"""Train the model. Works with the old Stockfish data and the packed Lichess data."""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

from model import build_model

ROOT = Path(__file__).resolve().parent.parent

def load_split(data_dir, name):
    X = torch.from_numpy(np.load(data_dir / f"{name}_X.npy"))   # stays uint8 (small)
    y = torch.from_numpy(np.load(data_dir / f"{name}_y.npy")).long()
    return TensorDataset(X, y)

def to_input(X):
    """Packed boards (112 bytes) -> 896 zeros and ones. Unpacked data passes through."""
    if X.shape[1] == 112:
        X = torch.from_numpy(np.unpackbits(X.numpy(), axis=1))
    return X.float()

def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss, correct, count = 0.0, 0, 0
    with torch.no_grad():
        for X, y in loader:
            X, y = to_input(X).to(device), y.to(device)
            out = model(X)
            total_loss += loss_fn(out, y).item() * len(y)
            correct += (out.argmax(dim=1) == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/encoded")
    p.add_argument("--arch", choices=["mlp", "cnn"], default="mlp")
    p.add_argument("--out", default="models/best.pt")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--blocks", type=int, default=6)
    p.add_argument("--hidden", type=int, default=1000)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--patience", type=int, default=3)
    args = p.parse_args()

    data_dir = ROOT / args.data_dir
    out_path = ROOT / args.out
    info_path = out_path.with_suffix(".json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_ds, val_ds = load_split(data_dir, "train"), load_split(data_dir, "val")
    print(f"Device: {device}   train: {len(train_ds):,}   val: {len(val_ds):,}")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=2048)

    model_args = {"arch": args.arch, "channels": args.channels, "blocks": args.blocks,
                  "hidden": args.hidden, "dropout": args.dropout}
    model = build_model(**model_args).to(device)
    print(f"Model: {args.arch}, {sum(p.numel() for p in model.parameters()):,} parameters")

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best = json.loads(info_path.read_text())["val_loss"] if info_path.exists() else float("inf")
    writer = SummaryWriter(ROOT / "runs" / f"{args.arch}-{datetime.now():%Y%m%d-%H%M%S}")
    bad_epochs = 0


    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()
        running, seen = 0.0, 0
        for X, y in train_loader:
            X, y = to_input(X).to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(X), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(y)
            seen += len(y)
        scheduler.step()
        train_loss = running / seen
        val_loss, val_acc = evaluate(model, val_loader, loss_fn, device)
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("accuracy/val", val_acc, epoch)

        note = ""
        if val_loss < best:
            best, bad_epochs = val_loss, 0
            torch.save({"state_dict": model.state_dict(), **model_args}, out_path)
            info_path.write_text(json.dumps({"val_loss": val_loss, "val_accuracy": val_acc,
                                             "epoch": epoch, "args": vars(args)}, indent=2))
            note = f"  <- saved {args.out}"
        else:
            bad_epochs += 1
        print(f"Epoch {epoch:2d}/{args.epochs}  train {train_loss:.3f}  val {val_loss:.3f}  "
              f"acc {val_acc:6.1%}  ({time.time() - start:.0f}s){note}")
        if args.patience and bad_epochs >= args.patience:
            print("No improvement - stopping early.")
            break
    writer.close()


if __name__ == "__main__":
    main()


