"""Phase 6: train the model on the encoded dataset.

Reads   data/encoded/train_X.npy, train_y.npy, val_X.npy, val_y.npy
Writes  models/best.pt     - the best model so far (lowest validation loss, across all runs)
        models/best.json   - its validation loss and accuracy (like the article's bestModel.txt)
        runs/<timestamp>/  - TensorBoard logs

Usage:
    python3 src/train.py                          # defaults: 60 epochs, batch 256, Adam
    python3 src/train.py --epochs 30 --dropout 0.2
    python3 src/train.py --optimizer sgd --lr 0.001 --batch-size 4   # the article's exact settings

Watch it live in a second terminal:  tensorboard --logdir runs
"""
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

from model import ChessModel

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "encoded"
MODEL_DIR = ROOT / "models"
RUNS_DIR = ROOT / "runs"


def load_split(name):
    X = torch.from_numpy(np.load(DATA_DIR / f"{name}_X.npy")).float()
    y = torch.from_numpy(np.load(DATA_DIR / f"{name}_y.npy")).long()
    return TensorDataset(X, y)


def evaluate(model, loader, loss_fn, device):
    """Average loss and top-1 accuracy (how often the model picks Stockfish's move)."""
    model.eval()
    total_loss, correct, count = 0.0, 0, 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            out = model(X)
            total_loss += loss_fn(out, y).item() * len(y)
            correct += (out.argmax(dim=1) == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count


def previous_best_loss():
    info = MODEL_DIR / "best.json"
    if info.exists():
        return json.loads(info.read_text())["val_loss"]
    return float("inf")


def main():
    p = argparse.ArgumentParser(description="Train the chess model")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--hidden", type=int, default=1000, help="size of the hidden layers")
    p.add_argument("--patience", type=int, default=10,
                   help="stop if validation loss hasn't improved for this many epochs (0 = never stop early)")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    train_ds, val_ds = load_split("train"), load_split("val")
    print(f"Training positions: {len(train_ds):,}   Validation positions: {len(val_ds):,}")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1024, shuffle=False)

    model = ChessModel(hidden=args.hidden, dropout=args.dropout).to(device)
    loss_fn = nn.CrossEntropyLoss()
    if args.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)

    MODEL_DIR.mkdir(exist_ok=True)
    writer = SummaryWriter(RUNS_DIR / datetime.now().strftime("%Y%m%d-%H%M%S"))
    best_this_run = float("inf")
    best_ever = previous_best_loss()
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()
        running_loss, seen = 0.0, 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(X), y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(y)
            seen += len(y)
        train_loss = running_loss / seen
        val_loss, val_acc = evaluate(model, val_loader, loss_fn, device)

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("accuracy/val", val_acc, epoch)

        note = ""
        if val_loss < best_this_run:
            best_this_run = val_loss
            epochs_without_improvement = 0
            if val_loss < best_ever:
                best_ever = val_loss
                torch.save({"state_dict": model.state_dict(),
                            "hidden": args.hidden,
                            "dropout": args.dropout}, MODEL_DIR / "best.pt")
                (MODEL_DIR / "best.json").write_text(json.dumps(
                    {"val_loss": val_loss, "val_accuracy": val_acc, "epoch": epoch,
                     "train_positions": len(train_ds), "args": vars(args),
                     "saved_at": datetime.now().isoformat(timespec="seconds")}, indent=2))
                note = "  <- saved models/best.pt"
        else:
            epochs_without_improvement += 1

        print(f"Epoch {epoch:3d}/{args.epochs}  train loss {train_loss:.3f}  "
              f"val loss {val_loss:.3f}  val acc {val_acc:6.1%}  ({time.time() - start:.1f}s){note}")

        if args.patience and epochs_without_improvement >= args.patience:
            print(f"Validation loss hasn't improved for {args.patience} epochs - stopping early.")
            break

    writer.close()
    print(f"\nBest validation loss this run: {best_this_run:.3f}")
    print(f"Best validation loss ever:     {best_ever:.3f}  (models/best.pt)")


if __name__ == "__main__":
    main()