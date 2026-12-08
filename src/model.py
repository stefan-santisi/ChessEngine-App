"""Phase 5: the neural network (the article's MLP).

Input:  a batch of encoded boards, shape (batch, 896)
Output: a score (logit) for each of the 4672 possible moves, shape (batch, 4672)

No softmax in forward(): nn.CrossEntropyLoss applies it during training.
Use predict_probs() when you want probabilities.

Self-test:  python3 src/model.py
"""
import torch
import torch.nn as nn

from encoding import NUM_MOVES

INPUT_SIZE = 14 * 8 * 8  # 896


class ChessModel(nn.Module):
    def __init__(self, hidden=1000, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUT_SIZE, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 200), nn.ReLU(),
            nn.Linear(200, NUM_MOVES),
        )

    def forward(self, x):
        return self.net(x.float())

    @torch.no_grad()
    def predict_probs(self, x):
        """Probabilities for every move (rows sum to 1)."""
        self.eval()
        return torch.softmax(self.forward(x), dim=1)


if __name__ == "__main__":
    model = ChessModel()
    batch = torch.randint(0, 2, (4, INPUT_SIZE))
    out = model(batch)
    assert out.shape == (4, NUM_MOVES), out.shape
    probs = model.predict_probs(batch)
    assert torch.allclose(probs.sum(dim=1), torch.ones(4))
    params = sum(p.numel() for p in model.parameters())
    print(f"Output shape: {tuple(out.shape)}")
    print(f"Parameters:   {params:,}")
    print("Model OK")