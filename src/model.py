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
    


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions; the input is added back at the end."""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + x)



class ChessCNN(nn.Module):
    def __init__(self, channels=64, blocks=6):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(14, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU())
        self.body = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])
        self.head = nn.Sequential(
            nn.Conv2d(channels, 32, 1), nn.ReLU(), nn.Flatten(),
            nn.Linear(32 * 64, NUM_MOVES))

    def forward(self, x):
        x = x.float().view(-1, 14, 8, 8)      # 896 numbers -> 14 planes of 8x8
        return self.head(self.body(self.stem(x)))

    @torch.no_grad()
    def predict_probs(self, x):
        self.eval()
        return torch.softmax(self.forward(x), dim=1)

def build_model(arch="mlp", **kwargs):
    if arch == "cnn":
        return ChessCNN(channels=kwargs.get("channels", 64), blocks=kwargs.get("blocks", 6))
    return ChessModel(hidden=kwargs.get("hidden", 1000), dropout=kwargs.get("dropout", 0.0))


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
    cnn = ChessCNN()
    assert cnn(batch).shape == (4, NUM_MOVES)
    print(f"CNN parameters: {sum(p.numel() for p in cnn.parameters()):,}")
    print("CNN OK")