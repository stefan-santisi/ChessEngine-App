# ♟️ ChessEngine-App

A chess engine powered by a neural network that learned to play by **imitating Stockfish**, plus a browser app where you can play against it.

> **Status:** ✅ v2. A residual CNN trained on Lichess elite games now replaces the first MLP. It predicts the right move 3× more often and beats a random mover in every game it doesn't draw. Further improvements are on the roadmap.

---

## About

Most chess engines search millions of positions to find a good move. This one doesn't search at all. It looks at the board once and predicts the move a strong player would make. The first version (MLP v1) learned by watching Stockfish play itself. The current version (CNN v2) learned from the winning side of strong human games on Lichess.

The project is a hands-on way to learn the whole machine learning pipeline: generating data, encoding it, training a model, evaluating it, and serving it in a real app.

It is inspired by the freeCodeCamp article [Create a Self-Playing AI Chess Engine from Scratch](https://www.freecodecamp.org/news/create-a-self-playing-ai-chess-engine-from-scratch/).

## Features

- **Two data sources:** Stockfish self-play games (with some randomness so games aren't repeated), and Lichess elite games imported from PGN.
- **Two models:** a baseline MLP and a residual CNN. Both score all 4,672 possible chess moves and pick the best legal one. The CNN is the default.
- **Play in your browser:**
  - Drag-and-drop board that only allows legal moves.
  - Play as White or Black, undo, and a move list.
  - Last-move highlight, plus check and game-over detection.
  - A panel with the AI's top 3 moves and their probabilities.
  - A temperature slider to make the AI more varied.
- **Opponents and model vs model:** play against my model, Stockfish (1320 Elo) or a random mover, or watch any two of them play each other.
- **Simulations:** play 50 (or up to 500) games between two players with colours swapped each game, and see wins, draws, losses and how the games ended.

## How it works

```
 Stockfish self-play ──► (position, move) pairs ──► encode as tensors
                                                          │
                                                          ▼
 Browser UI ◄──► Flask API ◄──► trained model ◄── train with PyTorch
```

1. **Generate data.** Stockfish plays thousands of games against itself. Every position and the move chosen are saved.
2. **Encode.** Each board becomes an 8×8×14 grid of piece and repetition planes. Each move becomes one of 4,672 classes (AlphaZero-style encoding: 64 from-squares × 73 move types).
3. **Train.** A neural network learns to predict Stockfish's move from the position, using cross-entropy loss.
4. **Play.** The model's highest-scoring legal move is played. A Flask API serves the move to the web UI.

## The CNN model (v2)

The MLP stopped improving at about 10% accuracy after just a few epochs, so v2 changes both the **data** and the **architecture**.

### Data: Lichess elite games

`src/import_pgn.py` reads games from the [Lichess Elite Database](https://database.nikonoid.ru/) (`lichess_elite_2023-01.pgn`, games between strong players) and filters them:

- **Decisive games only.** Draws and unfinished games are dropped, and so are games lost on time, because the loser's last moves there are often not real chess decisions.
- **At least 20 moves long**, so very short games are skipped.
- **Only the winner's moves are encoded**, so the model learns from the side that played better.
- **The first 5 moves are skipped**, so the data isn't dominated by the same few openings.
- **Train/validation are split by game** (10% validation), so positions from one game never end up on both sides.
- Boards are **bit-packed** (896 bits → 112 bytes) to keep 1M positions small on disk. `train.py` unpacks them on the fly.

The result is **901,216 training positions and 98,818 validation positions**, about 4.5× more than the Stockfish dataset and from a much wider range of games.

### Architecture: a small residual network

Instead of flattening the board into 896 numbers, the CNN keeps it as an image: **14 planes of 8×8**. A 3×3 convolution sees a square and its neighbours, so patterns like pawn chains, attacked squares and king safety are learned once and reused everywhere on the board.

```
input 14×8×8
  └─ stem:   3×3 conv → 64 channels, BatchNorm, ReLU
  └─ body:   6 × residual block
  │            (3×3 conv, BN, ReLU, 3×3 conv, BN, + skip connection, ReLU)
  └─ head:   1×1 conv → 32 channels, ReLU, flatten (2,048)
             Linear 2,048 → 4,672 move logits
```

- **Residual blocks** add each block's input back to its output. This lets a deeper network (13 conv layers) train smoothly without the signal fading.
- **BatchNorm** keeps activations at a steady scale and speeds up training.
- About **10.0M parameters** (the MLP has about 4.0M). Most of them sit in the final linear layer that maps to the 4,672 moves.

The code is in `src/model.py` (`ResidualBlock`, `ChessCNN`). `build_model(arch=...)` picks MLP or CNN, and the architecture is saved in the checkpoint, so `engine.py` rebuilds the right model automatically.

### Training

| Setting | Value |
|---|---|
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4 |
| LR schedule | Cosine annealing |
| Batch size | 512 |
| Epochs | up to 8, early stopping with patience 3 |
| Loss | Cross-entropy over 4,672 moves |
| Best checkpoint | epoch 2, val loss 2.50, **val accuracy 32.4%** |

To rebuild it:

```bash
python3 src/import_pgn.py data/pgn/lichess_elite_2023-01.pgn    # → data/encoded_lichess/
python3 src/train.py --arch cnn --data-dir data/encoded_lichess \
    --out models/lichess_cnn.pt --epochs 8 --batch-size 512
```

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.10+, JavaScript |
| Chess logic | [python-chess](https://python-chess.readthedocs.io/), [chess.js](https://github.com/jhlywa/chess.js) |
| Data source | [Stockfish](https://stockfishchess.org/) |
| Machine learning | [PyTorch](https://pytorch.org/), NumPy, TensorBoard |
| Backend | [Flask](https://flask.palletsprojects.com/) |
| Frontend | [chessboard.js](https://chessboardjs.com/) |

## Project structure

```
ChessEngine-App/
├── data/
│   ├── raw/              # Stockfish self-play games (not committed)
│   ├── encoded/          # Stockfish training arrays (not committed)
│   ├── pgn/              # Lichess PGN downloads (not committed)
│   └── encoded_lichess/  # Lichess training arrays, bit-packed (not committed)
├── models/               # trained weights + .json training info (not committed)
├── runs/                 # TensorBoard logs
├── notebooks/            # experiments
├── src/
│   ├── config.py         # paths and settings
│   ├── generate_data.py  # Stockfish self-play
│   ├── encoding.py       # board and move encoding
│   ├── build_dataset.py  # raw games → training arrays
│   ├── import_pgn.py     # Lichess PGN → training arrays
│   ├── model.py          # MLP and residual CNN
│   ├── train.py          # training loop
│   ├── engine.py         # load model, pick moves
│   └── smoke_test.py     # checks Stockfish is installed
├── web/
│   ├── app.py            # Flask API
│   ├── players.py        # the opponents (my model, Stockfish, random)
│   ├── simulate.py       # runs many games in the background
│   └── static/index.html # play UI
└── README.md
```

## Getting started

### Prerequisites

- Python 3.10 or newer
- [Stockfish](https://stockfishchess.org/download/) installed (`brew install stockfish` on macOS, `sudo apt install stockfish` on Ubuntu/Mint)

### Install

```bash
git clone https://github.com/stefan-santisi/ChessEngine-App.git
cd ChessEngine-App
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install chess stockfish torch numpy flask tensorboard tqdm
```

`STOCKFISH_PATH` in `src/config.py` defaults to `/usr/games/stockfish`. Change it if your Stockfish is installed somewhere else.

### Train your own model

```bash
python3 src/generate_data.py --games 2000 --workers 4   # 1. generate self-play games (--depth sets Stockfish's strength)
python3 src/build_dataset.py                            # 2. encode them
python3 src/train.py                                    # 3. train (saves models/best.pt)
```

To train the CNN on Lichess games instead, download a month from the [Lichess Elite Database](https://database.nikonoid.ru/) into `data/pgn/` and follow the steps in [The CNN model (v2)](#the-cnn-model-v2). `engine.py` loads `models/lichess_cnn.pt` by default. Change `MODEL_PATH` there to use another checkpoint.

Watch training live with `tensorboard --logdir runs`. Check the engine with `python3 src/engine.py`, which plays one full game against itself.

### Play against it

```bash
source .venv/bin/activate
python3 web/app.py
```

Then open [http://127.0.0.1:5000](http://127.0.0.1:5000) and make your move.

- **New game** starts with you as White. **Play as Black** flips the board, and the AI moves first.
- **Undo** takes back your last move and the AI's reply.
- **Temperature** 0 means the AI always plays its top move. Higher values make it sample more random moves.
- Switch **Mode** to *Model vs model* to watch two players, or to simulate a batch of games.

## Results

| Model | Data | Training positions | Parameters | Val. accuracy | Best epoch |
|---|---|---|---|---|---|
| MLP v1 (hidden 1000, Adam, lr 1e-3) | Stockfish self-play | 198,306 | ~4.0M | 10.2% | 4 of 60 |
| **CNN v2** (64 ch × 6 res. blocks, AdamW) | Lichess elite, winners' moves | 901,216 | ~10.0M | **32.4%** | 2 of 8 |

**Simulations** (50 games each, colours swapped every game, temperature 0.3):

| Model | Opponent | Wins | Draws | Losses | Score |
|---|---|---|---|---|---|
| MLP v1 | Random mover | 3 | 43 | 4 | 49% |
| **CNN v2** | Random mover | **24** | 26 | **0** | **74%** |
| MLP v1 | Stockfish (1320 Elo) | 0 | 1 | 49 | 1% |
| **CNN v2** | Stockfish (1320 Elo) | 0 | **4** | 46 | **4%** |

How the CNN's games ended:

| Opponent | Checkmate | Stalemate | Threefold | Fifty moves | Insuff. material | Avg. length |
|---|---|---|---|---|---|---|
| Random mover | 24 (all CNN wins) | 21 | 5 | 0 | 0 | 40 moves |
| Stockfish (1320 Elo) | 46 (all CNN losses) | 1 | 1 | 1 | 1 | 41.6 moves |

**MLP v1.** Against the random mover, most games were drawn by threefold repetition or the move limit. The model played sensible-looking moves but didn't know how to finish a game, so it scored no better than a coin flip against an opponent that picks moves at random. Validation loss stopped improving after only a few epochs, which means it started overfitting early.

**CNN v2.** It is clearly stronger:

- **Against the random mover** it never lost and won 24 of 50 games, equally as White and as Black (12 each). It now wins material and gets winning positions in every game. The remaining weakness is finishing: **21 of the 26 draws were stalemates**. The model learned from human games, where the losing side usually resigns long before mate, so it has seen very few "king alone in the corner" positions and often takes away the last legal move instead of giving mate.
- **Against Stockfish 1320** it still loses almost every game, but it lasts about 42 moves on average and drew 4 games (1 threefold repetition, 1 fifty-move, 1 stalemate, 1 insufficient material). Without any search, it can't see tactics a few moves deep, and a low-Elo Stockfish still punishes that.

Note: 50 games per match is a small sample, so the percentages are rough.

## What I learned

- **Training & overfitting:** training loss kept going down while validation accuracy stopped improving after a few epochs. Saving the best checkpoint and stopping early matter more than training for many epochs. About 10% accuracy sounds low, but it is already enough to produce plausible opening moves.
- **Data and architecture beat more epochs:** switching to 4.5× more (and more varied) data and a convolutional network tripled validation accuracy, from 10% to 32%. Longer training of the MLP never came close. Where the data comes from also shows up in how the model plays: it learned from games that end in resignation, so it is good at winning material but bad at delivering mate.
- **Serving a model:** wrapping a PyTorch model in a Flask API and connecting it to a browser UI. Small details matter: the model is loaded once at startup, and since the API only receives a FEN (no move history), the browser has to track repetitions itself.

## Roadmap

- [x] Data generation with Stockfish self-play
- [x] Board and move encoding
- [x] Train the baseline MLP
- [x] Flask API
- [x] Browser play UI
- [x] Play as Black, move list, undo
- [x] Add more models to the web app (Stockfish, random mover), model vs model, and 50-game simulations
- [ ] Train the current model more and improve it (more data, tuning, regularization)
- [x] Try a CNN: a residual CNN on Lichess elite games, at 32% accuracy vs 10% for the MLP
- [ ] Teach it to finish games (endgame / checkmate data) to cut down on stalemates
- [ ] Shallow search on top of the network's top moves

## Acknowledgements

- [Create a Self-Playing AI Chess Engine from Scratch](https://www.freecodecamp.org/news/create-a-self-playing-ai-chess-engine-from-scratch/) by Eivind Kjosbakken (freeCodeCamp)
- [Stockfish](https://stockfishchess.org/) and [python-chess](https://python-chess.readthedocs.io/)
- AlphaZero's move encoding, from DeepMind's [AlphaZero paper](https://arxiv.org/abs/1712.01815)

## License

No license chosen yet. Add one (for example, [MIT](https://choosealicense.com/licenses/mit/)) if you want others to reuse the code.
