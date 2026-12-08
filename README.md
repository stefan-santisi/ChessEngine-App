# ♟️ ChessEngine-App

A chess engine powered by a neural network that learned to play by **imitating Stockfish**, plus a browser app where you can play against it.

> **Status:** ✅ v1 complete. The model trains end to end and you can play it in your browser. Improvements are on the roadmap.

---

## About

Most chess engines search millions of positions to find a good move. This one doesn't search at all. It looks at the board once and predicts the move a strong engine would play, using what it learned from watching Stockfish play itself.

The project is a hands-on way to learn the whole machine learning pipeline: generating data, encoding it, training a model, evaluating it, and serving it in a real app.

It is inspired by the freeCodeCamp article [Create a Self-Playing AI Chess Engine from Scratch](https://www.freecodecamp.org/news/create-a-self-playing-ai-chess-engine-from-scratch/).

## Features

- **Self-generated training data:** Stockfish self-play games, with some randomness so games aren't repeated.
- **Neural network move prediction:** a PyTorch model that scores all 4,672 possible chess moves and picks the best legal one.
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
│   ├── raw/              # generated games (not committed)
│   └── encoded/          # training arrays (not committed)
├── models/               # trained weights (not committed)
├── notebooks/            # experiments
├── src/
│   ├── config.py         # paths and settings
│   ├── generate_data.py  # Stockfish self-play
│   ├── encoding.py       # board and move encoding
│   ├── build_dataset.py  # raw games → training arrays
│   ├── model.py          # neural network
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

| Model | Training positions | Val. accuracy | Best epoch |
|---|---|---|---|
| MLP v1 (hidden 1000, Adam, lr 1e-3) | 198,306 | 10.2% | 4 of 60 |

**Simulations** (50 games each, colours swapped every game, temperature 0.3):

| Opponent | Wins | Draws | Losses | Score |
|---|---|---|---|---|
| Random mover | 3 | 43 | 4 | 49% |
| Stockfish (1320 Elo) | 0 | 1 | 49 | 1% |

Against the random mover, most games were drawn by threefold repetition or the move limit. The model plays sensible-looking moves but doesn't know how to finish a game.

Validation loss stopped improving after only a few epochs, which means the model starts overfitting early. More data and regularization are the next things to try.

## What I learned

- **Training & overfitting:** training loss kept going down while validation accuracy stopped improving after a few epochs. Saving the best checkpoint and stopping early matter more than training for many epochs. About 10% accuracy sounds low, but it is already enough to produce plausible opening moves.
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
- [ ] Try a CNN, if it gives better results than the MLP
- [ ] Shallow search on top of the network's top moves

## Acknowledgements

- [Create a Self-Playing AI Chess Engine from Scratch](https://www.freecodecamp.org/news/create-a-self-playing-ai-chess-engine-from-scratch/) by Eivind Kjosbakken (freeCodeCamp)
- [Stockfish](https://stockfishchess.org/) and [python-chess](https://python-chess.readthedocs.io/)
- AlphaZero's move encoding, from DeepMind's [AlphaZero paper](https://arxiv.org/abs/1712.01815)

## License

No license chosen yet. Add one (for example, [MIT](https://choosealicense.com/licenses/mit/)) if you want others to reuse the code.
