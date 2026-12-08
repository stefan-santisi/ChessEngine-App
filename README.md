# ♟️ ChessEngine-App

A chess engine powered by a neural network that learned to play by **imitating Stockfish**, plus a browser app where you can play against it.

> **Status:** 🚧 In progress. The model and UI are being built from scratch.

---

## About

Most chess engines search millions of positions to find a good move. This one doesn't search at all. It looks at the board once and predicts the move a strong engine would play, using what it learned from watching Stockfish play itself.

The project is a hands-on way to learn the whole machine learning pipeline: generating data, encoding it, training a model, evaluating it, and serving it in a real app.

It is inspired by the freeCodeCamp article [Create a Self-Playing AI Chess Engine from Scratch](https://www.freecodecamp.org/news/create-a-self-playing-ai-chess-engine-from-scratch/).

## Features

- **Self-generated training data:** Stockfish self-play games, with some randomness so games aren't repeated.
- **Neural network move prediction:** a PyTorch model that scores all 4,672 possible chess moves and picks the best legal one.
- **Play in your browser:** drag-and-drop board with move validation, check and game-over detection, and a new game button.
- **Benchmarking:** automated matches against Stockfish and a random-move player to measure strength.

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
│   └── evaluate.py       # matches vs Stockfish / random
├── web/
│   ├── app.py            # Flask API
│   └── static/index.html # play UI
├── requirements.txt
└── README.md
```

## Getting started

### Prerequisites

- Python 3.10 or newer
- [Stockfish](https://stockfishchess.org/download/) installed (`brew install stockfish` on macOS, `sudo apt install stockfish` on Ubuntu)

### Install

```bash
git clone https://github.com/stefan-santisi/ChessEngine-App.git
cd ChessEngine-App
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Set the path to your Stockfish program in `src/config.py`.

### Train your own model

```bash
python src/generate_data.py --games 2000   # 1. generate self-play games
python src/build_dataset.py                # 2. encode them
python src/train.py                        # 3. train (saves models/best.pt)
python src/evaluate.py                     # 4. benchmark it
```

Watch training live with `tensorboard --logdir runs`.

### Play against it

```bash
python web/app.py
```

Then open [http://localhost:5000](http://localhost:5000) and make your move.

## Results

| Model | Training positions | Val. accuracy | vs Random | vs Stockfish (skill 0) |
|---|---|---|---|---|
| MLP v1 | – | – | – | – |

*Win / draw / loss over 20 games. To be filled in as models are trained.*

## Roadmap

- [ ] Data generation with Stockfish self-play
- [ ] Board and move encoding
- [ ] Train the baseline MLP
- [ ] Evaluation against Stockfish and a random player
- [ ] Flask API
- [ ] Browser play UI
- [ ] Play as Black, move list, undo
- [ ] CNN model and larger dataset
- [ ] Shallow search on top of the network's top moves

## Acknowledgements

- [Create a Self-Playing AI Chess Engine from Scratch](https://www.freecodecamp.org/news/create-a-self-playing-ai-chess-engine-from-scratch/) by Eivind Kjosbakken (freeCodeCamp)
- [Stockfish](https://stockfishchess.org/) and [python-chess](https://python-chess.readthedocs.io/)
- AlphaZero's move encoding, from DeepMind's [AlphaZero paper](https://arxiv.org/abs/1712.01815)

## License

No license chosen yet. Add one (for example, [MIT](https://choosealicense.com/licenses/mit/)) if you want others to reuse the code.
