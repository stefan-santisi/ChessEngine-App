from stockfish import Stockfish
sf = Stockfish(path="/usr/games/stockfish")
print(sf.get_best_move())