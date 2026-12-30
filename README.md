# ChessBrain

ChessBrain is a small Windows desktop chess-learning experiment. Its neural network begins with random weights: there are no opening books, pretrained weights, or imported game datasets. Stockfish can optionally act as an external training opponent, but its evaluation scores are not used as direct network targets.

## What it does

- Lets you play legal chess against the network.
- Runs self-play games with the same network controlling both colors.
- Trains against an optional weakened Stockfish opponent, alternating ChessBrain's color each game.
- Supports continuous training that keeps starting games until you stop it.
- Learns from completed outcomes with a policy-gradient move head and a value head.
- Saves model weights, optimizer state, and game summaries locally.
- Uses the Standard SVG chess pieces adapted from the ChessAI project.
- Builds as a single Windows executable through GitHub Actions.

The first version uses a compact NumPy network so it can run on a CPU and keep the packaged app smaller than a PyTorch build. `python-chess` handles legal moves, check, castling, en passant, promotions, and game endings. The network only scores from/to actions that are legal in the current position.

## Important expectations

A randomly initialized network will play very badly at first. Outcome-only reinforcement learning is a difficult problem, and meaningful chess strength will require many games and careful evaluation. Self-play counts are experience counts, not an Elo rating. The app does not claim to become strong after a small training run.

The policy chooses the destination square and defaults to queen promotion. It does not yet learn underpromotion choices, use search itself, or understand chess rules internally. The chess rules are supplied by the legal-move library; the neural network learns move preferences from outcomes.

The Windows build renders the ChessAI SVG sprite sheet into twelve transparent PNG piece images before packaging them into the executable. The original SVG and its attribution are kept in `assets/pieces/`.

## Training against Stockfish

1. Install a Windows Stockfish build from [stockfishchess.org/download](https://stockfishchess.org/download/).
2. In ChessBrain, choose **Stockfish (weak preset)** and browse to the **stockfish.exe** file.
3. Set a game count, or tick **Continuous mode** to keep training until you press **Stop after current game**.

The weak preset uses Stockfish's lowest supported skill/Elo settings where available, short searches, and randomized selection among several candidate moves. It is intended to approximate a weak, roughly 1000-level practice opponent, but it is **not calibrated to exactly 1000 Elo**. Stockfish builds may enforce a minimum UCI Elo above 1000. The Stockfish executable is a separate download and is not bundled into ChessBrain.\n\nAfter 20 Stockfish games, ChessBrain checks its most recent 20 results. If it scores at least 70%, the app raises the supported Stockfish strength settings by one stage (up to 10). This is a practical difficulty ladder, not a measured Elo rating. Results and the current stage are saved in the game history.

Choose **Self-play** to train against itself instead. Continuous mode works with either opponent. Checkpoints are saved every five games and again when training stops. The training history records the opponent mode, result, side played by ChessBrain, and number of learned moves.

The current learner still uses the same game-result learning method: all ChessBrain decisions from a win or loss receive the same outcome signal. More training games do not guarantee improvement, so playing strength should be checked with separate evaluation matches. Continuous mode is intended to be stopped manually; it does not make the application train after it has been closed.

## Run from source

Python 3.10 or newer is recommended. If you want the ChessAI pieces when running from source, render them first on a system with Cairo installed:

```bash
python -m pip install cairosvg
python scripts/render_pieces.py
```

CairoSVG's Windows setup also needs a Cairo runtime. Without rendered images, the app falls back to Unicode piece symbols.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m chessbrain
```

## Build locally on Windows

```powershell
python -m pip install -r requirements-build.txt
pyinstaller --noconfirm --clean --onefile --windowed --name ChessBrain --collect-all chess --collect-all numpy chessbrain/__main__.py
```

The executable is created at `dist\ChessBrain.exe`.

## Training data location

- Windows: `%LOCALAPPDATA%\ChessBrain\`
- Linux/macOS: `~/.local/share/ChessBrain/`

`chessbrain.npz` stores the network and optimizer state. `games.jsonl` stores completed-game summaries. These files remain separate from the executable so app updates do not erase training.

## GitHub Actions build

Every push to `main` runs tests and creates the Windows executable. Open the repository's **Actions** tab, select **Build Windows executable**, open the latest successful run, and download the `ChessBrain-Windows-x64` artifact.

## Current learning method

The input has 17 board planes from the side-to-move's perspective. A shared hidden layer feeds a 4096-action policy head and a scalar value head. During self-play, legal moves are sampled from the network's policy. At the end of each game, positions are labeled by the result from the perspective of the player who was to move, and the policy/value heads are updated with a small Adam optimizer.

This is an intentionally simple first experiment, not a state-of-the-art chess engine. Future versions can add replay buffers, tournament evaluation, search, richer action encoding, and stronger learning algorithms while preserving the from-scratch starting point.
