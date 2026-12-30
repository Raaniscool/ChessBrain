# ChessBrain

ChessBrain is a small Windows desktop chess-learning experiment. Its neural network begins with random weights: there are no opening books, pretrained weights, chess-engine evaluations, or imported game datasets.

## What it does

- Lets you play legal chess against the network.
- Runs self-play games with the same network controlling both colors.
- Learns from completed outcomes with a policy-gradient move head and a value head.
- Saves model weights, optimizer state, and game summaries locally.
- Builds as a single Windows executable through GitHub Actions.

The first version uses a compact NumPy network so it can run on a CPU and keep the packaged app smaller than a PyTorch build. `python-chess` handles legal moves, check, castling, en passant, promotions, and game endings. The network only scores from/to actions that are legal in the current position.

## Important expectations

A randomly initialized network will play very badly at first. Outcome-only reinforcement learning is a difficult problem, and meaningful chess strength will require many games and careful evaluation. Self-play counts are experience counts, not an Elo rating. The app does not claim to become strong after a small training run.

The policy chooses the destination square and defaults to queen promotion. It does not yet learn underpromotion choices, use search, or understand chess rules internally. The chess rules are supplied by the legal-move library; the neural network learns move preferences from outcomes.

## Run from source

Python 3.10 or newer is recommended.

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
