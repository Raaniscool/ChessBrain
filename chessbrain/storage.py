"""Local checkpoint and game-history storage."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

APP_NAME = "ChessBrain"


def data_directory() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    location = base / APP_NAME
    location.mkdir(parents=True, exist_ok=True)
    return location


def history_path() -> Path:
    return data_directory() / "games.jsonl"


def load_counts() -> tuple[int, int, int]:
    total = self_play = stockfish = 0
    path = history_path()
    if not path.exists():
        return total, self_play, stockfish
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                total += 1
                self_play += int(item.get("mode") == "self-play")
                stockfish += int(item.get("mode") == "stockfish-training")
    except OSError:
        pass
    return total, self_play, stockfish


def record_game(*, mode: str, result: str, plies: int, ai_color: str, learned_moves: int) -> None:
    item: dict[str, Any] = {
        "time": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "result": result,
        "plies": int(plies),
        "ai_color": ai_color,
        "learned_moves": int(learned_moves),
    }
    with history_path().open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, separators=(",", ":")) + "\n")
