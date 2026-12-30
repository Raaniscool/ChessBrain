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


def _stockfish_score(item: dict[str, Any]) -> float | None:
    if item.get("mode") != "stockfish-training":
        return None
    result = item.get("result")
    ai_color = item.get("ai_color")
    if result == "1/2-1/2":
        return 0.5
    if result == "1-0":
        return 1.0 if ai_color == "white" else 0.0
    if result == "0-1":
        return 1.0 if ai_color == "black" else 0.0
    return None


def load_counts() -> tuple[int, int, int, int, int, int, int]:
    total = self_play = stockfish = wins = draws = losses = stage = 0
    path = history_path()
    if not path.exists():
        return total, self_play, stockfish, wins, draws, losses, stage
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                total += 1
                mode = item.get("mode")
                self_play += int(mode == "self-play")
                stockfish += int(mode == "stockfish-training")
                if mode == "stockfish-training":
                    score = _stockfish_score(item)
                    if score == 1.0:
                        wins += 1
                    elif score == 0.5:
                        draws += 1
                    elif score == 0.0:
                        losses += 1
                    stage = max(stage, int(item.get("opponent_stage", 0) or 0))
    except OSError:
        pass
    return total, self_play, stockfish, wins, draws, losses, stage


def load_recent_stockfish_scores(limit: int = 20) -> list[float]:
    if limit < 1:
        return []
    scores: list[float] = []
    path = history_path()
    if not path.exists():
        return scores
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                score = _stockfish_score(item)
                if score is not None:
                    scores.append(score)
    except OSError:
        pass
    return scores[-limit:]


def record_game(
    *,
    mode: str,
    result: str,
    plies: int,
    ai_color: str,
    learned_moves: int,
    opponent_stage: int | None = None,
) -> None:
    item: dict[str, Any] = {
        "time": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "result": result,
        "plies": int(plies),
        "ai_color": ai_color,
        "learned_moves": int(learned_moves),
    }
    if opponent_stage is not None:
        item["opponent_stage"] = int(opponent_stage)
    with history_path().open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, separators=(",", ":")) + "\n")


def training_state_path() -> Path:
    return data_directory() / "training_state.json"


def load_training_stage() -> int:
    path = training_state_path()
    if not path.exists():
        return 0
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return max(0, min(10, int(data.get("stockfish_stage", 0))))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return 0


def save_training_stage(stage: int) -> None:
    safe_stage = max(0, min(10, int(stage)))
    path = training_state_path()
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps({"stockfish_stage": safe_stage}, separators=(",", ":")),
        encoding="utf-8",
    )
    os.replace(temporary, path)
