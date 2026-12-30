import struct
from pathlib import Path

from chessbrain.storage import load_counts, record_game


def test_piece_assets_are_valid_pngs():
    piece_dir = Path(__file__).resolve().parents[1] / "chessbrain" / "pieces"
    expected = {
        "wk", "wq", "wr", "wb", "wn", "wp",
        "bk", "bq", "br", "bb", "bn", "bp",
    }
    assert {path.stem for path in piece_dir.glob("*.png")} == expected
    for code in expected:
        data = (piece_dir / f"{code}.png").read_bytes()
        assert data.startswith(bytes((137, 80, 78, 71, 13, 10, 26, 10)))
        assert struct.unpack(">II", data[16:24]) == (64, 64)


def test_load_counts_tracks_training_modes_and_stockfish_results(tmp_path, monkeypatch):
    from chessbrain import storage

    monkeypatch.setattr(storage, "data_directory", lambda: tmp_path)
    record_game(
        mode="self-play", result="1/2-1/2", plies=80,
        ai_color="both", learned_moves=40,
    )
    record_game(
        mode="stockfish-training", result="0-1", plies=65,
        ai_color="white", learned_moves=32, opponent_stage=0,
    )
    record_game(
        mode="stockfish-training", result="1-0", plies=74,
        ai_color="white", learned_moves=37, opponent_stage=2,
    )
    record_game(
        mode="stockfish-training", result="1/2-1/2", plies=50,
        ai_color="black", learned_moves=25, opponent_stage=2,
    )
    record_game(
        mode="human-game", result="1-0", plies=50,
        ai_color="black", learned_moves=25,
    )
    assert load_counts() == (5, 1, 3, 1, 1, 1, 2)
    assert storage.load_recent_stockfish_scores(2) == [1.0, 0.5]


def test_stockfish_difficulty_stage_persists(tmp_path, monkeypatch):
    from chessbrain import storage

    monkeypatch.setattr(storage, "data_directory", lambda: tmp_path)
    assert storage.load_training_stage() == 0
    storage.save_training_stage(4)
    assert storage.load_training_stage() == 4
    storage.save_training_stage(99)
    assert storage.load_training_stage() == 10
