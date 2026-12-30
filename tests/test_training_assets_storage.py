import base64

from chessbrain.pieces_data import PIECE_PNGS
from chessbrain.storage import load_counts, record_game


def test_piece_assets_include_all_standard_png_pieces():
    assert set(PIECE_PNGS) == {
        "wk", "wq", "wr", "wb", "wn", "wp",
        "bk", "bq", "br", "bb", "bn", "bp",
    }
    for encoded in PIECE_PNGS.values():
        decoded = base64.b64decode(encoded, validate=True)
        assert decoded.startswith(bytes((137, 80, 78, 71, 13, 10, 26, 10)))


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
