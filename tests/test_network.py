import chess
import numpy as np

from chessbrain.network import ChessNetwork, INPUT_SIZE


def test_random_network_only_selects_legal_moves():
    network = ChessNetwork(seed=7)
    board = chess.Board()
    for _ in range(30):
        move, experience = network.select_move(board, sample=True)
        assert move in board.legal_moves
        assert experience["action"] in experience["legal"]
        board.push(move)
        if board.is_game_over(claim_draw=True):
            break


def test_board_encoding_has_expected_shape_and_turn_perspective():
    board = chess.Board()
    white = ChessNetwork.encode(board)
    board.push_uci("e2e4")
    black = ChessNetwork.encode(board)
    assert white.shape == (INPUT_SIZE,)
    assert black.shape == (INPUT_SIZE,)
    assert np.count_nonzero(white.reshape(17, 64)[:12]) == 32
    assert np.count_nonzero(black.reshape(17, 64)[:12]) == 32


def test_training_changes_weights_and_checkpoint_round_trips(tmp_path):
    network = ChessNetwork(seed=11)
    board = chess.Board()
    records = []
    for _ in range(8):
        move, experience = network.select_move(board, sample=True)
        records.append((experience, 1.0 if board.turn == chess.WHITE else -1.0))
        board.push(move)
    before = network.params["wp"].copy()
    loss = network.train_samples(records)
    assert np.isfinite(loss)
    assert not np.array_equal(before, network.params["wp"])

    path = tmp_path / "model.npz"
    network.save(path)
    restored = ChessNetwork(seed=99)
    assert restored.load(path)
    for key in network.params:
        np.testing.assert_allclose(restored.params[key], network.params[key])


def test_promotion_choice_is_a_legal_queen_promotion():
    network = ChessNetwork(seed=2)
    board = chess.Board("7k/P7/8/8/8/8/8/7K w - - 0 1")
    move, _ = network.select_move(board)
    assert move in board.legal_moves
    if move.from_square == chess.A7 and move.to_square == chess.A8:
        assert move.promotion == chess.QUEEN
