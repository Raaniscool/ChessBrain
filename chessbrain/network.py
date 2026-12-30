"""A small, randomly initialized policy/value network for learning chess."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import chess
import numpy as np

INPUT_SIZE = 17 * 64
ACTION_SIZE = 64 * 64
HIDDEN_SIZE = 128


class ChessNetwork:
    """CPU-only neural network with no pretrained chess knowledge.

    The board is encoded from the side-to-move's perspective. A policy head
    scores from/to actions and a value head predicts the eventual result.
    Only legal actions are considered when selecting or training a move.
    """

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.params: dict[str, np.ndarray] = {
            "w1": (self.rng.standard_normal((INPUT_SIZE, HIDDEN_SIZE)) * np.sqrt(2.0 / INPUT_SIZE)).astype(np.float32),
            "b1": np.zeros(HIDDEN_SIZE, dtype=np.float32),
            "wp": (self.rng.standard_normal((HIDDEN_SIZE, ACTION_SIZE)) * np.sqrt(1.0 / HIDDEN_SIZE)).astype(np.float32),
            "bp": np.zeros(ACTION_SIZE, dtype=np.float32),
            "wv": (self.rng.standard_normal((HIDDEN_SIZE, 1)) * 0.01).astype(np.float32),
            "bv": np.zeros(1, dtype=np.float32),
        }
        self.m = {key: np.zeros_like(value) for key, value in self.params.items()}
        self.v = {key: np.zeros_like(value) for key, value in self.params.items()}
        self.optimizer_step = 0
        self.learning_rate = 0.0003
        self.value_weight = 0.5

    @staticmethod
    def _oriented_square(square: chess.Square, turn: chess.Color) -> int:
        return square if turn == chess.WHITE else square ^ 56

    @classmethod
    def encode(cls, board: chess.Board) -> np.ndarray:
        """Encode 12 piece planes, 4 castling planes, and an en-passant plane."""
        features = np.zeros((17, 64), dtype=np.float32)
        turn = board.turn
        for square, piece in board.piece_map().items():
            oriented = cls._oriented_square(square, turn)
            color_offset = 0 if piece.color == turn else 6
            features[color_offset + piece.piece_type - 1, oriented] = 1.0

        rights = (
            board.has_kingside_castling_rights(turn),
            board.has_queenside_castling_rights(turn),
            board.has_kingside_castling_rights(not turn),
            board.has_queenside_castling_rights(not turn),
        )
        for plane, enabled in enumerate(rights, start=12):
            if enabled:
                features[plane, :] = 1.0
        if board.ep_square is not None:
            features[16, cls._oriented_square(board.ep_square, turn)] = 1.0
        return features.reshape(INPUT_SIZE)

    @staticmethod
    def _action(move: chess.Move, turn: chess.Color) -> int:
        from_square = move.from_square if turn == chess.WHITE else move.from_square ^ 56
        to_square = move.to_square if turn == chess.WHITE else move.to_square ^ 56
        return from_square * 64 + to_square

    def _forward(self, inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.atleast_2d(inputs).astype(np.float32, copy=False)
        hidden = np.tanh(x @ self.params["w1"] + self.params["b1"])
        logits = hidden @ self.params["wp"] + self.params["bp"]
        values = np.tanh((hidden @ self.params["wv"] + self.params["bv"]).reshape(-1))
        return hidden, logits, values

    def select_move(
        self,
        board: chess.Board,
        *,
        sample: bool = False,
        temperature: float = 1.0,
    ) -> tuple[chess.Move, dict[str, Any]]:
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            raise ValueError("Cannot choose a move in a terminal position.")

        by_action: dict[int, list[chess.Move]] = {}
        for move in legal_moves:
            by_action.setdefault(self._action(move, board.turn), []).append(move)
        legal_actions = np.asarray(sorted(by_action), dtype=np.int32)

        encoded = self.encode(board)
        _, logits, _ = self._forward(encoded)
        legal_logits = logits[0, legal_actions].astype(np.float64)

        if sample:
            safe_temperature = max(float(temperature), 0.05)
            scaled = (legal_logits - np.max(legal_logits)) / safe_temperature
            probabilities = np.exp(scaled)
            probabilities /= np.sum(probabilities)
            selected_position = int(self.rng.choice(len(legal_actions), p=probabilities))
        else:
            selected_position = int(np.argmax(legal_logits))

        selected_action = int(legal_actions[selected_position])
        candidates = by_action[selected_action]
        # Promotions share one from/to action; queen is the default choice.
        move = next((candidate for candidate in candidates if candidate.promotion == chess.QUEEN), candidates[0])
        experience = {
            "x": encoded,
            "action": selected_action,
            "legal": legal_actions,
            "player": board.turn,
        }
        return move, experience

    @staticmethod
    def _softmax(values: np.ndarray) -> np.ndarray:
        shifted = values - np.max(values)
        exp_values = np.exp(shifted)
        return exp_values / max(float(np.sum(exp_values)), 1e-12)

    def train_samples(self, samples: list[tuple[dict[str, Any], float]], passes: int = 2) -> float:
        """Update policy and value heads from a completed game's results."""
        if not samples:
            return 0.0

        xs = np.stack([item[0]["x"] for item in samples]).astype(np.float32, copy=False)
        actions = [int(item[0]["action"]) for item in samples]
        legal_sets = [item[0]["legal"] for item in samples]
        targets = np.asarray([item[1] for item in samples], dtype=np.float32)
        count = len(samples)
        last_loss = 0.0

        for _ in range(max(1, passes)):
            hidden, logits, predictions = self._forward(xs)
            grad_logits = np.zeros_like(logits, dtype=np.float32)
            policy_loss = 0.0
            for row, legal in enumerate(legal_sets):
                local_probs = self._softmax(logits[row, legal].astype(np.float64)).astype(np.float32)
                action_positions = np.flatnonzero(legal == actions[row])
                if action_positions.size == 0:
                    continue
                advantage = float(np.clip(targets[row] - predictions[row], -1.0, 1.0))
                grad_logits[row, legal] = advantage * local_probs
                grad_logits[row, actions[row]] -= advantage
                chosen_prob = max(float(local_probs[int(action_positions[0])]), 1e-9)
                policy_loss += -advantage * float(np.log(chosen_prob))

            value_error = predictions - targets
            grad_value = (self.value_weight * value_error * (1.0 - predictions * predictions)).reshape(-1, 1)
            scale = 1.0 / count

            grads: dict[str, np.ndarray] = {}
            grads["wp"] = (hidden.T @ grad_logits) * scale
            grads["bp"] = np.sum(grad_logits, axis=0) * scale
            grad_hidden = grad_logits @ self.params["wp"].T + grad_value @ self.params["wv"].T
            grad_hidden *= (1.0 - hidden * hidden)
            grads["w1"] = (xs.T @ grad_hidden) * scale
            grads["b1"] = np.sum(grad_hidden, axis=0) * scale
            grads["wv"] = (hidden.T @ grad_value) * scale
            grads["bv"] = np.sum(grad_value, axis=0) * scale

            norm = float(np.sqrt(sum(float(np.sum(grad * grad)) for grad in grads.values())))
            if norm > 5.0:
                factor = 5.0 / norm
                grads = {key: grad * factor for key, grad in grads.items()}

            self.optimizer_step += 1
            beta1, beta2, epsilon = 0.9, 0.999, 1e-8
            correction1 = 1.0 - beta1 ** self.optimizer_step
            correction2 = 1.0 - beta2 ** self.optimizer_step
            for key, parameter in self.params.items():
                grad = grads[key]
                self.m[key] = beta1 * self.m[key] + (1.0 - beta1) * grad
                self.v[key] = beta2 * self.v[key] + (1.0 - beta2) * (grad * grad)
                m_hat = self.m[key] / correction1
                v_hat = self.v[key] / correction2
                parameter -= self.learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)

            last_loss = policy_loss * scale + float(np.mean(value_error * value_error))
        return last_loss

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        data: dict[str, np.ndarray] = {f"p_{key}": value for key, value in self.params.items()}
        data.update({f"m_{key}": value for key, value in self.m.items()})
        data.update({f"v_{key}": value for key, value in self.v.items()})
        data["optimizer_step"] = np.asarray([self.optimizer_step], dtype=np.int64)
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **data)
        os.replace(temporary, path)

    def load(self, path: Path) -> bool:
        if not path.exists():
            return False
        with np.load(path, allow_pickle=False) as data:
            for key, current in self.params.items():
                loaded = data[f"p_{key}"]
                if loaded.shape != current.shape:
                    raise ValueError(f"Checkpoint shape mismatch for {key}.")
                self.params[key] = loaded.astype(np.float32, copy=True)
                self.m[key] = data[f"m_{key}"].astype(np.float32, copy=True)
                self.v[key] = data[f"v_{key}"].astype(np.float32, copy=True)
            self.optimizer_step = int(data["optimizer_step"][0])
        return True
