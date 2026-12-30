from __future__ import annotations

import threading
import tkinter as tk
from tkinter import ttk, messagebox
from typing import Any

import chess

from .network import ChessNetwork
from .storage import data_directory, load_counts, record_game

BG = "#101714"
PANEL = "#18231F"
PANEL_LIGHT = "#202E28"
TEXT = "#F1F4ED"
MUTED = "#A2B2A8"
ACCENT = "#C9A85B"
BOARD_LIGHT = "#E6E0CE"
BOARD_DARK = "#557266"
SELECTED = "#E4C36B"
LAST_MOVE = "#9DBA82"

PIECES = {
    (chess.WHITE, chess.KING): "♔", (chess.WHITE, chess.QUEEN): "♕",
    (chess.WHITE, chess.ROOK): "♖", (chess.WHITE, chess.BISHOP): "♗",
    (chess.WHITE, chess.KNIGHT): "♘", (chess.WHITE, chess.PAWN): "♙",
    (chess.BLACK, chess.KING): "♚", (chess.BLACK, chess.QUEEN): "♛",
    (chess.BLACK, chess.ROOK): "♜", (chess.BLACK, chess.BISHOP): "♝",
    (chess.BLACK, chess.KNIGHT): "♞", (chess.BLACK, chess.PAWN): "♟",
}


class ChessBrainApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("ChessBrain | Learn from zero")
        root.configure(bg=BG)
        root.geometry("1240x800")
        root.minsize(1080, 730)

        self.data_dir = data_directory()
        self.checkpoint = self.data_dir / "chessbrain.npz"
        self.network = ChessNetwork()
        try:
            loaded = self.network.load(self.checkpoint)
        except Exception as exc:
            loaded = False
            messagebox.showwarning("Checkpoint problem", f"A fresh random network will be used.\n\n{exc}")
        self.games_total, self.self_play_total = load_counts()

        self.board = chess.Board()
        self.user_color = chess.WHITE
        self.ai_color = chess.BLACK
        self.selected: chess.Square | None = None
        self.last_move: chess.Move | None = None
        self.move_rows: list[list[str]] = []
        self.ai_experiences: list[dict[str, Any]] = []
        self.game_finished = False
        self.training = False
        self.closing = False
        self.stop_event = threading.Event()

        self.side_var = tk.StringVar(value="White")
        self.games_var = tk.StringVar(value="25")
        self.status_var = tk.StringVar(value="Your move. ChessBrain has random initial weights.")
        self.network_status_var = tk.StringVar(value="Saved checkpoint loaded" if loaded else "Fresh random initialization")
        self.progress_var = tk.StringVar(value="Ready to learn")
        self.stats_var = tk.StringVar()

        self._styles()
        self._build()
        self._refresh_stats()
        self._draw_board()
        root.protocol("WM_DELETE_WINDOW", self._close)

    def _styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Brain.TCombobox", fieldbackground=PANEL_LIGHT, background=PANEL_LIGHT, foreground=TEXT, arrowcolor=TEXT)
        style.configure("Brain.Horizontal.TProgressbar", troughcolor=PANEL_LIGHT, background=ACCENT)

    def _section(self, parent: tk.Widget, title: str) -> tk.Frame:
        frame = tk.Frame(parent, bg=PANEL, highlightthickness=1, highlightbackground="#2A3932")
        tk.Label(frame, text=title.upper(), bg=PANEL, fg=MUTED, font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=13, pady=(12, 8))
        return frame

    def _button(self, parent: tk.Widget, label: str, command: Any, primary: bool = False) -> tk.Button:
        bg, fg = (ACCENT, "#1B211D") if primary else (PANEL_LIGHT, TEXT)
        return tk.Button(
            parent, text=label, command=command, bg=bg, fg=fg,
            activebackground="#D9BD7C" if primary else "#2B3D34",
            activeforeground=fg, relief="flat", bd=0, padx=9, pady=9,
            cursor="hand2", font=("Segoe UI", 9, "bold" if primary else "normal"),
            disabledforeground="#65756C",
        )

    def _build(self) -> None:
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=24, pady=(20, 14))
        tk.Label(header, text="CHESSBRAIN", bg=BG, fg=TEXT, font=("Segoe UI", 22, "bold")).pack(side="left")
        tk.Label(header, text="A chess network learning from zero", bg=BG, fg=MUTED, font=("Segoe UI", 10)).pack(side="left", padx=14, pady=(7, 0))
        tk.Label(header, text="NO OPENING BOOK · NO PRETRAINED WEIGHTS", bg=BG, fg=ACCENT, font=("Segoe UI", 9, "bold")).pack(side="right", pady=8)

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=20, pady=(0, 18))
        body.grid_columnconfigure(0, minsize=218)
        body.grid_columnconfigure(1, weight=1)
        body.grid_columnconfigure(2, minsize=232)
        body.grid_rowconfigure(0, weight=1)

        self._build_controls(body)
        self._build_board_panel(body)
        self._build_history_panel(body)

    def _build_controls(self, parent: tk.Frame) -> None:
        left = tk.Frame(parent, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        game = self._section(left, "Game setup")
        game.pack(fill="x", pady=(0, 11))
        tk.Label(game, text="Play as", bg=PANEL, fg=TEXT, font=("Segoe UI", 9)).pack(anchor="w", padx=13)
        self.side_box = ttk.Combobox(game, textvariable=self.side_var, values=("White", "Black"), state="readonly", style="Brain.TCombobox")
        self.side_box.pack(fill="x", padx=13, pady=(5, 9))
        self.side_box.bind("<<ComboboxSelected>>", lambda _event: self.new_game())
        self._button(game, "New game", self.new_game, True).pack(fill="x", padx=13, pady=(0, 13))

        training = self._section(left, "Self-play training")
        training.pack(fill="x", pady=(0, 11))
        tk.Label(training, text="Games to run", bg=PANEL, fg=TEXT, font=("Segoe UI", 9)).pack(anchor="w", padx=13)
        tk.Spinbox(training, from_=1, to=5000, textvariable=self.games_var, bg=PANEL_LIGHT, fg=TEXT,
                   insertbackground=TEXT, buttonbackground=PANEL_LIGHT, relief="flat", font=("Segoe UI", 10)).pack(fill="x", padx=13, pady=(5, 9))
        self.train_button = self._button(training, "Train through self-play", self.start_training, True)
        self.train_button.pack(fill="x", padx=13, pady=(0, 7))
        self.stop_button = self._button(training, "Stop after this game", self.stop_training)
        self.stop_button.pack(fill="x", padx=13, pady=(0, 10))
        self.stop_button.configure(state="disabled")
        self.progress = ttk.Progressbar(training, style="Brain.Horizontal.TProgressbar", maximum=100)
        self.progress.pack(fill="x", padx=13, pady=(0, 6))
        tk.Label(training, textvariable=self.progress_var, bg=PANEL, fg=MUTED, wraplength=185,
                 justify="left", font=("Segoe UI", 8)).pack(anchor="w", padx=13, pady=(0, 12))

        explainer = self._section(left, "Learning method")
        explainer.pack(fill="x")
        tk.Label(
            explainer,
            text="Random network weights. It plays both colors, records its decisions, and updates from the final game result. No search engine or opening book is used.",
            bg=PANEL, fg=MUTED, wraplength=185, justify="left", font=("Segoe UI", 9),
        ).pack(anchor="w", padx=13, pady=(0, 13))

    def _build_board_panel(self, parent: tk.Frame) -> None:
        center = tk.Frame(parent, bg=BG)
        center.grid(row=0, column=1, sticky="nsew", padx=8)
        tk.Label(center, textvariable=self.status_var, bg=BG, fg=TEXT, font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 10))
        self.board_size = 560
        self.canvas = tk.Canvas(center, width=self.board_size, height=self.board_size, bg=BOARD_DARK, highlightthickness=0)
        self.canvas.pack(anchor="center")
        self.canvas.bind("<Button-1>", self._board_click)
        tk.Label(center, text="Select a piece, then select a highlighted legal destination. Promotions default to queen.",
                 bg=BG, fg=MUTED, font=("Segoe UI", 8)).pack(anchor="w", pady=(9, 0))

    def _build_history_panel(self, parent: tk.Frame) -> None:
        right = tk.Frame(parent, bg=BG)
        right.grid(row=0, column=2, sticky="nsew", padx=(10, 0))

        stats = self._section(right, "Network status")
        stats.pack(fill="x", pady=(0, 11))
        tk.Label(stats, textvariable=self.network_status_var, bg=PANEL, fg=ACCENT, wraplength=200,
                 justify="left", font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=13, pady=(0, 8))
        tk.Label(stats, textvariable=self.stats_var, bg=PANEL, fg=TEXT, justify="left",
                 font=("Segoe UI", 9)).pack(anchor="w", padx=13, pady=(0, 12))

        history = self._section(right, "Move history")
        history.pack(fill="both", expand=True, pady=(0, 11))
        self.moves = tk.Text(history, bg=PANEL_LIGHT, fg=TEXT, insertbackground=TEXT, relief="flat",
                             wrap="word", font=("Consolas", 9), padx=8, pady=8, state="disabled")
        self.moves.pack(fill="both", expand=True, padx=9, pady=(0, 10))

        result = self._section(right, "Record result")
        result.pack(fill="x")
        tk.Label(result, text="Use if you resign or end a game early.", bg=PANEL, fg=MUTED,
                 wraplength=200, justify="left", font=("Segoe UI", 8)).pack(anchor="w", padx=13, pady=(0, 7))
        row = tk.Frame(result, bg=PANEL)
        row.pack(fill="x", padx=8, pady=(0, 10))
        self._button(row, "You won", lambda: self._manual_result("human")).pack(side="left", expand=True, fill="x", padx=2)
        self._button(row, "AI won", lambda: self._manual_result("ai")).pack(side="left", expand=True, fill="x", padx=2)
        self._button(row, "Draw", lambda: self._manual_result("draw")).pack(side="left", expand=True, fill="x", padx=2)

    def _refresh_stats(self) -> None:
        self.stats_var.set(
            f"Games recorded: {self.games_total}\nSelf-play games: {self.self_play_total}\nOptimizer updates: {self.network.optimizer_step:,}"
        )

    def _view_coords(self, square: chess.Square) -> tuple[int, int]:
        file_index, rank = chess.square_file(square), chess.square_rank(square)
        if self.user_color == chess.WHITE:
            return file_index, 7 - rank
        return 7 - file_index, rank

    def _draw_board(self) -> None:
        self.canvas.delete("all")
        cell = self.board_size / 8
        for visual_rank in range(8):
            for visual_file in range(8):
                if self.user_color == chess.WHITE:
                    file_index, rank = visual_file, 7 - visual_rank
                else:
                    file_index, rank = 7 - visual_file, visual_rank
                square = chess.square(file_index, rank)
                x0, y0 = visual_file * cell, visual_rank * cell
                x1, y1 = x0 + cell, y0 + cell
                color = BOARD_DARK if (file_index + rank) % 2 == 0 else BOARD_LIGHT
                if self.last_move and square in (self.last_move.from_square, self.last_move.to_square):
                    color = LAST_MOVE
                if self.selected == square:
                    color = SELECTED
                self.canvas.create_rectangle(x0, y0, x1, y1, fill=color, outline=color)
                if visual_file == 0:
                    self.canvas.create_text(x0 + 6, y0 + 5, text=str(rank + 1), anchor="nw", fill="#34423A", font=("Segoe UI", 8, "bold"))
                if visual_rank == 7:
                    self.canvas.create_text(x1 - 6, y1 - 4, text=chess.FILE_NAMES[file_index], anchor="se", fill="#34423A", font=("Segoe UI", 8, "bold"))
                piece = self.board.piece_at(square)
                if piece:
                    fill = "#FBFBF5" if piece.color == chess.WHITE else "#202522"
                    self.canvas.create_text((x0 + x1) / 2, (y0 + y1) / 2 + 1, text=PIECES[(piece.color, piece.piece_type)],
                                            fill=fill, font=("Segoe UI Symbol", 46))

        if self.selected is not None:
            for move in self.board.legal_moves:
                if move.from_square != self.selected:
                    continue
                vf, vr = self._view_coords(move.to_square)
                cx, cy = (vf + 0.5) * cell, (vr + 0.5) * cell
                if self.board.piece_at(move.to_square):
                    self.canvas.create_oval(cx - 29, cy - 29, cx + 29, cy + 29, outline="#D2AD51", width=4)
                else:
                    self.canvas.create_oval(cx - 7, cy - 7, cx + 7, cy + 7, fill="#2B3D34", outline="")

        if self.board.is_check():
            king = self.board.king(self.board.turn)
            if king is not None:
                vf, vr = self._view_coords(king)
                self.canvas.create_rectangle(vf * cell, vr * cell, (vf + 1) * cell, (vr + 1) * cell, outline="#C65A4B", width=4)

    def _board_click(self, event: tk.Event) -> None:
        if self.training or self.game_finished or self.board.turn == self.ai_color:
            return
        cell = self.board_size / 8
        vf = min(7, max(0, int(event.x // cell)))
        vr = min(7, max(0, int(event.y // cell)))
        if self.user_color == chess.WHITE:
            square = chess.square(vf, 7 - vr)
        else:
            square = chess.square(7 - vf, vr)

        piece = self.board.piece_at(square)
        if self.selected is None:
            if piece and piece.color == self.board.turn:
                self.selected = square
            self._draw_board()
            return

        choices = [move for move in self.board.legal_moves if move.from_square == self.selected and move.to_square == square]
        if choices:
            move = next((candidate for candidate in choices if candidate.promotion == chess.QUEEN), choices[0])
            self._play_move(move)
        elif piece and piece.color == self.board.turn:
            self.selected = square
            self._draw_board()
        else:
            self.selected = None
            self._draw_board()

    def _append_move(self, san: str, mover: chess.Color, number: int) -> None:
        if mover == chess.WHITE:
            self.move_rows.append([f"{number}. {san}", ""])
        elif self.move_rows:
            self.move_rows[-1][1] = san
        else:
            self.move_rows.append([f"{number}... ", san])
        self.moves.configure(state="normal")
        self.moves.delete("1.0", "end")
        for white, black in self.move_rows:
            self.moves.insert("end", f"{white:<13} {black}\n")
        self.moves.see("end")
        self.moves.configure(state="disabled")

    def _play_move(self, move: chess.Move, experience: dict[str, Any] | None = None) -> None:
        mover, number = self.board.turn, self.board.fullmove_number
        san = self.board.san(move)
        self.board.push(move)
        self.last_move = move
        self.selected = None
        self._append_move(san, mover, number)
        if experience is not None:
            self.ai_experiences.append(experience)
        self._draw_board()

        if self.board.is_game_over(claim_draw=True):
            outcome = self.board.outcome(claim_draw=True)
            self._finish_game(outcome.result() if outcome else "1/2-1/2")
        elif self.board.turn == self.ai_color:
            self.status_var.set("ChessBrain is choosing...")
            self.root.after(160, self._ai_move)
        else:
            self.status_var.set("Your move")

    def _ai_move(self) -> None:
        if self.training or self.game_finished or self.board.turn != self.ai_color:
            return
        if self.board.is_game_over(claim_draw=True):
            outcome = self.board.outcome(claim_draw=True)
            self._finish_game(outcome.result() if outcome else "1/2-1/2")
            return
        move, experience = self.network.select_move(self.board)
        self._play_move(move, experience)

    def new_game(self) -> None:
        if self.training:
            return
        self.user_color = chess.WHITE if self.side_var.get() == "White" else chess.BLACK
        self.ai_color = not self.user_color
        self.board = chess.Board()
        self.selected = None
        self.last_move = None
        self.move_rows = []
        self.ai_experiences = []
        self.game_finished = False
        self.moves.configure(state="normal")
        self.moves.delete("1.0", "end")
        self.moves.configure(state="disabled")
        self.status_var.set("Your move. ChessBrain chooses only from legal moves.")
        self._draw_board()
        if self.board.turn == self.ai_color:
            self.root.after(200, self._ai_move)

    def _finish_game(self, result: str) -> None:
        if self.game_finished:
            return
        self.game_finished = True
        winner = chess.WHITE if result == "1-0" else chess.BLACK if result == "0-1" else None
        samples = [
            (experience, 0.0 if winner is None else (1.0 if experience["player"] == winner else -1.0))
            for experience in self.ai_experiences
        ]
        loss = self.network.train_samples(samples)
        try:
            self.network.save(self.checkpoint)
            record_game(
                mode="human-game", result=result, plies=self.board.ply(),
                ai_color="white" if self.ai_color == chess.WHITE else "black",
                learned_moves=len(samples),
            )
            self.games_total += 1
        except OSError as exc:
            messagebox.showerror("Save failed", str(exc))
        self._refresh_stats()
        label = "White wins" if result == "1-0" else "Black wins" if result == "0-1" else "Draw"
        self.network_status_var.set(f"Updated from {len(samples)} AI moves · loss {loss:.4f}")
        self.status_var.set(f"{label}. ChessBrain learned from its {len(samples)} recorded decisions.")

    def _manual_result(self, winner: str) -> None:
        if self.training or self.game_finished or self.board.ply() == 0:
            return
        if winner == "draw":
            result = "1/2-1/2"
        elif winner == "ai":
            result = "1-0" if self.ai_color == chess.WHITE else "0-1"
        else:
            result = "0-1" if self.ai_color == chess.WHITE else "1-0"
        self._finish_game(result)

    def start_training(self) -> None:
        if self.training:
            return
        try:
            games = int(self.games_var.get())
        except ValueError:
            messagebox.showerror("Invalid number", "Enter a whole number of games.")
            return
        if not 1 <= games <= 5000:
            messagebox.showerror("Invalid number", "Choose between 1 and 5000 games.")
            return
        self.training = True
        self.stop_event.clear()
        self.train_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.side_box.configure(state="disabled")
        self.progress.configure(maximum=games, value=0)
        self.progress_var.set(f"0 / {games} games")
        self.status_var.set("Self-play is running. The board is paused while the model trains.")
        threading.Thread(target=self._training_worker, args=(games,), daemon=True).start()

    def stop_training(self) -> None:
        if self.training:
            self.stop_event.set()
            self.progress_var.set("Stop requested. Finishing the current game...")

    def _safe_after(self, callback: Any, *args: Any) -> None:
        if self.closing:
            return
        try:
            self.root.after(0, callback, *args)
        except tk.TclError:
            pass

    def _training_worker(self, requested: int) -> None:
        completed = 0
        failure = ""
        try:
            for _ in range(requested):
                if self.stop_event.is_set():
                    break
                board = chess.Board()
                trajectory: list[dict[str, Any]] = []
                for _ply in range(240):
                    if board.is_game_over(claim_draw=True):
                        break
                    move, experience = self.network.select_move(board, sample=True, temperature=1.05)
                    trajectory.append(experience)
                    board.push(move)
                outcome = board.outcome(claim_draw=True)
                winner = outcome.winner if outcome else None
                samples = [
                    (experience, 0.0 if winner is None else (1.0 if experience["player"] == winner else -1.0))
                    for experience in trajectory
                ]
                self.network.train_samples(samples)
                result = outcome.result() if outcome else "1/2-1/2"
                record_game(mode="self-play", result=result, plies=board.ply(), ai_color="both", learned_moves=len(samples))
                self.self_play_total += 1
                self.games_total += 1
                completed += 1
                if completed % 5 == 0:
                    self.network.save(self.checkpoint)
                self._safe_after(self._training_progress, completed, requested, board.ply(), result)
        except Exception as exc:
            failure = str(exc)
        try:
            self.network.save(self.checkpoint)
        except OSError as exc:
            failure = failure or str(exc)
        self._safe_after(self._training_finished, completed, requested, failure)

    def _training_progress(self, completed: int, requested: int, plies: int, result: str) -> None:
        self.progress.configure(value=completed)
        self.progress_var.set(f"{completed} / {requested} games · latest: {result} · {plies} plies")
        self._refresh_stats()

    def _training_finished(self, completed: int, requested: int, failure: str) -> None:
        self.training = False
        self.train_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.side_box.configure(state="readonly")
        self.progress_var.set(f"Completed {completed} of {requested} requested games")
        self.network_status_var.set("Self-play checkpoint saved")
        self.status_var.set(f"Training finished: {completed} self-play games completed.")
        if failure:
            messagebox.showerror("Training issue", failure)
        self._refresh_stats()
        self._draw_board()
        if not self.game_finished and self.board.turn == self.ai_color:
            self.root.after(180, self._ai_move)

    def _close(self) -> None:
        self.closing = True
        if self.training:
            self.stop_event.set()
        else:
            try:
                self.network.save(self.checkpoint)
            except OSError:
                pass
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    ChessBrainApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
