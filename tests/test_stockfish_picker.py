from pathlib import Path
from types import SimpleNamespace

from chessbrain import app as app_module


class FakeStringVar:
    def __init__(self, value: str = "") -> None:
        self.value = value

    def get(self) -> str:
        return self.value

    def set(self, value: str) -> None:
        self.value = value


def test_stockfish_browse_shows_exe_files_and_saves_selected_path(tmp_path, monkeypatch):
    executable = tmp_path / "stockfish-windows-x86-64-avx2.exe"
    executable.write_bytes(b"test executable")
    captured = {}
    root = object()

    def fake_open_file(**kwargs):
        captured.update(kwargs)
        return str(executable)

    monkeypatch.setattr(app_module.filedialog, "askopenfilename", fake_open_file)
    app = SimpleNamespace(root=root, stockfish_path_var=FakeStringVar())

    app_module.ChessBrainApp._browse_stockfish(app)

    assert captured["parent"] is root
    assert captured["filetypes"][0] == (
        "Windows executable files (*.exe)",
        "*.exe",
    )
    assert app.stockfish_path_var.get() == str(executable)


def test_stockfish_browse_cancel_keeps_existing_path(monkeypatch):
    existing_path = r"C:\ChessBrain\stockfish.exe"
    monkeypatch.setattr(
        app_module.filedialog,
        "askopenfilename",
        lambda **_kwargs: "",
    )
    app = SimpleNamespace(
        root=object(),
        stockfish_path_var=FakeStringVar(existing_path),
    )

    app_module.ChessBrainApp._browse_stockfish(app)

    assert app.stockfish_path_var.get() == existing_path
