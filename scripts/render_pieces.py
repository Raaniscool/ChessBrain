from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import cairosvg

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "assets" / "pieces" / "standard.svg"
OUTPUT = ROOT / "chessbrain" / "pieces"
PIECE_CODES = (
    "wk", "wq", "wr", "wb", "wn", "wp",
    "bk", "bq", "br", "bb", "bn", "bp",
)
SVG_NS = "http://www.w3.org/2000/svg"


def render_piece(source: Path, output_dir: Path, code: str) -> Path:
    tree = ET.parse(source)
    root = tree.getroot()
    for child in list(root):
        if child.tag == f"{{{SVG_NS}}}g" and child.get("id") != code:
            root.remove(child)

    svg_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{code}.png"
    cairosvg.svg2png(
        bytestring=svg_bytes,
        write_to=str(target),
        output_width=64,
        output_height=64,
    )
    return target


def main() -> None:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Missing ChessAI source artwork: {SOURCE}")
    for code in PIECE_CODES:
        path = render_piece(SOURCE, OUTPUT, code)
        if not path.read_bytes().startswith(bytes((137, 80, 78, 71, 13, 10, 26, 10))):
            raise RuntimeError(f"Generated asset is not a valid PNG: {path}")
        print(f"Rendered {code}: {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
