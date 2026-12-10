"""Split a wide comparison sheet into pieces that can be viewed at full resolution.

The candidate sheets are eleven panels wide, so viewing one as a single image
shrinks every panel past the point where a judgement about brushwork is
possible. This cuts a sheet into overlapping pieces that each keep the content
and style panels for reference.

    python -m src.split_sheet reports/figures/candidate_sheets/dev_alley__vangogh-bedroom.jpg
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

OUT = Path("/tmp/sheet_pieces")


def split(path: Path, panels_per_piece: int = 3, n_panels: int = 11,
          keep_first: int = 2) -> list[Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    img = Image.open(path).convert("RGB")
    cell = img.width // n_panels
    head = img.crop((0, 0, cell * keep_first, img.height))
    pieces: list[Path] = []
    index = 0
    for start in range(keep_first, n_panels, panels_per_piece):
        end = min(start + panels_per_piece, n_panels)
        body = img.crop((start * cell, 0, end * cell, img.height))
        piece = Image.new("RGB", (head.width + body.width, img.height), (255, 255, 255))
        piece.paste(head, (0, 0))
        piece.paste(body, (head.width, 0))
        index += 1
        dest = OUT / f"{path.stem}_piece{index}.jpg"
        piece.save(dest, quality=94)
        pieces.append(dest)
    return pieces


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sheet")
    ap.add_argument("--panels", type=int, default=3)
    ap.add_argument("--total", type=int, default=11)
    args = ap.parse_args()
    for p in split(Path(args.sheet), args.panels, args.total):
        print(p)


if __name__ == "__main__":
    main()
