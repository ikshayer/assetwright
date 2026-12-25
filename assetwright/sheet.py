"""Tile preview pictures into one contact sheet, so a whole rig can be judged at a glance."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

CELL = (300, 400)


def contact_sheet(rows: list[tuple[str, list[Path]]], target: Path) -> None:
    columns = max(len(paths) for _, paths in rows)
    sheet = Image.new("RGB", (columns * CELL[0], len(rows) * CELL[1]), "white")
    draw = ImageDraw.Draw(sheet)
    for y, (label, paths) in enumerate(rows):
        for x, path in enumerate(paths):
            with Image.open(path) as picture:
                sheet.paste(picture.convert("RGB").resize(CELL), (x * CELL[0], y * CELL[1]))
        draw.text((8, y * CELL[1] + 6), label, fill="black")
    sheet.save(target)
