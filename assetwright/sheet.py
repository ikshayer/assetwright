"""Tile preview pictures into one contact sheet, so a whole rig can be judged at a glance."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

CELL_WIDTH = 300


def contact_sheet(rows: list[tuple[str, list[Path]]], target: Path) -> None:
    with Image.open(rows[0][1][0]) as first:
        cell = (CELL_WIDTH, round(CELL_WIDTH * first.height / first.width))
    columns = max(len(paths) for _, paths in rows)
    sheet = Image.new("RGB", (columns * cell[0], len(rows) * cell[1]), "white")
    draw = ImageDraw.Draw(sheet)
    for y, (label, paths) in enumerate(rows):
        for x, path in enumerate(paths):
            with Image.open(path) as picture:
                sheet.paste(picture.convert("RGB").resize(cell), (x * cell[0], y * cell[1]))
        draw.text((8, y * cell[1] + 6), label, fill="black")
    sheet.save(target)
