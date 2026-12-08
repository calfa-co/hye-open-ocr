"""Synthetic newspaper-like pages of Armenian text, for benchmarks on
machines without real scans: columns of small DejaVu Sans text under a
headline, slightly blurred and saved as JPEG like a photo. The words are
random letters (the recognizer reads characters, not a language).

    python scripts/make_test_pages.py OUT_DIR [--pages 2]
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT = (
    Path(__file__).resolve().parents[1]
    / "armenian_ocr" / "export" / "fonts" / "DejaVuSans.ttf"
)
LOWER = "".join(chr(code) for code in range(0x0561, 0x0587))  # ա ... ֆ
PUNCTUATION = [",", ".", ":", "։", "՝"]  # incl. Armenian ։ ՝


def word(rng: random.Random) -> str:
    text = "".join(
        rng.choice(LOWER)
        for _ in range(rng.choice([1, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10]))
    )
    if rng.random() < 0.12:
        text = text[0].upper() + text[1:]
    if rng.random() < 0.08:
        text += rng.choice(PUNCTUATION)
    return text


def make_page(path: Path, seed: int, columns: int, size: int = 34) -> int:
    rng = random.Random(seed)
    width, height, margin, gutter = 4200, 5600, 160, 90
    image = Image.new("RGB", (width, height), (245, 242, 234))
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(str(FONT), size)
    headline = ImageFont.truetype(str(FONT), size * 3)
    draw.text(
        (margin, margin),
        " ".join(word(rng) for _ in range(4)).upper(),
        font=headline,
        fill=(20, 20, 20),
    )
    top = margin + size * 5
    column = (width - 2 * margin - (columns - 1) * gutter) // columns
    step = int(size * 1.4)
    lines = 0
    for index in range(columns):
        x, y = margin + index * (column + gutter), top
        while y + step < height - margin:
            if rng.random() < 0.06:  # paragraph break
                y += step
                continue
            line = word(rng)
            while True:
                longer = f"{line} {word(rng)}"
                if draw.textlength(longer, font=font) > column:
                    break
                line = longer
            draw.text((x, y), line, font=font, fill=(25, 25, 25))
            y += step
            lines += 1
    image.filter(ImageFilter.GaussianBlur(0.7)).save(path, quality=85)
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out_dir")
    parser.add_argument("--pages", type=int, default=2)
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for number in range(1, args.pages + 1):
        path = out / f"page{number}.jpg"
        lines = make_page(path, seed=number, columns=3 + number % 2)
        print(f"{path}: {lines} lines")


if __name__ == "__main__":
    main()
