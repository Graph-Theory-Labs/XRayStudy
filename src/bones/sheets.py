"""Lay pictures out on one sheet, for checking results by eye."""

from __future__ import annotations

from PIL import Image, ImageDraw

TEXT = (230, 230, 230)
STRIP_BACKGROUND = (25, 25, 25)


def grid(
    images: list[Image.Image],
    labels: list[str],
    cols: int,
    cell: tuple[int, int],
    header: int,
    background: tuple[int, int, int],
) -> Image.Image:
    """Each picture centered in a ``cell`` (width, height) under its label; none may be larger than the cell."""
    w, h = cell
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * (h + header)), background)
    draw = ImageDraw.Draw(sheet)
    for k, (im, label) in enumerate(zip(images, labels)):
        x, y = (k % cols) * w, (k // cols) * (h + header)
        sheet.paste(im, (x + (w - im.width) // 2, y + header + (h - im.height) // 2))
        draw.text((x + 6, y + header // 2 - 6), label, fill=TEXT)
    return sheet


def strip(
    images: list[Image.Image],
    height: int,
    labels: list[str] | None = None,
    header: int = 0,
    gap: int = 4,
    resample: Image.Resampling = Image.Resampling.BICUBIC,
) -> Image.Image:
    """Pictures side by side, scaled to one height, with any labels in a ``header`` band above them."""
    images = [im.resize((int(im.width * height / im.height), height), resample) for im in images]
    out = Image.new("RGB", (sum(im.width + gap for im in images), height + header), STRIP_BACKGROUND)
    draw = ImageDraw.Draw(out)
    x = 0
    for k, im in enumerate(images):
        out.paste(im, (x, header))
        if labels:
            draw.text((x + 4, 4), labels[k], fill=TEXT)
        x += im.width + gap
    return out


def stack(strips: list[Image.Image]) -> Image.Image:
    """Strips one below the other."""
    out = Image.new("RGB", (max(s.width for s in strips), sum(s.height for s in strips)), STRIP_BACKGROUND)
    y = 0
    for s in strips:
        out.paste(s, (0, y))
        y += s.height
    return out
