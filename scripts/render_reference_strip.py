"""Render ten seconds of MIT-BIH 233 as a calibrated image for the digitization workflow."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def render(signal, output):
    width, height = 1440, 360
    image = Image.new("RGB", (width, height), "#fffdfd")
    canvas = ImageDraw.Draw(image)
    for x in range(0, width, 18):
        canvas.line((x, 0, x, height), fill="#efd4d7" if x % 90 else "#eabfc4")
    for y in range(0, height, 18):
        canvas.line((0, y, width, y), fill="#efd4d7" if y % 90 else "#eabfc4")
    trace = np.interp(np.arange(width) * len(signal) / width, np.arange(len(signal)), signal)
    y = 28 + (trace.max() - trace) / np.ptp(trace) * (height - 56)
    canvas.line([(x, int(value)) for x, value in enumerate(y)], fill="#0b141a", width=2)
    image.save(output, format="PNG")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    with np.load(root / "app" / "reference.npz") as library:
        render(library["signal_233"][:3600], root / "app" / "static" / "example-strip.png")
