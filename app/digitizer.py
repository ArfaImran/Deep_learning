"""Recover a sampled waveform from a calibrated, single-track ECG strip."""

import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field, model_validator

from src.data import FS

MAX_IMAGE_BYTES = 2 * 1024 * 1024
MAX_PIXELS = 8_000_000


class Calibration(BaseModel):
    seconds: float = Field(ge=5, le=30, allow_inf_nan=False)
    left: float = Field(default=0, ge=0, le=1)
    right: float = Field(default=1, ge=0, le=1)
    top: float = Field(default=0, ge=0, le=1)
    bottom: float = Field(default=1, ge=0, le=1)
    ink_cutoff: int = Field(default=140, ge=50, le=220)

    @model_validator(mode="after")
    def nonempty_crop(self):
        if self.right <= self.left or self.bottom <= self.top:
            raise ValueError("Draw a non-empty crop around one waveform.")
        return self


def digitize(raw, calibration):
    try:
        with Image.open(io.BytesIO(raw), formats=["PNG", "JPEG"]) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Use a PNG or JPEG below 8 megapixels.")
            image = ImageOps.exif_transpose(image)
            width, height = image.size
            left, right = round(width * calibration.left), round(width * calibration.right)
            top, bottom = round(height * calibration.top), round(height * calibration.bottom)
            rgb = np.asarray(image.convert("RGB").crop((left, top, right, bottom)))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Upload a readable PNG or JPEG ECG strip.") from exc
    rows, columns = rgb.shape[:2]
    if columns / calibration.seconds < 80 or rows < 40:
        raise ValueError("Use a larger crop with at least 80 horizontal pixels per second and 40 pixels of height.")
    # Colored gridlines generally retain a bright channel. Require dark ink across all channels.
    dark = rgb.max(axis=2) < calibration.ink_cutoff
    line = np.full(columns, np.nan)
    previous = (rows - 1) / 2
    ambiguous = 0
    for x in range(columns):
        pixels = np.flatnonzero(dark[:, x])
        if not pixels.size or pixels.size > rows * .55:
            continue
        groups = np.split(pixels, np.flatnonzero(np.diff(pixels) > 1) + 1)
        if len(groups) > 1:
            ambiguous += 1
        group = min(groups, key=lambda region: abs(float(np.median(region)) - previous))
        previous = line[x] = float(np.median(group))
    fitted = np.flatnonzero(np.isfinite(line))
    coverage = len(fitted) / columns
    if coverage < .88 or ambiguous / columns > .25:
        raise ValueError("The crop does not contain one continuous dark trace. Exclude labels, axes and other leads.")
    gaps = np.diff(np.r_[-1, fitted, columns]) - 1
    gap_ms = float(gaps.max() / columns * calibration.seconds * 1000)
    if gap_ms > 140:
        raise ValueError("The trace has a long gap. Use a clearer image or shorten the calibrated crop.")
    track = np.interp(np.arange(columns), fitted, line[fitted])
    if np.ptp(track) < 4 or np.mean((track < 2) | (track > rows - 3)) > .04:
        raise ValueError("The crop is flat or clipped. Include the entire waveform with a small vertical margin.")
    normalized = (np.median(track) - track) / max(float(np.ptp(track)), 1.0)
    sample_count = round(calibration.seconds * FS)
    sample_x = np.arange(sample_count) * columns / sample_count
    samples = np.interp(sample_x, np.arange(columns), normalized)
    return {
        "sampling_hz": FS,
        "duration_s": calibration.seconds,
        "signal": samples.round(6).tolist(),
        "trace": (track + top).round(2).tolist(),
        "crop": {"x": left, "y": top, "width": columns, "height": rows},
        "quality": {"coverage": round(coverage, 4), "ambiguous_columns": ambiguous,
                    "longest_gap_ms": round(gap_ms, 1), "horizontal_pixels_per_second": round(columns / calibration.seconds, 1)},
        "amplitude_units": "normalized image units",
    }
