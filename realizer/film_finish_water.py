"""Restore missing projected water highlights before shot finishing."""

import json

import numpy as np


def composite(frame, alpha, samples, foam_rgb, reflection, foam):
    """Apply only the missing component along the expected RGB change, in BGR frames."""
    active = alpha.any(axis=2)
    if not active.any():
        return
    dry, mirrored = samples.astype(np.float32).transpose(1, 0, 2)
    a, b = (alpha[active].astype(np.float32) / 255).T
    a, b = (a * reflection)[:, None], (b * foam)[:, None]
    delta = (mirrored - dry) * a * (1 - b) + (foam_rgb - dry) * b
    current = frame[active, ::-1].astype(np.float32)
    observed = current - dry
    energy = (delta * delta).sum(axis=1)
    progress = np.clip((observed * delta).sum(axis=1) / np.maximum(energy, 1e-6), 0, 1)
    # A boat or shoreline shifted by generation can occupy a valid guide pixel.
    mismatch = np.abs(observed - progress[:, None] * delta).max(axis=1)
    confidence = np.clip((90 - mismatch) / 55, 0, 1)
    correction = ((1 - progress) * confidence)[:, None] * delta
    frame[active] = np.clip(np.rint(current + correction), 0, 255).astype(np.uint8)[:, ::-1]


class WaterPass:
    def __init__(self, folder, size, count, fps, reflection, foam):
        if not all(0 <= x <= 1 for x in (reflection, foam)):
            raise ValueError("water strengths must be in 0..1")
        row = json.loads((folder / "manifest.json").read_text())[0]
        if row.get("water_effects", {}).get("channels") != ["reflection", "foam"]:
            raise ValueError("expected a water guide with reflection and foam")
        if not np.isclose(fps, row["fps"], rtol=0, atol=1e-4):
            raise ValueError("water guide and source fps differ")
        with np.load(folder / "water.npz", allow_pickle=False) as archive:
            if not {"alpha", "samples", "foam_rgb"}.issubset(archive.files):
                raise ValueError("regenerate the water guide to include RGB finish passes")
            self.alpha = archive["alpha"]
            self.samples = archive["samples"]
            self.color = archive["foam_rgb"]
        if self.alpha.shape != (count, *size[::-1], 2) or self.alpha.dtype != np.uint8:
            raise ValueError("water guide must match source dimensions and frame count")
        counts = self.alpha.any(axis=3).sum(axis=(1, 2))
        self.offsets = np.r_[0, np.cumsum(counts)]
        if (
            self.samples.shape != (self.offsets[-1], 2, 3)
            or self.color.shape != (3,)
            or self.samples.dtype != np.uint8
            or self.color.dtype != np.uint8
        ):
            raise ValueError("invalid water RGB samples")
        self.reflection = reflection
        self.foam = foam

    def apply(self, index, frame):
        start, end = self.offsets[index : index + 2]
        composite(
            frame,
            self.alpha[index],
            self.samples[start:end],
            self.color,
            self.reflection,
            self.foam,
        )
