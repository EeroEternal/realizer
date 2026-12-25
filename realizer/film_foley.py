"""Offline sound design on the same 24 fps timeline as picture."""

import numpy as np

RATE = 24000


def render_scene(settings, frames, seed):
    rng = np.random.default_rng(seed)
    n = frames * 1000
    y = np.zeros(n, dtype=np.float32)
    t = np.arange(n) / RATE
    noise = rng.standard_normal(n)
    if settings.ambience == "room":
        y += 0.016 * np.sin(2 * np.pi * 100 * t) + 0.04 * np.convolve(
            noise, np.ones(12) / 12, "same"
        )
    if settings.ambience == "rain":
        y += 0.035 * noise
        for i in rng.integers(0, n, size=frames * 3):
            a = t[: min(600, n - i)]
            y[i : i + len(a)] += (
                0.09 * np.exp(-150 * a) * np.sin(2 * np.pi * rng.uniform(900, 3900) * a)
            )
    if settings.ambience == "wind":
        gust = np.interp(
            t, np.arange(frames // 12 + 2) / 2, rng.uniform(0.2, 1, frames // 12 + 2)
        )
        y += gust * np.convolve(noise, np.ones(72) / 72, "same") * 0.38

    def hit(start, freq, decay, strength, grit):
        i = round(start * RATE)
        if i >= n:
            return
        a = t[: min(n - i, round(7 * RATE / decay))]
        envelope = np.minimum(a * 1500, 1) * np.exp(-decay * a)
        ring = np.sin(2 * np.pi * freq * a) + 0.34 * np.sin(2 * np.pi * freq * 1.51 * a)
        y[i : i + len(a)] += (
            strength * envelope * (ring + grit * rng.normal(size=len(a)))
        )

    kind, start = settings.effect, settings.offset
    if kind != "off" and start >= n / RATE:
        raise ValueError("音效起点超出实际镜头长度")
    if kind == "tick":
        for j, at in enumerate(np.arange(start, n / RATE, 0.5)):
            hit(at, (1520, 1170)[j % 2], 108, 0.32, 0.24)
            hit(at + 0.014, 2430, 150, 0.09, 0.2)
    if kind == "steps":
        for at in np.arange(start, n / RATE, 0.54):
            hit(at, rng.uniform(72, 93), 26, 0.4, 0.12)
            hit(at + 0.1, 132, 39, 0.14, 0.42)
    if kind == "knock":
        for delay in [0, 0.22, 0.54]:
            hit(start + delay, 185, 24, 0.42, 0.06)
    if kind == "click":
        hit(start, 970, 62, 0.39, 0.26)
        hit(start + 0.04, 2100, 95, 0.31, 0.28)
    fade = min(n // 2, 600)
    y[:fade] *= np.linspace(0, 1, fade)
    y[-fade:] *= np.linspace(1, 0, fade)
    return y * 10 ** (settings.level / 20)


def render_room_tone(kind: str, frames: int, seed: int, level_db: float = -24.0) -> np.ndarray:
    """Continuous scene-spanning ambient bed (24 kHz mono) to glue cuts together."""
    rng = np.random.default_rng(seed)
    n = max(1, frames * 1000)
    t = np.arange(n, dtype=np.float32) / RATE
    noise = rng.standard_normal(n).astype(np.float32)
    y = np.zeros(n, dtype=np.float32)
    if kind == "room":
        y += 0.018 * np.sin(2 * np.pi * 60 * t) + 0.045 * np.convolve(
            noise, np.ones(18, dtype=np.float32) / 18, "same"
        )
    elif kind == "rain":
        y += 0.045 * np.convolve(noise, np.ones(6, dtype=np.float32) / 6, "same")
        for i in rng.integers(0, n, size=max(1, frames * 4)):
            a = t[: min(480, n - i)]
            y[i : i + len(a)] += (
                0.08 * np.exp(-160 * a) * np.sin(2 * np.pi * rng.uniform(1100, 4200) * a)
            )
    elif kind == "wind":
        knots = max(2, frames // 12 + 2)
        gust = np.interp(t, np.linspace(0, n / RATE, knots), rng.uniform(0.25, 1.0, knots))
        y += gust.astype(np.float32) * np.convolve(noise, np.ones(80, dtype=np.float32) / 80, "same") * 0.42
    elif kind == "street":
        # Low-frequency distant traffic rumble + subtle air hiss
        rumble = np.convolve(noise, np.ones(96, dtype=np.float32) / 96, "same")
        air = np.convolve(noise, np.ones(10, dtype=np.float32) / 10, "same")
        y += 0.35 * rumble + 0.03 * air + 0.02 * np.sin(2 * np.pi * 82 * t)
    elif kind == "cabin":
        # Warm tram/train/vehicle cabin hum + gentle low resonance
        y += (
            0.055 * np.sin(2 * np.pi * 55 * t)
            + 0.028 * np.sin(2 * np.pi * 110 * t)
            + 0.18 * np.convolve(noise, np.ones(64, dtype=np.float32) / 64, "same")
        )
    else:
        return y
    fade = min(n // 2, 6000)  # 0.25s smooth scene boundary fade
    if fade > 0:
        y[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        y[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return (y * (10 ** (level_db / 20))).astype(np.float32)


def apply_reverb(samples: np.ndarray, rate: int, space: str) -> np.ndarray:
    """Deterministic multi-tap acoustic space reflections for dialogue grounding."""
    if space == "off" or not len(samples):
        return samples
    profiles = {
        "small_room": (0.20, [(0.011, 0.42), (0.019, 0.31), (0.031, 0.22), (0.047, 0.14)]),
        "hall": (0.35, [(0.023, 0.50), (0.043, 0.38), (0.071, 0.28), (0.113, 0.20), (0.167, 0.12)]),
        "street": (0.25, [(0.037, 0.34), (0.067, 0.22), (0.109, 0.14)]),
    }
    if space not in profiles:
        return samples
    wet_mix, taps = profiles[space]
    dry = np.asarray(samples, dtype=np.float32)
    wet = np.zeros_like(dry)
    for delay_s, gain in taps:
        shift = round(delay_s * rate)
        if 0 < shift < len(dry):
            wet[shift:] += dry[:-shift] * gain
    out = dry * (1.0 - wet_mix * 0.35) + wet * wet_mix
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 0.98:
        out = out * (0.98 / peak)
    return out
