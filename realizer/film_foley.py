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
