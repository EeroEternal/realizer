"""Camera-projected, RGB-only water effects for rigid boat routes."""

import numpy as np

FOAM_RGB = (216, 241, 235)


def water_samples(mask, projection, level, bounds):
    """Intersect eligible pixel rays with the bounded world XY plane."""
    y, x = np.nonzero(mask)
    plane = projection[:, [0, 1, 3]].astype(float)
    plane[:, 2] += level * projection[:, 2]
    uvw = np.column_stack((x + 0.5, y + 0.5, np.ones(len(x)))) @ np.linalg.inv(plane).T
    valid = uvw[:, 2] > 0
    xy = uvw[valid, :2] / uvw[valid, 2:]
    low, high = bounds
    inside = ((xy >= low) & (xy <= high)).all(axis=1)
    return y[valid][inside], x[valid][inside], xy[inside]


def wake(xy, poses, size, fps, lifetime):
    """Emit expanding crests and a decaying foam trail along the historical stern path."""
    foam = np.zeros(len(xy))
    side = size[1] / 2
    time = (len(poses) - 1) / fps
    noise = np.sin(xy[:, 0] * 3.2 + xy[:, 1] * 1.9 - time * 2.3) * np.cos(xy[:, 1] * 4.7 - time)
    for n in range(1, min(len(poses), int(lifetime * fps) + 1)):
        age = n / fps
        p = poses[-1 - n]
        d = np.array([np.cos(p[3]), np.sin(p[3])])
        delta = xy - (p[:2] - d * size[0] / 2)
        along = delta @ d
        across = np.abs(delta[:, 1] * d[0] - delta[:, 0] * d[1])
        speed = np.linalg.norm(poses[-n, :2] - p[:2]) * fps
        fade = (1 - age / lifetime) ** 2 * min(1, speed / 6)
        lateral = across - side * 0.8 - age * 2.35 + 0.2 * noise
        crest = np.exp(-0.5 * (lateral / (0.32 + 0.15 * age)) ** 2)
        wash = np.exp(-0.5 * (across / (0.55 * side + 0.3 * age)) ** 2)
        packet = np.exp(-0.5 * (along / max(0.45, speed / fps)) ** 2)
        foam = np.maximum(foam, fade * packet * (crest * 0.77 + wash * 0.52))
    return np.clip(foam * (0.9 + 0.32 * noise), 0, 1)


def shade_water(rgb, mask, projection, edit, history, xyz, colors, rasterize, fps, *, passes=None):
    """Apply only to the background plate, never to foreground geometry or its depth."""
    spec = edit.water
    y, x, xy = water_samples(mask, projection, edit.water_z, spec.bounds)
    layers = np.zeros((*mask.shape, 2), np.uint8)
    if passes is not None:
        passes.append(np.empty((0, 2, 3), dtype=np.uint8))
    if not len(x):
        return layers
    base = rgb[y, x].astype(float)
    reflection = np.zeros((len(x), 3), np.uint8)
    if spec.reflection:
        mirror = xyz.copy()
        mirror[:, 2] = 2 * edit.water_z - mirror[:, 2]
        _, reflected = rasterize(mirror, projection, mask.shape[1], mask.shape[0])
        time = (len(history) - 1) / fps
        wave = np.sin(3 * xy[:, 1] + 0.7 * xy[:, 0] - 4 * time)
        shift = np.rint(wave * 1.2).astype(int)
        lookup = reflected[y, np.clip(x + shift, 0, mask.shape[1] - 1)]
        seen = lookup >= 0
        alpha = spec.reflection * (0.68 + 0.3 * wave[seen])
        reflection[seen] = colors[lookup[seen]]
        base[seen] += (reflection[seen] - base[seen]) * alpha[:, None]
        layers[y[seen], x[seen], 0] = np.rint(255 * alpha)
    if spec.foam:
        strength = np.zeros(len(x))
        for name, boat in edit.boats.items():
            poses = np.array([frame[name] for frame in history])
            strength = np.maximum(strength, wake(xy, poses, boat.size, fps, spec.lifetime))
        alpha = strength * spec.foam
        base += (np.array(FOAM_RGB) - base) * alpha[:, None]
        layers[y, x, 1] = np.rint(255 * alpha)
    if passes is not None:
        # Row-major order of the nonzero alpha pixels, shared with the finish pass.
        active = layers[y, x].any(axis=1)
        passes[-1] = np.stack((rgb[y[active], x[active]], reflection[active]), axis=1)
    rgb[y, x] = np.rint(base).astype(np.uint8)
    return layers
