"""Right-arm constraints for a right-facing, single-carrier side view."""

import numpy as np


def observe_arm(video, model):
    from .film_gait import analyze

    samples = []

    def collect(frame, poses):
        if len(poses) != 1:
            samples.append(None)
            return
        joints = [poses[0][i] for i in (12, 14, 16)]
        if min(min(j.visibility, j.presence) for j in joints) < 0.55:
            samples.append(None)
            return
        h, w = frame.shape[:2]
        samples.append([[j.x * w, j.y * h] for j in joints])

    analyze(video, model, observe=collect)
    if any(s is None for s in samples):
        raise ValueError(
            "joint guidance needs a visible right shoulder, elbow and wrist"
        )
    return np.asarray(samples)


def bend_arm(arm, shift):
    """Pin the shoulder, translate the wrist with the grip, bend the elbow backwards."""
    shoulder, elbow, wrist = arm
    goal = wrist - shift
    direction = goal - shoulder
    distance = np.linalg.norm(direction)
    upper, lower = np.linalg.norm(np.diff(arm, axis=0), axis=1)
    if min(upper, lower, distance) < 1:
        raise ValueError("degenerate projected arm")
    unit = direction / distance
    # Foreshortening and detector jitter mean projected lengths are approximate.
    along = np.clip((distance**2 + upper**2 - lower**2) / (2 * distance), 0, distance)
    height = np.sqrt(max(0, upper**2 - along**2))
    bend = shoulder + along * unit + height * np.array([-unit[1], unit[0]])
    # Avoid a pose change when the grip already agrees with the target.
    blend = min(1.0, np.linalg.norm(shift) / 28)
    return np.stack([shoulder, elbow + blend * (bend - elbow), goal])


def arm_field(arm, shift, shape):
    """Interpolate the two bone displacements in screen space on the H3 grid."""
    goal = bend_arm(arm, shift)
    y, x = np.mgrid[8 : shape[0] : 16, 8 : shape[1] : 16]
    grid = np.stack([x, y], axis=-1)
    best = np.full(x.shape, np.inf)
    flow = np.zeros_like(grid, dtype=float)
    for j in (0, 1):
        delta = goal[j + 1] - goal[j]
        t = np.clip(((grid - goal[j]) @ delta) / max(delta @ delta, 1e-6), 0, 1)[
            ..., None
        ]
        point = goal[j] + t * delta
        source = arm[j] + t * (arm[j + 1] - arm[j])
        distance = np.linalg.norm(grid - point, axis=-1)
        use = distance < best
        flow[use] = (source - point)[use]
        best = np.minimum(best, distance)
    weight = np.clip((24 - best) / 14, 0, 1)
    return flow / 16, weight[..., None]
