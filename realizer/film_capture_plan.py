"""Select a single continuous tracking move using the guide's depth compositor."""

import numpy as np

from .film_capture_background import plate_coordinates
from .film_capture_camera import FPS, FRAMES, HEIGHT, WIDTH
from .film_capture_edit import camera_path


def motion_peaks(path, fps=FPS):
    """Finite differences of world-space camera centers at the output frame rate."""
    samples = np.asarray(path["poses"], dtype=float)[:, 1:4]
    peaks = {}
    for name in ("speed", "acceleration", "jerk"):
        samples = np.diff(samples, axis=0) * fps
        if len(samples):
            peaks["peak_" + name] = float(np.linalg.norm(samples, axis=1).max())
    return peaks


def violations(move, peaks):
    if move.motion_limits is None:
        return []
    return [
        name
        for name, limit in move.motion_limits.model_dump(exclude_none=True).items()
        if not peaks.get(name.replace("max_", "peak_"), np.inf) <= limit
    ]


def orbit_options(base):
    for change in (0, -1, 1, -2, 2):
        angle = base.orbit_bend_deg + change
        if abs(angle) <= 15:
            yield change, base.model_copy(update={"orbit_bend_deg": angle})


def can_refine(camera, move, objects, boats):
    """An over-limit base can still seed a feasible follow orbit."""
    for change, trial in orbit_options(move):
        if change:
            path = camera_path(camera, trial, objects, boats=boats)
            if not violations(trial, motion_peaks(path)):
                return True
    return False


def candidates(camera, edit, objects):
    move = edit.camera
    k = np.asarray(camera["K"])
    start = np.asarray(camera["world_to_camera"][0])
    target = np.mean([edit.boats[n].center_xy(0) for n in move.follow], axis=0)
    point = np.array([*target, edit.water_z, 1])
    distance = np.linalg.norm(start @ point)
    right = start[0, :2]
    right = right / max(np.linalg.norm(right), 1e-8)
    forward = np.array([-right[1], right[0]])
    if forward @ start[2, :2] < 0:
        forward *= -1
    yield move
    for orbit in dict.fromkeys([move.orbit_deg, -move.orbit_deg]):
        for side, advance in [(0, 0), (0, 0.12), (-0.06, 0), (0.06, 0)]:
            shift = np.array([*(distance * (side * right + advance * forward)), 0])
            updates = {"orbit_deg": orbit, "offset": tuple(shift + move.offset)}
            if move.end_offset is not None:
                updates["end_offset"] = tuple(shift + move.end_offset)
            trial = move.model_copy(update=updates)
            path = camera_path(camera, trial, objects, boats=edit.boats)
            _, y, z = np.asarray(path["world_to_camera"][0]) @ point
            # Positive OpenCV pitch puts a low subject higher in the frame.
            angle = np.arctan2(y, z) - np.arctan2(0.85 * HEIGHT - k[1, 2], k[1, 1])
            tilt = move.tilt_deg + np.clip(np.rad2deg(angle), -15, 15)
            if abs(tilt) <= 90:
                yield trial.model_copy(update={"tilt_deg": float(tilt)})


def target_visibility(xyz, span, matrix, index, rasterize):
    """Measure the unclipped hull margin and the fraction remaining after depth tests."""
    points = xyz[span]
    uvz = points @ matrix[:, :3].T + matrix[:, 3]
    if np.min(uvz[:, 2]) <= 0:
        return -1.0, 0.0
    uv = uvz[:, :2] / uvz[:, 2:]
    margin = float(min(uv.min(), (np.array([WIDTH, HEIGHT]) - uv).min()))
    full = np.count_nonzero(rasterize(points, matrix)[0])
    seen = np.count_nonzero((index >= span.start) & (index < span.stop))
    return margin, float(seen / max(1, full))


def plan_camera(camera, edit, objects, xyz, motions, project, rasterize, *, plate=False):
    """Rank whole moves, preferring no clipping, fewer occlusions and 32 px clearance."""
    k = np.asarray(camera["K"])
    # Keep the same sampling density on extended takes and score each seam once.
    last = len(camera["poses"]) - 1
    segments = max(1, last // (FRAMES - 1))
    frames = np.rint(np.linspace(0, last, 24 * segments + 1)).astype(int)
    y, x = np.mgrid[4:HEIGHT:8, 4:WIDTH:8]
    rays = np.stack([x + 0.5, y + 0.5, np.ones_like(x)], axis=-1) @ np.linalg.inv(k).T

    def measure(move, path, indices):
        visibility, margins, gaps = [], [], []
        for i in indices:
            matrix = (k @ path["world_to_camera"][i]).astype(np.float32)
            _, index, _, _, _ = project(int(i), matrix)
            if plate:
                source = np.asarray(camera["world_to_camera"][0 if move.fixed_source else i])
                uv, front = plate_coordinates(
                    rays, k, source, path["world_to_camera"][i], edit.water_z
                )
                inside = front & (uv >= 0).all(axis=2) & (uv <= [WIDTH - 1, HEIGHT - 1]).all(axis=2)
                gaps.append(float(np.mean((index[y, x] < 0) & ~inside)))
            for name in move.follow:
                margin, fraction = target_visibility(
                    xyz, motions[name][0], matrix, index, rasterize
                )
                margins.append(margin)
                visibility.append(fraction)
        return {
            "camera": move.model_dump(mode="json"),
            "clipped": sum(m < 0 for m in margins),
            "below_half": sum(v < 0.5 for v in visibility),
            "hidden": visibility.count(0.0),
            # Suppress one-pixel slivers without a discontinuous visibility bonus.
            "usable_visibility": float(
                np.mean(np.maximum(0, np.asarray(visibility) - 0.05) / 0.95)
            ),
            "min_margin_px": min(margins),
            "outside_plate": float(np.mean(gaps)) if gaps else 0.0,
            "mean_visible": float(np.mean(visibility)),
        }

    scores = []
    best = None
    options = candidates(camera, edit, objects) if edit.auto_frame else [edit.camera]
    for move in options:
        path = camera_path(camera, move, objects, boats=edit.boats)
        if min(p[3] for p in path["poses"]) <= edit.water_z:
            continue
        peaks = motion_peaks(path)
        exceeded = violations(move, peaks)
        if exceeded and not (edit.refine_orbit and can_refine(camera, move, objects, edit.boats)):
            scores.append(
                {"camera": move.model_dump(mode="json"), "motion": peaks, "rejected": exceeded}
            )
            continue
        score = measure(move, path, frames)
        score["motion"] = peaks
        if exceeded:
            score["requires_refinement"] = exceeded
        scores.append(score)
        key = (
            score["clipped"],
            score["hidden"],
            max(0, 32 - score["min_margin_px"]),
            score["outside_plate"] - score["mean_visible"],
        )
        if best is None or key < best[0]:
            best = (key, len(scores) - 1, move, path)
    if best is None:
        if scores:
            failed = sorted({name for score in scores for name in score["rejected"]})
            raise ValueError(f"no camera candidate satisfies motion_limits: {', '.join(failed)}")
        raise ValueError("no camera candidate above water")
    _, selected, move, path = best
    plan = {"sample_indices": frames.tolist(), "selected": selected, "candidates": scores}
    if edit.refine_orbit:
        move, path, plan["refinement"] = refine_orbit(camera, move, objects, edit.boats, measure)
    return move, path, plan


def refine_orbit(camera, base, objects, boats, measure):
    """Try bounded, smooth changes to a follow orbit, scoring every frame."""
    scores = []
    best = None
    indices = range(len(camera["poses"]))
    for change, move in orbit_options(base):
        path = camera_path(camera, move, objects, boats=boats)
        peaks = motion_peaks(path)
        if exceeded := violations(move, peaks):
            scores.append(
                {"camera": move.model_dump(mode="json"), "motion": peaks, "rejected": exceeded}
            )
            continue
        score = measure(move, path, indices)
        score["motion"] = peaks
        # Integrated squared angular acceleration of the quartic deviation
        # is proportional to the squared amplitude for a fixed shot length.
        penalty = 0.001 * change**2
        score["motion_penalty"] = penalty
        scores.append(score)
        key = (
            score["clipped"],
            max(0, 32 - score["min_margin_px"]),
            score["outside_plate"] - score["usable_visibility"] + penalty,
        )
        if best is None or key < best[0]:
            best = (key, len(scores) - 1, move, path)
    if best is None:
        raise ValueError("no orbit candidate satisfies motion_limits")
    _, selected, move, path = best
    return move, path, {"selected": selected, "candidates": scores}
