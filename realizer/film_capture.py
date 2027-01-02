"""Capture a reusable static world and export a confidence-weighted H3 guide."""

import argparse
import json
import subprocess
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .film_capture_background import Background, sparse_pixels
from .film_capture_boat import attach_boats, position_boats
from .film_capture_camera import (
    FPS,
    FRAMES,
    HEIGHT,
    WIDTH,
    Survey,
    import_world,
    load_cloud,
)
from .film_capture_edit import Edit, camera_path, edit_scene
from .film_capture_layout import export_layout, write_layout
from .film_capture_lock import StaticLock, surface_file
from .film_capture_plan import motion_peaks, plan_camera, target_visibility, violations
from .film_capture_texture import bind_texture, filter_texture
from .film_capture_water import FOAM_RGB, shade_water
from .media import ffmpeg_path


def rasterize(xyz, projection, width=WIDTH, height=HEIGHT):
    """Z-buffer undistorted points. Missing depth is zero and missing ID is -1."""
    uvz = xyz @ projection[:, :3].T + projection[:, 3]
    x, y, z = uvz.T
    ids = np.flatnonzero((z > 0) & (x >= 0) & (x < width * z) & (y >= 0) & (y < height * z))
    uv = uvz[ids, :2] / z[ids, None]
    col, row = uv.astype(np.int32).T
    # A ratio immediately inside the frustum may round up in float32.
    np.minimum(col, width - 1, out=col)
    np.minimum(row, height - 1, out=row)
    pixel = row * width + col
    depth = np.full(width * height, np.inf, z.dtype)
    np.minimum.at(depth, pixel, z[ids])
    front = z[ids] == depth[pixel]
    index = np.full(width * height, -1, np.int32)
    index[pixel[front]] = ids[front]
    depth[index < 0] = 0
    return depth.reshape(height, width), index.reshape(height, width)


def merge_boats(depth, pixels, moving_depth, moving, static_count):
    """Update depth in place, keeping static IDs available for background projection."""
    front = (moving >= 0) & ((pixels < 0) | (moving_depth < depth))
    merged = pixels.copy()
    merged[front] = moving[front] + static_count
    depth[front] = moving_depth[front]
    return merged


def visible_pairs(first, current, first_depth, score):
    """Match identical frontmost point IDs only, at most one sample per 8px tile."""
    ids = current.ravel()
    target = np.flatnonzero(ids >= 0)
    if not len(target):
        return []
    lookup = np.full(int(ids[target].max()) + 1, -1, np.int32)
    lookup[ids[target]] = target
    source = np.flatnonzero((first >= 0) & (first < len(lookup)))
    dest = lookup[first.ravel()[source]]
    keep = dest >= 0
    source, dest = source[keep], dest[keep]
    y, x = np.divmod(source, WIDTH)
    v, u = np.divmod(dest, WIDTH)
    # Pick textured, well-supported landmarks, without consulting the video being evaluated.
    tile = (y // 8) * (WIDTH // 8) + x // 8
    order = np.argsort(-score[y, x], kind="stable")
    _, pos = np.unique(tile[order], return_index=True)
    take = order[pos]
    rows = np.column_stack(
        (
            (x + 0.5) / WIDTH,
            (y + 0.5) / HEIGHT,
            (u + 0.5) / WIDTH,
            (v + 0.5) / HEIGHT,
            first_depth[y, x],
        )
    )
    return rows[take].tolist()


def paint(index, cloud):
    valid = index >= 0
    rgb = np.full((*index.shape, 3), 127, np.uint8)
    rgb[valid] = cloud["rgb"][index[valid]]
    quality = np.zeros(index.shape, np.float32)
    quality[valid] = cloud["confidence"][index[valid]]
    # Fill only the RGB preview. Never invent depth, confidence or correspondences.
    if valid.any() and not valid.all():
        dist, labels = cv2.distanceTransformWithLabels(
            (~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        near = (~valid) & (dist <= 4)
        palette = np.empty((valid.sum() + 1, 3), np.uint8)
        palette[labels[valid]] = rgb[valid]
        rgb[near] = palette[labels[near]]
    return rgb, quality


@contextmanager
def encode(video, credit=""):
    cmd = [
        ffmpeg_path(),
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-metadata",
        f"comment={credit}",
        "-movflags",
        "+faststart",
        str(video),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc, proc.stdin:
        yield proc.stdin
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def save_boundary(out, i, image):
    if not cv2.imwrite(str(out / f"frame{i + 1:03}.png"), image):
        raise OSError("cannot save boundary frame")


def reference(world: Path, source: Path, out: Path, start=None, segments=1):
    """Resample actual source pixels on the same timeline and pinhole grid as the guide."""
    meta = json.loads((world / "world.json").read_text())
    survey = Survey(meta["poses"], meta["width"], meta["height"], meta["fps"])
    if segments < 1:
        raise ValueError("expected at least one segment")
    start = survey.times[0] if start is None else start
    # Adjacent 124-frame shots share one boundary. Round only at source decode.
    intervals = (FRAMES - 1) * segments
    survey.sample(start)
    survey.sample(start + intervals * survey.fps / FPS)
    times = start + np.arange(intervals + 1) * survey.fps / FPS
    indices = np.rint(times).astype(int)
    cap = cv2.VideoCapture(str(source))
    try:
        sx = cap.get(cv2.CAP_PROP_FRAME_WIDTH) / meta["width"]
        sy = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) / meta["height"]
        if (
            not cap.isOpened()
            or not np.isclose(sx, sy, rtol=0.002)
            or not np.isclose(cap.get(cv2.CAP_PROP_FPS), survey.fps, rtol=0.001)
        ):
            raise ValueError("source must match calibrated aspect ratio and fps")
        pose = next(iter(meta["poses"].values()))
        original = np.array(
            [[pose["f"] * sx, 0, pose["cx"] * sx], [0, pose["f"] * sy, pose["cy"] * sy], [0, 0, 1]]
        )
        maps = cv2.initUndistortRectifyMap(
            original,
            np.array([survey.k, 0, 0, 0]),
            None,
            survey.K,
            (WIDTH, HEIGHT),
            cv2.CV_32FC1,
        )
        out.mkdir(parents=True, exist_ok=False)
        video = out / "reference.mp4"
        # Decode sequentially so imprecise keyframe seeking cannot shift the anchors.
        last = -1
        with encode(video) as stream:
            for i, target in enumerate(indices):
                if target > last:
                    for _ in range(target - last):
                        if not cap.grab():
                            raise ValueError("short source video")
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise ValueError("source frame decode failed")
                    rectified = cv2.remap(frame, *maps, cv2.INTER_LINEAR)
                    last = target
                if i % (FRAMES - 1) == 0:
                    save_boundary(out, i, rectified)
                stream.write(cv2.cvtColor(rectified, cv2.COLOR_BGR2RGB).tobytes())
    finally:
        cap.release()
    (out / "reference.json").write_text(
        json.dumps(
            {
                "source_frames": indices.tolist(),
                "boundaries": times[:: FRAMES - 1].tolist(),
                "credit": meta.get("credit", ""),
                "fps": FPS,
            }
        )
    )
    return video


def object_anchor(index, owners, object_id):
    """Visible pixels only, after depth testing and sparse point rejection."""
    mask = ((index >= 0) & (owners[index] == object_id)).astype(np.uint8)
    return mask, list(cv2.boundingRect(mask)) if mask.any() else None


def render(
    world: Path,
    out: Path,
    start: float | None = None,
    edit: Edit | None = None,
    background: Path | None = None,
    anchor_object: str | None = None,
    texture: Path | None = None,
    texture_views: tuple[tuple[int, Path], ...] = (),
    texture_filter: bool = False,
    extra_anchors: tuple[str, ...] = (),
    segments: int = 1,
    bridges: bool = False,
    lock_object: str | None = None,
    extra_locks: tuple[str, ...] = (),
    lock_static: bool = False,
    match_reference: bool = False,
    reference_overlay: bool = False,
):
    meta = json.loads((world / "world.json").read_text())
    if meta["schema"] != "realizer.capture.v1" or not meta["dense_points"]:
        raise ValueError("guide requires an imported world with dense MVS measurements")
    survey = Survey(meta["poses"], meta["width"], meta["height"], meta["fps"])
    camera = survey.path(
        survey.times[0] if start is None else start,
        segments,
        fixed_source=bool(edit and edit.camera.fixed_source),
        match_reference=match_reference,
    )
    if reference_overlay and (
        not background
        or not match_reference
        or not edit
        or edit.move
        or edit.remove
        or edit.sun
        or edit.auto_frame
        or edit.refine_orbit
        or edit.camera.fixed_source
    ):
        raise ValueError("reference overlay requires matched background and additive edits only")
    if bridges and segments < 2:
        raise ValueError("bridges require at least two segments")
    intervals = len(camera["poses"]) - 1
    cloud = load_cloud(world / "mvs_cloud.npz", True)
    if len(cloud["xyz"]) != meta["dense_points"]:
        raise ValueError("dense cloud size differs from world metadata")
    water = edit.water if edit else None
    if water and not background:
        raise ValueError("water effects require a background plate")
    if water:
        water_layers = np.zeros((FRAMES, HEIGHT, WIDTH, 2), np.uint8)
    if background and not edit:
        edit = Edit()
    original_camera = camera
    source_xyz = np.ascontiguousarray(cloud["xyz"], dtype=np.float32)
    if edit:
        if edit.plate_box and not background:
            raise ValueError("plate_box requires a matching background reference")
        objects, cloud, changes = edit_scene(meta, cloud, edit)
        if edit.plate_box:
            source_xyz = source_xyz[~cloud["plate_region"]]
        if not (edit.auto_frame or edit.refine_orbit):
            camera = camera_path(camera, edit.camera, objects, boats=edit.boats)
    if reference_overlay and not np.allclose(
        camera["world_to_camera"], original_camera["world_to_camera"], rtol=0, atol=1e-7
    ):
        raise ValueError("reference overlay requires unchanged camera poses")
    names = ([lock_object] if lock_object else []) + list(extra_locks)
    if len(set(names)) != len(names):
        raise ValueError("expected distinct locked buildings")
    ranges = []
    for name in names:
        if not edit or name not in edit.add:
            raise ValueError("static lock requires an added building")
        owner = list(changes).index(name) + 1
        ids = np.flatnonzero(cloud["object_id"] == owner)
        ranges.append((ids[0], ids[-1]))
    static_count = len(cloud["xyz"])
    motions = attach_boats(edit, cloud, changes) if edit and edit.boats else {}
    motion_poses = []
    xyz = np.ascontiguousarray(cloud["xyz"], dtype=np.float32)
    if (texture_views or texture_filter) and texture is None:
        raise ValueError("extra views and filtering require a texture")
    if any(not 0 < frame <= intervals for frame, _ in texture_views):
        raise ValueError("texture view must use a noninitial zero-based frame in this guide")
    if texture is not None and (not edit or anchor_object not in edit.add):
        raise ValueError("texture requires an added building as anchor object")
    if extra_anchors and (
        anchor_object is None or len({anchor_object, *extra_anchors}) != 1 + len(extra_anchors)
    ):
        raise ValueError("expected distinct anchors with a primary object")
    if anchor_object is not None:
        if not edit or any(
            name not in (*edit.move, *edit.add, *edit.boats)
            for name in (anchor_object, *extra_anchors)
        ):
            raise ValueError("anchor object must be a moved or added object")
        anchor_id = list(changes).index(anchor_object) + 1
        masks = np.empty((FRAMES, HEIGHT, WIDTH), dtype=np.uint8)

    def project(frame, matrix):
        depth, pixels = rasterize(xyz[:static_count], matrix)
        rejected = 0
        if edit and edit.min_density:
            drop = sparse_pixels(pixels, edit.min_density, cloud["object_id"])
            rejected = int(drop.sum())
            pixels[drop] = -1
            depth[drop] = 0
        if not motions:
            return depth, pixels, pixels, rejected, None
        poses = position_boats(xyz, motions, edit, frame / intervals)
        moving_depth, moving = rasterize(xyz[static_count:], matrix)
        merged = merge_boats(depth, pixels, moving_depth, moving, static_count)
        return depth, merged, pixels, rejected, poses

    if out.exists():
        raise FileExistsError(out)
    plan = None
    if edit and (edit.auto_frame or edit.refine_orbit):
        move, camera, plan = plan_camera(
            original_camera,
            edit,
            objects,
            xyz,
            motions,
            project,
            rasterize,
            plate=background is not None,
        )
        edit = edit.model_copy(update={"camera": move, "auto_frame": False, "refine_orbit": False})
        plan["verification"] = {
            name: {
                "hidden_frames": [],
                "clipped_frames": [],
                "margin_px": [],
                "visible_fraction": [],
            }
            for name in move.follow
        }

    if edit and edit.camera.motion_limits:
        peaks = motion_peaks(camera)
        if exceeded := violations(edit.camera, peaks):
            raise ValueError(f"camera exceeds motion_limits: {', '.join(exceeded)}")

    context = (
        closing(Background(background, original_camera, source_xyz, edit, rasterize))
        if background
        else nullcontext()
    )

    def additional_views():
        for frame, path in texture_views:
            matrix = (survey.K @ camera["world_to_camera"][frame]).astype(np.float32)
            _, pixels, _, _, _ = project(frame, matrix)
            yield pixels, matrix, path

    binding = bound = None
    last_frame = -1

    def write_segment(out, camera, offset, plate):
        nonlocal binding, bound, last_frame
        water_passes = []
        boxes = []
        surfaces = [([], [], [0]) for _ in ranges]
        if lock_static:
            captured = np.zeros((FRAMES, HEIGHT, WIDTH), np.float32)
        additional = {name: (list(changes).index(name) + 1, [], []) for name in extra_anchors}
        out.mkdir(parents=True, exist_ok=False)
        if edit:
            if objects:
                write_layout({**meta, "objects": objects}, out / "buildings.obj")
            (out / "edit.json").write_text(edit.model_dump_json(indent=2))
            np.savez(
                out / "provenance.npz", source_id=cloud["source_id"], object_id=cloud["object_id"]
            )
            stats = []
        samples = np.rint(np.linspace(0, FRAMES - 1, 37)).astype(int)
        tracks, confidence, coverage = [], [], []
        video = out / "guide.mp4"
        with encode(video) as stream:
            for i, rt in enumerate(camera["world_to_camera"]):
                projection = (survey.K @ rt).astype(np.float32)
                frame = offset + i
                depth, index, static, rejected, poses = project(frame, projection)
                new_frame = frame > last_frame
                if new_frame:
                    last_frame = frame
                if motions and new_frame:
                    motion_poses.append(poses)
                if plan and new_frame:
                    for name, audit in plan["verification"].items():
                        margin, fraction = target_visibility(
                            xyz, motions[name][0], projection, index, rasterize
                        )
                        audit["margin_px"].append(margin)
                        audit["visible_fraction"].append(fraction)
                        if margin < 0:
                            audit["clipped_frames"].append(frame)
                        if fraction == 0:
                            audit["hidden_frames"].append(frame)
                if anchor_object is not None:
                    masks[i], box = object_anchor(index, cloud["object_id"], anchor_id)
                    boxes.append(box)
                    for other_id, packed, other_boxes in additional.values():
                        visible, bounds = object_anchor(index, cloud["object_id"], other_id)
                        packed.append(np.packbits(visible, axis=1))
                        other_boxes.append(bounds)
                if texture is not None and frame == 0:
                    binding = bind_texture(
                        cloud,
                        edit.add[anchor_object],
                        anchor_id,
                        index,
                        projection,
                        texture,
                        additional_views(),
                    )
                    if motions and texture_views:
                        position_boats(xyz, motions, edit, 0)
                    bound = np.zeros(len(xyz), bool)
                    bound[binding["point_id"]] = True
                if texture is not None and i == 0:
                    np.savez_compressed(out / "texture.npz", **binding)
                    texture_counts = []
                if texture is not None:
                    texture_counts.append(int(bound[index[masks[i].astype(bool)]].sum()))
                rgb, quality = paint(static, cloud)
                if texture_filter:
                    filter_texture(
                        rgb,
                        binding,
                        edit.add[anchor_object],
                        xyz,
                        cloud["object_id"],
                        anchor_id,
                        index,
                        projection,
                        bound,
                    )
                coverage.append(float((index >= 0).mean()))
                if reference_overlay:
                    mask = plate.fill(frame, rt, rgb, static, overlay_owners=cloud["object_id"])
                else:
                    mask = plate.fill(frame, rt, rgb, static) if plate else None
                if motions:
                    moving = index >= static_count
                    rgb[moving] = cloud["rgb"][index[moving]]
                    quality[moving] = cloud["confidence"][index[moving]]
                    if mask is not None:
                        mask[moving] = False
                if water:
                    water_layers[i] = shade_water(
                        rgb,
                        mask,
                        projection,
                        edit,
                        motion_poses if new_frame else motion_poses[: frame + 1],
                        xyz[static_count:],
                        cloud["rgb"][static_count:],
                        rasterize,
                        FPS,
                        passes=water_passes,
                    )
                if names or lock_static:
                    valid = index >= 0
                    if water:
                        valid &= ~water_layers[i].any(axis=2)
                    for (lo, hi), (pixels, ids, offsets) in zip(ranges, surfaces, strict=True):
                        selected = np.flatnonzero(valid & (index >= lo) & (index <= hi))
                        pixels.append(selected.astype(np.int32))
                        ids.append((index.ravel()[selected] - lo).astype(np.int32))
                        offsets.append(offsets[-1] + len(selected))
                    if lock_static:
                        if edit:
                            valid &= cloud["object_id"][index] == 0
                        captured[i, valid] = depth[valid]
                if edit:
                    seen = index[index >= 0]
                    counts = np.bincount(cloud["object_id"][seen], minlength=len(changes) + 1)
                    stats.append(
                        {
                            "unchanged": int(counts[0]),
                            "rejected_sparse": rejected,
                            "objects": {
                                name: int(n) for name, n in zip(changes, counts[1:], strict=True)
                            },
                            "missing": int(index.size - len(seen)),
                            "background": int(mask.sum()) if plate else 0,
                            "inferred_rgb": int(((index < 0) & ~mask).sum()) if plate else None,
                        }
                    )
                if i == 0:
                    first, first_depth = index, depth
                    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                    score = cv2.cornerMinEigenVal(gray, 5) * quality
                if i in samples:
                    if i:
                        tracks.append(visible_pairs(first, index, first_depth, score))
                    grid = quality.reshape(HEIGHT // 32, 32, WIDTH // 32, 32).mean(axis=(1, 3))
                    confidence.append(grid.tolist())
                    np.savez(
                        out / f"sample-{i:03}.npz",
                        depth=depth,
                        point_id=index,
                        confidence=quality,
                        **({"background": mask} if plate else {}),
                    )
                if i in (0, FRAMES - 1):
                    save_boundary(out, i, rgb[:, :, ::-1])
                stream.write(rgb.tobytes())
        if min(coverage) == 0 or not all(tracks):
            raise ValueError("insufficient common geometry for at least one guide sample")
        row = {
            "video": video.name,
            "camera": camera,
            "trajectory_tracks": tracks,
            "tracks": tracks[-1],
            "geometry_confidence": confidence,
            "sample_indices": samples.tolist(),
            "coverage": coverage,
            "credit": meta.get("credit", ""),
            "units": meta["units"],
            "fps": FPS,
            "prompt": "",
        }
        if edit and edit.camera.motion_limits:
            row["camera_motion"] = motion_peaks(camera)
        if segments > 1:
            row["sequence"] = {"start": offset, "frames": intervals + 1}
        if reference_overlay:
            row["reference_overlay"] = True
        if lock_static:
            row["lock_static"] = True
            np.save(out / "static-depth.npy", captured)
        if names:
            row["lock_object"] = names[0]
            if len(names) > 1:
                row["extra_locks"] = names[1:]
        for n, (pixels, ids, offsets) in enumerate(surfaces):
            filename = surface_file(n)
            np.savez_compressed(
                out / filename,
                pixels=np.concatenate(pixels),
                ids=np.concatenate(ids),
                offsets=offsets,
            )
        if plan and segments == 1:
            row["camera_plan"] = plan
        if edit:
            if water:
                np.savez_compressed(
                    out / "water.npz",
                    alpha=water_layers,
                    samples=np.concatenate(water_passes),
                    foam_rgb=np.array(FOAM_RGB, np.uint8),
                )
                row["water_effects"] = {"file": "water.npz", "channels": ["reflection", "foam"]}
            if motions:
                row["boat_poses_xyz_yaw_rad"] = motion_poses[offset : offset + FRAMES]
            row["edit"] = edit.model_dump()
            row["visibility"] = stats
            row["object_ids"] = {i: name for i, name in enumerate(changes, 1)}
            row["changed_points"] = changes
            if edit.plate_box:
                row["plate_points"] = int(cloud["plate_region"].sum())
        if anchor_object is not None:
            np.savez_compressed(out / "object-anchor.npz", visible=masks)
            cells = masks[samples].reshape(len(samples), HEIGHT // 32, 32, WIDTH // 32, 32)
            row["object_anchor"] = {
                "name": anchor_object,
                "object_id": anchor_id,
                "masks": "object-anchor.npz",
                "boxes_xywh": boxes,
                "coverage": cells.mean(axis=(2, 4)).tolist(),
            }
            if additional:
                union = masks[samples]
                row["additional_anchors"] = []
                for name, (other_id, packed, other_boxes) in additional.items():
                    visible = np.unpackbits(np.stack(packed), axis=2, count=WIDTH)
                    path = f"object-anchor-{other_id}.npz"
                    np.savez_compressed(out / path, visible=visible)
                    union |= visible[samples]
                    row["additional_anchors"].append(
                        {
                            "name": name,
                            "object_id": other_id,
                            "masks": path,
                            "boxes_xywh": other_boxes,
                        }
                    )
                row["anchor_union_coverage"] = union.reshape(cells.shape).mean(axis=(2, 4)).tolist()
            if texture is not None:
                row["object_anchor"]["texture"] = {
                    "file": "texture.npz",
                    "sha256": binding["sha256"],
                    "points": len(binding["point_id"]),
                    "visible_pixels": texture_counts,
                    "filter": texture_filter,
                    "sources": binding["sources"].tolist(),
                    "source_points": np.bincount(
                        binding["source_id"], minlength=len(binding["sources"])
                    ).tolist(),
                    "additional_frames": [frame for frame, _ in texture_views],
                }
        geometry = {
            "K": camera["K"],
            "world_to_camera": camera["world_to_camera"],
            "width": WIDTH,
            "height": HEIGHT,
            "frames": FRAMES,
            "duration": FRAMES / FPS,
            "source_frames": camera["source_frames"],
            "units": meta["units"],
        }
        (out / "geometry.json").write_text(json.dumps(geometry))
        path = out / "manifest.json"
        path.write_text(json.dumps([row]))
        return path

    parts = []
    windows = []
    previous = None
    with context as plate:
        if segments > 1:
            out.mkdir(parents=True, exist_ok=False)
        offsets = [n * (FRAMES - 1) for n in range(segments)]
        if bridges:
            offsets += [start + FRAMES // 2 for start in offsets[:-1]]
        for offset in sorted(offsets):
            part, shift = divmod(offset, FRAMES - 1)
            window = slice(offset, offset + FRAMES)
            local = {
                **camera,
                **{k: camera[k][window] for k in ("poses", "world_to_camera", "source_frames")},
            }
            local["poses"] = [[i + 1, *pose[1:]] for i, pose in enumerate(local["poses"])]
            folder = out if segments == 1 else out / f"segment-{part + 1:03}"
            if shift:
                folder = out / f"bridge-{part + 1:03}"
            path = write_segment(folder, local, offset, plate)
            if shift:
                windows.append(
                    {
                        "manifest": str(path.relative_to(out)),
                        "start": offset,
                        "end": offset + FRAMES - 1,
                    }
                )
                continue
            if segments == 1:
                return path
            if (
                previous is not None
                and (previous / "frame124.png").read_bytes()
                != (folder / "frame001.png").read_bytes()
            ):
                raise ValueError("inconsistent segment boundary")
            previous = folder
            parts.append(
                {
                    "manifest": str(path.relative_to(out)),
                    "start": offset,
                    "end": offset + FRAMES - 1,
                }
            )
    sequence = {
        "fps": FPS,
        "frames": intervals + 1,
        "segments": parts,
        "camera_motion": motion_peaks(camera),
        "credit": meta.get("credit", ""),
    }
    if bridges:
        sequence["bridges"] = windows
    if plan:
        sequence["camera_plan"] = plan
    if edit:
        (out / "edit.json").write_text(edit.model_dump_json(indent=2))
    result = out / "sequence.json"
    result.write_text(json.dumps(sequence))
    return result


def blend_boundary(frame, anchor, opposite, distance, radius):
    """Carry the opposite rendition of the shared pose along this clip's motion."""
    if distance == 0:
        return cv2.addWeighted(anchor, 0.5, opposite, 0.5, 0)
    if distance >= radius:
        return frame
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    ref = cv2.cvtColor(anchor, cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(gray, ref, None, 0.5, 3, 17, 3, 5, 1.2, 0)
    y, x = np.indices(gray.shape, dtype=np.float32)
    px, py = x + flow[:, :, 0], y + flow[:, :, 1]
    # Suppress the contribution of pixels that did not exist at the seam.
    error = cv2.absdiff(gray, cv2.remap(ref, px, py, cv2.INTER_LINEAR))
    confidence = np.clip(1 - error.astype(np.float32) / 64, 0, 1)
    other = cv2.remap(opposite, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    t = distance / radius
    weight = 0.5 * (1 - t * t * (3 - 2 * t)) * confidence
    return np.rint(frame + weight[:, :, None] * (other.astype(np.float32) - frame)).astype(np.uint8)


def read_segment(source):
    """Decode and validate one fixed-size segment, including any excess frames."""
    cap = cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened() or not np.isclose(cap.get(cv2.CAP_PROP_FPS), FPS):
            raise ValueError(f"missing clip or wrong fps: {source}")
        for i in range(FRAMES):
            ok, img = cap.read()
            if not ok or img.shape[:2] != (HEIGHT, WIDTH):
                raise ValueError(f"invalid frame {i} in {source}")
            yield img
        if cap.grab():
            raise ValueError(f"too many frames in {source}")
    finally:
        cap.release()


def bridge_windows(root, info):
    """Validate the centered time range of each bridge."""
    windows = info.get("bridges", [])
    if not windows or len(windows) != len(info["segments"]) - 1:
        raise ValueError("expected one bridge per seam")
    for n, window in enumerate(windows):
        folder = root / f"bridge-{n + 1:03}"
        start = n * (FRAMES - 1) + FRAMES // 2
        if (
            window["start"] != start
            or window["end"] != start + FRAMES - 1
            or window["manifest"] != f"{folder.name}/manifest.json"
        ):
            raise ValueError("unexpected bridge order or offset")
        yield folder, start


def bridge_anchors(sequence, clip):
    """Extract the two generated frames at each bridge's exact endpoints."""
    if Path(clip).name != clip or not clip.endswith(".mp4"):
        raise ValueError("expected a segment MP4 filename")
    info = json.loads(sequence.read_text())
    for n, (folder, _) in enumerate(bridge_windows(sequence.parent, info), 1):
        out = folder / "anchors"
        images = []
        for number in (n, n + 1):
            source = sequence.parent / f"segment-{number:03}" / clip
            images.extend(img for i, img in enumerate(read_segment(source)) if i == FRAMES // 2)
        out.mkdir()
        save_boundary(out, 0, images[0])
        save_boundary(out, FRAMES - 1, images[1])
    return sequence.parent


def bridge_frames(root, info, clip, fade):
    """Yield each replacement at its global frame, skipping zero-weight endpoints."""
    for folder, start in bridge_windows(root, info):
        with closing(read_segment(folder / clip)) as frames:
            for i, frame in enumerate(frames):
                distance = min(i, FRAMES - 1 - i)
                if distance:
                    u = min(1.0, distance / fade)
                    yield start + i, frame, u * u * (3 - 2 * u)


BRIDGE_MODES = ("fade", "detail", "align")


def _register_bridge(a, b, left, right, weight, plain):
    """Trust local motion only where it reduces disagreement between renditions."""
    grid = np.indices(left.shape, dtype=np.float32)[::-1].transpose(1, 2, 0)

    def flow(src, dst):
        return cv2.calcOpticalFlowFarneback(src, dst, None, 0.5, 3, 17, 3, 5, 1.2, 0)

    forward = flow(left, right)
    backward = flow(right, left)

    def warp(image, motion, inverse, fraction):
        coords = grid + motion
        reverse = cv2.remap(inverse, coords, None, cv2.INTER_LINEAR)
        error = np.sum((motion + reverse) ** 2, axis=2)
        # Avoid dragging edges across occlusions or large, implausible displacements.
        trust = np.clip(1 - error / 2.25, 0, 1) * np.clip(2 - np.sum(motion**2, axis=2) / 32, 0, 1)
        coords = grid - motion * (fraction * trust)[:, :, None]
        return cv2.remap(image, coords, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    first = warp(a, forward, backward, weight)
    second = warp(b, backward, forward, 1 - weight)
    mixed = cv2.addWeighted(first, 1 - weight, second, weight, 0)

    # Registration should bring the two observations closer together.
    def mismatch(x, y):
        return cv2.boxFilter(cv2.absdiff(x, y), cv2.CV_32F, (9, 9))

    original = mismatch(left, right)
    residual = mismatch(
        cv2.cvtColor(first, cv2.COLOR_BGR2GRAY), cv2.cvtColor(second, cv2.COLOR_BGR2GRAY)
    )
    confidence = np.clip((original - residual) / (1 + 0.2 * original), 0, 1)
    return np.rint(plain + (mixed.astype(np.float32) - plain) * confidence[:, :, None]).astype(
        np.uint8
    )


def blend_bridge(a, b, weight, mode):
    """Blend matching frames, optionally restoring lost local luma contrast."""
    if weight == 1:
        return b
    if weight == 0:
        return a
    mixed = cv2.addWeighted(a, 1 - weight, b, weight, 0)
    if mode == "fade" or np.array_equal(a, b):
        return mixed
    left, right = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (a, b))
    if mode == "align":
        mixed = _register_bridge(a, b, left, right, weight, mixed)

    def detail(gray):
        gray = gray.astype(np.float32)
        return gray - cv2.GaussianBlur(gray, (5, 5), 1)

    def energy(high):
        return cv2.boxFilter(high * high, -1, (9, 9))

    target = (1 - weight) * energy(detail(left)) + weight * energy(detail(right))
    high = detail(cv2.cvtColor(mixed, cv2.COLOR_BGR2GRAY))
    gain = np.clip(
        np.sqrt((target + 16) / (energy(high) + 16)) - 1, 0, 0.45 * 4 * weight * (1 - weight)
    )
    correction = np.clip(gain * high, -12, 12)
    return np.clip(np.rint(mixed + correction[:, :, None]), 0, 255).astype(np.uint8)


def join(
    sequence: Path,
    out: Path,
    clip="guide.mp4",
    blend=0,
    *,
    bridge_clip=None,
    fade=24,
    bridge_mode="fade",
    lock_strength=0.0,
    static_strength=0.0,
    lock_keyframes=(),
    static_fallback_scale=0.5,
    static_select=False,
    static_detail=0.0,
    temporal_detail=0.0,
    bidirectional=False,
):
    """Assemble silent 124-frame renders, keeping exactly one copy of each seam."""
    if not 0 <= lock_strength <= 1 or not 0 <= static_strength <= 1:
        raise ValueError("expected lock strength in [0,1]")
    if bidirectional and not temporal_detail:
        raise ValueError("bidirectional filtering requires positive temporal detail")
    if (static_select or static_detail or temporal_detail) and not static_strength:
        raise ValueError("static selection and detail require positive static strength")
    if static_select and not lock_keyframes:
        raise ValueError("static selection requires additional lock keyframes")
    lock = (
        StaticLock(
            sequence.parent,
            lock_strength,
            static_strength,
            static_fallback_scale,
            select=static_select,
            detail=static_detail,
            temporal=temporal_detail,
            bidirectional=bidirectional,
        )
        if lock_strength or static_strength
        else None
    )
    if bridge_mode not in BRIDGE_MODES:
        raise ValueError("unknown bridge mode")
    if bridge_mode != "fade" and bridge_clip is None:
        raise ValueError("enhanced blending requires a bridge clip")
    if not 0 <= blend <= FRAMES // 2:
        raise ValueError("blend radius must be between 0 and 62 frames")
    info = json.loads(sequence.read_text())
    parts = info["segments"]
    if not parts or info["fps"] != FPS or info["frames"] != 1 + (FRAMES - 1) * len(parts):
        raise ValueError("invalid sequence timing")
    if Path(clip).name != clip or not clip.endswith(".mp4"):
        raise ValueError("expected a segment MP4 filename")
    if bridge_clip is not None:
        if blend or not 1 <= fade < FRAMES // 2:
            raise ValueError("bridges require fade 1–61 without blend")
        if Path(bridge_clip).name != bridge_clip or not bridge_clip.endswith(".mp4"):
            raise ValueError("expected a bridge MP4 filename")
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if lock_keyframes and (
        lock is None
        or any(type(i) is not int or not 0 < i < info["frames"] for i in lock_keyframes)
        or list(lock_keyframes) != sorted(set(lock_keyframes))
    ):
        raise ValueError("lock keyframes require an active lock and increasing, in-range indices after 0")

    def assemble(consume):
        with closing(bridge_frames(sequence.parent, info, bridge_clip, fade)) as overlays:
            overlay = next(overlays) if bridge_clip is not None else None
            index = 0

            def emit(frame):
                nonlocal index, overlay
                if overlay is not None and overlay[0] == index:
                    _, other, weight = overlay
                    frame = blend_bridge(frame, other, weight, bridge_mode)
                    overlay = next(overlays, None)
                consume(frame, index)
                index += 1

            tail = []
            for n, part in enumerate(parts):
                folder = sequence.parent / f"segment-{n + 1:03}"
                if (
                    part["start"] != n * (FRAMES - 1)
                    or part["end"] != (n + 1) * (FRAMES - 1)
                    or part["manifest"] != f"{folder.name}/manifest.json"
                ):
                    raise ValueError("unexpected segment order or offset")
                with closing(read_segment(folder / clip)) as frames:
                    for i, img in enumerate(frames):
                        if n and i == 0:
                            if blend:
                                before, after = tail[-1], img
                                for j, buffered in enumerate(tail):
                                    emit(
                                        blend_boundary(
                                            buffered, before, after, blend - 1 - j, blend
                                        )
                                    )
                                tail.clear()
                            continue
                        if n and i < blend:
                            img = blend_boundary(img, after, before, i, blend)
                        if n + 1 < len(parts) and i >= FRAMES - blend:
                            tail.append(img)
                        else:
                            emit(img)

    if lock_keyframes:
        # Sample the same blended frames as the final pass, before any lock is applied.
        wanted = {0, *lock_keyframes}

        def capture(frame, index):
            if index in wanted:
                lock.add_key(frame, index)

        assemble(capture)

    with TemporaryDirectory(dir=out.parent) as tmp:
        video = Path(tmp) / "joined.mp4"
        with encode(video, info.get("credit", "")) as stream:

            def encode_frame(frame):
                if frame is not None:
                    stream.write(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).tobytes())

            def write(frame, index):
                encode_frame(lock.push(frame, index) if lock is not None else frame)

            assemble(write)
            if lock is not None:
                encode_frame(lock.flush())
        out.hardlink_to(video)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    capture = commands.add_parser("import")
    capture.add_argument("source", type=Path)
    capture.add_argument("out", type=Path)
    capture.add_argument("--dense", type=Path, help="aligned mvs_cloud.npz")
    layout = commands.add_parser("layout")
    layout.add_argument("world", type=Path)
    layout.add_argument("out", type=Path)
    ref = commands.add_parser("reference")
    ref.add_argument("world", type=Path)
    ref.add_argument("source", type=Path)
    ref.add_argument("out", type=Path)
    ref.add_argument("--segments", type=int, default=1, help="number of contiguous 124-frame shots")
    ref.add_argument("--start", type=float, help="zero-based source frame number")
    anchors = commands.add_parser("bridge-anchors")
    anchors.add_argument("sequence", type=Path)
    anchors.add_argument("--clip", default="continued.mp4")
    assemble = commands.add_parser("join")
    assemble.add_argument("sequence", type=Path, help="sequence.json from guide --segments")
    assemble.add_argument("out", type=Path)
    assemble.add_argument(
        "--blend", type=int, default=0, help="motion-compensated seam radius in frames"
    )
    assemble.add_argument("--bridge-clip", help="MP4 filename inside each bridge directory")
    assemble.add_argument(
        "--bridge-mode",
        choices=BRIDGE_MODES,
        default="fade",
        help="plain fade, detail recovery, or motion alignment with detail recovery",
    )
    assemble.add_argument(
        "--lock-strength",
        type=float,
        default=0,
        help="reproject selected generated buildings, 0–1",
    )
    assemble.add_argument(
        "--static-strength",
        type=float,
        default=0,
        help="reproject measured static surfaces, 0–1",
    )
    assemble.add_argument(
        "--lock-keyframe",
        action="append",
        type=int,
        default=[],
        help="additional zero-based joined frame for uncovered surfaces (repeat in increasing order)",
    )
    assemble.add_argument(
        "--static-fallback-scale",
        type=float,
        default=0.5,
        help="multiply measured surface strength for additional keys by this factor (0, 1]",
    )
    assemble.add_argument(
        "--static-select", action="store_true", help="prefer better sampled, sharper measured views"
    )
    assemble.add_argument(
        "--static-detail", type=float, default=0, help="restore measured keyframe luma detail, 0–1"
    )
    assemble.add_argument(
        "--temporal-detail", type=float, default=0,
        help="blend adjacent reprojected high-frequency luminance on static surfaces, 0–1",
    )
    assemble.add_argument(
        "--bidirectional", action="store_true", help="use both neighbors for temporal detail"
    )
    assemble.add_argument("--fade", type=int, default=24, help="bridge fade length on each side")
    assemble.add_argument("--clip", default="guide.mp4", help="MP4 filename inside every segment")
    guide = commands.add_parser("guide")
    guide.add_argument("world", type=Path)
    guide.add_argument("out", type=Path)
    guide.add_argument(
        "--segments", type=int, default=1, help="contiguous guides sharing one boundary frame"
    )
    guide.add_argument(
        "--bridges",
        action="store_true",
        help="also render a guide centered on each seam",
    )
    guide.add_argument(
        "--lock-object",
        action="append",
        default=[],
        help="added building to lock (repeatable)",
    )
    guide.add_argument(
        "--lock-static",
        action="store_true",
        help="save visible unedited MVS depth for reprojection",
    )
    guide.add_argument(
        "--match-reference", action="store_true",
        help="sample survey poses at the integer source frames decoded by reference",
    )
    guide.add_argument(
        "--reference-overlay",
        action="store_true",
        help="retain rectified footage outside depth-tested additions on the matched camera path",
    )
    guide.add_argument("--start", type=float, help="zero-based source frame number")
    guide.add_argument("--edit", type=Path, help="non-destructive JSON camera and world edits")
    guide.add_argument(
        "--background", type=Path, help="matched reference folder for unmeasured regions"
    )
    guide.add_argument(
        "--anchor-object",
        action="append",
        default=[],
        help="repeat for multiple moving or added objects; first is primary",
    )
    guide.add_argument(
        "--texture",
        type=Path,
        help="aligned first-frame image or saved texture.npz for an added building",
    )
    guide.add_argument(
        "--texture-view",
        action="append",
        nargs=2,
        default=[],
        metavar=("FRAME", "IMAGE"),
        help="fill missing points with an aligned image at a zero-based frame",
    )
    guide.add_argument(
        "--texture-filter", action="store_true", help="average visible samples per face and pixel"
    )
    args = parser.parse_args()
    if args.command == "import":
        print(import_world(args.source, args.out, args.dense))
    elif args.command == "reference":
        print(reference(args.world, args.source, args.out, args.start, args.segments))
    elif args.command == "bridge-anchors":
        print(bridge_anchors(args.sequence, args.clip))
    elif args.command == "join":
        print(
            join(
                args.sequence,
                args.out,
                args.clip,
                args.blend,
                bridge_clip=args.bridge_clip,
                fade=args.fade,
                bridge_mode=args.bridge_mode,
                lock_strength=args.lock_strength,
                static_strength=args.static_strength,
                lock_keyframes=args.lock_keyframe,
                static_fallback_scale=args.static_fallback_scale,
                static_select=args.static_select,
                static_detail=args.static_detail,
                temporal_detail=args.temporal_detail,
                bidirectional=args.bidirectional,
            )
        )
    elif args.command == "layout":
        print(export_layout(args.world, args.out))
    else:
        edit = Edit.model_validate_json(args.edit.read_bytes()) if args.edit else None
        print(
            render(
                args.world,
                args.out,
                args.start,
                edit,
                args.background,
                args.anchor_object[0] if args.anchor_object else None,
                args.texture,
                tuple((int(i), Path(path)) for i, path in args.texture_view),
                args.texture_filter,
                tuple(args.anchor_object[1:]),
                segments=args.segments,
                bridges=args.bridges,
                lock_object=args.lock_object[0] if args.lock_object else None,
                extra_locks=tuple(args.lock_object[1:]),
                lock_static=args.lock_static,
                match_reference=args.match_reference,
                reference_overlay=args.reference_overlay,
            )
        )


if __name__ == "__main__":
    main()
