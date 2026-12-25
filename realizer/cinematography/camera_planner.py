"""Physical camera trajectory & intrinsics/extrinsics planner (Issue #11 Section 4.4).

Produces reproducible per-frame camera poses T_t = [R_t | p_t; 0 | 1] in a unified
right-handed Z-up world coordinate system (meters, Blender-compatible), camera
intrinsics K, focus-distance curves, and terminal-frame framing checks.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

from pydantic import Field

from ..film_project import Camera, Point, Spec


class CameraIntrinsics(Spec):
    width: int = Field(ge=64)
    height: int = Field(ge=64)
    lens_mm: float = Field(ge=8.0, le=300.0)
    sensor_width_mm: float = Field(default=36.0, gt=0.0)
    fx: float
    fy: float
    cx: float
    cy: float
    hfov_deg: float
    vfov_deg: float
    matrix: list[list[float]]


class CameraFramePose(Spec):
    frame: int = Field(ge=0)
    time_s: float = Field(ge=0.0)
    position: Point
    target: Point
    focus_distance_m: float = Field(ge=0.0)
    extrinsics_c2w: list[list[float]]


class CameraTrajectory(Spec):
    shot_id: str = Field(min_length=1)
    movement: str = "static"
    fps: int = Field(default=24, ge=12, le=60)
    duration_s: float = Field(gt=0.0)
    total_frames: int = Field(ge=1)
    shutter_angle_deg: float = Field(default=180.0, gt=0.0, le=360.0)
    aperture: float | None = Field(default=None, ge=1.0, le=22.0)
    coordinate_system: str = "right_handed_z_up_meters"
    intrinsics: CameraIntrinsics
    frames: list[CameraFramePose] = Field(default_factory=list)
    terminal_check: dict[str, object] = Field(default_factory=dict)

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(self.model_dump(mode="json"), ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        tmp.replace(path)
        return path


def _sub(a: Point, b: Point) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(v: tuple[float, float, float]) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _normalize(v: tuple[float, float, float], fallback: tuple[float, float, float]) -> tuple[float, float, float]:
    n = _norm(v)
    if n < 1e-8:
        return fallback
    return (v[0] / n, v[1] / n, v[2] / n)


def _look_at_c2w(position: Point, target: Point) -> list[list[float]]:
    """Build Blender-convention right-handed camera-to-world 4x4 matrix (-Z forward, +Y up)."""
    forward = _normalize(_sub(target, position), (0.0, 1.0, 0.0))
    world_up = (0.0, 0.0, 1.0)
    right = _cross(forward, world_up)
    if _norm(right) < 1e-6:
        right = _cross(forward, (0.0, 1.0, 0.0))
    right = _normalize(right, (1.0, 0.0, 0.0))
    up = _normalize(_cross(right, forward), (0.0, 0.0, 1.0))
    back = (-forward[0], -forward[1], -forward[2])
    return [
        [round(right[0], 6), round(up[0], 6), round(back[0], 6), round(position[0], 6)],
        [round(right[1], 6), round(up[1], 6), round(back[1], 6), round(position[1], 6)],
        [round(right[2], 6), round(up[2], 6), round(back[2], 6), round(position[2], 6)],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _ease(u: float, mode: Literal["linear", "smoothstep"]) -> float:
    u = max(0.0, min(1.0, u))
    if mode == "smoothstep":
        return u * u * (3.0 - 2.0 * u)
    return u


def compute_intrinsics(
    lens_mm: float,
    *,
    width: int = 1344,
    height: int = 768,
    sensor_width_mm: float = 36.0,
) -> CameraIntrinsics:
    sensor_height_mm = sensor_width_mm * (height / width)
    fx = (lens_mm / sensor_width_mm) * width
    fy = (lens_mm / sensor_height_mm) * height
    cx = width / 2.0
    cy = height / 2.0
    hfov = math.degrees(2.0 * math.atan(sensor_width_mm / (2.0 * lens_mm)))
    vfov = math.degrees(2.0 * math.atan(sensor_height_mm / (2.0 * lens_mm)))
    return CameraIntrinsics(
        width=width,
        height=height,
        lens_mm=lens_mm,
        sensor_width_mm=sensor_width_mm,
        fx=round(fx, 4),
        fy=round(fy, 4),
        cx=round(cx, 4),
        cy=round(cy, 4),
        hfov_deg=round(hfov, 3),
        vfov_deg=round(vfov, 3),
        matrix=[
            [round(fx, 4), 0.0, round(cx, 4)],
            [0.0, round(fy, 4), round(cy, 4)],
            [0.0, 0.0, 1.0],
        ],
    )


def plan_camera_trajectory(
    shot_id: str,
    camera: Camera,
    *,
    duration: float = 5.0,
    fps: int = 24,
    width: int = 1344,
    height: int = 768,
    aperture: float | None = None,
    easing: Literal["linear", "smoothstep"] = "smoothstep",
) -> CameraTrajectory:
    """Generate per-frame camera poses and validate terminal framing/focus clearance."""
    total_frames = max(1, int(round(duration * fps)))
    intrinsics = compute_intrinsics(camera.lens_mm, width=width, height=height)
    frames: list[CameraFramePose] = []
    denom = max(1, total_frames - 1)

    for idx in range(total_frames):
        u = _ease(idx / denom, easing)
        pos: Point = (
            round(camera.start[0] + (camera.end[0] - camera.start[0]) * u, 6),
            round(camera.start[1] + (camera.end[1] - camera.start[1]) * u, 6),
            round(camera.start[2] + (camera.end[2] - camera.start[2]) * u, 6),
        )
        dist_m = round(_norm(_sub(camera.target, pos)), 4)
        frames.append(
            CameraFramePose(
                frame=idx,
                time_s=round(idx / fps, 4),
                position=pos,
                target=camera.target,
                focus_distance_m=dist_m,
                extrinsics_c2w=_look_at_c2w(pos, camera.target),
            )
        )

    travel_m = round(_norm(_sub(camera.end, camera.start)), 4)
    start_dist = frames[0].focus_distance_m
    end_dist = frames[-1].focus_distance_m
    warnings: list[str] = []
    if end_dist < 0.45:
        warnings.append(f"terminal focus distance {end_dist:.2f}m is closer than typical cinema lens minimum focus")
    if end_dist > 0 and start_dist > 0 and (max(start_dist, end_dist) / min(start_dist, end_dist)) > 4.0:
        warnings.append(f"extreme dolly ratio ({start_dist:.2f}m -> {end_dist:.2f}m) may destabilize diffusion depth")

    return CameraTrajectory(
        shot_id=shot_id,
        movement=camera.movement,
        fps=fps,
        duration_s=float(duration),
        total_frames=total_frames,
        aperture=aperture,
        intrinsics=intrinsics,
        frames=frames,
        terminal_check={
            "passed": not warnings,
            "start_focus_m": start_dist,
            "end_focus_m": end_dist,
            "camera_travel_m": travel_m,
            "warnings": warnings,
        },
    )
