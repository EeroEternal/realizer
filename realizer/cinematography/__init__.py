"""Physical cinematography planners: camera trajectories & temporal lighting (Issue #11 §4.4–4.5)."""

from .camera_planner import (
    CameraFramePose,
    CameraIntrinsics,
    CameraTrajectory,
    plan_camera_trajectory,
)
from .lighting_planner import (
    LightingPlan,
    LightSource,
    evaluate_lighting_at,
    infer_lighting_plan,
    planned_luma_allowance,
)

__all__ = [
    "CameraFramePose",
    "CameraIntrinsics",
    "CameraTrajectory",
    "LightingPlan",
    "LightSource",
    "evaluate_lighting_at",
    "infer_lighting_plan",
    "plan_camera_trajectory",
    "planned_luma_allowance",
]
