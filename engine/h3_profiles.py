"""Bind each H3 worker to one DiT partition and one sampling profile."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Profile:
    partition: str
    quality: str
    lora: str
    steps: int
    max_steps: int
    shift: float

    @property
    def reference(self):
        return self.partition == "transformer_ref"

    @property
    def modes(self):
        return ["ref2va"] if self.reference else ["t2va", "fl2va"]

    def validate_adapters(self, layers, camera, rays):
        if self.reference and layers:
            raise ValueError("H3_LAYER_LORA requires H3_PARTITION=fl2va")
        if camera and rays:
            raise ValueError("choose either H3_CAMERA_ADAPTER or H3_LAYER_CAMERA")
        if self.reference and (camera or rays):
            raise ValueError("camera control requires H3_PARTITION=fl2va")

    def validate(self, reference, steps):
        if reference != self.reference:
            raise ValueError("incorrect DiT partition for requested workflow")
        if not 1 <= steps <= self.max_steps:
            raise ValueError(f"steps outside 1..{self.max_steps} for {self.quality}")


def profile(env):
    task = env.get("H3_PARTITION", "fl2va")
    if task not in ("fl2va", "ref2va"):
        raise ValueError("H3_PARTITION must be fl2va or ref2va")
    partition = "transformer_ref" if task == "ref2va" else "transformer"
    path = env.get("H3_LORA_PATH")
    default = (
        "base" if path == "" else ("turbo8" if "8step" in (path or "") else "turbo4")
    )
    tier = env.get("H3_QUALITY", default)
    if tier == "base":
        if path:
            raise ValueError("base requires an unfused transformer, unset H3_LORA_PATH")
        return Profile(partition, tier, "", 24, 50, 12.0)
    if tier not in ("turbo4", "turbo8"):
        raise ValueError("H3_QUALITY must be base, turbo4 or turbo8")
    steps = int(tier[-1])
    if path is None:
        path = f"/workspace/lora/minimax_h3_{task[:-1]}_turbo_{steps}step_v1.0_768p_bf16.safetensors"
    name = Path(path).name.lower()
    if task[:-1] not in name or f"{steps}step" not in name:
        raise ValueError("Turbo LoRA filename must match workflow and step count")
    return Profile(
        partition, tier, path, steps, steps * 2, 12.0 if "8step_v1.2" in name else 6.0
    )
