"""Operator-loaded capture segments and bounded, explicit handoffs between requests."""

import json
import secrets
from collections import OrderedDict
from pathlib import Path

from PIL import Image

if __package__:
    from .h3_geometry_guide import configure_guide, load_guide
else:
    from h3_geometry_guide import configure_guide, load_guide


class SequenceGuides:
    def __init__(self, path, *, bridges=False, allow_styled_anchors=False):
        path = Path(path)
        info = json.loads(path.read_text())
        self.allow_styled_anchors = bool(allow_styled_anchors)
        self.segments = []
        self.tails = OrderedDict()
        previous = None
        for n, part in enumerate(info["segments"], 1):
            folder = path.parent / f"segment-{n:03}"
            if part["manifest"] != f"{folder.name}/manifest.json":
                raise ValueError("unexpected sequence layout")
            artifact = load_guide(folder / "sweep.safetensors")
            size, guide = artifact
            frames, height, width = size
            if previous is None:
                self.size = size
            if (
                size != self.size
                or guide.transport is None
                or info["fps"] != 24
                or part["start"] != (n - 1) * (frames - 1)
                or part["end"] != n * (frames - 1)
            ):
                raise ValueError("inconsistent sequence grid or missing transport")
            with (
                Image.open(folder / "frame001.png") as a,
                Image.open(folder / f"frame{frames:03}.png") as b,
            ):
                if a.size != (width, height) or b.size != a.size:
                    raise ValueError("unexpected boundary size")
                start, end = a.convert("RGB").tobytes(), b.convert("RGB").tobytes()
            if previous is not None and start != previous:
                raise ValueError("sequence boundaries differ")
            previous = end
            self.segments.append((artifact, start, end))
        if not self.segments or info["frames"] != info["segments"][-1]["end"] + 1:
            raise ValueError("invalid sequence length")

        self.bridges = []
        if bridges:
            windows = info.get("bridges", [])
            if not windows or len(windows) != len(self.segments) - 1:
                raise ValueError("expected one bridge per seam")
            for n, window in enumerate(windows, 1):
                folder = path.parent / f"bridge-{n:03}"
                start = (n - 1) * (frames - 1) + frames // 2
                if (
                    window["manifest"] != f"{folder.name}/manifest.json"
                    or window["start"] != start
                    or window["end"] != start + frames - 1
                ):
                    raise ValueError("unexpected bridge layout")
                artifact = load_guide(folder / "sweep.safetensors")
                if artifact[0] != self.size:
                    raise ValueError("unexpected bridge grid")
                self.bridges.append(artifact)

    def prepare(self, params, image, last_image, **size):
        if not isinstance(params, dict):
            raise TypeError("expected geometry settings")
        params = params.copy()
        if "bridge" in params:
            n = params.pop("bridge")
            if type(n) is not int or not 1 <= n <= len(self.bridges):
                raise ValueError("expected a one-based bridge index")
            _, height, width = self.size
            if any(im is None or im.size != (width, height) for im in (image, last_image)):
                raise ValueError("expected two generated bridge anchors")
            geometry = configure_guide(self.bridges[n - 1], params, **size)
            return geometry, image, None
        n = params.pop("segment", None)
        capture = params.pop("capture_tail", False)
        key = params.pop("continuation", None)
        carry = params.pop("carry_strength", 0)
        mix = params.pop("boundary_mix", 0)
        if type(n) is not int or not 1 <= n <= len(self.segments):
            raise ValueError("expected a one-based sequence segment")
        if type(capture) is not bool or (capture and n == len(self.segments)):
            raise ValueError("capture_tail requires a following segment")
        if any(type(v) not in (float, int) or not 0 <= v <= 1 for v in (carry, mix)):
            raise ValueError("expected carry_strength and boundary_mix in [0,1]")
        artifact, start, end = self.segments[n - 1]
        _, h, w = self.size
        for im, ref in ((image, start), (last_image, end)):
            if im is None or im.size != (w, h) or (not self.allow_styled_anchors and im.tobytes() != ref):
                raise ValueError("expected matching sequence anchors")
        geometry = configure_guide(artifact, params, **size)
        geometry.capture_tail = capture
        if key is not None:
            entry = self.tails.get(key) if isinstance(key, str) else None
            if entry is None or entry[0] != n or not (mix or carry):
                raise ValueError("invalid or expired continuation, segment or strength")
            _, residual, boundary = entry
            if carry:
                geometry.continue_from(residual, carry)
            if mix:
                image = Image.blend(image, boundary, mix)
        elif carry or mix:
            raise ValueError("missing continuation")
        return geometry, image, n

    def store(self, n, geometry, boundary):
        if geometry.tail is None:
            raise RuntimeError("no final H3 video latent captured")
        key = secrets.token_urlsafe(24)
        self.tails[key] = (n + 1, geometry.tail, boundary.copy())
        while len(self.tails) > 4:
            self.tails.popitem(last=False)
        return key
