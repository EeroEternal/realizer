"""Trainable low-rank attention branches and token-aligned camera controls."""

import math

import torch
from safetensors import safe_open
from torch import nn


class LowRank(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.a = nn.Linear(base.in_features, rank, bias=False)
        self.b = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, module, args, output):
        return output + self.b(self.a(args[0].float())).to(output.dtype)


class ActorMemory(nn.Module):
    """A per-actor dictionary shared by all frames at one DiT depth."""

    def __init__(self, dim, rank):
        super().__init__()
        self.query = nn.Linear(dim, rank, bias=False)
        self.keys = nn.Parameter(torch.randn(8, rank))
        self.values = nn.Parameter(torch.randn(8, rank))
        self.out = nn.Linear(rank, dim, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, x):
        q = self.query(nn.functional.layer_norm(x.float(), (x.shape[-1],)))
        weights = (q @ self.keys.T / math.sqrt(self.keys.shape[1])).softmax(-1)
        return self.out(weights @ self.values)


class ReferenceMemory(nn.Module):
    """Read face patches captured from clean training clips at this DiT depth."""

    def __init__(self, dim, rank, count):
        super().__init__()
        if not 2 <= count <= 128:
            raise ValueError("invalid reference count")
        self.register_buffer("references", torch.zeros(count, dim))
        self.query = nn.Linear(dim, rank, bias=False)
        self.key = nn.Linear(dim, rank, bias=False)
        self.value = nn.Linear(dim, rank, bias=False)
        self.out = nn.Linear(rank, dim, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, x):
        q = self.query(nn.functional.layer_norm(x.float(), (x.shape[-1],)))
        bank = nn.functional.layer_norm(self.references, (x.shape[-1],))
        scores = q @ self.key(bank).T / math.sqrt(q.size(-1))
        return self.out(scores.softmax(-1) @ self.value(bank))


class GatedReferenceMemory(ReferenceMemory):
    """Learn a bounded gain from local features, reference similarity and H3 time."""

    def __init__(self, dim, rank, count):
        super().__init__(dim, rank, count)
        self.gate = nn.Sequential(nn.Linear(rank + 2, 16), nn.SiLU(), nn.Linear(16, 1))

    def gain(self, features, timestep):
        x = features.float()
        sim = (
            nn.functional.normalize(x, dim=-1)
            @ nn.functional.normalize(self.references, dim=-1).T
        ).amax(-1, keepdim=True)
        t = timestep.float().reshape(()).clamp(0, 1).expand_as(sim)
        query = self.query(nn.functional.layer_norm(x, (x.size(-1),)))
        return self.gate(torch.cat((query, sim, t), dim=-1)).sigmoid()


def adaptive_actor_gain(features, references, timestep):
    """Token-local confidence and denoising gate, identical on each SP shard."""
    x = nn.functional.normalize(features.float(), dim=-1)
    bank = nn.functional.normalize(references.float(), dim=-1)
    similarity = (x @ bank.T).amax(-1, keepdim=True).clamp(0, 1)
    # Avoid forcing unrelated patches or rewriting nearly matching ones.
    relevance = 4 * similarity * (1 - similarity)
    t = timestep.float().reshape(()).clamp(0, 1)
    schedule = 0.25 + 0.75 * (4 * t * (1 - t))
    return relevance * schedule


def actor_spec(spec):
    if not isinstance(spec, dict) or set(spec) - {
        "box",
        "end_box",
        "track_boxes",
        "strength",
        "adaptive",
    }:
        raise ValueError("expected an actor region")
    adaptive = spec.get("adaptive", False)
    if adaptive is not True and adaptive is not False:
        raise ValueError("adaptive must be a boolean")
    box = spec.get("box")
    end = spec.get("end_box", box)
    strength = spec.get("strength", 1.0)
    boxes = (box, end)
    if "track_boxes" in spec:
        if "box" in spec or "end_box" in spec:
            raise ValueError("cannot mix a face track with endpoint boxes")
        boxes = spec["track_boxes"]
        if not isinstance(boxes, list) or not 2 <= len(boxes) <= 512:
            raise ValueError("expected 2 to 512 uniformly spaced face boxes")
        box, end = boxes[0], boxes[-1]
    for rect in boxes:
        if (
            not isinstance(rect, (list, tuple))
            or len(rect) != 4
            or not all(type(v) in (int, float) for v in rect)
            or not (0 <= rect[0] < rect[2] <= 1 and 0 <= rect[1] < rect[3] <= 1)
        ):
            raise ValueError("expected normalized face boxes")
        if "track_boxes" in spec and min(rect[2] - rect[0], rect[3] - rect[1]) < 1e-5:
            raise ValueError("face box too small")
    if type(strength) not in (int, float) or not 0 <= strength <= 2:
        raise ValueError("actor strength must be in [0,2]")
    return box, end, strength


def sample_track(boxes, frames, device):
    """Use the same normalized time axis in actor layers and the face refiner."""
    rect = torch.tensor(boxes, device=device, dtype=torch.float32)
    return nn.functional.interpolate(
        rect.T[None], size=frames, mode="linear", align_corners=True
    )[0].T


def actor_mask(positions, spec):
    """Feather inside an interpolated box on the target grid, independent of packing."""
    box, end, strength = actor_spec(spec)
    axes = []
    for axis in positions.T:
        values, index = axis.unique(sorted=True, return_inverse=True)
        axes.append((index.float(), len(values)))
    (t, frames), (y, height), (x, width) = axes
    if "track_boxes" in spec:
        rect = sample_track(spec["track_boxes"], frames, positions.device)
        left, top, right, bottom = rect.index_select(0, t.long()).unbind(-1)
    else:
        rect = torch.tensor([box, end], dtype=torch.float32, device=positions.device)
        left, top, right, bottom = torch.lerp(
            rect[0], rect[1], (t / max(1, frames - 1))[:, None]
        ).unbind(-1)
    x, y = (x + 0.5) / width, (y + 0.5) / height
    return feather_box(x, y, left, top, right, bottom) * strength


def feather_box(x, y, left, top, right, bottom):
    dx = torch.minimum(x - left, right - x) / (right - left)
    dy = torch.minimum(y - top, bottom - y) / (bottom - top)
    return (torch.minimum(dx, dy) * 6).clamp(0, 1)


def local_actor(rows, mask, start, length):
    keep = (mask > 0) & (rows >= start) & (rows < start + length)
    return rows[keep] - start, mask[keep]


def add_actor(x, selection, memory, *, timestep=None):
    indices, weights = selection
    if not indices.numel():
        return x
    features = x.index_select(1, indices)
    delta = memory(features) * weights[None, :, None]
    if isinstance(memory, GatedReferenceMemory) and timestep is None:
        raise ValueError("gated actor memory requires timestep")
    if timestep is not None:
        if not isinstance(memory, ReferenceMemory):
            raise ValueError("adaptive injection requires reference memory")
        gain = (
            memory.gain(features, timestep)
            if isinstance(memory, GatedReferenceMemory)
            else adaptive_actor_gain(features, memory.references, timestep)
        )
        delta = delta * gain
        # Bound the perturbation even on a low-energy patch.
        cap = 0.05 * features.float().norm(dim=-1, keepdim=True)
        delta = delta * (
            cap / delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        ).clamp_max(1)
    return x.index_add(1, indices, delta.to(x.dtype))


def load_actor(path, model):
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if (
            meta.get("format_version")
            not in (
                "realizer-actor-memory-1",
                "realizer-actor-memory-2",
                "realizer-actor-memory-3",
            )
            or meta.get("kind") != "actor_memory"
            or meta.get("partition") != "transformer"
        ):
            raise ValueError("expected FL2VA actor memory")
        rank = int(meta.get("alpha", "0"))
        if rank not in (8, 16, 32, 64):
            raise ValueError("invalid actor memory rank")
        heads = nn.ModuleDict()
        for k in meta.get("layers", "").split(","):
            if (
                k in heads
                or not k.isdecimal()
                or str(int(k)) != k
                or int(k) >= len(model.transformer_blocks)
            ):
                raise ValueError("invalid actor memory layer")
            if meta["format_version"] != "realizer-actor-memory-1":
                cls = (
                    GatedReferenceMemory
                    if meta["format_version"].endswith("-3")
                    else ReferenceMemory
                )
                heads[k] = cls(
                    model.proj_out.in_features, rank, int(meta.get("references", 0))
                )
            else:
                heads[k] = ActorMemory(model.proj_out.in_features, rank)
        keys = f.keys()
        heads.load_state_dict({k: f.get_tensor(k) for k in keys})
        if not all(p.isfinite().all() for p in heads.state_dict().values()):
            raise ValueError("nonfinite actor memory")
        return heads.eval().requires_grad_(False).to(model.proj_out.weight.device)


def make_camera(dim, rank):
    return nn.Sequential(
        nn.Linear(6, rank, bias=False), nn.SiLU(), nn.Linear(rank, dim, bias=False)
    )


def add_camera(x, rows, rays, head, start=0):
    """Apply only the part of the global target video grid owned by this SP rank."""
    keep = (rows >= start) & (rows < start + x.shape[1])
    delta = head(rays[keep]).to(x.dtype)
    return x.index_add(1, rows[keep] - start, delta.unsqueeze(0))


class Branches(nn.Module):
    def __init__(
        self, model, layers, rank, kind, ff=False, *, references=0, learned_gate=False
    ):
        super().__init__()
        if (
            not layers
            or len(set(layers)) != len(layers)
            or min(layers) < 0
            or max(layers) >= len(model.transformer_blocks)
        ):
            raise ValueError("select distinct valid DiT layers")
        self.kind = kind
        self.rank = rank
        self.layers = list(layers)
        self.branches = nn.ModuleDict()
        self.handles = []
        self.camera = None
        self.actor = None
        self.actor_time = None
        if learned_gate and (not references or kind != "actor_memory"):
            raise ValueError("learned gate requires actor references")
        memory_cls = GatedReferenceMemory if learned_gate else ReferenceMemory
        self.names = {}
        for lid in layers:
            block = model.transformer_blocks[lid]
            if kind == "actor_memory":
                dim = model.proj_out.in_features
                self.branches[str(lid)] = (
                    memory_cls(dim, rank, references)
                    if references
                    else ActorMemory(dim, rank)
                )
            elif kind == "camera":
                head = make_camera(model.proj_out.in_features, rank)
                nn.init.zeros_(head[-1].weight)
                self.branches[str(lid)] = head
            else:
                targets = ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0"]
                if ff:
                    targets += ["ff.net.0.proj", "ff.net.2"]
                for target in targets:
                    name = f"transformer_blocks.{lid}.{target}"
                    key = name.replace(".", "_")
                    self.names[key] = name
                    self.branches[key] = LowRank(block.get_submodule(target), rank)

    def attach(self, model):
        if self.handles:
            raise RuntimeError("already attached")
        for key, branch in self.branches.items():
            if self.kind == "actor_memory":
                block = model.transformer_blocks[int(key)]

                def inject_actor(module, args, kwargs, head=branch):
                    if args:
                        return (
                            add_actor(
                                args[0], self.actor, head, timestep=self.actor_time
                            ),
                            *args[1:],
                        ), kwargs
                    kwargs["hidden_states"] = add_actor(
                        kwargs["hidden_states"],
                        self.actor,
                        head,
                        timestep=self.actor_time,
                    )
                    return args, kwargs

                self.handles.append(
                    block.register_forward_pre_hook(inject_actor, with_kwargs=True)
                )
            elif self.kind == "camera":
                block = model.transformer_blocks[int(key)]

                def inject(module, args, head=branch):
                    rows, rays = self.camera
                    return (add_camera(args[0], rows, rays, head), *args[1:])

                self.handles.append(block.register_forward_pre_hook(inject))
            else:
                self.handles.append(
                    model.get_submodule(self.names[key]).register_forward_hook(branch)
                )

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def export(self):
        if self.kind in ("camera", "actor_memory"):
            return self.branches.state_dict()
        return {
            f"{self.names[key]}.lora_{tag}.default.weight": module.weight.detach()
            for key, b in self.branches.items()
            for tag, module in [("A", b.a), ("B", b.b)]
        }


def load_camera(path, model):
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if (
            meta.get("format_version")
            not in ("realizer-layers-1", "realizer-camera-relative-1")
            or meta.get("kind") != "camera"
            or meta.get("partition") != "transformer"
        ):
            raise ValueError("expected a multi-layer FL2VA camera adapter")
        heads = nn.ModuleDict()
        heads.relative_rays = meta["format_version"] == "realizer-camera-relative-1"
        rank = int(meta["alpha"])
        if rank not in (8, 16, 32, 64):
            raise ValueError("invalid camera rank")
        for k in meta["layers"].split(","):
            if (
                k in heads
                or not k.isdecimal()
                or str(int(k)) != k
                or int(k) >= len(model.transformer_blocks)
            ):
                raise ValueError("invalid camera layer")
            heads[k] = make_camera(model.proj_out.in_features, rank)
        keys = f.keys()
        heads.load_state_dict({k: f.get_tensor(k) for k in keys})
        return heads.eval().requires_grad_(False).to(model.proj_out.weight.device)


def validate_lora(path, model):
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if (
            meta.get("format_version") != "realizer-layers-1"
            or meta.get("kind") not in ("actor", "cinema")
            or meta.get("partition") != "transformer"
        ):
            raise ValueError("incompatible multi-layer LoRA")
        rank = int(meta["alpha"])
        keys = set(f.keys())
        expected = set()
        layers = meta["layers"].split(",")
        if rank not in (8, 16, 32, 64) or len(layers) != len(set(layers)):
            raise ValueError("invalid rank or layer list")
        targets = ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0"]
        if any(".ff." in key for key in keys):
            targets += ["ff.net.0.proj", "ff.net.2"]
        for lid in layers:
            if not lid.isdecimal() or int(lid) >= len(model.transformer_blocks):
                raise ValueError("unknown layer")
            for name in targets:
                prefix = f"transformer_blocks.{lid}.{name}"
                mod = model.get_submodule(prefix)
                for tag, shape in [
                    ("A", [rank, mod.in_features]),
                    ("B", [mod.out_features, rank]),
                ]:
                    key = f"{prefix}.lora_{tag}.default.weight"
                    if key not in keys or f.get_slice(key).get_shape() != shape:
                        raise ValueError(f"invalid LoRA matrix {key}")
                    expected.add(key)
        if keys != expected:
            raise ValueError("unexpected LoRA tensors")
        return meta["kind"], len(expected) // 2


def face_weights(positions, box, multiplier):
    """Mean-one loss weights for a normalized face rectangle after center crop."""
    left, top, right, bottom = box
    if not (
        0 <= left < right <= 1 and 0 <= top < bottom <= 1 and 1 <= multiplier <= 32
    ):
        raise ValueError("invalid face rectangle or multiplier")

    def centers(axis):
        values, index = axis.unique(sorted=True, return_inverse=True)
        return (index.float() + 0.5) / len(values)

    y = centers(positions[:, 1])
    x = centers(positions[:, 2])
    inside = (x >= left) & (x < right) & (y >= top) & (y < bottom)
    if not inside.any() or inside.all():
        raise ValueError("face rectangle must select part of the video grid")
    weights = 1 + (multiplier - 1) * inside.float()
    return weights / weights.mean()
