"""Trainable low-rank attention branches and token-aligned camera controls."""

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
    def __init__(self, model, layers, rank, kind, ff=False):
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
        self.names = {}
        for lid in layers:
            block = model.transformer_blocks[lid]
            if kind == "camera":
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
            if self.kind == "camera":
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
        if self.kind == "camera":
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
            meta.get("format_version") != "realizer-layers-1"
            or meta.get("kind") != "camera"
            or meta.get("partition") != "transformer"
        ):
            raise ValueError("expected a multi-layer FL2VA camera adapter")
        heads = nn.ModuleDict()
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
