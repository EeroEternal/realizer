"""FL2VA guidance from a matched render and visible surface tracks."""

import json
from contextlib import contextmanager

import torch


def _projection(row):
    if isinstance(row, list) and not row:
        return torch.empty(0, 5)
    points = torch.as_tensor(row, dtype=torch.float32)
    if (
        points.ndim != 2
        or points.shape[1] != 5
        or not len(points)
        or not points.isfinite().all()
        or (points[:, 4] <= 0).any()
        or (points[:, :4] < 0).any()
        or (points[:, :4] > 1).any()
    ):
        raise ValueError("invalid Blender projection")
    return points


def transport_indices(tracks, shape):
    """Map each destination latent cell to a visible first-frame cell, or -1."""
    frames, height, width = shape
    if len(tracks) != frames - 1 or frames < 2 or min(height, width) < 1:
        raise ValueError("expected one visibility set per noninitial latent frame")

    def cell(x, y):
        # H3 stores four spatial samples per patch, in row-major order.
        i = (x * (2 * width)).long().clamp_max(2 * width - 1)
        j = (y * (2 * height)).long().clamp_max(2 * height - 1)
        return ((j // 2) * width + i // 2) * 4 + (j % 2) * 2 + i % 2

    size = height * width * 4
    mapping = torch.full((frames, size), -1, dtype=torch.long)
    mapping[0] = torch.arange(size)
    for target, row in zip(mapping[1:], tracks, strict=True):
        x, y, u, v, depth = _projection(row).T
        src, dst = cell(x, y), cell(u, v)
        # Blender already checked destination visibility. For collisions prefer
        # the nearest source surface, then the lowest source index on ties.
        nearest = torch.full((size,), torch.inf)
        nearest.scatter_reduce_(0, dst, depth, "amin")
        keep = depth == nearest[dst]
        target.scatter_reduce_(0, dst[keep], src[keep], "amin", include_self=False)
    return mapping.reshape(-1, 4)


def geometry_weights(tracks, shape):
    """Splat visible points onto the destination grid, favoring near, moving surfaces."""
    frames, height, width = shape
    if len(tracks) != frames - 1 or frames < 2 or min(height, width) < 1:
        raise ValueError("expected one visibility set per noninitial latent frame")
    weights = [torch.ones(height * width)]
    for row in tracks:
        points = _projection(row)
        if not len(points):
            weights.append(torch.zeros(height * width))
            continue
        x, y, u, v, depth = points.T
        # Screen displacement in units of a latent patch, independent of FPS.
        distance = torch.hypot((u - x) * width, (v - y) * height)
        parallax = distance / (1 + distance)
        near = depth.median() / (depth + depth.median())
        score = 0.45 + 0.25 * near + 0.30 * parallax
        col = (u * width - 0.5).clamp(0, width - 1)
        line = (v * height - 0.5).clamp(0, height - 1)
        total = torch.zeros(height * width)
        mass = torch.zeros_like(total)
        for dx in (0, 1):
            for dy in (0, 1):
                i = col.floor() + dx
                j = line.floor() + dy
                influence = (1 - (i - col).abs()) * (1 - (j - line).abs())
                ids = (j.clamp_max(height - 1) * width + i.clamp_max(width - 1)).long()
                total.scatter_add_(0, ids, influence * score)
                mass.scatter_add_(0, ids, influence)
        # Leave holes without geometric support to the generator.
        weights.append(total / mass.clamp_min(1))
    return torch.cat(weights)[:, None]


def manifest_weights(row, shape, *, uniform=False):
    """Attenuate the existing geometry prior only where survey evidence is weak."""
    weights = geometry_weights(row["trajectory_tracks"], shape)
    if "geometry_confidence" not in row:
        return weights
    confidence = torch.as_tensor(row["geometry_confidence"], dtype=torch.float32)
    if (confidence.shape != shape or not confidence.isfinite().all()
            or (confidence < 0).any() or (confidence > 1).any()):
        raise ValueError("invalid geometry confidence grid")
    weighted = weights * confidence.reshape(-1, 1)
    if uniform:
        # Control arm: preserve total weight, discard spatial and temporal allocation.
        return weights * (weighted.mean().item() / weights.mean().item())
    return weighted


def anchor_weights(weights, row, shape, strength, *, sweep=False):
    """Increase only patches covered by visible object pixels, up to unit weight."""
    if not 0 <= strength <= 1:
        raise ValueError("invalid anchor strength")
    if not strength:
        return weights
    coverage = torch.as_tensor(
        row.get("anchor_union_coverage", row.get("object_anchor", {}).get("coverage", [])),
        dtype=torch.float32,
    )
    if (
        coverage.shape != shape
        or not coverage.isfinite().all()
        or (coverage < 0).any()
        or (coverage > 1).any()
    ):
        raise ValueError("expected object anchor coverage matching the guide grid")
    if sweep:
        # Keep guiding the vacated water and occluder, including fully hidden frames.
        coverage = (coverage.amax(dim=0) > 0).float().expand_as(coverage)
    return torch.lerp(weights, torch.ones_like(weights), coverage.reshape(-1, 1) * strength)


def visible_anchor_masks(folder, row, shape):
    import numpy as np

    anchors = ([row["object_anchor"]] if "object_anchor" in row else []) + row.get(
        "additional_anchors", []
    )
    for anchor in anchors:
        path = folder / anchor["masks"]
        if path.parent != folder:
            raise ValueError("expected local anchor masks")
        with np.load(path, allow_pickle=False) as data:
            masks = data["visible"]
        if masks.shape != shape or not np.isin(masks, [0, 1]).all():
            raise ValueError("invalid late anchor masks")
        yield anchor, masks.astype(bool, copy=False)


def boost_boat_colors(images, folder, row, strength):
    """Tint only visible boat pixels in the RGB conditioning frames before VAE encoding."""
    import numpy as np

    if not 0 <= strength <= 1:
        raise ValueError("expected boat color strength in [0,1]")
    if not strength:
        return
    boats = row.get("edit", {}).get("boats", {})
    found = False
    shape = (len(images), *images[0].shape[:2])
    for anchor, masks in visible_anchor_masks(folder, row, shape):
        if anchor["name"] not in boats:
            continue
        color = np.asarray(boats[anchor["name"]]["color"], dtype=np.float32)
        if color.shape != (3,) or not ((color >= 0) & (color <= 255)).all():
            raise ValueError("invalid RGB boat color")
        found = True
        for image, mask in zip(images, masks, strict=True):
            area = int(mask.sum())
            if area <= 8:
                continue
            # Fade out at occlusion and preserve hull detail on larger boats.
            alpha = strength * min(1, (area - 8) / 16, 100 / area)
            rgb = image.numpy()
            rgb[mask] = np.rint(rgb[mask] * (1 - alpha) + color * alpha)
    if not found:
        raise ValueError("expected a boat anchor for color guidance")


def late_anchor_map(folder, row, shape, frames):
    """Pack visible anchors and locked facades into H3's four 16px cells per patch."""
    import numpy as np

    times, h, w = shape
    samples = row.get("sample_indices")
    if (
        not isinstance(samples, list)
        or any(type(i) is not int for i in samples)
        or samples != np.rint(np.linspace(0, frames - 1, times)).astype(int).tolist()
    ):
        raise ValueError("expected capture sample indices matching the latent timeline")
    visible = np.zeros((times, h * 32, w * 32), bool)
    for _, masks in visible_anchor_masks(folder, row, (frames, h * 32, w * 32)):
        visible |= masks[samples]
    if row.get("lock_object"):
        for n in range(1 + len(row.get("extra_locks", []))):
            name = f"static-lock-{n}.npz" if n else "static-lock.npz"
            with np.load(folder / name, allow_pickle=False) as data:
                offsets, pixels = data["offsets"], data["pixels"]
            if (
                offsets.shape != (frames + 1,)
                or offsets.dtype.kind != "i"
                or offsets[0] != 0
                or offsets[-1] != len(pixels)
                or (np.diff(offsets) < 0).any()
                or pixels.ndim != 1
                or pixels.dtype.kind != "i"
                or (pixels < 0).any()
                or (pixels >= h * w * 1024).any()
            ):
                raise ValueError("invalid late facade masks")
            for dest, i in zip(visible, samples, strict=True):
                dest.ravel()[pixels[offsets[i] : offsets[i + 1]]] = True
    if not visible.any():
        raise ValueError("no visible late anchors")
    cells = torch.from_numpy(visible.reshape(times, h * 2, 16, w * 2, 16).any(axis=(2, 4))).float()
    # Allow for the temporal receptive field and feather the spatial edge.
    core = torch.nn.functional.max_pool3d(cells[None, None], (3, 1, 1), 1, (1, 0, 0))[0, 0]
    halo = torch.nn.functional.max_pool2d(core, 3, 1, 1)
    weights = torch.maximum(core, halo * 0.35)
    return weights.reshape(times, h, 2, w, 2).transpose(2, 3).reshape(-1, 4)


def structure_delta(delta, weights, patch_grid):
    """Smooth on the actual latent grid, without mixing frames or unsupported pixels."""
    from torch.nn.functional import pad

    h, w = patch_grid
    # H3 packs channel-major 2x2 patches. Unpack before the separable blur
    # so nearby samples on opposite sides of a patch boundary mix too.
    x = (
        delta.reshape(-1, h, w, 24, 2, 2)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(-1, 24, 2 * h, 2 * w)
    )
    mass = weights.reshape(-1, 1, h, w).repeat_interleave(2, 2).repeat_interleave(2, 3)

    def blur(v):
        v = pad(v, (1, 1, 1, 1), mode="replicate")
        v = (v[..., 2:] + 2 * v[..., 1:-1] + v[..., :-2]) * 0.25
        return (v[:, :, 2:] + 2 * v[:, :, 1:-1] + v[:, :, :-2]) * 0.25

    filtered = blur(x * mass) / blur(mass).clamp_min(1e-8)
    # Do not force the render's frame-wide channel offsets onto the prediction.
    center = (filtered * mass).sum((2, 3), keepdim=True) / mass.sum(
        (2, 3), keepdim=True
    ).clamp_min(1e-8)
    return (
        (filtered - center)
        .reshape(-1, 24, h, 2, w, 2)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape_as(delta)
    )


def move_features(guide, offsets, scale):
    """Sample a donor's own time slice. XY offsets point from output to donor in latent cells."""
    from torch.nn.functional import grid_sample

    frames, height, width, _ = offsets.shape
    h, w = height // 2, width // 2
    source = (
        guide.float()
        .reshape(frames, h, w, 24, 2, 2)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(frames, 24, height, width)
    )
    y, x = torch.meshgrid(
        torch.arange(height, device=guide.device),
        torch.arange(width, device=guide.device),
        indexing="ij",
    )
    cells = torch.stack((x, y), dim=-1)
    uv = cells + 0.5 + offsets.float() * scale
    grid = 2 * uv / uv.new_tensor([width, height]) - 1
    sampled = grid_sample(
        source, grid, mode="bilinear", padding_mode="border", align_corners=False
    )
    # Preserve the exact original value outside the moving region.
    moved = torch.where((offsets != 0).any(dim=-1)[:, None], sampled, source)
    return (
        moved.reshape(frames, 24, h, 2, w, 2)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape_as(guide)
    )


def crossing_mix(regions, patch_grid, far, near):
    """Interpolate by the distance of two visible centroids in 32px cells."""
    if regions is None or regions.shape[1] != 2:
        raise ValueError("crossing_mix requires exactly two named props")
    h, w = patch_grid
    y, x = torch.meshgrid(
        torch.arange(h, device=regions.device),
        torch.arange(w, device=regions.device),
        indexing="ij",
    )
    coords = torch.stack((x, y), dim=-1).reshape(h * w, 2).float()
    masses = regions.float().reshape(-1, h * w, 2).transpose(1, 2)
    area = masses.sum(dim=-1, keepdim=True)
    centers = (masses @ coords) / area.clamp_min(1e-8)
    distance = (centers[:, 0] - centers[:, 1]).norm(dim=1)
    # Flat near the crossing, smooth transition from three to six cells.
    t = ((distance - 3) / 3).clamp(0, 1)
    blend = near + (far - near) * (t * t * (3 - 2 * t))
    blend = torch.where((area.squeeze(-1) > 0).all(dim=1), blend, far)
    return blend.repeat_interleave(h * w).reshape(-1, 1)


class LatentGuide:
    """Release global guidance late, optionally retaining local anchor weights."""

    def __init__(
        self,
        guide,
        weights,
        strength=0.8,
        release=0.75,
        *,
        structure_mix=0.0,
        crossing_structure_mix=None,
        patch_grid=None,
        plate_coverage=None,
        plate_strength=0.0,
        transport=None,
        transport_mix=0.0,
        late_anchors=None,
        late_strength=0.0,
        regions=None,
        prop_regions=None,
        prop_names=(),
        prop_scales=None,
        motion_offsets=None,
        motion_scale=0.0,
        actor_scale=1.0,
        prop_scale=1.0,
        background_scale=1.0,
    ):
        if (
            guide.ndim != 2
            or not guide.numel()
            or weights.shape != (len(guide), 1)
            or not guide.isfinite().all()
            or not weights.isfinite().all()
            or (weights < 0).any()
            or (weights > 1).any()
            or not 0 <= strength <= 1
            or not 0 < release <= 1
            or not 0 <= structure_mix <= 1
            or (
                crossing_structure_mix is not None
                and not 0 <= crossing_structure_mix <= 1
            )
            or (
                (structure_mix or crossing_structure_mix is not None)
                and (
                    guide.shape[1] != 96
                    or not isinstance(patch_grid, tuple)
                    or len(patch_grid) != 2
                    or any(type(n) is not int or n < 1 for n in patch_grid)
                    or len(guide) % (patch_grid[0] * patch_grid[1])
                )
            )
        ):
            raise ValueError("invalid guide rows, weights or schedule")
        self.guide = guide
        if not 0 <= plate_strength <= 1:
            raise ValueError("invalid movie plate strength")
        if plate_coverage is not None and (
            plate_coverage.shape != weights.shape
            or not plate_coverage.is_floating_point()
            or not plate_coverage.isfinite().all()
            or (plate_coverage < 0).any()
            or (plate_coverage > 1).any()
        ):
            raise ValueError("invalid movie plate coverage")
        self.plate_coverage = plate_coverage
        if plate_strength:
            if plate_coverage is None:
                raise ValueError("this guide has no movie plate coverage")
            # Only fill visible plate regions. Never attenuate a boundary
            # patch already supported by the static geometry.
            weights = torch.maximum(weights, plate_strength * plate_coverage)
        self.transport = transport
        if transport is not None:
            if (
                not isinstance(patch_grid, tuple)
                or len(patch_grid) != 2
                or any(type(n) is not int or n < 1 for n in patch_grid)
                or guide.shape[1] != 96
                or transport.dtype != torch.long
                or transport.shape != (len(guide), 4)
            ):
                raise ValueError("invalid transport layout")
            patches = patch_grid[0] * patch_grid[1]
            if (
                len(guide) % patches
                or (transport < -1).any()
                or (transport >= patches * 4).any()
                or not torch.equal(
                    transport[:patches].flatten(), torch.arange(patches * 4)
                )
            ):
                raise ValueError("invalid transport indices")
        if not 0 <= transport_mix <= 1:
            raise ValueError("invalid transport mix")
        if transport_mix:
            if transport is None or structure_mix or plate_strength:
                raise ValueError(
                    "transport needs a map and excludes structure and plate mixing"
                )
            # Sample clean VAE features only. apply() adds each destination's
            # own noise, never the source noise or a previous frame's result.
            first = guide[:patches].reshape(-1, 24, 4).transpose(1, 2).reshape(-1, 24)
            moved = first[transport.clamp_min(0)].transpose(1, 2).reshape_as(guide)
            self.guide = guide.float().lerp(moved.float(), transport_mix)
            weights = weights * (transport >= 0).repeat(1, 24)
        if late_anchors is not None and (
            late_anchors.shape != (len(guide), 4)
            or guide.shape[1] != 96
            or not late_anchors.is_floating_point()
            or not late_anchors.isfinite().all()
            or (late_anchors < 0).any()
            or (late_anchors > 1).any()
        ):
            raise ValueError("invalid late anchor map")
        if not 0 <= late_strength <= 1 or (
            late_strength
            and (
                late_anchors is None
                or structure_mix
                or crossing_structure_mix is not None
                or transport_mix
                or not strength
            )
        ):
            raise ValueError("late strength requires anchors and direct geometry guidance")
        self.late_anchors = late_anchors
        self.late_weights = late_anchors.repeat(1, 24) * late_strength if late_strength else None
        self.motion_offsets = motion_offsets
        if motion_offsets is not None and (
            not isinstance(patch_grid, tuple)
            or len(patch_grid) != 2
            or min(patch_grid) < 1
            or guide.shape[1] != 96
            or len(guide) % (patch_grid[0] * patch_grid[1])
            or motion_offsets.shape
            != (
                len(guide) // (patch_grid[0] * patch_grid[1]),
                2 * patch_grid[0],
                2 * patch_grid[1],
                2,
            )
            or not motion_offsets.is_floating_point()
            or not motion_offsets.isfinite().all()
            or motion_offsets[[0, -1]].count_nonzero()
        ):
            raise ValueError("invalid motion offsets")
        if not 0 <= motion_scale <= 1:
            raise ValueError("motion_scale must be in [0, 1]")
        if motion_scale:
            if motion_offsets is None or transport_mix:
                raise ValueError(
                    "motion_scale needs offsets and excludes first-frame transport"
                )
            self.guide = move_features(guide, motion_offsets, motion_scale)
        self.regions = regions
        scales = (actor_scale, prop_scale, background_scale)
        if not all(0 <= value <= 1 for value in scales):
            raise ValueError("region scales must be in [0, 1]")
        if regions is not None and (
            regions.shape != (len(guide), 2)
            or not regions.is_floating_point()
            or not regions.isfinite().all()
            or (regions < 0).any()
            or (regions.sum(dim=1) > 1).any()
        ):
            raise ValueError("invalid actor and prop coverage")
        if prop_regions is not None and (
            regions is None
            or not isinstance(prop_names, (list, tuple))
            or not prop_names
            or not all(isinstance(k, str) and k for k in prop_names)
            or len(set(prop_names)) != len(prop_names)
            or prop_regions.shape != (len(guide), len(prop_names))
            or not prop_regions.is_floating_point()
            or (prop_regions < 0).any()
            or not torch.equal(prop_regions.sum(dim=1), regions[:, 1])
        ):
            raise ValueError("invalid named prop coverage")
        self.prop_regions = prop_regions
        self.prop_names = tuple(prop_names)
        if prop_scales is not None and (
            not isinstance(prop_scales, dict)
            or prop_regions is None
            or set(prop_scales).difference(prop_names)
            or any(
                type(v) not in (float, int) or not 0 <= v <= 1
                for v in prop_scales.values()
            )
        ):
            raise ValueError(
                "prop_scales require known props and numeric scales in [0, 1]"
            )
        if scales != (1, 1, 1) or prop_scales:
            if regions is None:
                raise ValueError("region scales require a guide with region coverage")
            actor, prop = regions.split(1, dim=1)
            background = (1 - actor - prop).clamp_min(0)
            prop_weight = prop * prop_scale
            if prop_scales:
                factors = prop_regions.new_tensor(
                    [prop_scales.get(k, prop_scale) for k in prop_names]
                )
                prop_weight = (prop_regions * factors).sum(dim=1, keepdim=True)
            weights = weights * (
                actor * actor_scale + prop_weight + background * background_scale
            )
        self.weights = weights
        self.strength = strength
        self.release = release
        self.structure_mix = structure_mix
        self.mix_rows = None
        if crossing_structure_mix is not None:
            self.mix_rows = crossing_mix(
                prop_regions, patch_grid, structure_mix, crossing_structure_mix
            )
        self.patch_grid = patch_grid
        self.capture_tail = False
        self.tail = None
        self.carry = None

    def continue_from(self, residual, strength):
        """Advect the old shot's terminal error along the new shot's visible tracks."""
        if self.transport is None or not 0 < strength <= 1:
            raise ValueError("continuation needs transport and a positive strength")
        patches = self.patch_grid[0] * self.patch_grid[1]
        if residual.shape != (patches, 96) or not residual.isfinite().all():
            raise ValueError("invalid continuation grid")
        frames = min(4, len(self.guide) // patches - 1)
        mapping = self.transport[: frames * patches]
        src = residual.float().reshape(-1, 24, 4).transpose(1, 2).reshape(-1, 24)
        moved = src[mapping.clamp_min(0)] * (mapping >= 0).unsqueeze(-1)
        fade = 1 - torch.arange(frames, dtype=torch.float32) / frames
        self.carry = moved.transpose(1, 2).reshape(-1, 96) * (
            strength * fade.repeat_interleave(patches)[:, None]
        )

    def boundary_step(self, guided, t):
        if t >= 1 - 1e-6:
            if self.capture_tail:
                patches = self.patch_grid[0] * self.patch_grid[1]
                self.tail = guided[-patches:].detach().float().cpu() - self.guide[-patches:].float()
            if self.carry is not None:
                guided = guided.clone()
                guided[: len(self.carry)] += self.carry.to(guided)
        return guided

    def apply(self, predicted, noise, t):
        if noise.shape != self.guide.shape or predicted.shape != noise.shape:
            raise ValueError("guide and H3 video layout differ")
        if not 0 <= t <= 1:
            raise ValueError("invalid H3 time")
        if (t >= self.release and self.late_weights is None) or not self.strength:
            return predicted
        fade = max(0.0, min(1.0, (self.release - t) / 0.15))
        amount = self.weights.to(predicted.device) * (self.strength * fade)
        # A local floor keeps the original schedule everywhere else.
        if self.late_weights is not None:
            amount = torch.maximum(amount, self.late_weights.to(predicted.device))
        target = noise.float().lerp(self.guide.to(predicted.device).float(), t)
        if self.structure_mix or self.mix_rows is not None:
            delta = target - predicted.float()
            coarse = structure_delta(delta, amount.float(), self.patch_grid)
            mix = (
                self.structure_mix
                if self.mix_rows is None
                else self.mix_rows.to(delta.device)
            )
            update = delta.lerp(coarse, mix)
            return (predicted.float() + amount * update).to(predicted.dtype)
        return predicted.float().lerp(target, amount.float()).to(predicted.dtype)

    @contextmanager
    def attach(self, scheduler):
        """Wrap a request-local H3 video scheduler. Never touch audio or condition tokens."""
        original = scheduler.step
        prior = vars(scheduler).get("step")
        noise = None

        def step(model_output, timestep, sample, return_dict=True):
            nonlocal noise
            if noise is None:
                if abs(float(timestep)) > 1e-5:
                    raise ValueError("geometry guidance needs a fresh noise schedule")
                noise = sample.detach().clone()
            result = original(model_output, timestep, sample, return_dict=return_dict)
            t = 1.0 - float(scheduler.sigmas[scheduler.step_index])
            guided = self.boundary_step(self.apply(result[0], noise, t), t)
            if return_dict:
                result["prev_sample"] = guided
                return result
            return (guided, *result[1:])

        scheduler.step = step
        try:
            yield
            if noise is None:
                raise RuntimeError("H3 scheduler did not consume the guide")
        finally:
            if prior is None:
                del scheduler.step
            else:
                scheduler.step = prior


def load_guide(path):
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if meta.get("format_version") != "realizer-geometry-1":
            raise ValueError("expected FL2VA geometry guide")
        size = tuple(int(meta[key]) for key in ("frames", "height", "width"))
        frames, height, width = size
        guide = f.get_tensor("guide")
        if (
            not 120 <= frames <= 360
            or (frames - 5) % 17
            or min(height, width) < 32
            or height % 32
            or width % 32
            or guide.shape
            != (((frames - 5) // 17 * 5 + 2) * (height // 32) * (width // 32), 96)
        ):
            raise ValueError("invalid H3 geometry grid")
        keys = set(f.keys())
        coverage = f.get_tensor("plate_coverage") if "plate_coverage" in keys else None
        return size, LatentGuide(
            guide,
            f.get_tensor("weights"),
            plate_coverage=coverage,
            late_anchors=f.get_tensor("late_anchors") if "late_anchors" in keys else None,
            patch_grid=(height // 32, width // 32),
            motion_offsets=f.get_tensor("motion_offsets")
            if "motion_offsets" in keys
            else None,
            prop_regions=f.get_tensor("prop_regions")
            if "prop_regions" in keys
            else None,
            prop_names=json.loads(meta.get("bob_props", "[]"))
            if "prop_regions" in keys
            else (),
            regions=f.get_tensor("regions") if "regions" in keys else None,
            transport=f.get_tensor("transport") if "transport" in keys else None,
        )


def configure_guide(artifact, request, *, frames, height, width):
    """H3 rounds the requested number of frames up to 17*n+5."""
    if request is None:
        return None
    if artifact is None:
        raise ValueError("no geometry guide loaded")
    size, base = artifact
    if size != (((frames - 5 + 16) // 17) * 17 + 5, height, width):
        raise ValueError("duration or resolution does not match geometry guide")
    if not isinstance(request, dict) or set(request) - {
        "strength",
        "release",
        "structure_mix",
        "crossing_structure_mix",
        "plate_strength",
        "transport_mix",
        "late_strength",
        "actor_scale",
        "motion_scale",
        "prop_scale",
        "prop_scales",
        "background_scale",
    }:
        raise ValueError(
            "expected geometry strength, release, structure_mix, plate_strength, transport_mix, late_strength, motion_scale or region scales"
        )
    if any(
        type(v) not in (float, int) for k, v in request.items() if k != "prop_scales"
    ):
        raise ValueError("expected numeric geometry settings")
    return LatentGuide(
        base.guide,
        base.weights,
        plate_coverage=base.plate_coverage,
        late_anchors=base.late_anchors,
        transport=base.transport,
        regions=base.regions,
        prop_names=base.prop_names,
        prop_regions=base.prop_regions,
        motion_offsets=base.motion_offsets,
        patch_grid=(height // 32, width // 32),
        **request,
    )


@torch.no_grad()
def main():
    import argparse
    import hashlib
    import json
    from pathlib import Path

    import cv2
    from diffusers import AutoencoderKLMiniMaxH3, MiniMaxH3ModularPipeline
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        patchify_video_latents,
    )
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
    from safetensors.torch import save_file

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", default="/models/MiniMax-H3")
    parser.add_argument("--row", type=int, default=-1)
    parser.add_argument(
        "--anchor-strength", type=float, default=0, help="visible object weight boost, 0 to 1"
    )
    parser.add_argument(
        "--anchor-sweep", action="store_true",
        help="apply anchor strength to all cells crossed by the object at any guide sample",
    )
    parser.add_argument(
        "--late-anchors",
        action="store_true",
        help="encode local boat and facade masks for late guidance",
    )
    parser.add_argument(
        "--boat-color-strength",
        type=float,
        default=0,
        help="tint small visible boat silhouettes before VAE encoding (0 to 1)",
    )
    confidence = parser.add_mutually_exclusive_group()
    confidence.add_argument("--ignore-confidence", action="store_true", help="use baseline weights")
    confidence.add_argument(
        "--uniform-confidence", action="store_true", help="match mean weight without local scaling"
    )
    parser.add_argument(
        "--donor-video",
        type=Path,
        help="encode a matched appearance video while keeping the manifest tracks",
    )
    parser.add_argument(
        "--with-transport",
        action="store_true",
        help="include the visible first-frame feature map",
    )
    args = parser.parse_args()
    if args.anchor_sweep and not args.anchor_strength:
        parser.error("--anchor-sweep requires nonzero --anchor-strength")
    if args.output.exists():
        parser.error("choose a new output")
    row = json.loads(args.manifest.read_text())[args.row]
    if args.ignore_confidence:
        row.pop("geometry_confidence", None)
    source = args.manifest.parent / row["video"]
    donor_meta = {}
    if args.donor_video:
        original = cv2.VideoCapture(str(source))
        try:
            layout = tuple(
                int(original.get(k))
                for k in (
                    cv2.CAP_PROP_FRAME_COUNT,
                    cv2.CAP_PROP_FRAME_HEIGHT,
                    cv2.CAP_PROP_FRAME_WIDTH,
                )
            )
        finally:
            original.release()
        donor_meta["donor_sha256"] = hashlib.sha256(
            args.donor_video.read_bytes()
        ).hexdigest()
    cap = cv2.VideoCapture(str(args.donor_video or source))
    try:
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        h, w = (
            int(cap.get(k))
            for k in (cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_WIDTH)
        )
        if args.donor_video and (
            (frames, h, w) != layout or abs(cap.get(cv2.CAP_PROP_FPS) - 24) > 0.01
        ):
            parser.error(
                "expected a 24 fps donor matching the original frame count and resolution"
            )
        if (
            not 120 <= frames <= 360
            or (frames - 5) % 17
            or min(h, w) < 32
            or h % 32
            or w % 32
        ):
            parser.error("expected H3-sized guide video with 17*n+5 frames")
        shape = ((frames - 5) // 17 * 5 + 2, h // 32, w // 32)
        weights = manifest_weights(row, shape, uniform=args.uniform_confidence)
        tensors = {
            "weights": anchor_weights(
                weights, row, shape, args.anchor_strength, sweep=args.anchor_sweep
            )
        }
        if args.late_anchors:
            tensors["late_anchors"] = late_anchor_map(args.manifest.parent, row, shape, frames)
        if args.with_transport:
            tensors["transport"] = transport_indices(row["trajectory_tracks"], shape)
        if "plate_coverage" in row:
            coverage = torch.tensor(row["plate_coverage"], dtype=torch.float32)
            if coverage.shape != ((frames - 5) // 17 * 5 + 2, h // 32, w // 32):
                parser.error("movie plate coverage must match the guide grid")
            tensors["plate_coverage"] = coverage.reshape(-1, 1)
        images = []
        for _ in range(frames):
            ok, frame = cap.read()
            if not ok:
                parser.error("incomplete guide video")
            images.append(torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    finally:
        cap.release()
    boost_boat_colors(images, args.manifest.parent, row, args.boat_color_strength)
    pipe = MiniMaxH3ModularPipeline.from_pretrained(args.root, local_files_only=True)
    vae = (
        AutoencoderKLMiniMaxH3.from_pretrained(
            args.root,
            subfolder="vae",
            local_files_only=True,
            torch_dtype=torch.bfloat16,
        )
        .to("cuda")
        .eval()
    )
    pixels = torch.stack(images).permute(3, 0, 1, 2)[None].to(vae.device)
    z = encode_vae_condition(vae, pixels, pipe.pixel_mean, pipe.pixel_std)
    guide = patchify_video_latents(z, pipe.patch_size).float().contiguous().cpu()
    LatentGuide(guide, patch_grid=shape[1:], **tensors)
    save_file(
        {"guide": guide, **tensors},
        str(args.output),
        metadata={
            **donor_meta,
            "format_version": "realizer-geometry-1",
            "frames": str(frames),
            "height": str(h),
            "width": str(w),
        },
    )


if __name__ == "__main__":
    main()
