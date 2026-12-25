from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
try:
    from diffusers.models.transformers.transformer_minimax_h3 import (
        MINIMAX_H3_MODALITY_NUM,
        MiniMaxH3TransformerOutput,
        _apply_rotary_emb,
    )
except ImportError:  # Allows CPU unit testing of control helpers without diffusers
    MINIMAX_H3_MODALITY_NUM = 3
    MiniMaxH3TransformerOutput = None  # type: ignore[assignment]
    _apply_rotary_emb = None  # type: ignore[assignment]
from safetensors import safe_open
from torch.nn.attention import SDPBackend, sdpa_kernel


@dataclass
class ScheduledPromptSegment:
    """One normalized [start, end] denoising-progress window with its pre-encoded embedding."""

    start: float
    end: float
    prompt: str
    weight: float = 1.0
    embed: torch.Tensor | None = None


def parse_prompt_schedule(raw: Any) -> list[ScheduledPromptSegment]:
    """Validate and normalize a JSON prompt_schedule list into ordered [0.0, 1.0] segments."""
    if not isinstance(raw, list):
        return []
    segments: list[ScheduledPromptSegment] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        prompt = str(item.get("prompt", "")).strip()
        if not prompt:
            continue
        start = max(0.0, min(1.0, float(item.get("start", 0.0))))
        end = max(start, min(1.0, float(item.get("end", 1.0))))
        weight = max(0.0, min(2.0, float(item.get("weight", 1.0))))
        segments.append(ScheduledPromptSegment(start=start, end=end, prompt=prompt, weight=weight))
    segments.sort(key=lambda s: (s.start, s.end))
    return segments


def align_text_embed(embed: torch.Tensor, target_len: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Pad or truncate (B, L, D) text embeddings to match base encoder_hidden_states length."""
    e = embed.to(device=device, dtype=dtype)
    cur_len = e.shape[1]
    if cur_len == target_len:
        return e
    if cur_len > target_len:
        return e[:, :target_len, :].contiguous()
    pad_shape = (e.shape[0], target_len - cur_len, e.shape[2])
    return torch.cat([e, e.new_zeros(pad_shape)], dim=1).contiguous()


@dataclass
class DiffusionControlState:
    """Per-request L3 inference-time control state with full per-step trace (Issue #11)."""

    requested_steps: int = 4
    total_steps: int = 4
    step_index: int = 0
    text_embed_scale: float = 1.0
    blend_mode: str = "blend"  # "blend" (default per 72-clip ablation) or "replace"
    base_weight: float = 0.5
    blend_curve: str = "constant"  # "constant" | "linear" | "cosine"
    schedule: list[ScheduledPromptSegment] = field(default_factory=list)
    step_trace: list[dict[str, Any]] = field(default_factory=list)

    def reset(
        self,
        total_steps: int,
        text_embed_scale: float = 1.0,
        schedule: list[ScheduledPromptSegment] | None = None,
        *,
        requested_steps: int | None = None,
        blend_mode: str = "blend",
        base_weight: float = 0.5,
        blend_curve: str = "constant",
    ) -> None:
        self.total_steps = max(1, int(total_steps))
        self.requested_steps = max(1, int(requested_steps if requested_steps is not None else total_steps))
        self.step_index = 0
        self.text_embed_scale = max(0.1, min(3.0, float(text_embed_scale)))
        self.blend_mode = blend_mode if blend_mode in ("replace", "blend") else "blend"
        self.base_weight = max(0.0, min(2.0, float(base_weight))) if self.blend_mode == "blend" else 0.0
        self.blend_curve = blend_curve if blend_curve in ("constant", "linear", "cosine") else "constant"
        self.schedule = list(schedule or [])
        self.step_trace = []

    def resolve_encoder_hidden_states(self, base_states: torch.Tensor) -> tuple[torch.Tensor, float]:
        """Return (effective_encoder_hidden_states, text_embed_scale), recording full step telemetry."""
        call_idx = self.step_index
        progress = 0.0 if self.total_steps <= 1 else min(1.0, call_idx / (self.total_steps - 1))
        self.step_index += 1
        target_len = int(base_states.shape[1])

        if not self.schedule:
            self.step_trace.append(
                {
                    "call": call_idx,
                    "progress": round(progress, 4),
                    "matched": [],
                    "fallback_reason": "schedule_empty",
                    "base_len": target_len,
                    "text_embed_scale": self.text_embed_scale,
                }
            )
            return base_states, self.text_embed_scale

        in_window = [
            (idx, seg) for idx, seg in enumerate(self.schedule) if seg.start <= progress <= seg.end
        ]
        active = [(idx, seg) for idx, seg in in_window if seg.embed is not None]
        if not active:
            reason = "missing_embed" if in_window else "no_active_segment"
            self.step_trace.append(
                {
                    "call": call_idx,
                    "progress": round(progress, 4),
                    "matched": [],
                    "fallback_reason": reason,
                    "base_len": target_len,
                    "text_embed_scale": self.text_embed_scale,
                }
            )
            return base_states, self.text_embed_scale

        detail_sum = torch.zeros_like(base_states)
        detail_w = 0.0
        align_info: list[dict[str, int]] = []
        for idx, seg in active:
            w = seg.weight if seg.weight > 0 else 1.0
            src_len = int(seg.embed.shape[1])
            detail_sum = detail_sum + align_text_embed(seg.embed, target_len, base_states.dtype, base_states.device) * w
            detail_w += w
            align_info.append({"segment": idx, "src_len": src_len, "target_len": target_len})

        effective_alpha = 1.0
        if self.blend_mode == "blend" and self.blend_curve in ("linear", "cosine") and detail_w > 0:
            detail_avg = detail_sum / detail_w
            curve_t = progress if self.blend_curve == "linear" else 0.5 * (1.0 - math.cos(math.pi * progress))
            base_floor = min(0.95, max(0.0, self.base_weight))
            effective_alpha = (1.0 - base_floor) * curve_t
            blended = (1.0 - effective_alpha) * base_states + effective_alpha * detail_avg
        else:
            blended = detail_sum
            total_w = detail_w
            if self.blend_mode == "blend" and self.base_weight > 0.0:
                blended = blended + base_states * self.base_weight
                total_w += self.base_weight
            if total_w > 0:
                blended = blended / total_w
                effective_alpha = detail_w / total_w

        self.step_trace.append(
            {
                "call": call_idx,
                "progress": round(progress, 4),
                "matched": [idx for idx, _ in active],
                "overlap": len(active) > 1,
                "fallback_reason": None,
                "blend_mode": self.blend_mode,
                "blend_curve": self.blend_curve,
                "base_weight": self.base_weight,
                "effective_alpha": round(float(effective_alpha), 4),
                "alignments": align_info,
                "text_embed_scale": self.text_embed_scale,
            }
        )
        return blended, self.text_embed_scale

    def trace_summary(self) -> dict[str, Any]:
        return {
            "requested_steps": self.requested_steps,
            "effective_steps": self.total_steps,
            "transformer_calls": len(self.step_trace),
            "blend_mode": self.blend_mode,
            "blend_curve": self.blend_curve,
            "base_weight": self.base_weight,
            "text_embed_scale": self.text_embed_scale,
            "fallback_count": sum(1 for s in self.step_trace if s.get("fallback_reason") is not None),
            "overlap_count": sum(1 for s in self.step_trace if s.get("overlap")),
            "steps": self.step_trace,
        }


def fuse_minimax_h3_lora(model: nn.Module, lora_path: str) -> int:
    """Fuse a minimax-h3-diffusers LoRA safetensors checkpoint in-place."""
    with safe_open(lora_path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        alpha = float(meta.get("alpha", 128.0))
        keys = list(f.keys())
        pairs: dict[str, tuple[str, str]] = {}
        for k in keys:
            if ".lora_A." in k:
                prefix = k.split(".lora_A.")[0]
                b_key = k.replace(".lora_A.", ".lora_B.")
                if b_key in keys:
                    pairs[prefix] = (k, b_key)

        modules = dict(model.named_modules())
        fused = 0
        for prefix, (ak, bk) in pairs.items():
            mod = modules.get(prefix)
            if mod is None or not hasattr(mod, "weight"):
                continue
            dev = mod.weight.device if mod.weight.device.type == "cuda" else torch.device(f"cuda:{dist.get_rank() if dist.is_initialized() else 0}")
            a = f.get_tensor(ak).to(device=dev, dtype=torch.bfloat16)
            b = f.get_tensor(bk).to(device=dev, dtype=torch.bfloat16)
            rank = a.shape[0]
            scale = alpha / rank
            delta = ((b @ a) * scale).to(device=mod.weight.device, dtype=mod.weight.dtype)
            with torch.no_grad():
                mod.weight.data.add_(delta)
            fused += 1
    return fused


class FP8Linear(nn.Module):
    """Row-wise (per-token x per-channel) FP8 W8A8 Linear using Blackwell native torch._scaled_mm."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None) -> None:
        super().__init__()
        with torch.no_grad():
            w_f32 = weight.detach().to(torch.float32)
            # Per-output-channel scale: (out_features, 1) -> stored as (1, out_features) for _scaled_mm
            w_max = w_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            w_scale_col = (w_max / 448.0).to(torch.float32)
            w_fp8 = (w_f32 / w_scale_col).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            # _scaled_mm expects mat2 (in_features, out_features) column-major -> w_fp8.contiguous().t()
            self.register_buffer("weight_col", w_fp8.contiguous())
            self.register_buffer("weight_scale", w_scale_col.t().contiguous())
            if bias is not None:
                self.register_buffer("bias", bias.detach().to(torch.bfloat16).contiguous())
            else:
                self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        x_max = x2d.abs().amax(dim=-1, keepdim=True).to(torch.float32).clamp(min=1e-12)
        x_scale = (x_max / 448.0).contiguous()
        x_fp8 = (x2d.to(torch.float32) / x_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(
            x_fp8,
            self.weight_col.t(),
            scale_a=x_scale,
            scale_b=self.weight_scale,
            out_dtype=torch.bfloat16,
            bias=self.bias,
        )
        return out.reshape(*orig_shape[:-1], out.shape[-1])


class FusedQKVAttention(nn.Module):
    """Ulysses sequence-parallel self-attention with fused FP8 QKV and cuDNN SDPA."""

    def __init__(self, attn: nn.Module, sp_group: dist.ProcessGroup | None, use_fp8: bool = True) -> None:
        super().__init__()
        self.heads = attn.heads
        self.head_dim = attn.head_dim
        self.sp_size = dist.get_world_size() if dist.is_initialized() else 1
        self.local_heads = self.heads // self.sp_size

        w_qkv = torch.cat([attn.to_q.weight.data, attn.to_k.weight.data, attn.to_v.weight.data], dim=0)
        if use_fp8:
            self.qkv_proj: nn.Module = FP8Linear(w_qkv)
            self.o_proj: nn.Module = FP8Linear(attn.to_out[0].weight.data, attn.to_out[0].bias)
        else:
            qkv = nn.Linear(w_qkv.shape[1], w_qkv.shape[0], bias=False, dtype=torch.bfloat16, device=w_qkv.device)
            qkv.weight.data.copy_(w_qkv)
            self.qkv_proj = qkv
            self.o_proj = attn.to_out[0]

        self.norm_q = attn.norm_q
        self.norm_k = attn.norm_k

    @torch.compiler.disable
    def _all_to_all_s2h(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S_local, H, D) -> (B, S_full, H_local, D), FP8-compressed transport (2x less PCIe bytes)
        if self.sp_size == 1:
            return x
        B, S_local, H, D = x.shape
        x_p = x.view(B, S_local, self.sp_size, self.local_heads, D).permute(2, 1, 0, 3, 4).contiguous()
        # Per-rank scale (1 float32) -> quantize to float8_e4m3fn -> uint8 view for NCCL
        scale = (x_p.abs().amax(dim=(1, 2, 3, 4), keepdim=True).to(torch.float32) / 448.0).clamp(min=1e-12)
        x_q = (x_p / scale.to(x_p.dtype)).to(torch.float8_e4m3fn).view(torch.uint8)
        out_q = torch.empty_like(x_q)
        dist.all_to_all_single(out_q, x_q)
        scales_in = torch.empty_like(scale)
        dist.all_to_all_single(scales_in, scale)
        out = out_q.view(torch.float8_e4m3fn).to(torch.bfloat16) * scales_in.to(torch.bfloat16)
        return out.permute(2, 0, 1, 3, 4).reshape(B, self.sp_size * S_local, self.local_heads, D)

    @torch.compiler.disable
    def _all_to_all_h2s(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S_full, H_local, D) -> (B, S_local, H, D), FP8-compressed transport
        if self.sp_size == 1:
            return x
        B, S_full, H_local, D = x.shape
        S_local = S_full // self.sp_size
        x_p = x.view(B, self.sp_size, S_local, H_local, D).permute(1, 2, 0, 3, 4).contiguous()
        scale = (x_p.abs().amax(dim=(1, 2, 3, 4), keepdim=True).to(torch.float32) / 448.0).clamp(min=1e-12)
        x_q = (x_p / scale.to(x_p.dtype)).to(torch.float8_e4m3fn).view(torch.uint8)
        out_q = torch.empty_like(x_q)
        dist.all_to_all_single(out_q, x_q)
        scales_in = torch.empty_like(scale)
        dist.all_to_all_single(scales_in, scale)
        out = out_q.view(torch.float8_e4m3fn).to(torch.bfloat16) * scales_in.to(torch.bfloat16)
        return out.permute(2, 1, 0, 3, 4).reshape(B, S_local, self.heads, D)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        B, S_local, _ = hidden_states.shape
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.chunk(3, dim=-1)
        q = self.norm_q(q.view(B, S_local, self.heads, self.head_dim))
        k = self.norm_k(k.view(B, S_local, self.heads, self.head_dim))
        v = v.view(B, S_local, self.heads, self.head_dim)

        q = _apply_rotary_emb(q, *rotary_emb)
        k = _apply_rotary_emb(k, *rotary_emb)

        q = self._all_to_all_s2h(q).transpose(1, 2)  # (B, H_local, S_full, D)
        k = self._all_to_all_s2h(k).transpose(1, 2)
        v = self._all_to_all_s2h(v).transpose(1, 2)

        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)

        attn_out = attn_out.transpose(1, 2).contiguous()  # (B, S_full, H_local, D)
        attn_out = self._all_to_all_h2s(attn_out).reshape(B, S_local, self.heads * self.head_dim)
        return self.o_proj(attn_out)


class FastSwiGLU(nn.Module):
    def __init__(self, ff: nn.Module, use_fp8: bool = True) -> None:
        super().__init__()
        up_proj = ff.net[0].proj
        dn_proj = ff.net[2]
        if use_fp8:
            self.up_proj: nn.Module = FP8Linear(up_proj.weight.data, up_proj.bias)
            self.dn_proj: nn.Module = FP8Linear(dn_proj.weight.data, dn_proj.bias)
        else:
            self.up_proj = up_proj
            self.dn_proj = dn_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden, gate = self.up_proj(x).chunk(2, dim=-1)
        return self.dn_proj(hidden * F.silu(gate))


class FastH3Block(nn.Module):
    """Optimized MiniMax-H3 block with AdaLN caching, FP8 GEMMs, and Ulysses-8 attention."""

    def __init__(self, block: nn.Module, sp_group: dist.ProcessGroup | None, use_fp8: bool = True) -> None:
        super().__init__()
        self.norm1 = block.norm1
        self.norm2 = block.norm2
        self.attn = FusedQKVAttention(block.attn, sp_group=sp_group, use_fp8=use_fp8)
        self.ff = FastSwiGLU(block.ff, use_fp8=use_fp8)
        self.adaln_proj = block.adaln_proj.cpu()
        self._adaln_cache: dict[tuple[float, ...], tuple[torch.Tensor, ...]] = {}

    def get_adaln(self, temb: torch.Tensor, cache_key: tuple[float, ...]) -> tuple[torch.Tensor, ...]:
        cached = self._adaln_cache.get(cache_key)
        if cached is not None:
            return cached
        with torch.no_grad():
            dev = temb.device
            vals = self.adaln_proj(temb.to(self.adaln_proj.linear.weight.device))
            vals = tuple(v.to(device=dev, dtype=torch.bfloat16).contiguous() for v in vals)
        if len(self._adaln_cache) < 64:
            self._adaln_cache[cache_key] = vals
        return vals

    def forward(
        self,
        hidden_states: torch.Tensor,
        mod: tuple[torch.Tensor, ...],
        adaln_indices: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod

        residual = hidden_states
        h = self.norm1(hidden_states)
        h = h * (1.0 + scale_msa.index_select(0, adaln_indices)) + shift_msa.index_select(0, adaln_indices)
        h = self.attn(h, rotary_emb)
        hidden_states = residual + gate_msa.index_select(0, adaln_indices) * h

        residual = hidden_states
        h = self.norm2(hidden_states)
        h = h * (1.0 + scale_mlp.index_select(0, adaln_indices)) + shift_mlp.index_select(0, adaln_indices)
        h = self.ff(h)
        hidden_states = residual + gate_mlp.index_select(0, adaln_indices) * h
        return hidden_states


class FastH3Transformer(nn.Module):
    """Drop-in Ulysses-8 + FP8 + AdaLN-cached replacement for MiniMaxH3Transformer3DModel."""

    def __init__(
        self,
        base: nn.Module,
        sp_group: dist.ProcessGroup | None,
        use_fp8: bool = True,
        compile_blocks: bool = True,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.config = base.config
        self.dtype = base.dtype
        target_dev = device or base.device
        self.device = target_dev
        self.sp_size = dist.get_world_size() if dist.is_initialized() else 1
        self.sp_rank = dist.get_rank() if dist.is_initialized() else 0

        self.proj_in = base.proj_in
        self.audio_proj_in = base.audio_proj_in
        self.context_embedder = base.context_embedder
        self.time_proj = base.time_proj
        self.time_embedder = base.time_embedder
        self.rope = base.rope
        self.token_refiner = base.token_refiner
        self.norm_out = base.norm_out
        self.proj_out = base.proj_out
        self.audio_proj_out = base.audio_proj_out

        blocks = []
        for idx in range(len(base.transformer_blocks)):
            b = base.transformer_blocks[idx]
            b.norm1.to(target_dev)
            b.norm2.to(target_dev)
            b.attn.to(target_dev)
            b.ff.to(target_dev)
            fb = FastH3Block(b, sp_group=sp_group, use_fp8=use_fp8)
            blocks.append(fb)
            # Free original BF16 attention & ffn weights immediately
            base.transformer_blocks[idx] = None
            torch.cuda.empty_cache()
        if compile_blocks:
            # Compile per-block forward (RMSNorm + FP8 _scaled_mm + RoPE + SwiGLU)
            for b in blocks:
                b.forward = torch.compile(b.forward, mode="default", dynamic=True)
        self.transformer_blocks = nn.ModuleList(blocks)

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        attention_kwargs: dict[str, Any] | None = None,
        return_dict: bool = True,
    ) -> MiniMaxH3TransformerOutput | tuple[torch.Tensor, torch.Tensor]:
        seq_len = position_ids.shape[0]
        pad = (self.sp_size - (seq_len % self.sp_size)) % self.sp_size

        video_embeds = self.proj_in(hidden_states.to(self.proj_in.weight.dtype))
        audio_embeds = self.audio_proj_in(audio_hidden_states.to(self.audio_proj_in.weight.dtype))
        text_embeds = self.context_embedder(encoder_hidden_states.to(self.context_embedder.weight.dtype))
        text_embeds = self.token_refiner(text_embeds)
        text_scale = float((attention_kwargs or {}).get("text_embed_scale", 1.0))
        if abs(text_scale - 1.0) > 1e-4:
            text_embeds = text_embeds * text_scale

        packed = text_embeds.new_zeros((text_embeds.shape[0], seq_len + pad, text_embeds.shape[-1]))
        packed = packed.index_copy(1, text_indices, text_embeds)
        packed = packed.index_copy(1, video_indices, video_embeds.to(text_embeds.dtype))
        packed = packed.index_copy(1, audio_indices, audio_embeds.to(text_embeds.dtype))

        temb = self.time_proj(timestep)
        temb = self.time_embedder(temb.to(self.time_embedder.linear_1.weight.dtype))
        cache_key = tuple(round(float(x), 6) for x in timestep.detach().cpu().tolist())

        adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags
        if pad:
            adaln_indices = F.pad(adaln_indices, (0, pad), value=0)
            pos_pad = F.pad(position_ids, (0, 0, 0, pad), value=0)
        else:
            pos_pad = position_ids

        cos, sin = self.rope(pos_pad)
        s_pad = seq_len + pad
        s_local = s_pad // self.sp_size
        start = self.sp_rank * s_local
        end = start + s_local

        h_local = packed[:, start:end, :].contiguous()
        adaln_local = adaln_indices[start:end].contiguous()
        rot_local = (cos[start:end].contiguous(), sin[start:end].contiguous())

        for block in self.transformer_blocks:
            mod = block.get_adaln(temb, cache_key)
            h_local = block(h_local, mod, adaln_local, rot_local)

        if self.sp_size > 1:
            gathered = [torch.empty_like(h_local) for _ in range(self.sp_size)]
            dist.all_gather(gathered, h_local)
            packed_out = torch.cat(gathered, dim=1)[:, :seq_len, :]
        else:
            packed_out = h_local[:, :seq_len, :]

        out_norm = self.norm_out(packed_out, temb, timestep_indices).to(self.proj_out.weight.dtype)
        video_output = self.proj_out(out_norm).index_select(1, video_indices)
        audio_output = self.audio_proj_out(out_norm).index_select(1, audio_indices)

        if not return_dict:
            return (video_output, audio_output)
        return MiniMaxH3TransformerOutput(sample=video_output, audio_sample=audio_output)
