"""Code-Driven + MiniMax-H3 Hybrid Movie Studio (Astra-inspired workflow).

Combines:
1. Official ``H3-Context-IR`` timeline prompt compilation (T2VA / I2VA / FL2VA).
2. Procedural 3D perspective wireframe & IMF tactical HUD renderer (NumPy/Pillow).
3. Procedural 5/4 tactical espionage score & telemetry audio synthesizer (32 kHz stereo).
4. Multimodal ``ShotCritic`` (6-frame contact sheet, motion/luminance, seam PSNR, A/V sync).
5. Code-driven post-production ``TimelineComposer`` (HUD overlay, cinema letterbox,
   bilingual subtitles, FFmpeg ``acrossfade`` seamless audio splicing & score mix).
"""

from __future__ import annotations

import asyncio
import json
import math
import subprocess
import tempfile
import time
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import Settings
from .h3 import build_h3
from .media import (
    MediaError,
    extract_first_frame,
    extract_last_frame,
    ffmpeg_path,
    frame_similarity,
)
from .world import ShotPlan

_CJK_FONT_CANDIDATES = (
    "/workspace/fonts/cjk.ttf",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/TTF/MisansTC-Semibold.ttf",
    "/usr/share/fonts/TTF/LXGWWenKai-Regular.ttf",
)
_MONO_FONT_CANDIDATES = (
    "/usr/share/fonts/TTF/CaskaydiaMonoNerdFont-Regular.ttf",
    "/usr/share/fonts/gsfonts/NimbusMonoPS-Bold.otf",
    "/usr/share/fonts/TTF/LXGWWenKai-Regular.ttf",
)


def _load_font(candidates: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# 1. Official MiniMax-H3 Context-IR Prompt Compiler
# ---------------------------------------------------------------------------


@dataclass
class TimelineBeat:
    """One sub-shot inside an H3 clip timeline."""

    description: str
    cut_at_s: float | None = None  # None for [Shot 1], strictly increasing > 0 for [Shot 2+]


@dataclass
class H3ContextIR:
    """Structured prompt following MiniMax-H3's official VIDEO_PROMPT_WRITING_GUIDE."""

    beats: list[TimelineBeat]
    overall_soundscape: str
    non_diegetic_music: str

    def compile(
        self,
        mode: Literal["t2v", "i2v", "fl2v"] = "t2v",
        duration_s: float = 5.0,
    ) -> str:
        if not self.beats:
            raise ValueError("H3ContextIR requires at least one TimelineBeat")

        shot_parts: list[str] = []
        last_t = 0.0
        for idx, beat in enumerate(self.beats, start=1):
            desc = beat.description.strip()
            if idx == 1:
                shot_parts.append(f"[Shot 1] {desc}")
            else:
                if beat.cut_at_s is None or beat.cut_at_s <= last_t or beat.cut_at_s >= duration_s:
                    raise ValueError(
                        f"Beat {idx} cut_at_s={beat.cut_at_s} must be strictly increasing within (0, {duration_s})"
                    )
                last_t = beat.cut_at_s
                mins = int(beat.cut_at_s // 60)
                secs = beat.cut_at_s - mins * 60
                ts = f"{mins:02d}:{secs:06.3f}"
                if not desc.lower().startswith("the camera") and not desc.lower().startswith("the shot"):
                    desc = f"the camera cuts to {desc}"
                shot_parts.append(f"[Shot {idx}] At {ts}, {desc}")

        body = (
            f"integrated_multimodal_description: {' '.join(shot_parts)}\n\n"
            f"overall_soundscape: {self.overall_soundscape.strip()}\n\n"
            f"non_diegetic_music: {self.non_diegetic_music.strip()}"
        )

        if mode == "i2v":
            header = (
                "For the target video, at 0.00 seconds into the target video, "
                "<Picture 1> (from [Shot 1]) is fully referenced."
            )
            return f"{header}\n\n{body}"
        if mode == "fl2v":
            n = len(self.beats)
            header = (
                f"How the reference pictures align with the target video — "
                f"Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; "
                f"Picture 2 (from Shot {n}) aligns with the {duration_s:.2f}-second mark of the target video."
            )
            return f"{header}\n\n{body}"
        return body


# ---------------------------------------------------------------------------
# 2. Procedural 5/4 Espionage Score & Telemetry Audio Synthesizer
# ---------------------------------------------------------------------------


def synthesize_tactical_score(
    out_wav: str | Path,
    duration_s: float,
    sample_rate: int = 32000,
    bpm: float = 156.0,
    include_pings: bool = True,
) -> Path:
    """Synthesize a 5/4 time-signature espionage percussion & bass ostinato (32 kHz stereo)."""
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    n_samples = max(1, int(round(duration_s * sample_rate)))
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)

    beat_dur = 60.0 / bpm
    eighth_dur = beat_dur / 2.0
    # Classic 5/4 ostinato pattern in eighth notes (10 eighths per bar):
    # Hits at 0, 3, 6, 8 (dotted-quarter, dotted-quarter, quarter, quarter -> 3+3+2+2 = 10!)
    bar_dur = 10.0 * eighth_dur
    ostinato_steps = [
        (0.0, 55.0, 1.00),   # A1 root
        (3.0, 55.0, 0.92),   # A1 root
        (6.0, 65.41, 0.88),  # C2 minor third
        (8.0, 73.42, 0.90),  # D2 fourth
    ]

    left = np.zeros(n_samples, dtype=np.float32)
    right = np.zeros(n_samples, dtype=np.float32)

    # Dark sub-bass tension drone with slow LFO
    drone_lfo = 0.5 + 0.5 * np.sin(2.0 * np.pi * 0.35 * t)
    drone = 0.14 * drone_lfo * (
        np.sin(2.0 * np.pi * 55.0 * t) + 0.4 * np.sin(2.0 * np.pi * 110.2 * t)
    )
    left += drone
    right += drone * 0.95

    rng = np.random.default_rng(42)
    noise_buf = rng.standard_normal(n_samples).astype(np.float32)

    num_bars = int(math.ceil(duration_s / bar_dur)) + 1
    for bar in range(num_bars):
        bar_t0 = bar * bar_dur
        for step_eighth, freq, vel in ostinato_steps:
            hit_t = bar_t0 + step_eighth * eighth_dur
            idx0 = int(hit_t * sample_rate)
            if idx0 >= n_samples:
                continue
            hit_len = min(int(0.32 * sample_rate), n_samples - idx0)
            lt = np.arange(hit_len, dtype=np.float32) / float(sample_rate)

            # Punchy pitch-drop kick + gritty FM bass pluck
            pitch_env = freq * (1.0 + 1.8 * np.exp(-lt * 42.0))
            phase = 2.0 * np.pi * np.cumsum(pitch_env) / float(sample_rate)
            amp_env = np.exp(-lt * 9.5) * (1.0 - np.exp(-lt * 400.0))
            bass_hit = vel * 0.48 * amp_env * np.tanh(1.8 * np.sin(phase) + 0.5 * np.sin(2.0 * phase))

            # Crisp metallic tactical rim tick
            tick_env = np.exp(-lt * 65.0)
            tick = vel * 0.16 * tick_env * noise_buf[idx0 : idx0 + hit_len]

            pan = 0.12 if step_eighth in (3.0, 8.0) else -0.12
            left[idx0 : idx0 + hit_len] += bass_hit + tick * (1.0 - pan)
            right[idx0 : idx0 + hit_len] += bass_hit + tick * (1.0 + pan)

        # High-hat / tactical clock pulse on every eighth note
        for e in range(10):
            ht = bar_t0 + e * eighth_dur
            i0 = int(ht * sample_rate)
            if i0 >= n_samples:
                continue
            hlen = min(int(0.05 * sample_rate), n_samples - i0)
            lt = np.arange(hlen, dtype=np.float32) / float(sample_rate)
            hat = 0.06 * np.exp(-lt * 110.0) * noise_buf[i0 : i0 + hlen] * np.sin(2.0 * np.pi * 6200.0 * lt)
            left[i0 : i0 + hlen] += hat
            right[i0 : i0 + hlen] += hat * 0.85

    if include_pings:
        # Sonar / satellite lock pings every 1.25s
        ping_interval = 1.25
        for p in range(int(duration_s / ping_interval)):
            pt = 0.25 + p * ping_interval
            i0 = int(pt * sample_rate)
            if i0 >= n_samples:
                continue
            plen = min(int(0.28 * sample_rate), n_samples - i0)
            lt = np.arange(plen, dtype=np.float32) / float(sample_rate)
            freq_p = 1760.0 if p % 2 == 0 else 2349.3
            ping = 0.14 * np.exp(-lt * 14.0) * np.sin(2.0 * np.pi * freq_p * lt)
            left[i0 : i0 + plen] += ping * (0.7 if p % 2 else 1.0)
            right[i0 : i0 + plen] += ping * (1.0 if p % 2 else 0.7)

    # Soft limiter & fade-in / fade-out
    fade = min(int(0.08 * sample_rate), n_samples // 4)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        left[:fade] *= ramp
        right[:fade] *= ramp
        left[-fade:] *= ramp[::-1]
        right[-fade:] *= ramp[::-1]

    stereo = np.stack([np.tanh(left), np.tanh(right)], axis=-1)
    pcm16 = np.clip(stereo * 30000.0, -32767, 32767).astype(np.int16)

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return out_wav


# ---------------------------------------------------------------------------
# 3. Code-Driven 3D Tactical Wireframe & IMF Briefing Renderer
# ---------------------------------------------------------------------------


def _project_points(
    pts: np.ndarray,
    cam_pos: np.ndarray,
    yaw: float,
    pitch: float,
    width: int,
    height: int,
    fov_deg: float = 55.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D world coordinates (N, 3) onto 2D screen coordinates (N, 2) + depth Z."""
    rel = pts - cam_pos[None, :]
    cy, sy = math.cos(-yaw), math.sin(-yaw)
    cp, sp = math.cos(-pitch), math.sin(-pitch)

    # Yaw around Y-up, then pitch around X
    x1 = rel[:, 0] * cy + rel[:, 2] * sy
    z1 = -rel[:, 0] * sy + rel[:, 2] * cy
    y1 = rel[:, 1]

    y2 = y1 * cp - z1 * sp
    z2 = y1 * sp + z1 * cp

    focal = (height * 0.5) / math.tan(math.radians(fov_deg * 0.5))
    z_safe = np.maximum(z2, 0.15)
    sx = (width * 0.5) + (x1 / z_safe) * focal
    sy_scr = (height * 0.5) - (y2 / z_safe) * focal
    return np.stack([sx, sy_scr], axis=-1), z2


def render_tactical_briefing_clip(
    out_mp4: str | Path,
    duration_s: float = 4.0,
    width: int = 1344,
    height: int = 768,
    fps: int = 24,
    operation_code: str = "OPERATION: IRON ECLIPSE",
    operation_cn: str = "绝密行动：铁蚀 // 战术渗透简报",
    target_coords: str = "48.2082 N  16.3738 E  //  BRIDGE SECTOR 07",
) -> Path:
    """Render an Astra-style 3D wireframe satellite & tactical briefing sequence to MP4."""
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(1, int(round(duration_s * fps)))

    # Build procedural 3D terrain + bridge + fortress compound wireframe segments
    grid_n = 25
    xs = np.linspace(-14.0, 14.0, grid_n)
    zs = np.linspace(-14.0, 14.0, grid_n)
    terrain_pts = []
    for z in zs:
        row = []
        for x in xs:
            # River canyon along x in [-2.5, 2.5], hills on flanks
            canyon = -1.6 * math.exp(-(x * x) / 6.0)
            ridge = 1.4 * math.sin(0.35 * x) * math.cos(0.35 * z) + 0.5 * math.cos(0.8 * x)
            y = canyon + ridge * (0.25 if abs(x) < 2.8 else 1.0)
            row.append([x, y, z])
        terrain_pts.append(row)
    terrain = np.array(terrain_pts, dtype=np.float32)  # (G, G, 3)

    # Bridge & compound boxes: list of (p0, p1, category)
    boxes: list[tuple[float, float, float, float, float, float, str]] = [
        # Main tactical bridge deck + towers across canyon
        (0.0, 0.25, 0.0, 1.4, 0.18, 9.5, "target"),
        (-1.2, 1.3, -3.5, 0.28, 1.3, 0.28, "target"),
        (1.2, 1.3, -3.5, 0.28, 1.3, 0.28, "target"),
        (-1.2, 1.3, 3.5, 0.28, 1.3, 0.28, "target"),
        (1.2, 1.3, 3.5, 0.28, 1.3, 0.28, "target"),
        # Surrounding fortress buildings
        (-6.0, 1.4, -4.0, 1.6, 1.4, 1.6, "bldg"),
        (-5.5, 2.0, 2.5, 1.3, 2.0, 1.5, "bldg"),
        (6.2, 1.8, -2.5, 1.8, 1.8, 1.4, "bldg"),
        (5.5, 1.2, 4.2, 1.5, 1.2, 1.8, "bldg"),
        (0.0, 2.2, 8.8, 2.4, 2.2, 1.6, "target"),
    ]

    box_edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]

    font_title = _load_font(_CJK_FONT_CANDIDATES, max(18, height // 24))
    font_sub = _load_font(_CJK_FONT_CANDIDATES, max(14, height // 36))
    font_mono = _load_font(_MONO_FONT_CANDIDATES, max(11, height // 46))
    font_mono_lg = _load_font(_MONO_FONT_CANDIDATES, max(14, height // 32))

    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "briefing_score.wav"
        synthesize_tactical_score(wav_path, duration_s=duration_s, include_pings=True)

        cmd = [
            ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-i", str(wav_path),
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "32000", "-ac", "2", "-shortest",
            str(out_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None

        try:
            for f_idx in range(n_frames):
                u = f_idx / max(1, n_frames - 1)
                t_sec = f_idx / float(fps)

                # Smooth tactical drone descent + orbital sweep + subtle handheld micro-jitter
                ease = 1.0 - (1.0 - u) ** 2.4
                radius = 18.5 - 8.2 * ease
                yaw = -0.65 + 0.85 * ease + 0.006 * math.sin(t_sec * 19.0)
                cam_h = 11.5 - 6.8 * ease + 0.05 * math.cos(t_sec * 23.0)
                pitch = math.atan2(cam_h - 0.8, radius)
                cam_pos = np.array(
                    [-math.sin(yaw) * radius, cam_h, -math.cos(yaw) * radius],
                    dtype=np.float32,
                )

                # Base dark slate canvas with subtle vignette & scanlines
                canvas = np.zeros((height, width, 3), dtype=np.uint8)
                canvas[:, :, 0] = 7
                canvas[:, :, 1] = 12
                canvas[:, :, 2] = 18
                canvas[::3, :, :] = (canvas[::3, :, :] * 0.78).astype(np.uint8)

                img = Image.fromarray(canvas, mode="RGB")
                draw = ImageDraw.Draw(img)

                # Project & draw 3D terrain mesh
                flat_pts = terrain.reshape(-1, 3)
                scr, depth = _project_points(flat_pts, cam_pos, yaw, pitch, width, height)
                scr_g = scr.reshape(grid_n, grid_n, 2)
                dep_g = depth.reshape(grid_n, grid_n)

                for i in range(grid_n):
                    for j in range(grid_n - 1):
                        if dep_g[i, j] > 0.5 and dep_g[i, j + 1] > 0.5:
                            fade_d = max(0.18, min(1.0, 22.0 / (dep_g[i, j] + 4.0)))
                            col = (int(18 * fade_d), int(125 * fade_d), int(175 * fade_d))
                            draw.line([tuple(scr_g[i, j]), tuple(scr_g[i, j + 1])], fill=col, width=1)
                        if dep_g[j, i] > 0.5 and dep_g[j + 1, i] > 0.5:
                            fade_d = max(0.18, min(1.0, 22.0 / (dep_g[j, i] + 4.0)))
                            col = (int(18 * fade_d), int(115 * fade_d), int(165 * fade_d))
                            draw.line([tuple(scr_g[j, i]), tuple(scr_g[j + 1, i])], fill=col, width=1)

                # Draw 3D tactical structures (bridge & fortress)
                for cx, cy_b, cz, hx, hy, hz, cat in boxes:
                    corners = np.array(
                        [
                            [cx - hx, cy_b - hy, cz - hz],
                            [cx + hx, cy_b - hy, cz - hz],
                            [cx + hx, cy_b - hy, cz + hz],
                            [cx - hx, cy_b - hy, cz + hz],
                            [cx - hx, cy_b + hy, cz - hz],
                            [cx + hx, cy_b + hy, cz - hz],
                            [cx + hx, cy_b + hy, cz + hz],
                            [cx - hx, cy_b + hy, cz + hz],
                        ],
                        dtype=np.float32,
                    )
                    b_scr, b_dep = _project_points(corners, cam_pos, yaw, pitch, width, height)
                    if np.all(b_dep > 0.4):
                        if cat == "target":
                            pulse = 0.72 + 0.28 * math.sin(t_sec * 12.0)
                            col = (int(255 * pulse), int(68 * pulse), int(58 * pulse))
                            w_line = 2
                        else:
                            col = (48, 210, 245)
                            w_line = 1
                        for e0, e1 in box_edges:
                            draw.line([tuple(b_scr[e0]), tuple(b_scr[e1])], fill=col, width=w_line)

                # Project bridge target center for HUD lock-on reticle
                tgt_scr, tgt_dep = _project_points(
                    np.array([[0.0, 0.8, 0.0]], dtype=np.float32),
                    cam_pos, yaw, pitch, width, height,
                )
                if tgt_dep[0] > 0.5:
                    tx, ty = float(tgt_scr[0, 0]), float(tgt_scr[0, 1])
                    box_r = int(58 - 26 * ease)
                    ret_col = (255, 72, 62) if u > 0.42 else (80, 230, 255)
                    # Corner brackets around target
                    blen = max(8, box_r // 2)
                    for sx_s in (-1, 1):
                        for sy_s in (-1, 1):
                            x0, y0 = tx + sx_s * box_r, ty + sy_s * box_r
                            draw.line([(x0, y0), (x0 - sx_s * blen, y0)], fill=ret_col, width=2)
                            draw.line([(x0, y0), (x0, y0 - sy_s * blen)], fill=ret_col, width=2)
                    draw.ellipse([(tx - 4, ty - 4), (tx + 4, ty + 4)], outline=ret_col, width=2)
                    lock_txt = "LOCK ACQUIRED // PRIMARY OBJECTIVE" if u > 0.45 else "SCANNING TARGET..."
                    draw.text((tx + box_r + 10, ty - 10), lock_txt, fill=ret_col, font=font_mono)

                # Top & Bottom HUD framing bars + Radar widget
                pad = 26
                hud_cyan = (70, 215, 245)
                hud_dim = (40, 110, 135)
                hud_red = (255, 75, 65)
                draw.rectangle([(pad, pad), (width - pad, height - pad)], outline=hud_dim, width=1)

                # Top-left IMF dossier header (typewriter reveal)
                reveal_n = max(1, int(len(operation_code) * min(1.0, u * 2.2)))
                draw.text((pad + 16, pad + 12), "IMF // SATELLITE RECONNAISSANCE LINK [ENCRYPTED]", fill=hud_cyan, font=font_mono)
                draw.text((pad + 16, pad + 34), operation_code[:reveal_n], fill=(240, 248, 255), font=font_title)
                if u > 0.22:
                    draw.text((pad + 16, pad + 74), operation_cn, fill=hud_red, font=font_sub)

                # Top-right countdown & coordinates
                rem = max(0.0, duration_s - t_sec)
                tc = f"T-MINUS 00:0{int(rem)}:{int((rem % 1.0) * 100):02d}"
                draw.text((width - pad - 290, pad + 14), tc, fill=hud_red, font=font_mono_lg)
                draw.text((width - pad - 360, pad + 42), target_coords, fill=hud_cyan, font=font_mono)

                # Bottom-left circular radar sweep
                rcx, rcy, rr = pad + 74, height - pad - 74, 48
                draw.ellipse([(rcx - rr, rcy - rr), (rcx + rr, rcy + rr)], outline=hud_cyan, width=1)
                draw.ellipse([(rcx - rr // 2, rcy - rr // 2), (rcx + rr // 2, rcy + rr // 2)], outline=hud_dim, width=1)
                ang = t_sec * 4.2
                draw.line([(rcx, rcy), (rcx + rr * math.cos(ang), rcy + rr * math.sin(ang))], fill=hud_red, width=2)

                # Bottom-right 5/4 beat spectrum bars
                bx0 = width - pad - 180
                by0 = height - pad - 20
                for b_i in range(16):
                    bh = int(8 + 28 * abs(math.sin(t_sec * 9.5 + b_i * 0.55)))
                    bcol = hud_red if b_i < 4 else hud_cyan
                    draw.rectangle([(bx0 + b_i * 10, by0 - bh), (bx0 + b_i * 10 + 6, by0)], fill=bcol)

                proc.stdin.write(img.tobytes())
        finally:
            proc.stdin.close()
            rc = proc.wait()
            if rc != 0:
                raise MediaError(f"ffmpeg briefing encode failed with exit code {rc}")

    return out_mp4


# ---------------------------------------------------------------------------
# 4. Astra-Style Multimodal ShotCritic (Video + Audio + Continuity Inspector)
# ---------------------------------------------------------------------------


@dataclass
class ShotQualityReport:
    name: str
    clip_path: str
    contact_sheet_path: str | None
    width: int
    height: int
    video_duration_s: float
    audio_duration_s: float
    av_sync_drift_s: float
    mean_luma: float
    motion_score: float
    seam_psnr_db: float | None
    passed: bool
    notes: list[str] = field(default_factory=list)
    lighting: dict = field(default_factory=dict)


def lighting_stats(frames: list[Image.Image]) -> dict:
    """Summarize sampled exposure without assuming the scene should be evenly lit."""
    means, shadows, highlights = [], [], []
    for frame in frames:
        hist = np.asarray(frame.convert("L").histogram(), dtype=float)
        hist /= hist.sum()
        means.append(float(hist @ np.arange(256)))
        shadows.append(round(float(hist[:6].sum()) * 100, 3))
        highlights.append(round(float(hist[250:].sum()) * 100, 3))
    return {
        "mean_luma": [round(v, 2) for v in means],
        "max_luma_jump": round(max((abs(a - b) for a, b in zip(means, means[1:])), default=0), 2),
        "near_black_pct": shadows,
        "near_white_pct": highlights,
    }


def inspect_clip(
    clip_path: str | Path,
    *,
    name: str,
    contact_sheet_out: str | Path | None = None,
    anchor_first_frame: str | Path | None = None,
    min_seam_psnr: float = 20.0,
    allow_silent: bool = False,
    allow_static: bool = False,
    samples_out: list[Image.Image] | None = None,
) -> ShotQualityReport:
    """Probe video/audio streams, compute motion & luminance across 6 frames, and build a contact sheet."""
    clip = Path(clip_path)
    if not clip.exists():
        raise MediaError(f"clip not found for inspection: {clip}")

    ffprobe_bin = str(Path(ffmpeg_path()).with_name("ffprobe"))
    if not Path(ffprobe_bin).exists():
        ffprobe_bin = "ffprobe"

    probe_raw = subprocess.check_output(
        [
            ffprobe_bin, "-v", "error",
            "-show_entries", "stream=codec_type,width,height,duration",
            "-of", "json", str(clip),
        ],
        text=True,
    )
    streams = json.loads(probe_raw).get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if v_stream is None:
        raise MediaError(f"no video stream in {clip}")

    w = int(v_stream.get("width", 0))
    h = int(v_stream.get("height", 0))
    v_dur = float(v_stream.get("duration") or 0.0)
    a_dur = float(a_stream.get("duration") or 0.0) if a_stream else 0.0
    av_drift = abs(v_dur - a_dur) if a_stream else v_dur

    notes: list[str] = []
    if a_stream is None:
        notes.append("missing audio stream")
    elif av_drift > 0.35:
        notes.append(f"A/V duration drift {av_drift:.2f}s > 0.35s")

    # Sample 6 evenly spaced frames for motion energy, brightness & contact sheet
    n_grid = 6
    timestamps = [max(0.0, min(v_dur - 0.05, v_dur * (i + 0.5) / n_grid)) for i in range(n_grid)]
    sampled_arrays: list[np.ndarray] = []
    sampled_imgs: list[Image.Image] = []

    with tempfile.TemporaryDirectory() as tmp:
        for idx, ts in enumerate(timestamps):
            f_jpg = Path(tmp) / f"f_{idx}.jpg"
            subprocess.run(
                [
                    ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y",
                    "-ss", f"{ts:.3f}", "-i", str(clip), "-frames:v", "1", "-q:v", "2", str(f_jpg),
                ],
                check=True,
            )
            im = Image.open(f_jpg).convert("RGB")
            sampled_imgs.append(im.copy())
            sampled_arrays.append(np.asarray(im, dtype=np.float32))

        seam_psnr: float | None = None
        if anchor_first_frame is not None and Path(anchor_first_frame).exists():
            first_jpg = Path(tmp) / "actual_first.jpg"
            extract_first_frame(clip, first_jpg)
            # Compare at the actual output size, including half-resolution previs.
            with Image.open(anchor_first_frame) as ref:
                normalized = Path(tmp) / "anchor.png"
                ref.convert("RGB").resize((w, h), Image.Resampling.LANCZOS).save(normalized)
            seam_psnr = frame_similarity(normalized, first_jpg)
            if seam_psnr is not None and seam_psnr < min_seam_psnr:
                notes.append(f"low seam PSNR {seam_psnr:.2f} dB < {min_seam_psnr:.1f} dB")

    if samples_out is not None:
        samples_out.extend(sampled_imgs)
    lumas = [float(arr.mean()) for arr in sampled_arrays]
    mean_luma = sum(lumas) / len(lumas)
    diffs = [
        float(np.abs(sampled_arrays[i + 1] - sampled_arrays[i]).mean())
        for i in range(len(sampled_arrays) - 1)
    ]
    motion_score = sum(diffs) / max(1, len(diffs))

    if mean_luma < 4.0 or mean_luma > 251.0:
        notes.append(f"abnormal exposure mean_luma={mean_luma:.1f}")
    if motion_score < 0.8:
        notes.append(f"near-static clip motion_score={motion_score:.2f}")

    sheet_str: str | None = None
    if contact_sheet_out is not None:
        sheet_path = Path(contact_sheet_out)
        sheet_path.parent.mkdir(parents=True, exist_ok=True)
        tw, th = 448, 252
        sheet = Image.new("RGB", (tw * 3, th * 2), (10, 12, 16))
        font = _load_font(_MONO_FONT_CANDIDATES, 14)
        for i, im in enumerate(sampled_imgs):
            thumb = im.resize((tw, th), Image.Resampling.BILINEAR)
            d = ImageDraw.Draw(thumb)
            d.rectangle([(6, 6), (138, 26)], fill=(0, 0, 0))
            d.text((10, 8), f"{name} @ {timestamps[i]:.2f}s", fill=(80, 225, 250), font=font)
            sheet.paste(thumb, ((i % 3) * tw, (i // 3) * th))
        sheet.save(sheet_path, quality=90)
        sheet_str = str(sheet_path)

    audio_ok = allow_silent if a_stream is None else av_drift <= 0.45
    passed = audio_ok and 4.0 <= mean_luma <= 251.0 and (allow_static or motion_score >= 0.8)
    return ShotQualityReport(
        name=name,
        clip_path=str(clip),
        contact_sheet_path=sheet_str,
        width=w,
        height=h,
        video_duration_s=round(v_dur, 3),
        audio_duration_s=round(a_dur, 3),
        av_sync_drift_s=round(av_drift, 3),
        mean_luma=round(mean_luma, 2),
        motion_score=round(motion_score, 2),
        seam_psnr_db=seam_psnr,
        lighting=lighting_stats(sampled_imgs),
        passed=passed,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# 5. Code-Driven Tactical HUD & Subtitle Overlay + Master Timeline Composer
# ---------------------------------------------------------------------------


def apply_tactical_hud_and_subtitle(
    in_mp4: str | Path,
    out_mp4: str | Path,
    *,
    hud_tag: str,
    subtitle_cn: str,
    subtitle_en: str,
    letterbox_px: int = 56,
) -> Path:
    """Composite a 2.39:1 cinema letterbox, subtle IMF tactical telemetry, and bilingual subtitles."""
    in_mp4 = Path(in_mp4)
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    ffprobe_bin = str(Path(ffmpeg_path()).with_name("ffprobe"))
    if not Path(ffprobe_bin).exists():
        ffprobe_bin = "ffprobe"
    meta = json.loads(
        subprocess.check_output(
            [
                ffprobe_bin, "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height,r_frame_rate",
                "-of", "json", str(in_mp4),
            ],
            text=True,
        )
    )["streams"][0]
    w, h = int(meta["width"]), int(meta["height"])
    num, den = (int(x) for x in meta["r_frame_rate"].split("/"))
    fps = max(1, round(num / max(1, den)))

    font_cn = _load_font(_CJK_FONT_CANDIDATES, max(16, h // 30))
    font_en = _load_font(_MONO_FONT_CANDIDATES, max(12, h // 48))
    font_hud = _load_font(_MONO_FONT_CANDIDATES, max(11, h // 54))

    frame_bytes = w * h * 3
    dec = subprocess.Popen(
        [
            ffmpeg_path(), "-hide_banner", "-loglevel", "error",
            "-i", str(in_mp4), "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        stdout=subprocess.PIPE,
    )
    enc = subprocess.Popen(
        [
            ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
            "-i", str(in_mp4),
            "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "copy", "-shortest", str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    assert dec.stdout is not None and enc.stdin is not None

    f_idx = 0
    try:
        while True:
            buf = dec.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3)).copy()
            # Cool cinema teal/steel color grade + contrast boost
            arr[:, :, 0] = np.clip(arr[:, :, 0].astype(np.float32) * 0.94, 0, 255).astype(np.uint8)
            arr[:, :, 2] = np.clip(arr[:, :, 2].astype(np.float32) * 1.06 + 4.0, 0, 255).astype(np.uint8)

            # 2.39:1 anamorphic cinema letterbox bars
            if letterbox_px > 0:
                arr[:letterbox_px, :, :] = 0
                arr[h - letterbox_px :, :, :] = 0

            img = Image.fromarray(arr, mode="RGB")
            draw = ImageDraw.Draw(img)

            # Subtle tactical corner brackets & live timecode inside top letterbox
            tc_sec = f_idx / float(fps)
            tc_str = f"REC ●  01:14:{int(tc_sec):02d}:{f_idx % fps:02d}   //   {hud_tag}"
            draw.text((28, 18), tc_str, fill=(90, 215, 240), font=font_hud)
            draw.text((w - 230, 18), "IMF TACTICAL FEED // 24FPS", fill=(235, 78, 68), font=font_hud)

            c_y0 = letterbox_px + 14
            c_y1 = h - letterbox_px - 14
            for cx, sx in ((28, 1), (w - 28, -1)):
                for cy, sy in ((c_y0, 1), (c_y1, -1)):
                    draw.line([(cx, cy), (cx + sx * 18, cy)], fill=(70, 190, 215), width=1)
                    draw.line([(cx, cy), (cx, cy + sy * 18)], fill=(70, 190, 215), width=1)

            # Bilingual subtitles centered at bottom
            if subtitle_cn:
                bbox_cn = draw.textbbox((0, 0), subtitle_cn, font=font_cn)
                cw = bbox_cn[2] - bbox_cn[0]
                draw.text(((w - cw) // 2 + 1, h - letterbox_px - 36 + 1), subtitle_cn, fill=(0, 0, 0), font=font_cn)
                draw.text(((w - cw) // 2, h - letterbox_px - 36), subtitle_cn, fill=(242, 246, 250), font=font_cn)
            if subtitle_en:
                bbox_en = draw.textbbox((0, 0), subtitle_en, font=font_en)
                ew = bbox_en[2] - bbox_en[0]
                draw.text(((w - ew) // 2, h - letterbox_px + 14), subtitle_en, fill=(175, 195, 210), font=font_en)

            enc.stdin.write(img.tobytes())
            f_idx += 1
    finally:
        dec.stdout.close()
        enc.stdin.close()
        dec.wait()
        rc = enc.wait()
        if rc != 0:
            raise MediaError(f"HUD overlay encode failed ({rc})")

    return out_mp4


def assemble_master_movie(
    clips: list[Path],
    out_mp4: str | Path,
    *,
    crossfade_s: float = 0.28,
    score_underlay_volume: float = 0.24,
) -> Path:
    """Splice clips with smooth video xfade + audio acrossfade and mix an underlying 5/4 tactical score."""
    if not clips:
        raise ValueError("assemble_master_movie requires at least one clip")
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    if len(clips) == 1:
        subprocess.run([ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(clips[0]), "-c", "copy", str(out_mp4)], check=True)
        return out_mp4

    ffprobe_bin = str(Path(ffmpeg_path()).with_name("ffprobe"))
    if not Path(ffprobe_bin).exists():
        ffprobe_bin = "ffprobe"

    durations: list[float] = []
    target_w, target_h = 1344, 768
    for idx, c in enumerate(clips):
        meta = json.loads(
            subprocess.check_output(
                [
                    ffprobe_bin, "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=width,height,duration",
                    "-of", "json", str(c),
                ],
                text=True,
            )
        )["streams"][0]
        if idx == 0:
            target_w, target_h = int(meta["width"]), int(meta["height"])
        durations.append(float(meta["duration"]))

    total_dur = sum(durations) - crossfade_s * (len(clips) - 1)

    with tempfile.TemporaryDirectory() as tmp:
        score_wav = Path(tmp) / "master_score.wav"
        synthesize_tactical_score(score_wav, duration_s=total_dur + 0.5, include_pings=False)

        inputs: list[str] = []
        for c in clips:
            inputs += ["-i", str(c)]
        inputs += ["-i", str(score_wav)]
        score_idx = len(clips)

        # Normalize every video & audio input to identical resolution/SAR/FPS and 32kHz stereo before crossfading
        vf_parts: list[str] = []
        af_parts: list[str] = []
        for idx in range(len(clips)):
            vf_parts.append(
                f"[{idx}:v]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
                f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24,format=yuv420p[sv{idx}]"
            )
            af_parts.append(
                f"[{idx}:a]aresample=32000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"apad,atrim=0:{durations[idx]:.4f},asetpts=PTS-STARTPTS[sa{idx}]"
            )
        cur_v = "[sv0]"
        cur_a = "[sa0]"
        acc_offset = durations[0] - crossfade_s

        for i in range(1, len(clips)):
            next_v = f"[v{i}]"
            next_a = f"[a{i}]"
            vf_parts.append(
                f"{cur_v}[sv{i}]xfade=transition=fadeblack:duration={crossfade_s:.3f}:offset={acc_offset:.3f}{next_v}"
            )
            af_parts.append(
                f"{cur_a}[sa{i}]acrossfade=d={crossfade_s:.3f}:c1=tri:c2=tri{next_a}"
            )
            cur_v = next_v
            cur_a = next_a
            if i + 1 < len(clips):
                acc_offset += durations[i] - crossfade_s

        # Mix underlying 5/4 score under the crossfaded diegetic track
        af_parts.append(
            f"[{score_idx}:a]volume={score_underlay_volume:.2f}[sc];"
            f"{cur_a}[sc]amix=inputs=2:duration=first:dropout_transition=0.2[aout]"
        )
        filter_complex = ";".join(vf_parts + af_parts)

        cmd = [
            ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y",
            *inputs,
            "-filter_complex", filter_complex,
            "-map", cur_v, "-map", "[aout]",
            "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "32000", "-ac", "2", "-b:a", "192k",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True)

    return out_mp4


# ---------------------------------------------------------------------------
# 6. End-to-End Mission: Impossible War Short Film Producer
# ---------------------------------------------------------------------------


async def produce_mission_impossible_short(
    settings: Settings,
    out_dir: str | Path = "data/studio_mi",
) -> dict:
    """Produce 'OPERATION: IRON ECLIPSE' combining 3D code-driven briefing + H3 GPU shots + HUD post."""
    work = Path(out_dir)
    work.mkdir(parents=True, exist_ok=True)
    t_t0 = time.perf_counter()

    # Act I: Code-driven 3D wireframe satellite & IMF tactical briefing (4.0s)
    act1_raw = work / "act1_tactical_briefing.mp4"
    render_tactical_briefing_clip(act1_raw, duration_s=4.0, width=1344, height=768, fps=24)
    rep1 = inspect_clip(act1_raw, name="Act1_3D_Briefing", contact_sheet_out=work / "sheet_act1.jpg")

    h3 = build_h3(settings)
    try:
        # Act II: H3 T2VA Live-Action War Espionage Infiltration (2 internal camera cuts via Context-IR!)
        ir_act2 = H3ContextIR(
            beats=[
                TimelineBeat(
                    description=(
                        "Live-action, cinematic, gritty espionage war thriller in the style of Mission Impossible, "
                        "35mm anamorphic lens, cold steel-blue and fiery orange high-contrast lighting. "
                        "A tracking shot at fast speed follows a covert operative in dark tactical night-ops gear "
                        "sprinting across a rain-slicked concrete fortress bridge at night while harsh white searchlights "
                        "sweep across armoured barricades and red tracer rounds streak across the stormy sky."
                    )
                ),
                TimelineBeat(
                    cut_at_s=2.7,
                    description=(
                        "the camera cuts to a tight low-angle medium close-up pushing in with strong camera shake "
                        "as a mortar shell detonates against a sandbag bunker behind him, sending glowing orange sparks "
                        "and rain spray flying past his determined face as he dives behind steel cover."
                    ),
                ),
            ],
            overall_soundscape=(
                "Heavy rain lashing concrete, rapid tactical boots splashing through puddles, distant anti-aircraft "
                "gunfire bursts, sweeping searchlight hum, followed at 2.7 seconds by a thunderous bass-heavy explosion, "
                "whistling shrapnel, and scattering debris."
            ),
            non_diegetic_music=(
                "High-tension Hollywood espionage orchestral percussion in 5/4 rhythm with urgent staccato low brass "
                "and pulsing synth sub-bass building sharply toward the explosion."
            ),
        )
        prompt2 = ir_act2.compile(mode="t2v", duration_s=5.0)
        tid2 = await h3.create(ShotPlan(prompt=prompt2, mode="t2v", duration=5, resolution="768P", ratio="16:9"))
        info2 = await h3.wait(tid2)
        act2_h3 = await h3.download(info2.url, work / "act2_h3_raw.mp4")
        act2_last_frame = extract_last_frame(act2_h3, work / "act2_last.jpg")
        rep2 = inspect_clip(act2_h3, name="Act2_H3_Infiltration", contact_sheet_out=work / "sheet_act2.jpg")

        # Act III: H3 I2VA Seamless First-Frame Continuation -> Bridge Breach & Extraction Escape
        ir_act3 = H3ContextIR(
            beats=[
                TimelineBeat(
                    description=(
                        "Live-action, cinematic espionage war thriller continuing directly from the rain-drenched "
                        "fortress bridge explosion. From behind the smoking steel barricade, the covert operative "
                        "triggers a tactical detonator in his gloved hand and sprints forward as the camera tracks "
                        "alongside him with slight handheld shake; secondary fuel barrels erupt in a towering fireball "
                        "behind him, silhouetting him in dramatic orange light as a black extraction helicopter banks "
                        "low into view through the smoke and rain ahead."
                    )
                ),
            ],
            overall_soundscape=(
                "Sharp electronic detonator click, roaring secondary fuel explosion echoing across the canyon, "
                "crackling fire, heavy rain, and the approaching rhythmic thump of heavy helicopter rotor blades "
                "cutting through wind."
            ),
            non_diegetic_music=(
                "Driving espionage action climax with pounding timpani, urgent brass swells, and fast rhythmic strings."
            ),
        )
        prompt3 = ir_act3.compile(mode="i2v", duration_s=5.0)
        tid3 = await h3.create(
            ShotPlan(
                prompt=prompt3,
                mode="i2v",
                first_frame=str(act2_last_frame),
                duration=5,
                resolution="768P",
                ratio="16:9",
            )
        )
        info3 = await h3.wait(tid3)
        act3_h3 = await h3.download(info3.url, work / "act3_h3_raw.mp4")
        rep3 = inspect_clip(
            act3_h3,
            name="Act3_H3_Extraction",
            contact_sheet_out=work / "sheet_act3.jpg",
            anchor_first_frame=act2_last_frame,
        )
    finally:
        await h3.aclose()

    # Code-driven HUD + Cinema Letterbox + Bilingual Subtitles post-processing on H3 shots
    act2_graded = apply_tactical_hud_and_subtitle(
        act2_h3,
        work / "act2_graded.mp4",
        hud_tag="SECTOR 07 // INFILTRATION",
        subtitle_cn="警报触发——突破防空火网，向大桥核心掩体推进！",
        subtitle_en="ALERT TRIGGERED — BREACH THE FLAK PERIMETER, ADVANCE TO BRIDGE COVER!",
    )
    act3_graded = apply_tactical_hud_and_subtitle(
        act3_h3,
        work / "act3_graded.mp4",
        hud_tag="OBJECTIVE DETONATED // EXTRACTION",
        subtitle_cn="起爆完成，撤离直升机已抵达接应点！",
        subtitle_en="CHARGES DETONATED. EXTRACTION CHOPPER ON STATION — GO!",
    )

    # Master assembly with video fadeblack + audio acrossfade + underlying 5/4 score glue
    master_mp4 = assemble_master_movie(
        [act1_raw, act2_graded, act3_graded],
        work / "mission_iron_eclipse.mp4",
        crossfade_s=0.25,
        score_underlay_volume=0.22,
    )
    rep_master = inspect_clip(master_mp4, name="Master_Film", contact_sheet_out=work / "sheet_master.jpg")

    report = {
        "title": "OPERATION: IRON ECLIPSE (绝密行动：铁蚀)",
        "total_production_seconds": round(time.perf_counter() - t_t0, 2),
        "master_movie": str(master_mp4.resolve()),
        "shots": [asdict(rep1), asdict(rep2), asdict(rep3)],
        "master_report": asdict(rep_master),
        "prompts": {"act2_t2va": prompt2, "act3_i2va": prompt3},
    }
    report_path = work / "production_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


async def produce_mission_impossible_extended(
    settings: Settings,
    out_dir: str | Path = "data/studio_mi_extended",
    reuse_bridge_dir: str | Path | None = None,
) -> dict:
    """Produce a ~41-second 9-Act Extended Director's Cut ('OPERATION: IRON ECLIPSE — DIRECTOR'S CUT').

    Story Arc (9 Acts):
      - Act 1 (3.8s, 3D Wireframe HUD): Phase I Satellite Recon & Bunker Target Lock
      - Act 2 (5.2s, H3 T2VA, 2 cuts): Night-rain tactical motorcycle chase breaching outer perimeter
      - Act 3 (5.2s, H3 T2VA, 2 cuts): Ceiling cable drop above red laser grid into subterranean warhead server vault
      - Act 4 (5.2s, H3 I2VA <- Act 3): Vault alarm firefight, shattering glass server racks & arming C4 on reactor pillar
      - Act 5 (5.2s, H3 T2VA): Strobing red-light concrete stairwell close-quarters combat & rooftop blast-door breach
      - Act 6 (3.2s, 3D Wireframe HUD): Phase III Detonation Countdown & Exfil Chopper Telemetry
      - Act 7 (5.2s, H3 T2VA, 2 cuts): Rain-drenched fortress bridge sprint under searchlights & mortar explosion
      - Act 8 (5.2s, H3 I2VA <- Act 7): Tactical detonator click, twin fuel fireballs & sprint toward Black Hawk
      - Act 9 (5.2s, H3 I2VA <- Act 8): Leap onto hovering helicopter skid as fortress bridge explodes below
    """
    import shutil

    work = Path(out_dir)
    work.mkdir(parents=True, exist_ok=True)
    t_t0 = time.perf_counter()

    # --- Act 1: Code-driven 3D Recon Briefing (Phase I) ---
    act1_mp4 = work / "ext_act1_recon.mp4"
    render_tactical_briefing_clip(
        act1_mp4,
        duration_s=3.8,
        width=1344,
        height=768,
        fps=24,
        operation_code="OPERATION: IRON ECLIPSE // PHASE I",
        operation_cn="绝密行动：铁蚀 // 阶段一：外围突防与地下核控库潜入",
        target_coords="46.5547° N, 15.6459° E  |  BUNKER VAULT B-04",
    )
    rep1 = inspect_clip(act1_mp4, name="Act1_3D_Recon", contact_sheet_out=work / "sheet_ext_act1.jpg")

    # --- Act 6: Code-driven 3D Exfil Countdown Interstitial (Phase III) ---
    act6_mp4 = work / "ext_act6_countdown.mp4"
    render_tactical_briefing_clip(
        act6_mp4,
        duration_s=3.2,
        width=1344,
        height=768,
        fps=24,
        operation_code="ALERT // C4 ARMED — BRIDGE EXFIL",
        operation_cn="倒计时引爆已激活 // 撤离黑鹰直升机正在切入大桥接应点",
        target_coords="EXFIL VECTOR 07  |  T-MINUS DETONATION IMMINENT",
    )
    rep6 = inspect_clip(act6_mp4, name="Act6_3D_Countdown", contact_sheet_out=work / "sheet_ext_act6.jpg")

    prompts_used: dict[str, str] = {}
    shot_reports: list[ShotQualityReport] = [rep1]

    h3 = build_h3(settings)
    try:
        # --- Act 2: Night-Rain Tactical Motorcycle Perimeter Breach (T2VA, 2 cuts) ---
        ir_act2 = H3ContextIR(
            beats=[
                TimelineBeat(
                    description=(
                        "Live-action, cinematic, gritty espionage war thriller in the style of Mission Impossible, "
                        "35mm anamorphic lens, cold steel-blue and fiery orange lighting. A low-angle high-speed tracking "
                        "shot follows a covert operative in black tactical rain gear riding a matte-black military "
                        "motorcycle at full throttle down a rain-soaked mountain fortress road at night, weaving past "
                        "burning armoured vehicles while red tracer rounds streak overhead."
                    )
                ),
                TimelineBeat(
                    cut_at_s=2.6,
                    description=(
                        "the camera cuts to a tight dynamic side tracking shot with rain spray hitting the lens as the "
                        "operative slides the motorcycle sideways through a concrete checkpoint barrier in a shower of "
                        "sparks, aiming a suppressed pistol toward a guard tower searchlight as it shatters."
                    ),
                ),
            ],
            overall_soundscape=(
                "Roaring high-RPM motorcycle engine echoing in pouring rain, tires hydroplaning across wet asphalt, "
                "distant anti-aircraft gunfire, screeching tire skid at 2.6 seconds, metallic crash of checkpoint barrier, "
                "sharp suppressed gunshots, and shattering searchlight glass."
            ),
            non_diegetic_music=(
                "Urgent 5/4 Hollywood espionage percussion ostinato with driving low strings and brass stabs."
            ),
        )
        p2_str = ir_act2.compile(mode="t2v", duration_s=5.0)
        prompts_used["act2_motorcycle_t2va"] = p2_str
        tid = await h3.create(ShotPlan(prompt=p2_str, mode="t2v", duration=5, resolution="768P", ratio="16:9"))
        info = await h3.wait(tid)
        act2_raw = await h3.download(info.url, work / "ext_act2_raw.mp4")
        shot_reports.append(inspect_clip(act2_raw, name="Act2_Motorcycle_Breach", contact_sheet_out=work / "sheet_ext_act2.jpg"))

        # --- Act 3: Subterranean Server Vault Cable Drop Over Laser Grid (T2VA, 2 cuts) ---
        ir_act3 = H3ContextIR(
            beats=[
                TimelineBeat(
                    description=(
                        "Live-action, cinematic espionage heist thriller inside a vast subterranean military server vault "
                        "lit by cold cyan server racks and razor-thin red security laser beams crisscrossing the dark floor. "
                        "A smooth vertical crane shot follows the covert operative in black tactical harness descending "
                        "silently upside-down on a steel cable from an overhead ventilation shaft, stopping inches above "
                        "the glowing red laser grid."
                    )
                ),
                TimelineBeat(
                    cut_at_s=2.7,
                    description=(
                        "the camera cuts to a tense close-up as the suspended operative reaches down with steady gloved "
                        "hands and inserts a glowing metallic encrypted decryptor drive into the central warhead mainframe "
                        "terminal, causing the console status lights to flash bright amber."
                    ),
                ),
            ],
            overall_soundscape=(
                "Low subterranean server room cooling hum, taut steel cable winch clicking softly, faint electronic buzz "
                "of security lasers, followed at 2.7 seconds by a crisp USB hardware insertion click and rapid high-tech "
                "computer data decryption beeps."
            ),
            non_diegetic_music=(
                "Suspenseful minimalist espionage pulsing synth bass and muted pizzicato strings in 5/4 time."
            ),
        )
        p3_str = ir_act3.compile(mode="t2v", duration_s=5.0)
        prompts_used["act3_vault_drop_t2va"] = p3_str
        tid = await h3.create(ShotPlan(prompt=p3_str, mode="t2v", duration=5, resolution="768P", ratio="16:9"))
        info = await h3.wait(tid)
        act3_raw = await h3.download(info.url, work / "ext_act3_raw.mp4")
        act3_last = extract_last_frame(act3_raw, work / "ext_act3_last.jpg")
        shot_reports.append(inspect_clip(act3_raw, name="Act3_Vault_Drop", contact_sheet_out=work / "sheet_ext_act3.jpg"))

        # --- Act 4: Vault Alarm Firefight & Arming C4 (I2VA seamless continuation from Act 3) ---
        ir_act4 = H3ContextIR(
            beats=[
                TimelineBeat(
                    description=(
                        "Live-action, cinematic espionage action thriller continuing directly inside the subterranean "
                        "server vault as crimson emergency strobe lights erupt across the room. The operative yanks the "
                        "decrypted drive free, drops into a crouch behind the steel mainframe console as enemy guards "
                        "fire rounds that shatter glass server cabinets in showers of white sparks, and slams a magnetic "
                        "C4 explosive pack with a blinking red LED timer onto the central reactor column."
                    )
                ),
            ],
            overall_soundscape=(
                "Blaring submarine-style security klaxon alarm, bursts of automatic rifle fire, shattering tempered glass "
                "and sparking electronics, heavy metallic thud of magnetic C4 charge locking onto steel, and rapid "
                "high-pitched electronic timer arming beeps."
            ),
            non_diegetic_music=(
                "Explosive espionage brass hits and accelerating snare percussion driving the firefight."
            ),
        )
        p4_str = ir_act4.compile(mode="i2v", duration_s=5.0)
        prompts_used["act4_vault_c4_i2va"] = p4_str
        tid = await h3.create(
            ShotPlan(prompt=p4_str, mode="i2v", first_frame=str(act3_last), duration=5, resolution="768P", ratio="16:9")
        )
        info = await h3.wait(tid)
        act4_raw = await h3.download(info.url, work / "ext_act4_raw.mp4")
        shot_reports.append(
            inspect_clip(
                act4_raw,
                name="Act4_Vault_C4",
                contact_sheet_out=work / "sheet_ext_act4.jpg",
                anchor_first_frame=act3_last,
            )
        )

        # --- Act 5: Strobing Red Corridor Close-Quarters Combat & Blast Door Escape (T2VA) ---
        ir_act5 = H3ContextIR(
            beats=[
                TimelineBeat(
                    description=(
                        "Live-action, visceral espionage action thriller in a narrow concrete bunker corridor bathed in "
                        "strobing red emergency lights and steam. Handheld kinetic camera follows the covert operative "
                        "disarming an armoured sentry with a lightning-fast Krav Maga forearm block and knee strike, "
                        "slamming him against the concrete wall before kicking open the heavy steel exterior blast door "
                        "into the blinding searchlights and pouring night rain outside."
                    )
                ),
            ],
            overall_soundscape=(
                "Echoing alarm siren in concrete corridor, sharp fabric rustle, heavy martial arts bone-crunching impacts, "
                "clatter of dropped rifle on concrete, and a booming hydraulic clang as the steel blast door bursts open "
                "into roaring night wind and rain."
            ),
            non_diegetic_music=(
                "Aggressive taut percussion and staccato low brass building toward the outdoor bridge escape."
            ),
        )
        p5_str = ir_act5.compile(mode="t2v", duration_s=5.0)
        prompts_used["act5_corridor_cqc_t2va"] = p5_str
        tid = await h3.create(ShotPlan(prompt=p5_str, mode="t2v", duration=5, resolution="768P", ratio="16:9"))
        info = await h3.wait(tid)
        act5_raw = await h3.download(info.url, work / "ext_act5_raw.mp4")
        shot_reports.append(inspect_clip(act5_raw, name="Act5_Corridor_CQC", contact_sheet_out=work / "sheet_ext_act5.jpg"))
        shot_reports.append(rep6)

        # --- Acts 7 & 8: Fortress Bridge Assault & Detonation Sprint (reuse verified cache if present, else generate) ---
        reuse_dir = Path(reuse_bridge_dir) if reuse_bridge_dir else None
        cached_a7 = reuse_dir / "act2_h3_raw.mp4" if reuse_dir else None
        cached_a8 = reuse_dir / "act3_h3_raw.mp4" if reuse_dir else None

        act7_raw = work / "ext_act7_raw.mp4"
        act8_raw = work / "ext_act8_raw.mp4"

        if cached_a7 and cached_a7.exists() and cached_a8 and cached_a8.exists():
            shutil.copy2(cached_a7, act7_raw)
            shutil.copy2(cached_a8, act8_raw)
        else:
            ir_act7 = H3ContextIR(
                beats=[
                    TimelineBeat(
                        description=(
                            "Live-action, cinematic, gritty espionage war thriller in the style of Mission Impossible, "
                            "35mm anamorphic lens, cold steel-blue and fiery orange high-contrast lighting. "
                            "A tracking shot at fast speed follows a covert operative in dark tactical night-ops gear "
                            "sprinting across a rain-slicked concrete fortress bridge at night while harsh white searchlights "
                            "sweep across armoured barricades and red tracer rounds streak across the stormy sky."
                        )
                    ),
                    TimelineBeat(
                        cut_at_s=2.7,
                        description=(
                            "the camera cuts to a tight low-angle medium close-up pushing in with strong camera shake "
                            "as a mortar shell detonates against a sandbag bunker behind him, sending glowing orange sparks "
                            "and rain spray flying past his determined face as he dives behind steel cover."
                        ),
                    ),
                ],
                overall_soundscape=(
                    "Heavy rain lashing concrete, rapid tactical boots splashing through puddles, distant anti-aircraft "
                    "gunfire bursts, followed at 2.7 seconds by a thunderous explosion and scattering debris."
                ),
                non_diegetic_music="High-tension 5/4 espionage percussion building sharply toward the explosion.",
            )
            p7_str = ir_act7.compile(mode="t2v", duration_s=5.0)
            prompts_used["act7_bridge_t2va"] = p7_str
            tid = await h3.create(ShotPlan(prompt=p7_str, mode="t2v", duration=5, resolution="768P", ratio="16:9"))
            info = await h3.wait(tid)
            await h3.download(info.url, act7_raw)

            a7_last_tmp = extract_last_frame(act7_raw, work / "ext_act7_last.jpg")
            ir_act8 = H3ContextIR(
                beats=[
                    TimelineBeat(
                        description=(
                            "Live-action, cinematic espionage war thriller continuing directly from the rain-drenched "
                            "fortress bridge explosion. From behind the smoking steel barricade, the covert operative "
                            "triggers a tactical detonator in his gloved hand and sprints forward as secondary fuel barrels "
                            "erupt in a towering fireball behind him and a black extraction helicopter banks low into view ahead."
                        )
                    )
                ],
                overall_soundscape=(
                    "Sharp electronic detonator click, roaring secondary fuel explosion, heavy rain, and approaching "
                    "helicopter rotor blades."
                ),
                non_diegetic_music="Driving espionage action climax with pounding timpani and urgent brass swells.",
            )
            p8_str = ir_act8.compile(mode="i2v", duration_s=5.0)
            prompts_used["act8_detonation_i2va"] = p8_str
            tid = await h3.create(
                ShotPlan(prompt=p8_str, mode="i2v", first_frame=str(a7_last_tmp), duration=5, resolution="768P", ratio="16:9")
            )
            info = await h3.wait(tid)
            await h3.download(info.url, act8_raw)

        act7_last = extract_last_frame(act7_raw, work / "ext_act7_last.jpg")
        act8_last = extract_last_frame(act8_raw, work / "ext_act8_last.jpg")
        shot_reports.append(inspect_clip(act7_raw, name="Act7_Bridge_Assault", contact_sheet_out=work / "sheet_ext_act7.jpg"))
        shot_reports.append(
            inspect_clip(
                act8_raw,
                name="Act8_Bridge_Detonation",
                contact_sheet_out=work / "sheet_ext_act8.jpg",
                anchor_first_frame=act7_last,
            )
        )

        # --- Act 9: Helicopter Skid Leap & Total Fortress Bridge Collapse Explosion (I2VA <- Act 8) ---
        ir_act9 = H3ContextIR(
            beats=[
                TimelineBeat(
                    description=(
                        "Live-action, epic cinematic espionage war finale continuing directly on the burning rain-swept "
                        "fortress bridge as the black extraction helicopter hovers just above the wet concrete ahead. "
                        "The sprinting operative leaps upward and grabs onto the helicopter's landing skid as the camera "
                        "tilts up dynamically; beneath the rising helicopter, the entire concrete fortress bridge erupts "
                        "in a colossal chain-reaction fireball lighting up the stormy night clouds as the chopper banks away."
                    )
                ),
            ],
            overall_soundscape=(
                "Deafening helicopter rotor wash whipping rain spray, metallic clang of gloved hands gripping landing skid, "
                "followed by an earth-shattering deep subterranean and bridge chain-reaction explosion roaring below as "
                "turbine engines climb into the storm."
            ),
            non_diegetic_music=(
                "Triumphant full orchestral Mission Impossible style brass fanfare climax resolving over thunderous timpani."
            ),
        )
        p9_str = ir_act9.compile(mode="i2v", duration_s=5.0)
        prompts_used["act9_chopper_exfil_i2va"] = p9_str
        tid = await h3.create(
            ShotPlan(prompt=p9_str, mode="i2v", first_frame=str(act8_last), duration=5, resolution="768P", ratio="16:9")
        )
        info = await h3.wait(tid)
        act9_raw = await h3.download(info.url, work / "ext_act9_raw.mp4")
        shot_reports.append(
            inspect_clip(
                act9_raw,
                name="Act9_Helicopter_Exfil",
                contact_sheet_out=work / "sheet_ext_act9.jpg",
                anchor_first_frame=act8_last,
            )
        )
    finally:
        await h3.aclose()

    # Apply 2.39:1 cinema grade, IMF HUD & bilingual Chinese/English subtitles across all 7 live-action acts
    graded_specs = [
        (act2_raw, "ext_act2_graded.mp4", "PERIMETER BREACH // MOTORCYCLE ASSAULT", "“鹰眼”骑乘战术摩托突破外围防线，击碎哨塔探照灯！", "HAWKEYE BREACHING OUTER PERIMETER — TAKING OUT SEARCHLIGHT TOWER!"),
        (act3_raw, "ext_act3_graded.mp4", "VAULT B-04 // LASER GRID INFILTRATION", "悬索潜入地下核控机房——避开激光网，注入“铁蚀”解密器！", "DESCENDING ABOVE LASER GRID — INJECTING IRON ECLIPSE DECRYPTOR!"),
        (act4_raw, "ext_act4_graded.mp4", "VAULT COMPROMISED // C4 ARMED", "密钥到手！警卫强攻机房，已在主反应柱装设 C4 炸药！", "CIPHER SECURED! HOSTILES IN VAULT — MAGNETIC C4 ARMED ON CORE!"),
        (act5_raw, "ext_act5_graded.mp4", "CORRIDOR CQC // BLAST DOOR ESCAPE", "近身格斗肃清地下走廊——踹开防爆门冲向大桥撤离区！", "CORRIDOR SENTRY NEUTRALIZED — BREACHING BLAST DOOR TO BRIDGE!"),
        (act7_raw, "ext_act7_graded.mp4", "SECTOR 07 // FLAK & MORTAR BARRAGE", "防空火网全面封锁大桥——迫击炮来袭，依托沙袋掩体！", "BRIDGE UNDER HEAVY FLAK & MORTAR FIRE — TAKE COVER BEHIND BUNKER!"),
        (act8_raw, "ext_act8_graded.mp4", "CHARGES DETONATED // CHOPPER ON STATION", "引信起爆！燃料库连环殉爆，向桥头黑鹰直升机全力冲刺！", "CHARGES DETONATED! SPRINT THROUGH THE FIREBALL TO EXTRACTION CHOPPER!"),
        (act9_raw, "ext_act9_graded.mp4", "EXFIL COMPLETE // FORTRESS DESTROYED", "飞身抓住直升机起落架升空！要塞大桥彻底炸毁，任务完成。", "AGENT ABOARD HELICOPTER SKID! FORTRESS BRIDGE DESTROYED — MISSION COMPLETE."),
    ]
    graded_map: dict[str, Path] = {}
    for raw_p, out_name, h_tag, sub_cn, sub_en in graded_specs:
        graded_map[out_name] = apply_tactical_hud_and_subtitle(
            raw_p,
            work / out_name,
            hud_tag=h_tag,
            subtitle_cn=sub_cn,
            subtitle_en=sub_en,
        )

    timeline_clips = [
        act1_mp4,
        graded_map["ext_act2_graded.mp4"],
        graded_map["ext_act3_graded.mp4"],
        graded_map["ext_act4_graded.mp4"],
        graded_map["ext_act5_graded.mp4"],
        act6_mp4,
        graded_map["ext_act7_graded.mp4"],
        graded_map["ext_act8_graded.mp4"],
        graded_map["ext_act9_graded.mp4"],
    ]

    master_mp4 = assemble_master_movie(
        timeline_clips,
        work / "mission_iron_eclipse_extended.mp4",
        crossfade_s=0.22,
        score_underlay_volume=0.20,
    )
    rep_master = inspect_clip(master_mp4, name="Extended_Master_Film", contact_sheet_out=work / "sheet_ext_master.jpg")

    report = {
        "title": "OPERATION: IRON ECLIPSE — DIRECTOR'S CUT (绝密行动：铁蚀 · 9幕导演加长版)",
        "total_production_seconds": round(time.perf_counter() - t_t0, 2),
        "master_movie": str(master_mp4.resolve()),
        "shots": [asdict(r) for r in shot_reports],
        "master_report": asdict(rep_master),
        "prompts": prompts_used,
    }
    (work / "production_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Produce the Astra + H3 Mission Impossible war short film")
    parser.add_argument("--out-dir", default="data/studio_mi", help="Output directory for clips, sheets, and master film")
    parser.add_argument("--provider", choices=["omni", "minimax", "sand", "mock"], default=None)
    parser.add_argument("--extended", action="store_true", help="Produce the ~41s 9-act Extended Director's Cut")
    parser.add_argument("--reuse-bridge-dir", default=None, help="Optional dir with cached act2_h3_raw.mp4 & act3_h3_raw.mp4")
    args = parser.parse_args()

    settings = Settings.from_env()
    if args.provider:
        settings.h3_provider = args.provider
    if args.extended:
        report = asyncio.run(
            produce_mission_impossible_extended(
                settings,
                out_dir=args.out_dir,
                reuse_bridge_dir=args.reuse_bridge_dir,
            )
        )
    else:
        report = asyncio.run(produce_mission_impossible_short(settings, out_dir=args.out_dir))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
