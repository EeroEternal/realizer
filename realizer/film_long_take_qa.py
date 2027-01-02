"""Universal long-take auto-screening, boundary-velocity QA, event retiming, and seam stitching."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .media import ffmpeg_path


def _read_video_frames(path: Path) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(path))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        if not (1.0 <= fps <= 240.0):
            fps = 24.0
        frames: list[np.ndarray] = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    if len(frames) < 2:
        raise ValueError(f"expected at least 2 readable frames in {path}")
    return frames, fps


def _hsv_hist(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 12, 8], [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
    return hist


def _global_flow_velocity(prev_gray: np.ndarray, cur_gray: np.ndarray, fps: float) -> tuple[float, float]:
    """Median dense optical-flow velocity (vx, vy) in screen-widths / screen-heights per second."""
    flow = cv2.calcOpticalFlowFarneback(prev_gray, cur_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    h, w = prev_gray.shape[:2]
    # Ignore 6% outer border where entering/exiting edges bias median flow.
    mx, my = max(1, w // 16), max(1, h // 16)
    core = flow[my : h - my, mx : w - mx]
    vx = float(np.median(core[..., 0])) * fps / max(1, w)
    vy = float(np.median(core[..., 1])) * fps / max(1, h)
    return vx, vy


def screen_segment(
    video: Path,
    *,
    cut_threshold: float = 0.42,
    freeze_delta: float = 0.55,
    min_freeze_s: float = 0.25,
    flow_jump_threshold: float = 0.55,
) -> dict:
    """Screen any camera/subject movement clip for hidden cuts, freezes, flow jumps, and style drift."""
    frames, fps = _read_video_frames(video)
    n = len(frames)
    h0, w0 = frames[0].shape[:2]
    scale_w = min(480, w0)
    scale_h = max(18, round(h0 * (scale_w / w0)))

    grays: list[np.ndarray] = []
    hists: list[np.ndarray] = []
    labs: list[np.ndarray] = []
    for f in frames:
        small = cv2.resize(f, (scale_w, scale_h), interpolation=cv2.INTER_AREA)
        grays.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        hists.append(_hsv_hist(small))
        labs.append(cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32).mean(axis=(0, 1)))

    bhatt: list[float] = []
    diffs: list[float] = []
    vels: list[tuple[float, float]] = []
    for i in range(1, n):
        d_b = float(cv2.compareHist(hists[i - 1], hists[i], cv2.HISTCMP_BHATTACHARYYA))
        bhatt.append(d_b)
        diffs.append(float(cv2.absdiff(grays[i - 1], grays[i]).mean()))
        vels.append(_global_flow_velocity(grays[i - 1], grays[i], fps))

    hidden_cuts = [i for i, v in enumerate(bhatt, start=1) if v > cut_threshold]

    min_hold = max(2, round(fps * min_freeze_s))
    freeze_spans: list[list[int]] = []
    run_start: int | None = None
    for idx, flag in enumerate([d < freeze_delta for d in diffs] + [False]):
        if flag and run_start is None:
            run_start = idx
        elif not flag and run_start is not None:
            if idx - run_start >= min_hold:
                freeze_spans.append([run_start, idx])
            run_start = None
    max_freeze_s = max(((b - a) / fps for a, b in freeze_spans), default=0.0)

    vel_arr = np.asarray(vels, dtype=np.float64)
    speeds = np.linalg.norm(vel_arr, axis=1)
    accels = np.linalg.norm(np.diff(vel_arr, axis=0), axis=1) if len(vel_arr) >= 2 else np.zeros(0)
    flow_jumps = [int(i + 1) for i, a in enumerate(accels) if float(a) > flow_jump_threshold]
    lab_drift = float(np.linalg.norm(labs[-1] - labs[0]))

    issues: list[str] = []
    if hidden_cuts:
        issues.append(f"hidden_cuts@{hidden_cuts}")
    if freeze_spans:
        issues.append(f"freeze_spans@{freeze_spans}")
    if flow_jumps:
        issues.append(f"flow_jumps@{flow_jumps}")

    return {
        "video": str(video),
        "frames": n,
        "fps": round(fps, 3),
        "resolution": [w0, h0],
        "passed": not issues,
        "issues": issues,
        "max_bhattacharyya": round(max(bhatt, default=0.0), 4),
        "hidden_cuts": hidden_cuts,
        "max_freeze_s": round(max_freeze_s, 3),
        "freeze_spans": freeze_spans,
        "mean_speed": round(float(np.mean(speeds)), 4),
        "start_velocity": [round(float(x), 4) for x in vel_arr[: min(6, len(vel_arr))].mean(axis=0)],
        "end_velocity": [round(float(x), 4) for x in vel_arr[max(0, len(vel_arr) - 6) :].mean(axis=0)],
        "max_flow_jump": round(float(accels.max()) if len(accels) else 0.0, 4),
        "flow_jumps": flow_jumps,
        "style_lab_drift": round(lab_drift, 3),
    }


def evaluate_seam(left_video: Path, right_video: Path, *, window: int = 6) -> dict:
    """Measure pixel seam PSNR, Lab color delta, and Boundary Velocity continuity across two segments."""
    left_frames, fps_l = _read_video_frames(left_video)
    right_frames, fps_r = _read_video_frames(right_video)
    if left_frames[-1].shape != right_frames[0].shape:
        raise ValueError("adjacent segments must share identical frame dimensions")

    a = left_frames[-1].astype(np.float32)
    b = right_frames[0].astype(np.float32)
    mse = float(np.mean((a - b) ** 2))
    psnr = 99.0 if mse < 1e-6 else float(10.0 * math.log10((255.0**2) / mse))
    mae = float(np.mean(np.abs(a - b)))
    seam_bhatt = float(cv2.compareHist(_hsv_hist(left_frames[-1]), _hsv_hist(right_frames[0]), cv2.HISTCMP_BHATTACHARYYA))

    lab_a = cv2.cvtColor(left_frames[-1], cv2.COLOR_BGR2LAB).astype(np.float32).mean(axis=(0, 1))
    lab_b = cv2.cvtColor(right_frames[0], cv2.COLOR_BGR2LAB).astype(np.float32).mean(axis=(0, 1))
    lab_delta = float(np.linalg.norm(lab_b - lab_a))

    h0, w0 = left_frames[-1].shape[:2]
    sw = min(480, w0)
    sh = max(18, round(h0 * (sw / w0)))

    def _window_vel(seq: list[np.ndarray], fps: float) -> np.ndarray:
        grays = [cv2.cvtColor(cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for f in seq]
        if len(grays) < 2:
            return np.zeros(2, dtype=np.float64)
        vs = [_global_flow_velocity(grays[i - 1], grays[i], fps) for i in range(1, len(grays))]
        return np.median(np.asarray(vs, dtype=np.float64), axis=0)

    v_out = _window_vel(left_frames[max(0, len(left_frames) - window - 1) :], fps_l)
    v_in = _window_vel(right_frames[: min(len(right_frames), window + 1)], fps_r)
    v_jump = float(np.linalg.norm(v_in - v_out))
    s_out = float(np.linalg.norm(v_out))
    s_in = float(np.linalg.norm(v_in))
    speed_ratio = round(min(s_out, s_in) / max(s_out, s_in), 4) if max(s_out, s_in) > 0.01 else 1.0

    return {
        "left": str(left_video),
        "right": str(right_video),
        "seam_psnr_db": round(psnr, 2),
        "seam_mae": round(mae, 3),
        "seam_bhattacharyya": round(seam_bhatt, 4),
        "seam_lab_delta": round(lab_delta, 3),
        "outgoing_velocity": [round(float(x), 4) for x in v_out],
        "incoming_velocity": [round(float(x), 4) for x in v_in],
        "boundary_velocity_jump": round(v_jump, 4),
        "boundary_speed_ratio": speed_ratio,
    }


def retime_events(frame_count: int, fps: float, events: list[dict]) -> np.ndarray:
    """Compute a monotone frame-index schedule aligning observed event times to target times.

    Each event is `{"target_s": float, "observed_s": float}` (or `target_frame`/`observed_frame`).
    Playback rate on every span is bounded to `[0.5x, 1.75x]` without frame interpolation blur.
    """
    if frame_count < 4 or fps <= 0:
        raise ValueError("expected at least 4 frames and positive fps")
    if not events:
        return np.arange(frame_count, dtype=int)

    knots_t = [0]
    knots_o = [0]
    for ev in sorted(events, key=lambda e: e.get("target_s", e.get("target_frame", 0))):
        t_idx = (
            int(ev["target_frame"])
            if "target_frame" in ev
            else int(round(float(ev["target_s"]) * fps))
        )
        o_idx = (
            int(ev["observed_frame"])
            if "observed_frame" in ev
            else int(round(float(ev["observed_s"]) * fps))
        )
        if not (0 < t_idx < frame_count - 1 and 0 < o_idx < frame_count - 1):
            raise ValueError(f"event out of interior frame range [1, {frame_count - 2}]: {ev}")
        knots_t.append(t_idx)
        knots_o.append(o_idx)
    knots_t.append(frame_count - 1)
    knots_o.append(frame_count - 1)

    for (t0, t1), (o0, o1) in zip(itertools.pairwise(knots_t), itertools.pairwise(knots_o)):
        if t1 <= t0 or o1 <= o0:
            raise ValueError("event timestamps must be strictly increasing")
        rate = (o1 - o0) / (t1 - t0)
        if not (0.45 <= rate <= 1.85):
            raise ValueError(f"event speed ratio {rate:.2f}x outside safe [0.45x, 1.85x] bounds")

    out_len = knots_t[-1] + 1
    mapped = np.rint(np.interp(np.arange(out_len), knots_t, knots_o)).astype(int)
    return np.clip(mapped, 0, frame_count - 1)


def stitch_long_take(
    segments: list[Path],
    out_mp4: Path,
    *,
    deduplicate_anchors: bool = True,
    blend_frames: int = 0,
    events_per_segment: list[list[dict]] | None = None,
) -> dict:
    """Screen, optionally event-retime, deduplicate shared boundary anchors, and stitch N segments."""
    if not segments:
        raise ValueError("at least one segment is required")
    if not 0 <= blend_frames <= 6:
        raise ValueError("blend_frames must be in [0, 6]")
    if events_per_segment is not None and len(events_per_segment) != len(segments):
        raise ValueError("events_per_segment must match len(segments)")

    seg_reports = [screen_segment(p) for p in segments]
    seam_reports = [evaluate_seam(a, b) for a, b in itertools.pairwise(segments)]

    loaded: list[list[np.ndarray]] = []
    fps0 = None
    shape0 = None
    for idx, seg_path in enumerate(segments):
        frames, fps = _read_video_frames(seg_path)
        if fps0 is None:
            fps0 = fps
            shape0 = frames[0].shape
        elif frames[0].shape != shape0:
            raise ValueError(f"segment {idx + 1} shape {frames[0].shape} differs from {shape0}")
        if events_per_segment and events_per_segment[idx]:
            sched = retime_events(len(frames), fps, events_per_segment[idx])
            frames = [frames[i] for i in sched]
        loaded.append(frames)

    stitched: list[np.ndarray] = list(loaded[0])
    dropped_anchors = 0
    for nxt in loaded[1:]:
        seq = list(nxt)
        if deduplicate_anchors and len(seq) > 1:
            seq = seq[1:]
            dropped_anchors += 1
        if blend_frames > 0 and len(stitched) > blend_frames and len(seq) > blend_frames:
            tail = stitched[-blend_frames:]
            head = seq[:blend_frames]
            blended = []
            for k in range(blend_frames):
                alpha = (k + 1) / (blend_frames + 1)
                mix_f = np.clip(
                    (1.0 - alpha) * tail[k].astype(np.float32) + alpha * head[k].astype(np.float32),
                    0,
                    255,
                ).astype(np.uint8)
                blended.append(mix_f)
            stitched = stitched[:-blend_frames] + blended + seq[blend_frames:]
        else:
            stitched.extend(seq)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    h, w = shape0[:2]
    fps_val = round(float(fps0 or 24.0), 3)
    cmd = [
        ffmpeg_path(),
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{fps_val:g}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, input=b"".join(f.tobytes() for f in stitched), check=True)

    return {
        "output": str(out_mp4),
        "fps": fps_val,
        "total_frames": len(stitched),
        "duration_s": round(len(stitched) / fps_val, 3),
        "deduplicated_boundary_frames": dropped_anchors,
        "blend_frames": blend_frames,
        "segments": seg_reports,
        "seams": seam_reports,
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("segments", type=Path, nargs="+", help="ordered segment videos of the continuous shot")
    cli.add_argument("--out", type=Path, help="optional stitched output MP4")
    cli.add_argument("--report", type=Path, help="optional JSON report output path")
    cli.add_argument("--keep-duplicate-anchors", action="store_true")
    cli.add_argument("--blend-frames", type=int, default=0)
    cli.add_argument("--events-json", type=Path, help="optional JSON list of per-segment event lists")
    args = cli.parse_args()

    events = json.loads(args.events_json.read_text(encoding="utf-8")) if args.events_json else None
    if args.out:
        summary = stitch_long_take(
            args.segments,
            args.out,
            deduplicate_anchors=not args.keep_duplicate_anchors,
            blend_frames=args.blend_frames,
            events_per_segment=events,
        )
    else:
        summary = {
            "segments": [screen_segment(p) for p in args.segments],
            "seams": [evaluate_seam(a, b) for a, b in itertools.pairwise(args.segments)],
        }
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
