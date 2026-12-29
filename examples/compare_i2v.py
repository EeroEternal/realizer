"""Compare the two frozen MAGI-2 and FastH3 I2V seeds on a common timeline."""

import argparse
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from realizer.film_face_eval import compare_many
from realizer.film_identity_loss import identity_loss
from realizer.film_performance import analyze


def common_frames(source, dest):
    """Sample 65 presentation times without interpolating facial motion."""
    cap = cv2.VideoCapture(str(source))
    writer = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        width, height = (
            int(cap.get(prop))
            for prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)
        )
        if (fps, width, height) not in [(24, 864, 480), (12.5, 848, 480)]:
            raise ValueError(f"unexpected input format: {source}")
        start = (width - 848) // 2
        writer = cv2.VideoWriter(
            str(dest), cv2.VideoWriter_fourcc(*"FFV1"), 12.5, (848, 480)
        )
        if not writer.isOpened():
            raise RuntimeError("FFV1 video writer unavailable")
        count = 0
        for i in range(65):
            index = round(i * fps / 12.5)
            while count <= index:
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"short clip: {source}")
                count += 1
            writer.write(frame[:, start : start + 848])
        if cap.grab():
            raise ValueError(f"long clip: {source}")
    finally:
        cap.release()
        if writer is not None:
            writer.release()


def clip_motion_stats(mp4: Path, first_img: Path) -> dict:
    cap = cv2.VideoCapture(str(mp4))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        raise ValueError(f"no frames decoded from {mp4}")

    ref_im = cv2.imread(str(first_img))
    h, w = frames[0].shape[:2]
    rh, rw = ref_im.shape[:2]
    if rh * w > rw * h:
        cw, ch = rw, max(1, int(rw * h / w))
    else:
        cw, ch = max(1, int(rh * w / h)), rh
    y0, x0 = (rh - ch) // 2, (rw - cw) // 2
    ref_crop = cv2.resize(
        ref_im[y0 : y0 + ch, x0 : x0 + cw], (w, h), interpolation=cv2.INTER_AREA
    )
    mse = float(
        np.mean((frames[0].astype(np.float32) - ref_crop.astype(np.float32)) ** 2)
    )
    psnr0 = 99.0 if mse < 1e-6 else float(10.0 * np.log10(255.0**2 / mse))

    mags = []
    div_vals = []
    prev = cv2.cvtColor(cv2.resize(frames[0], (424, 240)), cv2.COLOR_BGR2GRAY)
    for f in frames[1:]:
        cur = cv2.cvtColor(cv2.resize(f, (424, 240)), cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(prev, cur, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.hypot(flow[..., 0], flow[..., 1])
        mags.append(float(np.mean(mag)))
        du_dx = np.gradient(flow[..., 0], axis=1)
        dv_dy = np.gradient(flow[..., 1], axis=0)
        div_vals.append(float(np.mean(du_dx + dv_dy)))
        prev = cur
    deltas = np.abs(np.diff(mags)) if len(mags) > 1 else np.array([0.0])
    return {
        "frames": len(frames),
        "fps": round(fps, 3),
        "width": w,
        "height": h,
        "frame0_psnr_db": round(psnr0, 2),
        "flow_mean_px": round(float(np.mean(mags)), 3),
        "flow_p95_px": round(float(np.percentile(mags, 95)), 3),
        "flow_jerk_mean": round(float(np.mean(deltas)), 3),
        "flow_jerk_max": round(float(np.max(deltas)), 3),
        "flow_divergence_mean": round(float(np.mean(div_vals)), 5),
    }


def compare(magi, h3, data):
    refs = [data / "h3lab/actor.jpg", data / "h3lab/memory/first.png"]
    result = {}
    for case, first in [
        ("caseA_soldier", refs[1]),
        ("caseB_street", data / "frames/a6e421b87892.jpg"),
    ]:
        for seed in (1951, 1952):
            key = f"{case}_{seed}"
            pair = result[key] = {}
            with tempfile.TemporaryDirectory() as tmp:
                paths = []
                for name, folder in [("magi", magi), ("h3", h3)]:
                    source = folder / (key + ".mp4")
                    dest = Path(tmp) / (name + ".mkv")
                    common_frames(source, dest)
                    paths.append(dest)
                    stats = pair[name] = clip_motion_stats(dest, first)
                    if stats["frames"] != 65:
                        raise ValueError("failed to write aligned clip")
                    if case == "caseA_soldier":
                        report = analyze(
                            source,
                            data / "models/face.task",
                            source,
                            vad_model=data / "models/silero_vad.onnx",
                            lips=True,
                        )
                        stats["native_lip_timing"] = report["lip_timing"]
                if case == "caseA_soldier":
                    for ref, report in zip(
                        refs,
                        compare_many(refs, paths, stride=1, sface=True),
                        strict=True,
                    ):
                        pair["matched"] = report["matched"]
                        for name, take in zip(
                            ("magi", "h3"), report["takes"], strict=True
                        ):
                            take.pop("path")
                            take["loss"] = (
                                identity_loss(take) if take.get("weakest_run") else None
                            )
                            pair[name][ref.name] = take
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("magi", type=Path)
    cli.add_argument("h3", type=Path)
    cli.add_argument("--data", type=Path, default=Path("data"))
    args = cli.parse_args()
    cv2.setNumThreads(2)
    print(json.dumps(compare(args.magi, args.h3, args.data), indent=2))
