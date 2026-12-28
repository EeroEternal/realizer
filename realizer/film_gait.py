"""Screen-space cadence diagnostics for a single person walking in profile."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def ankle_offset(poses, width, height):
    if len(poses) != 1:
        return None
    body = poses[0]

    def point(i):
        v = body[i]
        if min(v.visibility, v.presence) < 0.55 or not (
            0 <= v.x <= 1 and 0 <= v.y <= 1
        ):
            return None
        return np.array([v.x * width, v.y * height])

    left, right = point(27), point(28)
    if left is None or right is None:
        return None
    lengths = []
    for shoulder, hip in [(11, 23), (12, 24)]:
        a, b = point(shoulder), point(hip)
        if a is not None and b is not None:
            lengths.append(np.linalg.norm(a - b))
    if not lengths or np.mean(lengths) < 24:
        return None
    return float((left[0] - right[0]) / np.mean(lengths))


def cadence(values, fps):
    """Require alternating leg leads and never bridge long visibility gaps."""
    if fps <= 0 or not values:
        raise ValueError("expected a decoded video with positive fps")
    seen = 0
    runs = []
    run = []
    last = None
    sign = 0
    for i, x in enumerate(values):
        if x is None or not np.isfinite(x):
            continue
        seen += 1
        if last is not None and i - last > max(1, round(0.15 * fps)):
            runs.append(run)
            run = []
            sign = 0
        last = i
        if abs(x) < 0.18:
            continue
        lead = 1 if x > 0 else -1
        if lead != sign:
            if sign:
                run.append(i)
            sign = lead
    runs.append(run)
    crossings = max(runs, key=len)
    result = {
        "frames": len(values),
        "visible_frames": seen,
        "crossings": crossings,
        "status": "inconclusive",
    }
    if seen < 0.6 * len(values) or len(crossings) < 4:
        return result
    periods = np.diff(crossings) / fps
    if np.min(periods) < 0.18 or np.max(periods) > 1.25:
        return {**result, "status": "review_intervals"}
    return {
        **result,
        "status": "measured",
        "steps_per_minute": round(float(60 / np.median(periods)), 1),
        "interval_cv": round(float(np.std(periods) / np.mean(periods)), 3),
    }


def analyze(video, model, *, observe=None):
    import mediapipe as mp

    vision = mp.tasks.vision
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=2,
    )
    cap = cv2.VideoCapture(str(video))
    values = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not 5 <= fps <= 120:
            raise ValueError("expected a 5–120 fps video")
        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                poses = landmarker.detect_for_video(
                    image, round(len(values) * 1000 / fps)
                ).pose_landmarks
                if observe is not None:
                    observe(frame, poses)
                values.append(ankle_offset(poses, rgb.shape[1], rgb.shape[0]))
        if len(values) != int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
            raise ValueError("incomplete video decode")
    finally:
        cap.release()
    return {"fps": fps, **cadence(values, fps)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", type=Path, nargs="+")
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            {str(video): analyze(video, args.model) for video in args.videos}, indent=2
        )
    )


if __name__ == "__main__":
    main()
