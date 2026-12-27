"""Restore a single CFR shot with an installed SeedVR2 3B runner and retain its audio."""

import argparse
import json
import os
import subprocess as sp
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2


def windows(count, size, overlap):
    if not 1 <= overlap < size or count < 2:
        raise ValueError("invalid temporal window")
    start = 0
    while True:
        end = min(start + size, count)
        yield start, end
        if end == count:
            break
        start = end - overlap


def runner(root, device, folder, height, width):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=device,
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(29500 + int(device)),
        RANK="0",
        WORLD_SIZE="1",
        LOCAL_RANK="0",
        LOCAL_WORLD_SIZE="1",
    )
    env["PYTHONPATH"] = os.pathsep.join([str(root), env.get("PYTHONPATH", "")])
    sp.run(
        [
            sys.executable,
            "projects/inference_seedvr2_3b.py",
            "--video_path",
            str(folder / "input"),
            "--output_dir",
            str(folder / "output"),
            "--sp_size",
            "1",
            "--res_h",
            str(height),
            "--res_w",
            str(width),
        ],
        env=env,
        cwd=root,
        check=True,
    )


def blend(parts, size, overlap):
    tail = []
    for i, (path, count) in enumerate(parts):
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened() or int(cap.get(7)) != count:
                raise ValueError(f"missing or truncated SeedVR output: {path}")
            pending = []
            for j in range(count):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("incomplete restoration")
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                if j < len(tail):
                    w = (j + 1) / (overlap + 1)
                    frame = cv2.addWeighted(tail[j], 1 - w, frame, w, 0)
                if i < len(parts) - 1 and j >= count - overlap:
                    pending.append(frame)
                else:
                    yield frame
            tail = pending
        finally:
            cap.release()


def restore(source, out, root, devices="0", height=1080, size=9):
    source = source.resolve()
    root = root.resolve()
    if out.exists():
        raise FileExistsError(out)
    gpus = devices.split(",")
    if len(set(gpus)) != len(gpus) or not all(x.isdecimal() for x in gpus):
        raise ValueError("provide unique GPU indices")
    if not (root / "projects/inference_seedvr2_3b.py").is_file():
        raise FileNotFoundError(root)
    cap = cv2.VideoCapture(str(source))
    try:
        count = int(cap.get(7))
        fps = cap.get(5)
        if fps <= 0 or count < 2 or not cap.get(4):
            raise ValueError("invalid source")
        width = 2 * round(height * cap.get(3) / cap.get(4) / 2)
    finally:
        cap.release()
    overlap = 3 if size == 9 else 5
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent.resolve()) as tmp:
        tmp = Path(tmp)
        parts = []
        workers = {}
        for i, (start, end) in enumerate(windows(count, size, overlap)):
            gpu = gpus[i % len(gpus)]
            folder = workers.setdefault(gpu, tmp / gpu)
            (folder / "input").mkdir(parents=True, exist_ok=True)
            name = f"{start:05d}.mp4"
            sp.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-nostdin",
                    "-i",
                    str(source),
                    "-an",
                    "-vf",
                    f"trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS",
                    "-threads",
                    "4",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-crf",
                    "0",
                    str(folder / "input" / name),
                ],
                check=True,
            )
            parts.append((folder / "output" / name, end - start))
        with ThreadPoolExecutor(len(workers)) as pool:
            jobs = [
                pool.submit(runner, root, gpu, folder, height, width)
                for gpu, folder in workers.items()
            ]
            for j in jobs:
                j.result()
        dest = tmp / "restored.mp4"
        args = [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-i",
            str(source),
            "-map",
            "0:v",
            "-map",
            "1:a?",
            "-c:v",
            "libx264",
            "-threads",
            "6",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(dest),
        ]
        with sp.Popen(args, stdin=sp.PIPE) as proc:
            try:
                for frame in blend(parts, (width, height), overlap):
                    proc.stdin.write(frame.tobytes())
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError("mux failed")
        cap = cv2.VideoCapture(str(dest))
        try:
            if int(cap.get(7)) != count:
                raise ValueError("restored frame count changed")
        finally:
            cap.release()
        out.hardlink_to(dest)
    return {
        "model": "SeedVR2-3B",
        "width": width,
        "height": height,
        "frames": count,
        "fps": fps,
        "windows": len(parts),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--devices", default="0")
    parser.add_argument("--height", type=int, choices=[1080, 1440], default=1080)
    parser.add_argument("--size", type=int, choices=[9, 17, 33], default=9)
    print(json.dumps(restore(**vars(parser.parse_args()))))


if __name__ == "__main__":
    main()
