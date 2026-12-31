"""Composite an aligned H3 dialogue take onto an existing shot of the same speaker."""

import argparse
import math
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .film_face_restore import locate
from .film_identity import detector
from .media import ffmpeg_path

# Outer lip contour in MediaPipe topology.
LIPS = [
    61,
    185,
    40,
    39,
    37,
    0,
    267,
    269,
    270,
    409,
    291,
    375,
    321,
    405,
    314,
    17,
    84,
    181,
    91,
    146,
]


def mouth_basis(points):
    left, right = points[[61, 291]]
    axis = right - left
    width = np.linalg.norm(axis)
    if not np.isfinite(width) or width < 32 or axis[0] < 0.8 * width:
        raise ValueError("need a clear, near-frontal mouth at least 32 pixels wide")
    return (left + right) * 0.5, np.stack((axis, [-axis[1], axis[0]]), axis=1)


def patch_frame(frame, donor, target_points, donor_points, *, opacity=1.0):
    """Warp only the lips and estimate the color offset on nearby skin."""
    center, basis = mouth_basis(target_points)
    origin, axes = mouth_basis(donor_points)
    width = np.linalg.norm(basis[:, 0])
    radius = math.ceil(0.85 * width)
    x, y = np.rint(center).astype(int) - radius
    size = 2 * radius
    if min(x, y) < 0 or x + size > frame.shape[1] or y + size > frame.shape[0]:
        raise ValueError("target mouth too close to frame edge")
    patch = frame[y : y + size, x : x + size]
    transform = basis @ np.linalg.inv(axes)
    src_lips = (donor_points[LIPS] - origin) @ transform.T + center
    # Cover both mouth shapes to avoid a second lip edge when they disagree.
    hull = np.vstack((target_points[LIPS], src_lips)) - [x, y]
    if (
        not np.isfinite(hull).all()
        or hull.min() < 0.20 * width
        or hull.max() > size - 0.20 * width
    ):
        raise ValueError("implausible lip contour")
    mask = np.ones((size, size), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(hull).astype(np.int32)), 0)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5) / width
    alpha = np.clip((0.17 - distance) / 0.15, 0, 1)
    alpha = opacity * (alpha**2 * (3 - 2 * alpha))[..., None]
    yy, xx = np.indices((size, size), dtype=np.float32)
    coords = (
        (np.stack([xx + x, yy + y], axis=-1) - center) @ np.linalg.inv(transform).T
        + origin
    ).astype(np.float32)
    active = coords[distance <= 0.20]
    if np.any(active < 0) or np.any(active >= np.array(donor.shape[1::-1]) - 1):
        raise ValueError("donor mouth too close to frame edge")
    warped = cv2.remap(donor, coords, None, cv2.INTER_LINEAR).astype(np.float32)
    ring = (distance >= 0.10) & (distance <= 0.20)
    offset = np.median(patch[ring] - warped[ring], axis=0)
    corrected = np.clip(warped + offset, 0, 255)
    patch[:] = np.rint(patch * (1 - alpha) + corrected * alpha).astype(np.uint8)


def composite(
    source, donor, output, *, roi=None, donor_roi=None, delay_frames=0, window=None
):
    """Delay or advance the donor only. Preserve source audio and duration."""
    import subprocess

    if output.exists():
        raise FileExistsError(output)
    if output.suffix.lower() != ".mkv":
        raise ValueError("use an MKV output for lossless review")
    with ExitStack() as stack:
        caps = [cv2.VideoCapture(str(path)) for path in (source, donor)]
        for cap in caps:
            stack.callback(cap.release)
        fps, rate = (cap.get(cv2.CAP_PROP_FPS) for cap in caps)
        if not 5 <= fps <= 120 or not math.isclose(fps, rate, abs_tol=0.001):
            raise ValueError("need readable clips at the same frame rate")
        count = int(caps[0].get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 1:
            # Streamed Matroska files may lack duration metadata.
            count = 0
            while caps[0].grab():
                count += 1
            if not count or not caps[0].open(str(source)):
                raise ValueError("unknown source length")
        if type(delay_frames) is not int or abs(delay_frames) >= count:
            raise ValueError("delay must be shorter than the shot")
        start, stop = (0, count) if window is None else window
        if not 0 <= start < stop <= count:
            raise ValueError("invalid dialogue window")
        for _ in range(max(0, start - delay_frames)):
            if not caps[1].grab():
                raise ValueError("donor too short for advance")
        w, h = (
            int(caps[0].get(key))
            for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)
        )
        reader = stack.enter_context(detector())
        tmp = stack.enter_context(TemporaryDirectory(dir=output.parent))
        dest = Path(tmp) / "shot.mkv"
        args = [
            ffmpeg_path(),
            "-v",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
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
            "-c:a",
            "copy",
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "bgr0",
            str(dest),
        ]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
            donor_index = None
            for i in range(count):
                ok, frame = caps[0].read()
                if not ok:
                    raise ValueError(f"missing frame {i}")
                if start <= i < stop:
                    target = locate(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), reader, roi)
                    index = max(0, i - delay_frames)
                    if donor_index != index:
                        ok, generated = caps[1].read()
                        if not ok:
                            raise ValueError(f"missing frame {index} in donor")
                        points = locate(
                            cv2.cvtColor(generated, cv2.COLOR_BGR2RGB),
                            reader,
                            donor_roi,
                        )
                        donor_index = index
                    if target is None or points is None:
                        raise ValueError(f"expected a single face at frame {i}")
                    # Blend only at interior cuts. Keep shot boundaries at full opacity.
                    fade_in = (i - start + 1) / 4 if start else 1
                    fade_out = (stop - i) / 4 if stop < count else 1
                    patch_frame(
                        frame,
                        generated,
                        target,
                        points,
                        opacity=min(1, fade_in, fade_out),
                    )
                proc.stdin.write(frame.tobytes())
            if caps[0].grab():
                raise ValueError("unexpected extra source frames")
        if proc.returncode:
            raise RuntimeError("failed to mux dialogue patch")
        output.hardlink_to(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "donor", "output"):
        parser.add_argument(name, type=Path)
    for option in ("--roi", "--donor-roi"):
        parser.add_argument(option, type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    parser.add_argument(
        "--delay-frames",
        type=int,
        default=0,
        help="positive holds the first donor frame, negative skips donor frames",
    )
    parser.add_argument(
        "--window",
        nargs=2,
        type=int,
        metavar=("START", "STOP"),
        help="zero-based source frames, exclusive stop, three-frame fades at internal cuts",
    )
    composite(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
