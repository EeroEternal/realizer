"""Restore one continuous single-speaker shot with a local GFPGAN 1.4 ONNX model."""

import argparse
import subprocess
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .film_identity import detector, solo_landmarks

# Five-point template in the model's 512px aligned crop.
TEMPLATE = np.float32(
    [
        [192.98138, 239.94708],
        [318.90277, 240.1936],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ]
)
Y, X = np.indices((512, 512), dtype=np.float32)
GRID = np.dstack((X, Y))


def alignment(points):
    src = np.vstack(
        [points[[33, 133]].mean(0), points[[263, 362]].mean(0), points[[1, 61, 291]]]
    )
    centered = src - src.mean(0)
    norm = np.sum(centered**2)
    if norm < 1 or not np.isfinite(norm):
        raise ValueError("degenerate face landmarks")
    u, s, vt = np.linalg.svd(centered.T @ (TEMPLATE - TEMPLATE.mean(0)))
    rotation = (u @ vt).T
    if np.linalg.det(rotation) < 0:
        raise ValueError("reflected face landmarks")
    mat = rotation * (s.sum() / norm)
    return np.column_stack([mat, TEMPLATE.mean(0) - mat @ src.mean(0)]).astype(
        np.float32
    )


def load_model(weights):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 6
    session = ort.InferenceSession(
        str(weights), sess_options=options, providers=["CPUExecutionProvider"]
    )
    key = session.get_inputs()[0].name

    def infer(bgr):
        rgb = bgr[:, :, ::-1].astype(np.float32) / 127.5 - 1
        result = session.run(None, {key: rgb.transpose(2, 0, 1)[None]})[0]
        if result.shape != (1, 3, 512, 512) or not np.isfinite(result).all():
            raise ValueError("invalid GFPGAN output")
        return np.clip((result[0].transpose(1, 2, 0)[:, :, ::-1] + 1) * 127.5, 0, 255)

    return infer


def blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma)


def face_mask(points):
    def cover(ids, margin, sigma):
        mask = np.zeros_like(X)
        hull = cv2.convexHull(points[ids].astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 1)
        return blur(cv2.dilate(mask, np.ones((margin, margin), np.uint8)), sigma)

    mask = cover(slice(468), 17, 13)
    mask *= np.clip(np.minimum(Y, 511 - Y) / 32, 0, 1) * np.clip(
        np.minimum(X, 511 - X) / 38, 0, 1
    )
    # Retain original teeth, blinks and gaze even at full restoration strength.
    mouth = cover([61, 291, 13, 14, 78, 308, 82, 312, 87, 317], 13, 6)
    eyes = np.maximum(
        cover([33, 133, 159, 145], 7, 4), cover([263, 362, 386, 374], 7, 4)
    )
    return (mask * (1 - 0.7 * mouth - 0.36 * eyes).clip(0, 1))[:, :, None]


@dataclass
class Crop:
    image: np.ndarray
    gray: np.ndarray
    restored: np.ndarray


def temporal_detail(center, neighbors, flow):
    total = center.restored * 1.5
    den = 1.5
    for distance, other in neighbors:
        pos = GRID + flow.calc(center.gray, other.gray, None)

        def warp(image, pos=pos):
            return cv2.remap(
                image, pos, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )

        # Reject occlusions using the source pixels, independent of model output.
        error = blur(abs(warp(other.image) - center.image).mean(2), 1.5)
        weight = np.exp(-np.square(error / 11))[:, :, None] * (
            0.74 if distance == 1 else 0.36
        )
        total += warp(other.restored) * weight
        den = den + weight
    detail = total / den
    detail += blur(center.image - detail, 17) * 0.47
    return detail + 0.24 * (detail - blur(detail, 0.95)) - center.image


def restore_frames(frames, landmarks, infer, strength):
    """Keep at most five aligned crops and two frames of lookahead."""
    if not 0 <= strength <= 1:
        raise ValueError("strength must be in [0, 1]")
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    history = deque(maxlen=2)
    pending = deque()

    def emit():
        frame, mat, points, center = pending.popleft()
        neighbors = [
            (i, c)
            for seq in (reversed(history), (item[-1] for item in pending))
            for i, c in enumerate(seq, 1)
        ]
        history.append(center)
        correction = (
            temporal_detail(center, neighbors, flow) * face_mask(points) * strength
        )
        delta = cv2.warpAffine(
            correction,
            cv2.invertAffineTransform(mat),
            frame.shape[1::-1],
            flags=cv2.INTER_CUBIC,
        )
        return np.clip(frame + delta, 0, 255).round().astype(np.uint8)

    for index, frame in enumerate(frames):
        face = landmarks(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if face is None:
            raise ValueError(f"expected one visible face at frame {index}")
        mat = alignment(face)
        image = cv2.warpAffine(
            frame,
            mat,
            (512, 512),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_REFLECT,
        )
        crop = Crop(
            image.astype(np.float32),
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
            infer(image),
        )
        pending.append((frame, mat, face @ mat[:, :2].T + mat[:, 2], crop))
        if len(pending) == 3:
            yield emit()
    while pending:
        yield emit()


def locate(rgb, reader, roi):
    if roi is None:
        return solo_landmarks(rgb, reader)
    x, y, w, h = roi
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > rgb.shape[1] or y + h > rgb.shape[0]:
        raise ValueError("face region outside source")
    points = solo_landmarks(rgb[y : y + h, x : x + w], reader)
    return None if points is None else points + np.float32([x, y])


def restore(source, out, weights, strength=0.56, roi=None):
    if out.exists():
        raise FileExistsError(out)
    if out.suffix.lower() != ".mp4":
        raise ValueError("expected .mp4 output")
    cap = cv2.VideoCapture(str(source))
    try:
        w, h, n = (
            int(cap.get(k))
            for k in (
                cv2.CAP_PROP_FRAME_WIDTH,
                cv2.CAP_PROP_FRAME_HEIGHT,
                cv2.CAP_PROP_FRAME_COUNT,
            )
        )
        fps = cap.get(cv2.CAP_PROP_FPS)
        if min(w, h, n, fps) <= 0 or w % 2 or h % 2:
            raise ValueError("expected a readable even-sized constant-rate shot")

        def frames():
            for _ in range(n):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("truncated source")
                yield frame
            if cap.grab():
                raise ValueError("unexpected extra frames")

        infer = load_model(weights)
        with detector() as reader, TemporaryDirectory(dir=out.parent) as tmp:
            dest = Path(tmp) / "shot.mp4"
            args = [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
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
                "libx264",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(dest),
            ]
            with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
                for frame in restore_frames(
                    frames(), lambda rgb: locate(rgb, reader, roi), infer, strength
                ):
                    proc.stdin.write(frame.tobytes())
            if proc.returncode:
                raise RuntimeError("ffmpeg failed")
            out.hardlink_to(dest)
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--strength", type=float, default=0.56)
    parser.add_argument(
        "--roi",
        nargs=4,
        type=int,
        metavar=("X", "Y", "WIDTH", "HEIGHT"),
        help="Limit detection to this source rectangle in pixels",
    )
    args = parser.parse_args()
    cv2.setNumThreads(3)
    restore(args.source, args.out, args.weights, args.strength, args.roi)


if __name__ == "__main__":
    main()
