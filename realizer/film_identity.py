"""Local cast fitting, representative view selection and solo-shot drift checks."""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageOps

from .film_sound import models


def detector(*, blendshapes=False):
    import mediapipe as mp

    vision = mp.tasks.vision
    opts = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(models() / "face.task")),
        num_faces=2,
        output_face_blendshapes=blendshapes,
        min_face_detection_confidence=0.55,
    )
    return vision.FaceLandmarker.create_from_options(opts)


def sface_encoder():
    import hashlib

    path = models() / "sface.onnx"
    expected = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(
            "install OpenCV SFace 2021dec at REALIZER_MODEL_DIR/sface.onnx"
        )
    return cv2.FaceRecognizerSF.create(str(path), "")


def sface_detection(face):
    # FaceRecognizerSF.alignCrop takes the five YuNet landmarks after the box.
    points = np.float32(
        [
            face[[33, 133]].mean(axis=0),
            face[[362, 263]].mean(axis=0),
            face[1],
            face[61],
            face[291],
        ]
    )
    return np.r_[np.zeros(4), points.flatten(), 1.0].astype(np.float32)


def sface_vector(encoder, rgb, face):
    detection = sface_detection(face)
    crop = encoder.alignCrop(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), detection)
    feature = encoder.feature(crop).reshape(-1)
    norm = np.linalg.norm(feature)
    if feature.shape != (128,) or not np.isfinite(norm) or norm < 1e-6:
        raise ValueError("invalid SFace embedding")
    return feature / norm


def solo_landmarks(frame, reader):
    """Return pixel coordinates only for a single detected face."""
    import mediapipe as mp

    rgb = np.ascontiguousarray(frame, dtype=np.uint8)
    faces = reader.detect(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    ).face_landmarks
    if len(faces) != 1:
        return None
    h, w = rgb.shape[:2]
    return np.float32([(p.x * w, p.y * h) for p in faces[0]])


def extract(frame, reader, encoder=None):
    """Align on eyes and nose. Exclude multiple faces and heavily occluded profiles."""
    rgb = np.ascontiguousarray(frame, dtype=np.uint8)
    face = solo_landmarks(rgb, reader)
    if face is None:
        return None
    return extract_landmarks(rgb, face, encoder)


def extract_landmarks(rgb, face, encoder=None):
    """Compute identity and detail from an already detected solo face."""
    h, w = rgb.shape[:2]
    left, right, nose = face[[33, 263, 1]]
    axis = right - left
    scale = np.linalg.norm(axis)
    if scale < 32 or axis[0] < 0.82 * scale:
        return None
    yaw = float((nose - (left + right) / 2) @ axis / (scale * scale))
    if abs(yaw) > 0.4:
        return None
    up = np.array([axis[1], -axis[0]])
    trans = cv2.getAffineTransform(
        np.float32([left, right, left - up]),
        np.float32([[36, 55], [92, 55], [36, 111]]),
    )
    crop = cv2.warpAffine(rgb, trans, (128, 144), borderMode=cv2.BORDER_REFLECT)
    grey = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    # Concentrate on brows, eyes and nose; expression and hair change between takes.
    roi = grey[23:105, 22:106]
    smooth = cv2.resize(roi, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
    smooth -= cv2.GaussianBlur(smooth, (0, 0), 3)
    vector = smooth.flatten()
    norm = np.linalg.norm(vector)
    if norm < 50:
        return None
    view = "front" if abs(yaw) <= 0.12 else "screen_right" if yaw > 0 else "screen_left"
    # Keep a full head crop for conditioning, never a normalized feature map.
    center = (left + right) / 2 - up * 0.16
    x, y = np.maximum(0, (center - 1.55 * scale).astype(int))
    x2, y2 = np.minimum([w, h], (center + 1.55 * scale).astype(int))
    sharpness = float(cv2.Laplacian(roi, cv2.CV_64F).var())
    embedding = vector / norm if encoder is None else sface_vector(encoder, rgb, face)
    return embedding, view, sharpness, rgb[y:y2, x:x2].copy()


def fit(vectors):
    """Fit an appearance subspace without external identity services or pickle."""
    samples = np.asarray(vectors, dtype=np.float32)
    if len(samples) < 3:
        raise ValueError("need at least three clear single-face samples")
    center = samples.mean(axis=0)
    _, values, components = np.linalg.svd(samples - center, full_matrices=False)
    rank = min(8, len(samples) // 3, int((values > 0.01).sum()))
    return center, components[:rank]


def similarity(vector, center, basis):
    residual = vector - center
    delta = residual - (basis @ residual) @ basis
    return float(np.clip(100 * (1 - 0.5 * (delta @ delta)), 0, 100))


def images(paths):
    for path in paths:
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            with Image.open(path) as im:
                yield np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        else:
            cap = cv2.VideoCapture(str(path))
            try:
                count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if count <= 0:
                    raise ValueError(f"cannot read {path.name}")
                for frame in np.linspace(0, count - 1, min(24, count), dtype=int):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
                    ok, bgr = cap.read()
                    if ok:
                        yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            finally:
                cap.release()


def export_actor(folder, name, profile):
    description = "，".join(filter(None, [profile["appearance"], profile["costume"]]))
    if (
        not name.strip()
        or len(name.encode("utf-16-le")) > 96
        or len(description.encode("utf-16-le")) > 480
    ):
        raise ValueError(
            "web actors need a name up to 48 characters and description up to 240"
        )
    portraits = []
    for view in ("front", "screen_left", "screen_right"):
        if view not in profile["views"]:
            continue
        with Image.open(folder / profile["views"][view]) as photo:
            size = max(256, min(1280, max(photo.size)))
            image = ImageOps.pad(
                photo.convert("RGB"), (size, size), method=Image.Resampling.LANCZOS
            )
            data = io.BytesIO()
            image.save(data, "JPEG", quality=95)
            portraits.append(
                "data:image/jpeg;base64,"
                + base64.b64encode(data.getvalue()).decode("ascii")
            )
    payload = {
        "format": "realizer-actor-1",
        "name": name,
        "appearance": description,
        "portraits": portraits,
    }
    (folder / "web-actor.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )


def train(paths, appearance, costume, out, name=None, *, sface=False):
    if out.exists():
        raise FileExistsError(out)
    encoder = sface_encoder() if sface else None
    vectors, best = [], {}
    with detector() as reader:
        for image in images(paths):
            item = extract(image, reader, encoder)
            if item is None:
                continue
            vector, view, quality, portrait = item
            if any(float(v @ vector) > 0.99995 for v in vectors):
                continue
            vectors.append(vector)
            if view not in best or quality > best[view][0]:
                best[view] = quality, portrait
            if len(vectors) == 96:
                break
    center, basis = fit(vectors)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as work:
        folder = Path(work) / "actor"
        folder.mkdir()
        views = {}
        for view, (_, portrait) in best.items():
            views[view] = f"{view}.png"
            Image.fromarray(portrait).save(folder / views[view])
        np.savez_compressed(
            folder / "identity.npz",
            center=center,
            basis=basis,
            encoder="sface-2021dec" if sface else "texture",
        )
        profile = {
            "appearance": appearance,
            "costume": costume,
            "views": views,
            "identity_model": "identity.npz",
        }
        (folder / "actor.json").write_text(
            json.dumps(profile, ensure_ascii=False, indent=2)
        )
        if name is not None:
            export_actor(folder, name, profile)
        folder.rename(out)
    return {"samples": len(vectors), "rank": len(basis), "views": list(views)}


def check_identity(path, frames):
    with np.load(path, allow_pickle=False) as model:
        center, basis = model["center"], model["basis"]
        kind = str(model["encoder"].item()) if "encoder" in model else "texture"
    dimension = 128 if kind == "sface-2021dec" else 576
    if (
        kind not in ("texture", "sface-2021dec")
        or center.shape != (dimension,)
        or basis.ndim != 2
        or basis.shape[1] != dimension
        or len(basis) > 8
        or not np.isfinite(center).all()
        or not np.isfinite(basis).all()
    ):
        raise ValueError("invalid actor model")
    scores = []
    encoder = sface_encoder() if kind == "sface-2021dec" else None
    with detector() as reader:
        for frame in frames:
            item = extract(frame, reader, encoder)
            scores.append(
                round(similarity(item[0], center, basis), 2) if item else None
            )
    valid = [v for v in scores if v is not None]
    return {
        "samples": scores,
        "score": float(np.median(valid)) if len(valid) >= 2 else None,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sources", type=Path, nargs="+")
    cli.add_argument("--name", help="also export a portable web-actor.json")
    cli.add_argument("--appearance", required=True)
    cli.add_argument("--costume", default="")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--sface", action="store_true")
    args = cli.parse_args()
    print(
        json.dumps(
            train(
                args.sources,
                args.appearance,
                args.costume,
                args.out,
                args.name,
                sface=args.sface,
            )
        )
    )


if __name__ == "__main__":
    main()
