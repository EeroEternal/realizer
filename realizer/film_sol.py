"""Refine one 24 fps H3 shot with NVIDIA SoL-Engine Open-H3-Regenerate-2K-IC."""

import argparse
import json
import os
import subprocess as sp
import sys
import tempfile
from fractions import Fraction
from pathlib import Path


def probe(path):
    info = json.loads(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,width,height,start_time,duration:frame=media_type,best_effort_timestamp_time",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    video = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    if video is None:
        raise ValueError("expected a video stream")
    times = [
        float(f["best_effort_timestamp_time"])
        for f in info.get("frames", [])
        if f["media_type"] == "video"
    ]
    if not 113 <= len(times) <= 124:
        raise ValueError(
            "IC needs one 113–124 frame shot; split longer inputs before refining"
        )
    if any(abs(t - times[0] - i / 24) > 0.001 for i, t in enumerate(times)):
        raise ValueError("IC needs constant 24 fps")
    audio = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    return (video["width"], video["height"]), len(times), times[0], audio


def framing(size, resolution):
    """Fit without cutting the composition. Remove only the added margins on export."""
    width, height = size
    if resolution == "768p":
        low = next(
            (h for h in (384, 512, 576) if width <= h * 7 // 4 and height <= h), 576
        )
        target = (1344, 768)
    elif resolution == "2k":
        low = 768
        target = (2560, 1440)
    else:
        raise ValueError("unsupported IC resolution")
    canvas = (low * 7 // 4, low)

    def fit(bounds):
        factor = min(Fraction(b, s) for b, s in zip(bounds, size, strict=True))
        return tuple(2 * round(factor * s / 2) for s in size)

    fitted = fit(canvas)
    output = fit(target)
    if min(*fitted, *output) < 2:
        raise ValueError("unsupported aspect ratio")
    crop = tuple(
        2 * round(Fraction(t * f, 2 * b))
        for t, f, b in zip(target, fitted, canvas, strict=True)
    )
    return canvas, fitted, target, crop, output


def ffmpeg(*args):
    sp.run(["ffmpeg", "-v", "error", "-nostdin", "-n", *map(str, args)], check=True)


def prepare(source, draft, canvas, fitted):
    w, h = canvas
    fw, fh = fitted
    # Keep the upstream muxer away from short audio tracks. FFV1 is lossless.
    vf = f"scale={fw}:{fh}:flags=lanczos,setsar=1,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2"
    ffmpeg(
        "-i",
        source,
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        vf,
        "-r",
        "24",
        "-c:v",
        "ffv1",
        draft,
    )


def finish(video, source, dest, crop, output, start, audio):
    args = ["-i", video, "-i", source, "-map", "0:v:0"]
    if audio is not None:
        offset = float(audio.get("start_time", start)) - start
        sync = (
            f"adelay={round(offset * 48000)}S:all=1"
            if offset >= 0
            else f"atrim=start={-offset:.9f}"
        )
        args += [
            "-map",
            "1:a:0",
            "-af",
            f"aresample=48000,{sync},asetpts=PTS-STARTPTS,apad",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
        ]
    else:
        args += ["-an"]
    if crop is None:
        args += ["-c:v", "copy"]
    else:
        w, h = crop
        ow, oh = output
        args += [
            "-vf",
            f"crop={w}:{h},scale={ow}:{oh}:flags=lanczos,setsar=1",
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-pix_fmt",
            "yuv420p",
        ]
    ffmpeg(*args, "-movflags", "+faststart", dest)


def export_shot(video, source, target, crop, output, count, start, audio):
    dest = video.with_name("final.mp4")
    if probe(video)[:2] != (target, count):
        raise ValueError("IC returned unexpected dimensions or frame count")
    finish(
        video,
        source,
        dest,
        None if output == crop == target else crop,
        output,
        start,
        audio,
    )
    final, n, _, track = probe(dest)
    if final != output or n != count or (track is None) != (audio is None):
        raise ValueError("IC export failed video or audio verification")
    if track and abs(float(track["duration"]) - count / 24) > 1 / 24:
        raise ValueError("IC export audio length differs from video")
    return dest


def refine(
    source,
    out,
    root,
    weights,
    devices="0",
    resolution="2k",
    seed=0,
    caption="",
    vae="standard",
    vae_engine="auto",
    save_latent=False,
):
    source, out, root, weights = (
        Path(p).resolve() for p in (source, out, root, weights)
    )
    if out.exists():
        raise FileExistsError(out)
    if out.suffix.lower() != ".mp4":
        raise ValueError("use an MP4 output")
    latent = out.with_suffix(".latent.pt")
    if save_latent and (latent.exists() or latent.is_symlink()):
        raise FileExistsError(latent)
    if vae_engine != "auto" and vae != "fast":
        raise ValueError("--vae-engine requires --vae fast")
    ids = devices.split(",")
    if (
        len(ids) not in (1, 2, 4, 7, 8)
        or any(not x.isdecimal() for x in ids)
        or len(set(map(int, ids))) != len(ids)
    ):
        raise ValueError("select 1, 2, 4, 7 or 8 distinct GPU indices")
    for p in (root / "infer.py", weights / "config.json"):
        if not p.is_file():
            raise FileNotFoundError(p)
    size, count, start, audio = probe(source)
    canvas, fitted, target, crop, output = framing(size, resolution)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        draft, video = (Path(tmp) / name for name in ("draft.mkv", "ic.mp4"))
        prepare(source, draft, canvas, fitted)
        if probe(draft)[:2] != (canvas, count):
            raise ValueError("draft dimensions or frame count changed")
        cmd = [sys.executable]
        if len(ids) > 1:
            cmd += [
                "-m",
                "torch.distributed.run",
                "--rdzv-backend=c10d",
                "--rdzv-endpoint=127.0.0.1:0",
                "--local-addr=127.0.0.1",
                f"--nproc-per-node={len(ids)}",
            ]
        if vae_engine == "ref-chunked":
            cmd.append(str(Path(__file__).resolve().with_name("film_sol_worker.py")))
            vae_engine = "ref"
        cmd += [
            str(root / "infer.py"),
            "--weights",
            str(weights),
            "--input",
            str(draft),
            "--output",
            str(video),
            "--resolution",
            resolution,
            "--sampler",
            "up3",
            "--attention",
            "native",
            "--vae",
            vae,
            "--seed",
            str(seed),
            f"--caption={caption}",
        ]
        if save_latent:
            cmd.append("--save-latent")
        if vae == "fast":
            cmd.extend(["--vae-engine", vae_engine])
        if resolution == "768p":
            cmd += ["--lq", str(canvas[1])]
        sp.run(
            cmd,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=devices),
            cwd=root,
            check=True,
            stdout=sys.stderr,
        )
        dest = export_shot(video, source, target, crop, output, count, start, audio)
        if save_latent:
            saved = video.with_suffix(".latent.pt")
            if not saved.is_file() or not saved.stat().st_size:
                raise ValueError("IC did not export a latent")
            latent.hardlink_to(saved)
        try:
            out.hardlink_to(dest)
        except BaseException:
            if save_latent:
                latent.unlink()
            raise
    return {
        "model": "Open-H3-Regenerate-2K-IC",
        "sampler": "up3",
        "frames": count,
        "size": output,
        "audio": audio is not None,
        **({"latent": str(latent)} if save_latent else {}),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    for key in ("out", "root", "weights"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--devices", default="0")
    cli.add_argument("--resolution", choices=["768p", "2k"], default="2k")
    cli.add_argument("--vae", choices=["standard", "fast"], default="standard")
    cli.add_argument(
        "--vae-engine", choices=["auto", "ref", "ref-chunked", "fast"], default="auto"
    )
    cli.add_argument("--save-latent", action="store_true")
    cli.add_argument("--caption", default="")
    cli.add_argument("--seed", type=int, default=0)
    print(json.dumps(refine(**vars(cli.parse_args()))))


if __name__ == "__main__":
    main()
