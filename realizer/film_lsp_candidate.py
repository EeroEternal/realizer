"""Package decoded FastH3 RGB frames with the original shot's audio."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .film_lsp_eval import _local_file, _sha256
from .film_lsp_media import encode_video, probe_video


def _audio_packets(path):
    # Matroska remuxing can change ffprobe's inferred packet duration by a
    # tick. Compare PTS, payload and side data (including sample trimming).
    data = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "a", "-show_packets",
        "-show_data_hash", "sha256", "-show_entries",
        "stream=index,codec_name,sample_rate,channels,extradata_hash:"
        "packet=stream_index,pts_time,data_hash:packet_side_data",
        "-of", "json", str(path.absolute()),
    ]))
    # Stream numbers may change when the new video is mapped first.
    tracks = {}
    for stream in data["streams"]:
        tracks[stream.pop("index")] = (stream, [])
    for packet in data["packets"]:
        if "data_hash" not in packet or "pts_time" not in packet:
            raise ValueError("missing audio packet hash or timestamp")
        tracks[packet.pop("stream_index")][1].append(packet)
    return list(tracks.values())


def verify_candidate_media(reference, candidate, info, *, size):
    """Require the source frame clock and all original audio packets in order."""
    if probe_video(candidate, len(info.timestamps), size=size) != info:
        raise ValueError("candidate frame timing or audio track count changed")
    if info.tracks and _audio_packets(reference) != _audio_packets(candidate):
        raise ValueError("audio packets or timing changed")


def _verify_pixels(path, rgb):
    capture = cv2.VideoCapture(str(path))
    try:
        for i, frame in enumerate(rgb):
            ok, bgr = capture.read()
            if not ok or not np.array_equal(bgr[:, :, ::-1], frame):
                raise ValueError(f"candidate pixel mismatch at frame {i}")
        if capture.read()[0]:
            raise ValueError("unexpected extra candidate frame")
    finally:
        capture.release()


def export_candidate(reference, frames_path, output):
    reference = _local_file(reference, "reference")
    frames_path = _local_file(frames_path, "frames")
    output = Path(output).absolute()
    if output.suffix.lower() != ".mkv":
        raise ValueError("candidate must be an MKV")
    if output.exists():
        raise FileExistsError(output)
    inputs = (_sha256(reference), _sha256(frames_path))
    rgb = np.load(frames_path, mmap_mode="r", allow_pickle=False)
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 4
            or not rgb.size or rgb.shape[-1] != 3):
        raise ValueError("expected nonempty uint8 RGB frames [T,H,W,3]")
    frames, height, width, _ = rgb.shape
    size = width, height
    info = probe_video(reference, frames, size=size)
    with TemporaryDirectory(dir=output.parent) as folder:
        candidate = Path(folder) / "candidate.mkv"
        with encode_video(reference, candidate, info.rate, width, height) as stream:
            for frame in rgb:
                stream.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        verify_candidate_media(reference, candidate, info, size=size)
        _verify_pixels(candidate, rgb)
        if inputs != (_sha256(reference), _sha256(frames_path)):
            raise ValueError("candidate inputs changed during export")
        report = {
            "reference_sha256": inputs[0], "frames_sha256": inputs[1],
            "candidate_sha256": _sha256(candidate), "file": output.name,
            "frames": frames, "height": height, "width": width,
            "frame_rate": info.rate, "audio_tracks": info.tracks,
        }
        # Publish only a complete file, without replacing a concurrent export.
        os.link(candidate, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        report = export_candidate(args.reference, args.frames, args.output)
    except (EOFError, OSError, ValueError, subprocess.SubprocessError, cv2.error) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
