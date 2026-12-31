import json
import shutil
import subprocess
import sys

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from realizer.film_lsp_eval import evaluate, main


def clip(path, frames, fps=24):
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"FFV1"), fps, frames.shape[2:0:-1]
    )
    if not writer.isOpened():
        pytest.skip("OpenCV needs FFV1 for lossless video fixtures")
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    return path


@pytest.fixture
def pair(tmp_path):
    frames = np.full((4, 16, 16, 3), 128, np.uint8)
    return clip(tmp_path / "ref.avi", frames), frames, np.zeros(frames.shape[:3], np.uint8)


def test_regions_and_signed_flicker(pair, tmp_path):
    ref, frames, labels = pair
    labels[1:3, 5, 5] = 1
    labels[1:3, 5, 6] = 2
    labels[1:3, 6, 5] = 3
    frames[1:3, 5, 5] = 130
    frames[1:3, 5, 6] = 131
    frames[1:3, 6, 5] = 132
    frames[1, 4, 4] = 0
    frames[2, 4, 4] = 255
    frames[0] = 129
    result = evaluate(ref, clip(tmp_path / "edit.avi", frames), labels, start=1, stop=3, radius=1)
    regions = result["regions"]
    assert sum(r["pixels"] for r in regions.values()) == labels.size
    assert regions["target"]["mae"] == 2
    assert regions["protected"]["mae"] == 3
    assert regions["occluded"]["mae"] == 4
    assert regions["background"]["mae"] == 0
    assert regions["boundary"] == {"pixels": 12, "mae": 255 / 12, "max_abs": 128}
    assert regions["outside_window"]["mae"] == 0.5
    assert result["boundary_flicker"] == {"pixels": 6, "mae": 255 / 6, "max_abs": 255}


def test_fast_motion_and_occlusion(pair):
    ref, _, labels = pair
    labels[0, 1, 1] = labels[1, 12, 12] = 1
    labels[2:] = 3
    result = evaluate(ref, ref, labels, start=0, stop=4)
    assert result["regions"]["target"]["pixels"] == 2
    assert result["regions"]["occluded"]["pixels"] == 512
    assert result["boundary_flicker"]["mae"] is None


@pytest.mark.parametrize("seed", [1947, 1948, 1949])
@pytest.mark.parametrize("label,region", [(0, "background"), (1, "target")])
def test_cli_replay(tmp_path, monkeypatch, capsys, seed, label, region):
    frames = np.random.default_rng(seed).integers(0, 256, (3, 16, 16, 3), dtype=np.uint8)
    path = str(clip(tmp_path / "input.avi", frames))
    mask = tmp_path / "labels.npy"
    np.save(mask, np.full(frames.shape[:3], label, np.uint8))
    monkeypatch.setattr(sys, "argv", [
        "eval", path, path, str(mask), "--start", "0", "--stop", "3",
        "--seed", str(seed), "--mode", "replay",
    ])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["seed"] == seed
    assert report["sha256"]["reference"] == report["sha256"]["candidate"]
    assert report["regions"][region] == {"pixels": 768, "mae": 0, "max_abs": 0}
    assert report["regions"]["boundary"]["mae"] is None


def test_reject_misaligned_clips(pair, tmp_path):
    ref, frames, labels = pair
    with pytest.raises(ValueError, match="rates"):
        evaluate(ref, clip(tmp_path / "25.avi", frames, 25), labels, start=0, stop=1)
    with pytest.raises(ValueError, match="extra frames"):
        evaluate(ref, ref, labels[:-1], start=0, stop=1)
    with pytest.raises(ValueError, match="ended early or decode failed at frame 3"):
        evaluate(ref, clip(tmp_path / "short.avi", frames[:-1]), labels, start=0, stop=1)
    with pytest.raises(ValueError, match="dimensions"):
        evaluate(ref, ref, labels[:, :-1], start=0, stop=1)


def test_invalid_annotations(pair):
    ref, _, labels = pair
    with pytest.raises(ValueError, match="window"):
        evaluate(ref, ref, labels, start=1, stop=1)
    with pytest.raises(ValueError, match="radius"):
        evaluate(ref, ref, labels, start=0, stop=1, radius=0)
    labels[0] = 4
    with pytest.raises(ValueError, match="labels"):
        evaluate(ref, ref, labels, start=0, stop=1)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg to mux audio")
@pytest.mark.parametrize("codec", ["flac", "aac"])
def test_mkv_with_longer_audio(tmp_path, codec):
    frames = np.full((72, 16, 16, 3), 128, np.uint8)
    video = clip(tmp_path / "silent.avi", frames)
    muxed = tmp_path / "audio.mkv"
    subprocess.run([
        "ffmpeg", "-v", "error", "-i", str(video),
        "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono:d=3.06",
        "-c:v", "copy", "-c:a", codec, str(muxed),
    ], check=True)
    labels = np.zeros(frames.shape[:3], np.uint8)
    report = evaluate(muxed, muxed, labels, start=0, stop=72)
    assert report["frames"] == 72
    assert report["regions"]["background"] == {"pixels": labels.size, "mae": 0, "max_abs": 0}


def test_require_local_videos(pair, tmp_path, monkeypatch):
    ref, _, labels = pair
    monkeypatch.setattr(cv2, "VideoCapture", lambda: pytest.fail("opened before validation"))
    with pytest.raises(ValueError, match="reference must be an existing local file"):
        evaluate(tmp_path, ref, labels, start=0, stop=1)
    with pytest.raises(ValueError, match="candidate must be an existing local file"):
        evaluate(ref, str(tmp_path / "missing.mkv"), labels, start=0, stop=1)


def test_unreadable_video(pair, tmp_path):
    ref, _, labels = pair
    invalid = tmp_path / "invalid.mkv"
    invalid.touch()
    with pytest.raises(ValueError, match="cannot open video: .*invalid.mkv"):
        evaluate(ref, invalid, labels, start=0, stop=1)


@pytest.mark.parametrize("content", [None, b"", b"\x93NUMPY"])
def test_cli_invalid_labels(tmp_path, monkeypatch, capsys, content):
    mask = tmp_path / "labels.npy"
    if content is not None:
        mask.write_bytes(content)
    monkeypatch.setattr(sys, "argv", [
        "eval", "ref.avi", "edit.avi", str(mask), "--start", "0", "--stop", "1",
        "--seed", "1947", "--mode", "replay",
    ])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    output = capsys.readouterr()
    assert not output.out
    assert "error:" in output.err and "Traceback" not in output.err
    if content is None:
        assert "labels must be an existing local file" in output.err
