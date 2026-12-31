import hashlib
import json
import shutil
import subprocess
import sys

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from realizer import film_lsp_candidate as candidate

pytestmark = pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")),
    reason="ffmpeg and ffprobe required",
)


def samples(path, track=0):
    return subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path), "-map", f"0:a:{track}", "-f", "s16le", "-",
    ])


def shot(folder, audio=False):
    reference = folder / "reference.mkv"
    frames = folder / "frames.npy"
    output = folder / "local.mkv"
    args = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x32:r=24:d=0.2"]
    if audio:
        args += [
            "-f", "lavfi", "-i", "sine=duration=0.35",
            "-itsoffset", "0.05", "-f", "lavfi", "-i", "sine=frequency=700:duration=0.1",
            "-map", "0:v", "-map", "1:a", "-map", "2:a", "-c:a", "pcm_s16le",
        ]
    subprocess.run([*args, "-c:v", "ffv1", str(reference)], check=True)
    np.save(frames, np.random.default_rng(1947).integers(256, size=(5, 32, 64, 3), dtype=np.uint8))
    return reference, frames, output


@pytest.mark.parametrize("audio", [False, True])
def test_export(tmp_path, monkeypatch, capsys, audio):
    reference, frames, output = shot(tmp_path, audio)
    original = reference.read_bytes()
    monkeypatch.setattr(sys, "argv", ["candidate", str(reference), str(frames), str(output)])
    candidate.main()
    report = json.loads(capsys.readouterr().out)
    assert report["audio_tracks"] == (2 if audio else 0)
    assert report["frames"] == 5 and report["frame_rate"] == "24"
    assert report["candidate_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    decoded = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(output), "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    assert decoded == np.load(frames).tobytes()
    if audio:
        for i in range(2):
            assert samples(reference, i) == samples(output, i) != b""
        assert len(samples(output, 0)) > 44100 * 2 * 5 / 24
    with pytest.raises(FileExistsError):
        candidate.export_candidate(reference, frames, reference)
    assert reference.read_bytes() == original


@pytest.mark.parametrize("shape,dtype,message", [
    ((5, 32, 64, 3), "float32", "uint8 RGB"),
    ((5, 32, 64), "uint8", "uint8 RGB"),
    ((4, 32, 64, 3), "uint8", "constant-rate"),
    ((5, 64, 32, 3), "uint8", "dimensions"),
])
def test_invalid_frames(tmp_path, shape, dtype, message):
    reference, frames, output = shot(tmp_path)
    np.save(frames, np.zeros(shape, dtype=dtype))
    with pytest.raises(ValueError, match=message):
        candidate.export_candidate(reference, frames, output)
    assert not output.exists()


def test_audio_mismatch_discards_export(tmp_path, monkeypatch):
    reference, frames, output = shot(tmp_path, audio=True)
    packets = candidate._audio_packets

    def altered(path):
        result = packets(path)
        if path != reference:
            result[1][1][0]["pts_time"] = "0.000000"
        return result

    monkeypatch.setattr(candidate, "_audio_packets", altered)
    with pytest.raises(ValueError, match="audio packets"):
        candidate.export_candidate(reference, frames, output)
    assert set(tmp_path.iterdir()) == {reference, frames}


def test_shifted_reference(tmp_path):
    reference, frames, output = shot(tmp_path)
    shifted = tmp_path / "shifted.mkv"
    subprocess.run([
        "ffmpeg", "-v", "error", "-itsoffset", "0.1", "-i", str(reference),
        "-c", "copy", str(shifted),
    ], check=True)
    with pytest.raises(ValueError, match="constant-rate"):
        candidate.export_candidate(shifted, frames, output)
    assert not output.exists()


@pytest.mark.parametrize("codec,rate", [("flac", 32000), ("aac", 44100), ("libopus", 48000)])
def test_compressed_audio(tmp_path, codec, rate):
    if codec == "libopus" and "libopus" not in subprocess.check_output(
            ["ffmpeg", "-hide_banner", "-encoders"], text=True):
        pytest.skip("libopus encoder required")
    reference = tmp_path / "reference.mkv"
    frames = tmp_path / "frames.npy"
    output = tmp_path / "local.mkv"
    duration = 73 / 24
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=s=64x32:r=24:d={duration}",
        "-f", "lavfi", "-i", f"sine=sample_rate={rate}:duration={duration}",
        "-c:v", "ffv1", "-c:a", codec, "-avoid_negative_ts", "disabled", str(reference),
    ], check=True)
    np.save(frames, np.zeros((73, 32, 64, 3), dtype=np.uint8))
    candidate.export_candidate(reference, frames, output)
    assert samples(reference) == samples(output) != b""
    if codec == "libopus":
        packets = candidate._audio_packets(output)[0][1]
        assert any(side.get("discard_padding", 0) > 0
                   for side in packets[-1]["side_data_list"])


def test_empty_frames_cli(tmp_path, monkeypatch, capsys):
    reference, frames, output = shot(tmp_path)
    frames.write_bytes(b"")
    monkeypatch.setattr(sys, "argv", ["candidate", str(reference), str(frames), str(output)])
    with pytest.raises(SystemExit) as error:
        candidate.main()
    assert error.value.code == 2
    assert "error:" in capsys.readouterr().err
    assert not output.exists()


def test_extra_decoded_frame(tmp_path):
    reference, frames, _ = shot(tmp_path)
    with pytest.raises(ValueError, match="extra candidate frame"):
        candidate._verify_pixels(reference, np.zeros_like(np.load(frames)[:-1]))


def test_opencv_error_cli(tmp_path, monkeypatch, capsys):
    reference, frames, output = shot(tmp_path)

    def fail_capture(path):
        raise cv2.error("cannot decode candidate")

    monkeypatch.setattr(cv2, "VideoCapture", fail_capture)
    monkeypatch.setattr(sys, "argv", ["candidate", str(reference), str(frames), str(output)])
    with pytest.raises(SystemExit) as error:
        candidate.main()
    assert error.value.code == 2
    assert "cannot decode candidate" in capsys.readouterr().err
    assert set(tmp_path.iterdir()) == {reference, frames}
