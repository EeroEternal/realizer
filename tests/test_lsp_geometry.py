import json
import shutil

import pytest

pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from realizer.film_camera_eval import projection_error
from realizer.film_lsp_eval import _sha256
from realizer.film_lsp_geometry import ARMS, Review, _paired, _review, compare
from realizer.film_lsp_media import encode_video


def test_compare_only_common_surfaces():
    def stream(lost):
        errors = np.arange(20, dtype=float)
        errors[lost] = np.nan
        return [({"frame": 3, "matched": 16}, errors)]

    report = _paired([stream(slice(i, i + 4)) for i in (0, 4, 2)])
    assert report["samples"][0]["common"] == 12
    assert report["mean_median_px"] == dict.fromkeys(ARMS, 13.5)
    report = _paired([stream(slice(i, i + 4)) for i in (0, 4, 8)])
    assert report["samples"][0]["common"] == 8
    assert report["status"] == "inconclusive"
    assert report["transport_minus_px"] == {"unguided": None, "geometry": None}


def review(digest):
    return {
        "reviewer": "A",
        "sha256": digest,
        "playback_rate": 1,
        "bent_lines": [{"start": 1, "stop": 4, "evidence": "窗框"},
                       {"start": 3, "stop": 5, "evidence": "门框"}],
        "occlusion_ghosts": [],
        "repeated_texture": None,
    }


def test_bind_review_and_check_windows():
    data = review("0" * 64)
    record = Review.model_validate(data)
    with pytest.raises(ValueError, match="SHA-256"):
        _review(record, "1" * 64, 22)
    with pytest.raises(ValueError, match="range"):
        _review(record, record.sha256, 4)
    data["playback_rate"] = 2
    with pytest.raises(ValueError):
        Review.model_validate(data)


def plan(tmp_path, runs):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({
        "manifest": "manifest.json", "model_revision": "synthetic",
        "generation_input": "rng-11", "prompt": "translation",
        "scheduler": "none", "steps": 1, "precision": "uint8", "runs": runs,
    }))
    return path


def test_invalid_groups(tmp_path):
    run = {"seed": 1947, **{k: {"video": "test.mkv"} for k in ARMS}}
    with pytest.raises(ValueError, match="duplicate seed"):
        compare(plan(tmp_path, [run, run]))
    with pytest.raises(ValueError, match="transport"):
        compare(plan(tmp_path, [{**run, "transport": None}]))
    (tmp_path / "manifest.json").write_text(json.dumps([
        {"camera": {"poses": [0] * 124}, "trajectory_tracks": [[]] * 6}
    ]))
    with pytest.raises(ValueError, match="trajectory"):
        compare(plan(tmp_path, [run]))


@pytest.mark.skipif(not all(map(shutil.which, ("ffmpeg", "ffprobe"))), reason="needs FFmpeg")
def test_transport_on_lossless_mkv(tmp_path):
    image = np.random.default_rng(11).integers(0, 256, (192, 320), dtype=np.uint8)
    tracks = [
        [[(x + 0.5) / 320, (y + 0.5) / 192, (x + step + 0.5) / 320, (y + 0.5) / 192, 2]
         for x in range(60, 240, 20) for y in range(48, 160, 24)]
        for step in range(1, 37)
    ]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([
        {"camera": {"poses": list(range(124))}, "trajectory_tracks": tracks}
    ]))
    run = {"seed": 1947}
    for arm, shift in zip(ARMS, (0, 18, 36), strict=True):
        path = tmp_path / f"{arm}.mkv"
        with encode_video(None, path, "24", 320, 192) as output:
            for i in range(124):
                frame = np.roll(image, round(i * shift / 123), axis=1)
                output.write(np.repeat(frame[:, :, None], 3, axis=2).tobytes())
        run[arm] = {"video": path.name}
    run["transport"]["review"] = review(_sha256(path))
    result = compare(plan(tmp_path, [run]))["runs"][0]
    assert result["status"] == "measured"
    assert result["samples"][-1]["frame"] == 123
    assert result["transport_minus_px"]["unguided"] == pytest.approx(-18.5, abs=0.1)
    assert result["transport_minus_px"]["geometry"] == pytest.approx(-9.25, abs=0.2)
    assert result["clips"]["transport"]["affected_frames"] == {
        "bent_lines": 4, "occlusion_ghosts": 0, "repeated_texture": None,
    }
    assert result["clips"]["geometry"]["affected_frames"] is None
    assert projection_error(path, [[]])["mean_median_px"] is None
    with encode_video(None, tmp_path / "wrong.mkv", "25", 320, 192) as output:
        for _ in range(124):
            output.write(bytes(320 * 192 * 3))
    wrong = {**run, "unguided": {"video": "wrong.mkv"}}
    with pytest.raises(ValueError, match="constant-rate"):
        compare(plan(tmp_path, [wrong]))
    run["geometry"] = run["unguided"]
    with pytest.raises(ValueError, match="reused"):
        compare(plan(tmp_path, [run]))
