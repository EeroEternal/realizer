import hashlib
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from h3_local_repair import editable_tokens
from h3_mask_preflight import coverage, main, preflight


def test_moving_target_and_overlapping_vetoes():
    labels = torch.zeros(5, 32, 96, dtype=torch.uint8)
    labels[1, 0, :2] = 1
    labels[1, 1, :2] = 3  # Window veto wins for the first bin.
    labels[2, 0, 0] = 1
    labels[2, 0, 32:35] = 1
    labels[3, 1, 32] = 2
    labels[3, 0, 64:68] = 1
    labels[4, 1, 64:66] = torch.tensor([2, 3])
    report = coverage(labels, start=1, stop=5)
    assert report["grid_shape"] == [2, 1, 3]
    assert report["status"] == "partial"
    assert report["target_coverage"] == 0.1
    assert report["blocked_target_pixels"] == {
        "protected": 3, "occluded": 4, "outside_window": 2,
    }
    assert report["editable_tokens"] == editable_tokens(labels, start=1, stop=5).sum() == 1
    assert report["editable_background_pixels"] == 3 * 1024 - 1
    assert report["frames"][-1] == {
        "frame": 4, "bin": 1, "target_pixels": 0, "editable_target_pixels": 0,
        "editable_background_pixels": 1024,
    }


@pytest.fixture
def plan(tmp_path):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(dict(
        shot="车窗", model_revision="test", generation_input="input.jpg", prompt="test",
        scheduler="test", precision="bf16", steps=24, fps=24,
        seeds=[1947, 1948, 1949], start=0, stop=22,
    )))
    for seed in (1947, 1948, 1949):
        folder = tmp_path / str(seed)
        folder.mkdir()
        labels = np.zeros((22, 32, 32), dtype=np.uint8)
        if seed == 1947:
            labels.fill(1)
        elif seed == 1948:
            labels[0, 2, 2] = 1
            labels[1, 1, 1] = 2
        np.save(folder / "labels.npy", labels)
        writer = cv2.VideoWriter(
            str(folder / "reference.mkv"), cv2.VideoWriter_fourcc(*"FFV1"), 24, (32, 32)
        )
        if not writer.isOpened():
            pytest.skip("requires FFV1")
        for _ in labels:
            writer.write(np.zeros((32, 32, 3), np.uint8))
        writer.release()
    return path


def test_preflight_cli(plan, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["preflight", str(plan)])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["shape"] == [22, 32, 32]
    seeds = result["seeds"]
    assert seeds["1947"]["status"] == "full"
    assert seeds["1947"]["editable_tokens"] == 7
    assert seeds["1947"]["editable_background_pixels"] == 0
    assert seeds["1948"]["status"] == "blocked"
    assert seeds["1948"]["target_coverage"] == 0
    assert seeds["1949"]["status"] == "empty"
    assert seeds["1949"]["target_coverage"] is None
    for seed, report in seeds.items():
        for name in ("labels.npy", "reference.mkv"):
            digest = hashlib.sha256((plan.parent / seed / name).read_bytes()).hexdigest()
            assert report[name.split(".")[0] + "_sha256"] == digest


def test_invalid_later_seed(plan):
    np.save(plan.parent / "1949/labels.npy", np.zeros((22, 64, 32), dtype=np.uint8))
    with pytest.raises(ValueError, match="1949: inconsistent"):
        preflight(plan)


@pytest.mark.parametrize("change, error", [
    ({"fps": 25}, "frame rate"),
    ({"stop": 23}, "window"),
])
def test_plan_mismatch(plan, change, error):
    plan.write_text(json.dumps({**json.loads(plan.read_text()), **change}))
    with pytest.raises(ValueError, match=error):
        preflight(plan)
