import hashlib
import json
import shutil
import sys

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from realizer.film_lsp_baseline import Registration, Shot, baseline, compare, main


def write_clip(path, frames):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 24, (32, 32))
    if not writer.isOpened():
        pytest.skip("FFV1 with Matroska required")
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


@pytest.fixture
def plan(tmp_path):
    seeds = [1947, 1948, 1949]
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(dict(
        shot="车窗", model_revision="test-v1", generation_input="first.png", prompt="test",
        scheduler="test", precision="bf16", steps=24, fps=24, seeds=seeds, start=1, stop=3,
    )))
    labels = np.zeros((4, 32, 32), np.uint8)
    labels[1:3, 8, 8] = 1
    labels[1:3, 9, 8] = 2
    labels[1:3, 10, 8] = 3
    cv2.imwrite(str(tmp_path / "first.png"), labels[0])
    for seed in seeds:
        folder = tmp_path / str(seed)
        folder.mkdir()
        if seed == 1949:
            labels[2, 8, 8] = 0
            labels[2, 20, 20] = 1
        np.save(folder / "labels.npy", labels)
        frames = np.full((4, 32, 32, 3), seed % 100, np.uint8)
        write_clip(folder / "reference.mkv", frames)
        shutil.copyfile(folder / "reference.mkv", folder / "replay.mkv")
        write_clip(folder / "vae.mkv", frames + 1)
        write_clip(folder / "retake.mkv", frames + 5)
        frames[labels == 1] += 30
        if seed == 1948:
            frames[1, 9, 8] += 4
        write_clip(folder / "local.mkv", frames)
    return path


def register(plan, data):
    measured = plan.with_name("baseline.json")
    measured.write_text(data)
    registration = plan.with_name("limits.json")
    limits = {key: dict(mae=1, max_abs=1) for key in Registration.model_fields
              if key != "baseline_sha256"}
    limits["baseline_sha256"] = hashlib.sha256(measured.read_bytes()).hexdigest()
    registration.write_text(json.dumps(limits))
    return measured, registration


def test_cli_comparison(plan, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["baseline", "measure", str(plan)])
    main()
    measured, limits = register(plan, capsys.readouterr().out)
    digest = hashlib.sha256(limits.read_bytes()).hexdigest()
    monkeypatch.setattr(sys, "argv", [
        "baseline", "compare", str(plan), str(measured), str(limits),
        "--registration-sha256", digest,
    ])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["registration_sha256"] == hashlib.sha256(limits.read_bytes()).hexdigest()
    results = report["results"]
    first = results["1947"]
    assert first["replay"]["regions"]["background"]["mae"] == 0
    assert first["vae"]["drift"]["status"] == "within_limits"
    assert "background.mae" in first["retake"]["drift"]["exceeded"]
    assert first["local"]["regions"]["target"]["mae"] == 30
    assert first["local"]["drift"]["status"] == "within_limits"
    assert results["1948"]["local"]["drift"]["exceeded"] == ["protected.mae", "protected.max_abs"]
    assert results["1949"]["local"]["drift"] == {
        "status": "incomplete", "unmeasured": ["boundary_flicker"], "exceeded": [],
    }


@pytest.mark.parametrize("changed", ["limits.json", "baseline.json", "plan.json", "1947/labels.npy",
                                     "1948/replay.mkv", "first.png", "1949/reference.mkv"])
def test_reject_baseline_drift(plan, changed):
    measured, limits = register(plan, json.dumps(baseline(plan)))
    digest = hashlib.sha256(limits.read_bytes()).hexdigest()
    if changed == "plan.json":
        plan.write_text(plan.read_text().replace("bf16", "fp16"))
    else:
        with (plan.parent / changed).open("ab") as file:
            file.write(b" ")
    with pytest.raises(ValueError, match="changed|digest"):
        compare(plan, measured, limits, digest)


@pytest.mark.parametrize("seeds", [[1, 2], [1, 2, 2], [1, -1, 2], [True, 2, 3]])
def test_require_fixed_distinct_seeds(plan, seeds):
    with pytest.raises(ValueError):
        Shot.model_validate({**json.loads(plan.read_text()), "seeds": seeds})


def test_reject_empty_window_and_wrong_fps(plan):
    data = json.loads(plan.read_text())
    plan.write_text(json.dumps({**data, "fps": 25}))
    with pytest.raises(ValueError, match="frame rate"):
        baseline(plan)
    plan.write_text(json.dumps({**data, "stop": 1, "start": 0}))
    with pytest.raises(ValueError, match="visible target"):
        baseline(plan)


@pytest.mark.parametrize("value", [-1, float("nan"), 256, True])
def test_reject_invalid_tolerances(plan, value):
    _, limits = register(plan, "{}")
    data = json.loads(limits.read_text())
    data["background"]["mae"] = value
    with pytest.raises(ValueError):
        Registration.model_validate(data)
