import hashlib
import json
import shutil
import subprocess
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


requires_media = pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="requires FFmpeg tools"
)


def screening_args(plan, directory):
    measured, registration = register(plan, json.dumps(baseline(plan)))
    return [
        "baseline", "compare", str(plan), str(measured), str(registration),
        "--registration-sha256", hashlib.sha256(registration.read_bytes()).hexdigest(),
        "--review-dir", str(directory),
    ]


@requires_media
def test_screening(plan, monkeypatch, capsys):
    directory = plan.parent / "screening"
    ref = plan.parent / "1947/reference.mkv"
    subprocess.run([
        "ffmpeg", "-v", "error", "-i", str(ref.with_name("replay.mkv")),
        "-f", "lavfi", "-i", "sine=duration=0.25", "-c:v", "copy", "-c:a", "pcm_s16le",
        "-y", str(ref),
    ], check=True)
    monkeypatch.setattr(sys, "argv", screening_args(plan, directory))
    main()
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads((directory / "comparison.json").read_text())
    assert report["results"]["1948"]["local"]["drift"]["status"] == "exceeded"
    for seed in (1947, 1948, 1949):
        entry = report["screening"][str(seed)]
        path = directory / entry["file"]
        assert entry["audio_tracks"] == int(seed == 1947)
        assert entry["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        capture = cv2.VideoCapture(str(path))
        try:
            assert capture.get(cv2.CAP_PROP_FPS) == 24
            value = seed % 100
            for i in range(4):
                ok, sheet = capture.read()
                assert ok and sheet.shape == (112, 64, 3)
                assert np.all(sheet[24:56, :32] == value)
                assert np.all(sheet[24:56, 32:] == value + 5)
                overlay = sheet[80:, 32:]
                if i in (1, 2):
                    y = 20 if seed == 1949 and i == 2 else 8
                    assert np.all(sheet[80+y, y] == value + 30)
                    assert overlay[y, y, 2] > 127
                    assert np.all(overlay[y, y+1, 1:] > 127)
                    assert overlay[9, 8, 1] > 127 and overlay[10, 8, 0] > 127
                else:
                    assert np.all(overlay == value)
            assert not capture.read()[0]
        finally:
            capture.release()

    def audio(path):
        return subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a", "-c:a", "copy",
            "-f", "s16le", "-",
        ])

    assert audio(ref) == audio(directory / "1947.mkv") != b""
    with pytest.raises(SystemExit):
        main()
    assert report == json.loads((directory / "comparison.json").read_text())


@requires_media
def test_screening_rejects_shifted_video_and_cleans_partial_output(plan, monkeypatch, capsys):
    directory = plan.parent / "screening"
    candidate = plan.parent / "1948/local.mkv"
    subprocess.run([
        "ffmpeg", "-v", "error", "-itsoffset", "0.1", "-i", str(candidate.with_name("retake.mkv")),
        "-c", "copy", "-y", str(candidate),
    ], check=True)
    monkeypatch.setattr(sys, "argv", screening_args(plan, directory))
    with pytest.raises(SystemExit):
        main()
    assert "zero-based" in capsys.readouterr().err
    assert not directory.exists()


@requires_media
def test_blind_review_and_tally(plan, monkeypatch, capsys):
    directory = plan.parent / "blind"
    ref = plan.parent / "1947/reference.mkv"
    subprocess.run([
        "ffmpeg", "-v", "error", "-i", str(ref.with_name("replay.mkv")),
        "-f", "lavfi", "-i", "sine=duration=0.25", "-c:v", "copy", "-c:a", "pcm_s16le",
        "-metadata", "title=1947-reference", "-y", str(ref),
    ], check=True)
    args = screening_args(plan, directory)
    args[-2] = "--blind-dir"
    monkeypatch.setattr(sys, "argv", args)
    main()
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads((directory / "comparison.json").read_text())
    assert report["results"]["1948"]["local"]["drift"]["status"] == "exceeded"
    public = directory / "review"
    ballot = json.loads((public / "ballot.json").read_text())
    assert set(ballot) == {"reviewer", "comparison_sha256", "votes"}
    assert len(ballot["votes"]) == 9
    assert {p.name for p in public.iterdir()} == {"ballot.json", *report["blind"]}
    for vote in ballot["votes"]:
        assert set(vote) == {"file", "sha256", "choice", "reason"}
        entry = report["blind"][vote["file"]]
        path = public / vote["file"]
        assert vote["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        info = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path),
        ]))
        assert [s["codec_type"] for s in info["streams"]] == ["video"]
        assert "1947-reference" not in str(info)
        seed, order = entry["seed"], entry["order"]
        capture = cv2.VideoCapture(str(path))
        try:
            assert capture.get(cv2.CAP_PROP_FPS) == 24
            for i in range(4):
                ok, frame = capture.read()
                assert ok and frame.shape == (56, 64, 3)
                y = 20 if seed == "1949" and i == 2 else 8
                for j, mode in enumerate(order):
                    delta = {"reference": 0, "retake": 5, "local": 30 if i in (1, 2) else 0}[mode]
                    assert np.all(frame[24+y, 32*j+y] == int(seed) % 100 + delta)
            assert not capture.read()[0]
        finally:
            capture.release()
        vote["reason"] = "可见斑点"
        if "local" in order:
            winner = "local" if "reference" in order else "retake"
            vote["choice"] = "AB"[order.index(winner)]
        else:
            vote["choice"] = "tie" if seed == "1947" else "unusable"

    ballot["reviewer"] = "human-1"
    ballot["votes"].reverse()
    filled = plan.parent / "filled.json"
    filled.write_text(json.dumps(ballot))
    monkeypatch.setattr(sys, "argv", ["baseline", "tally", str(directory), str(filled)])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["counts"] == {
        "local_vs_reference": dict(win=3, tie=0, loss=0, unusable=0),
        "local_vs_retake": dict(win=0, tie=0, loss=3, unusable=0),
        "retake_vs_reference": dict(win=0, tie=1, loss=0, unusable=2),
    }
    assert len(result["results"]) == 9
    assert all(r["reason"] == "可见斑点" for r in result["results"])

    votes = ballot["votes"]
    for invalid in [
        {"votes": votes[:-1]}, {"votes": votes[:-1] + votes[:1]},
        {"comparison_sha256": "0" * 64}, {"reviewer": " "},
        *({"votes": [{**votes[0], **edit}, *votes[1:]]}
          for edit in ({"reason": ""}, {"choice": "local"}, {"sha256": "0" * 64})),
    ]:
        filled.write_text(json.dumps({**ballot, **invalid}))
        with pytest.raises(SystemExit):
            main()
        capsys.readouterr()
    # Even a matching manifest digest cannot excuse a duplicated matchup.
    manifest = directory / "comparison.json"
    original = manifest.read_bytes()
    first, second = (report["blind"][v["file"]] for v in votes[:2])
    second.update(seed=first["seed"], order=first["order"][::-1])
    manifest.write_text(json.dumps(report))
    changed = hashlib.sha256(manifest.read_bytes()).hexdigest()
    filled.write_text(json.dumps({**ballot, "comparison_sha256": changed}))
    with pytest.raises(SystemExit):
        main()
    assert "repeated comparison" in capsys.readouterr().err
    manifest.write_bytes(original)
    filled.write_text(json.dumps(ballot))
    (public / votes[0]["file"]).write_bytes(b"changed")
    with pytest.raises(SystemExit):
        main()
    assert "video digest changed" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        main()
    assert (public / votes[0]["file"]).read_bytes() == b"changed"


def test_blind_review_cleans_partial_output(plan, monkeypatch):
    from realizer import film_lsp_blind

    def fail(paths, output, run):
        output.write_bytes(b"partial")
        raise ValueError("failed render")

    monkeypatch.setattr(film_lsp_blind, "_render", fail)
    directory = plan.parent / "blind"
    args = screening_args(plan, directory)
    args[-2] = "--blind-dir"
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        main()
    assert not directory.exists()


def test_summarize_blind_review(plan, monkeypatch, capsys):
    from realizer import film_lsp_blind

    # Exercise manifest generation and counting independently of the video codec.
    def render(paths, output, run):
        output.write_bytes(output.name.encode())

    monkeypatch.setattr(film_lsp_blind, "_render", render)
    directory = plan.parent / "blind"
    args = screening_args(plan, directory)
    args[-2] = "--blind-dir"
    monkeypatch.setattr(sys, "argv", args)
    main()
    report = json.loads(capsys.readouterr().out)
    ballot = json.loads((directory / "review/ballot.json").read_text())
    first, second = (plan.parent / name for name in ("one.json", "two.json"))
    for reviewer, path in (("one", first), ("two", second)):
        ballot["reviewer"] = reviewer
        ballot["votes"].reverse()
        for vote in ballot["votes"]:
            entry = report["blind"][vote["file"]]
            order = entry["order"]
            vote["reason"] = f"{reviewer} 的依据"
            if "local" not in order:
                vote["choice"] = "unusable"
            elif "reference" in order and reviewer == "two":
                vote["choice"] = {"1947": "tie", "1948": "AB"[order.index("reference")],
                                  "1949": "unusable"}[entry["seed"]]
            else:
                vote["choice"] = "AB"[order.index("local")]
        path.write_text(json.dumps(ballot))

    monkeypatch.setattr(sys, "argv", ["baseline", "summarize", str(directory), str(first), str(second)])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["comparison_sha256"] == ballot["comparison_sha256"]
    assert result["registration_sha256"] == report["registration_sha256"]
    assert result["reviewers"] == ["one", "two"]
    assert result["counts"] == {
        "local_vs_reference": dict(win=3, tie=1, loss=1, unusable=1),
        "local_vs_retake": dict(win=6, tie=0, loss=0, unusable=0),
        "retake_vs_reference": dict(win=0, tie=0, loss=0, unusable=6),
    }
    for seed, data in result["seeds"].items():
        assert data["drift"] == {k: v["drift"] for k, v in report["results"][seed].items()}
        pairs = data["comparisons"]
        assert not pairs["local_vs_retake"]["vote_review_required"]
        assert pairs["retake_vs_reference"]["vote_review_required"]
        group = pairs["local_vs_reference"]
        assert group["vote_review_required"] and group["disagreement"] == (seed != "1949")
        assert [v["reviewer"] for v in group["votes"]] == ["one", "two"]
        assert group["votes"][1]["reason"] == "two 的依据"
        assert group["counts"][{"1947": "tie", "1948": "loss", "1949": "unusable"}[seed]] == 1

    for invalid, message in [
        ({"reviewer": " one "}, "distinct reviewers"),
        ({"comparison_sha256": "0" * 64}, "comparison digest"),
        ({"votes": ballot["votes"][1:]}, "one vote per pair"),
        ({"votes": [{**v, "sha256": "0" * 64} for v in ballot["votes"]]}, "video digest"),
    ]:
        second.write_text(json.dumps({**ballot, **invalid}))
        with pytest.raises(SystemExit):
            main()
        output = capsys.readouterr()
        assert not output.out and message in output.err
    with pytest.raises(ValueError, match="distinct reviewers"):
        film_lsp_blind.summarize(directory, [first])


def add_tracks(path, frequency=700, delay="0.05"):
    source = path.with_suffix(".silent.mkv")
    path.rename(source)
    subprocess.run([
        "ffmpeg", "-v", "error", "-i", str(source),
        "-f", "lavfi", "-i", "sine=duration=0.25",
        "-itsoffset", delay, "-f", "lavfi", "-i", f"sine=frequency={frequency}:duration=0.1",
        "-map", "0:v", "-map", "1:a", "-map", "2:a",
        "-c:v", "copy", "-c:a", "pcm_s16le", str(path),
    ], check=True)


@requires_media
def test_verify_media_blind_panel(plan, monkeypatch, capsys):
    folder = plan.parent / "1948"
    for mode in ("reference", "local", "retake"):
        add_tracks(folder / f"{mode}.mkv")
    directory = plan.parent / "blind"
    args = screening_args(plan, directory)
    args[-2] = "--blind-dir"
    monkeypatch.setattr(sys, "argv", [*args, "--verify-media"])
    main()
    report = json.loads(capsys.readouterr().out)
    ballot = json.loads((directory / "review/ballot.json").read_text())
    assert "media_verification" not in ballot
    for vote in ballot["votes"]:
        vote.update(choice="tie", reason="相当")
    paths = [plan.parent / f"{name}.json" for name in ("one", "two")]
    for path in paths:
        path.write_text(json.dumps({**ballot, "reviewer": path.stem}))
    monkeypatch.setattr(sys, "argv", ["baseline", "summarize", str(directory), *map(str, paths)])
    main()
    panel = json.loads(capsys.readouterr().out)
    for seed in ("1947", "1948", "1949"):
        verification = report["media_verification"][seed]
        assert verification == {
            "verified_modes": ["local", "retake"], "frames": 4, "frame_rate": "24",
            "audio_tracks": 2 if seed == "1948" else 0,
        }
        assert panel["seeds"][seed]["media_verification"] == verification
    assert panel["seeds"]["1948"]["drift"]["local"]["status"] == "exceeded"


@requires_media
@pytest.mark.parametrize("mode,change,message", [
    ("local", "missing", "track count"),
    ("retake", "content", "audio packets"),
    ("local", "offset", "audio packets"),
    ("retake", "video", "zero-based"),
])
def test_verify_media_rejects_changes(plan, monkeypatch, capsys, mode, change, message):
    folder = plan.parent / "1948"
    path = folder / f"{mode}.mkv"
    if change == "video":
        source = path.with_suffix(".original.mkv")
        path.rename(source)
        subprocess.run([
            "ffmpeg", "-v", "error", "-itsoffset", "0.1", "-i", str(source),
            "-c", "copy", str(path),
        ], check=True)
    else:
        add_tracks(folder / "reference.mkv")
        if mode == "retake":
            add_tracks(folder / "local.mkv")
        if change == "content":
            add_tracks(path, frequency=750)
        elif change == "offset":
            add_tracks(path, delay="0.06")
    directory = plan.parent / "screening"
    args = screening_args(plan, directory)
    monkeypatch.setattr(sys, "argv", [*args, "--verify-media"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert f"1948/{mode}" in captured.err and message in captured.err
    assert not captured.out and not directory.exists()


@pytest.fixture
def comparison_file(plan):
    return comparison_file_from_plan(plan)


def comparison_file_from_plan(plan):
    measured, limits = register(plan, json.dumps(baseline(plan)))
    report = compare(plan, measured, limits, hashlib.sha256(limits.read_bytes()).hexdigest())
    comparison = plan.with_name("comparison.json")
    comparison.write_text(json.dumps(report))
    return comparison


@pytest.fixture
def costs(comparison_file):
    comparison = comparison_file
    report = json.loads(comparison.read_bytes())
    attempt = dict(gpu_seconds=1.5, peak_gpu_bytes=10, checkpoint_bytes=0)
    runs = [
        dict(seed=seed, shared=[dict(attempt, checkpoint_bytes=20)], local=[attempt],
             retake=[attempt], keep="reference", reason="接缝")
        for seed in report["shot"]["seeds"]
    ]
    runs[1]["local"].insert(0, dict(attempt, failure="OOM", peak_gpu_bytes=50, checkpoint_bytes=2))
    return comparison, dict(comparison_sha256=hashlib.sha256(comparison.read_bytes()).hexdigest(),
                            runs=runs)


@pytest.mark.parametrize("accepted", [0, 2])
def test_costs_cli(costs, accepted, monkeypatch, capsys):
    comparison, data = costs
    for run, mode in zip(data["runs"][:accepted], ("local", "retake")):
        run.update(keep=mode, reason="人工选择")
    ledger = comparison.with_name("ledger.json")
    ledger.write_text(json.dumps(data))
    monkeypatch.setattr(sys, "argv", ["baseline", "costs", str(comparison), str(ledger)])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["total"] == dict(gpu_seconds=15, peak_gpu_bytes=50, checkpoint_bytes=62, retries=1)
    assert result["by_stage"]["local"] == dict(
        gpu_seconds=6, peak_gpu_bytes=50, checkpoint_bytes=2, retries=1,
    )
    assert result["by_stage"]["shared"]["checkpoint_bytes"] == 60
    assert result["ledger_sha256"] == hashlib.sha256(ledger.read_bytes()).hexdigest()
    assert result["accepted_edits"] == accepted
    assert result["gpu_seconds_per_accepted_edit"] == (7.5 if accepted else None)
    assert result["seeds"]["1949"]["reason"] == "接缝"
    seed = result["seeds"]["1948"]
    assert seed["total"]["gpu_seconds"] == 6
    assert seed["local"][0]["failure"] == "OOM"
    assert seed["drift"]["local"]["exceeded"] == ["protected.mae", "protected.max_abs"]


def test_costs_reject_inconsistent_ledger(costs):
    from copy import deepcopy

    from realizer.film_lsp_cost import summarize_costs

    comparison, data = costs
    ledger = comparison.with_name("ledger.json")
    for mutate in (
        lambda d: d.update(comparison_sha256="0" * 64),
        lambda d: d["runs"].pop(),
        lambda d: d["runs"].append(d["runs"][0]),
        lambda d: d["runs"][0].update(seed=999),
        lambda d: d["runs"][0].update(reason=" ", keep="local"),
        lambda d: d["runs"][0].update(shared=[]),
        lambda d: d["runs"][1]["local"].pop(),
        lambda d: d["runs"][1]["local"][0].pop("failure"),
        lambda d: d["runs"][0]["retake"][0].update(gpu_seconds=float("inf")),
        lambda d: d["runs"][0]["shared"][0].update(checkpoint_bytes=-1),
        lambda d: d["runs"][0]["local"][0].update(peak_gpu_bytes=True),
    ):
        invalid = deepcopy(data)
        mutate(invalid)
        ledger.write_text(json.dumps(invalid))
        with pytest.raises(ValueError):
            summarize_costs(comparison, ledger)


@pytest.fixture
def defects(comparison_file, monkeypatch):
    root = comparison_file.parent
    for seed in (1947, 1948, 1949):
        folder = root / str(seed)
        for mode in ("reference", "local", "retake"):
            labels = np.zeros((4, 32, 32), np.uint8)
            if mode == "reference":
                labels[1:3, 0, 0] = 1
            elif mode == "local":
                labels[0, 0, 0] = 1
                labels[1, 0, :2 * (seed - 1947)] = 1
            np.save(folder / f"{mode}.defect.npy", labels)
            review = dict(
                video_sha256=hashlib.sha256((folder / f"{mode}.mkv").read_bytes()).hexdigest(),
                reviewer="test", defect="斑点", evidence="首帧疑似斑点",
                confidence=0.85 if mode == "local" else 0.9, uncertain=mode == "retake",
                spans=[dict(start=0, stop=1, left=0, top=0, right=1, bottom=1)],
            )
            (folder / f"{mode}.review.json").write_text(json.dumps(review))
    monkeypatch.setattr(sys, "argv", [
        "baseline", "defects", str(comparison_file), str(root), "--min-confidence", "0.9",
    ])
    return comparison_file


def test_defects_three_way(defects, capsys):
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["comparison_sha256"] == hashlib.sha256(defects.read_bytes()).hexdigest()
    assert report["inside_pixel_change_counts"] == {
        "local": dict(reduced=1, unchanged=1, increased=1),
        "retake": dict(reduced=3, unchanged=0, increased=0),
    }
    first = report["seeds"]["1947"]
    assert first["manual_review"] == ["local", "retake"]
    assert first["delta_from_reference"]["local"] == dict(
        inside_frames=-2, inside_pixels=-2, outside_frames=1, outside_pixels=1,
    )
    local = first["reviews"]["local"]
    assert local["temporal_iou"] == local["region_iou"] == 1
    assert local["false_positive_frames"] == 0
    assert first["reviews"]["reference"]["missed_frames"] == 2
    assert first["reviews"]["retake"]["false_positive_pixels"] == 1
    assert report["seeds"]["1948"]["drift"]["local"]["status"] == "exceeded"
    assert report["seeds"]["1949"]["drift"]["local"]["status"] == "incomplete"


@pytest.mark.parametrize("change", ["missing", "video", "review", "defect", "shape", "labels"])
def test_defects_reject_mismatches(defects, capsys, change):
    folder = defects.parent / "1948"
    path = folder / "local.review.json"
    if change == "missing":
        path.unlink()
    elif change == "video":
        shutil.copyfile(folder / "reference.mkv", folder / "local.mkv")
    elif change in ("review", "defect"):
        data = json.loads(path.read_bytes())
        if change == "review":
            data["video_sha256"] = "0" * 64
        else:
            data["defect"] = "接缝"
        path.write_text(json.dumps(data))
    else:
        shape = (3 if change == "shape" else 4, 32, 32)
        np.save(folder / "local.defect.npy", np.full(shape, 2, np.uint8))
    with pytest.raises(SystemExit) as exc:
        main()
    result = capsys.readouterr()
    assert exc.value.code == 2 and not result.out
    assert "1948/local" in result.err


@pytest.fixture
def identity(comparison_file, monkeypatch):
    from contextlib import nullcontext

    pytest.importorskip("PIL")
    from realizer import film_lsp_identity as module

    root = comparison_file.parent
    for name in ("face.task", "sface.onnx"):
        (root / name).write_bytes(name.encode())
    monkeypatch.setenv("REALIZER_MODEL_DIR", str(root))
    monkeypatch.setattr(module, "detector", nullcontext)
    monkeypatch.setattr(module, "sface_encoder", object)
    monkeypatch.setattr(module, "version", lambda name: "test")

    def extract(frame, reader, encoder):
        # The moving target identifies local, while the uniform offset identifies retake.
        if frame[0, 0, 0] == 52:
            return None
        vector = [0.6, 0.8] if frame.max() > 70 else [1.0, 0.0]
        return (np.array(vector),)

    monkeypatch.setattr(module, "extract", extract)
    monkeypatch.setattr(sys, "argv", ["baseline", "identity", str(comparison_file), str(root)])
    return comparison_file


@requires_media
def test_identity_same_frame_drift(identity, capsys):
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["comparison_sha256"] == hashlib.sha256(identity.read_bytes()).hexdigest()
    assert result["model_sha256"]["face.task"] == hashlib.sha256(b"face.task").hexdigest()
    assert list(result["seeds"]) == ["1947", "1948", "1949"]
    first = result["seeds"]["1947"]
    inside = first["inside"]
    assert inside["missing_frames"]["retake"] == [1, 2]
    assert inside["delta_from_replay"]["retake"] == {
        "matched": 0, "median": None, "p10": None, "worst_frame": None,
    }
    assert inside["similarity"]["vae"]["median"] == 1
    assert inside["similarity"]["local"]["median"] == 0.6
    assert inside["delta_from_replay"]["local"] == {
        "matched": 2, "median": -0.4, "p10": -0.4, "worst_frame": 1,
    }
    assert first["outside"]["delta_from_replay"]["local"]["median"] == 0
    assert result["seeds"]["1948"]["drift"]["local"]["status"] == "exceeded"


@requires_media
@pytest.mark.parametrize("mode", ["reference", "replay", "vae", "local", "retake"])
def test_identity_rejects_replaced_video(identity, capsys, mode):
    with (identity.parent / "1947" / f"{mode}.mkv").open("ab") as video:
        video.write(b"changed")
    with pytest.raises(SystemExit):
        main()
    assert f"1947/{mode}.mkv: video differs" in capsys.readouterr().err


def test_identity_rejects_misaligned_replay(identity, monkeypatch, capsys):
    from realizer import film_lsp_identity as module
    from realizer.film_lsp_media import VideoInfo

    def probe(path, frames, fps, size):
        shift = 0.001 if path.stem == "replay" else 0
        return VideoInfo("24", 0, tuple(i / fps + shift for i in range(frames)))

    monkeypatch.setattr(module, "probe_video", probe)
    with pytest.raises(SystemExit):
        main()
    assert "1947/replay.mkv: frame timestamps differ" in capsys.readouterr().err


def test_identity_pairs_only_shared_frames():
    pytest.importorskip("PIL")
    from realizer.film_lsp_identity import _region

    a, b = np.eye(2)
    vectors = {
        "reference": [a, a, a, None], "replay": [b, None, a, a],
        "local": [a, b, None, a], "retake": [a, a, a, a],
    }
    report = _region(vectors, range(4))
    assert report["similarity"]["local"]["matched"] == 2
    assert report["similarity"]["local"]["worst_frame"] == 1
    assert report["delta_from_replay"]["local"]["matched"] == 1
    assert report["delta_from_replay"]["local"]["median"] == 1
    assert report["delta_from_replay"]["retake"]["matched"] == 2
    assert _region(vectors, [])["similarity"]["local"]["median"] is None


@pytest.fixture
def syncnet_cli(comparison_file, monkeypatch):
    from realizer import film_lsp_syncnet as module

    root = comparison_file.parent
    for name in ("face.task", "syncnet_v2.model"):
        (root / name).write_bytes(name.encode())
    monkeypatch.setenv("REALIZER_MODEL_DIR", str(root))
    monkeypatch.setattr(module, "load_syncnet", object)
    monkeypatch.setattr(module, "version", lambda name: "test")
    monkeypatch.setattr(sys, "argv", ["baseline", "syncnet", str(comparison_file), str(root)])
    return comparison_file


@requires_media
def test_syncnet_requires_one_track(syncnet_cli, capsys):
    with pytest.raises(SystemExit):
        main()
    out = capsys.readouterr()
    assert not out.out and "1947: expected exactly one dialogue track" in out.err


@requires_media
@pytest.mark.parametrize("codec,duration", [("pcm_s16le", 3), ("aac", 3), ("pcm_s16le", 4)])
def test_syncnet_compares_shared_windows(syncnet_cli, monkeypatch, capsys, codec, duration):
    from realizer import film_lsp_syncnet as module

    report = json.loads(syncnet_cli.read_bytes())
    report["shot"].update(start=12, stop=36)
    video = syncnet_cli.parent / "source.mkv"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=32x32:rate=24:duration=3",
        "-f", "lavfi", "-i", f"sine=sample_rate=32000:duration={duration}",
        "-c:v", "ffv1", "-c:a", codec, "-avoid_negative_ts", "disabled", str(video),
    ], check=True)
    digest = hashlib.sha256(video.read_bytes()).hexdigest()
    for seed, runs in report["results"].items():
        report["sha256"][f"{seed}/reference.mkv"] = digest
        for mode in module.MODES:
            shutil.copyfile(video, syncnet_cli.parent / seed / f"{mode}.mkv")
            if mode != "reference":
                runs[mode].update(frames=72, candidate_sha256=digest)
    syncnet_cli.write_text(json.dumps(report))

    audio = np.random.default_rng(42).normal(size=(71, 32))
    sync = module.sync
    if codec == "pcm_s16le" and duration == 3:
        monkeypatch.setattr(sync, "analyze", lambda *a, **kw: dict(frames=72, fps=24))
    else:
        # Exercise the real OpenCV decode and frame check without model weights.
        from unittest.mock import MagicMock
        from realizer.media import MediaError

        mp = pytest.importorskip("mediapipe")
        factory = MagicMock()
        monkeypatch.setattr(mp.tasks.vision.FaceLandmarker, "create_from_options", factory)
        with pytest.raises(MediaError, match="incomplete video decode"):
            sync.analyze(video, syncnet_cli.parent / "face.task", expected_frames=73)
    monkeypatch.setattr(sync, "audio_features", lambda model, pcm: audio)
    monkeypatch.setattr(sync, "shifted_audio", lambda model, pcm: {
        "-120": np.roll(audio, -3, axis=0), "120": np.roll(audio, 3, axis=0),
    }.items())

    def crops(path, report):
        mask = np.ones(len(audio), dtype=bool)
        mask[20 + module.MODES.index(path.stem)] = False
        return path.stem, mask

    def visual(model, mode):
        if mode == "retake":
            return np.zeros_like(audio)
        return np.roll(audio, -2 if mode == "local" else 0, axis=0)

    monkeypatch.setattr(sync, "crops", crops)
    monkeypatch.setattr(sync, "visual_features", visual)
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["comparison_sha256"] == hashlib.sha256(syncnet_cli.read_bytes()).hexdigest()
    assert set(result["seeds"]) == {"1947", "1948", "1949"}
    for seed in result["seeds"].values():
        timing = seed["timing"]
        assert timing["shared_windows"] == 68
        for key, windows in (("full", 44), ("inside", 20)):
            region = timing[key]
            assert region["delta_from_reference_ms"] == {"local": 80, "retake": None}
            assert region["manual_review"] == ["retake"]
            for run in region["runs"].values():
                assert run["scores"]["0"]["windows"] == windows

    with (syncnet_cli.parent / "1947/local.mkv").open("ab") as changed:
        changed.write(b"changed")
    with pytest.raises(SystemExit):
        main()
    out = capsys.readouterr()
    assert not out.out and "candidate changed" in out.err


@requires_media
def test_syncnet_rejects_late_audio(tmp_path):
    from realizer.film_lsp_syncnet import _check_audio_clock

    path = tmp_path / "late.mkv"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=32x32:duration=1",
        "-itsoffset", "0.1", "-f", "lavfi", "-i", "sine=duration=1",
        "-c:v", "ffv1", "-c:a", "pcm_s16le", str(path),
    ], check=True)
    with pytest.raises(ValueError, match="continuous audio"):
        _check_audio_clock(path)


@pytest.mark.parametrize("probe", [
    {"streams": []},
    {"streams": [{}]},
    {"streams": [{"sample_rate": "32000"}], "frames": [{}]},
    {"streams": [{"sample_rate": "32000"}], "frames": [{"best_effort_timestamp_time": "0"}]},
])
def test_syncnet_missing_audio_clock_includes_seed(syncnet_cli, monkeypatch, probe):
    from realizer import film_lsp_syncnet as module

    monkeypatch.setattr(module, "_verify_media", lambda *args: {"audio_tracks": 1})
    monkeypatch.setattr(subprocess, "check_output", lambda *args: json.dumps(probe))
    with pytest.raises(ValueError, match="1947: missing audio clock"):
        module.summarize_syncnet(syncnet_cli, syncnet_cli.parent)


@pytest.mark.parametrize("status", ["silent", "short_clip", "missing_or_short_audio"])
def test_syncnet_unmeasured(plan, monkeypatch, status):
    from realizer import film_lsp_syncnet as module

    def decode(path):
        if status == "missing_or_short_audio":
            raise module.sync.MissingDialogue("short audio")
        return np.array([int(status != "silent")])

    monkeypatch.setattr(module, "_check_audio_clock", lambda path: None)
    monkeypatch.setattr(module.sync, "decode_audio", decode)
    shot = Shot.model_validate_json(plan.read_bytes())
    result = module._diagnose(plan.parent, shot, {"frames": 4, "fps": 24}, None)
    assert result == {"status": status}


def dialogue_ledger(comparison):
    reviews = []
    for reviewer in ("甲", "乙"):
        reviews.append(dict(reviewer=reviewer, playback_rate=1, runs=[
            dict(seed=seed, heard="茶未凉", reference="natural", local="natural", retake="natural")
            for seed in (1947, 1948, 1949)
        ]))
    return dict(comparison_sha256=hashlib.sha256(comparison.read_bytes()).hexdigest(),
                expected="茶，未凉。", reviews=reviews)


@requires_media
def test_dialogue_full_speed(plan, monkeypatch, capsys):
    for seed in ("1947", "1948", "1949"):
        folder = plan.parent / seed
        for mode in ("reference", "local", "retake"):
            path = folder / f"{mode}.mkv"
            subprocess.run([
                "ffmpeg", "-v", "error", "-i", str(path), "-f", "lavfi", "-i",
                "sine=duration=0.17", "-c:v", "copy", "-c:a", "pcm_s16le", str(folder / "mux.mkv"),
            ], check=True)
            (folder / "mux.mkv").replace(path)
    comparison = comparison_file_from_plan(plan)
    ledger = dialogue_ledger(comparison)
    a, b = [r["runs"] for r in ledger["reviews"]]
    a[0]["heard"] = "茶 未凉！"
    a[1].update(heard="茶未冷", local="mismatch", note="嘴未动")
    b[1].update(heard="茶未凉了", retake="uncertain")
    a[2]["heard"] = None
    b[2]["heard"] = ""
    b.reverse()
    path = plan.parent / "dialogue.json"
    path.write_text(json.dumps(ledger))
    monkeypatch.setattr(sys, "argv", ["baseline", "dialogue", str(comparison), str(plan.parent), str(path)])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["ledger_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert result["manual_review_seeds"] == [1948, 1949]
    good, bad, unclear = result["seeds"].values()
    assert good["reviews"]["甲"]["cer"] == 0
    assert bad["reviews"]["甲"]["note"] == "嘴未动"
    assert bad["reviews"]["甲"]["cer"] == bad["reviews"]["乙"]["cer"] == 1 / 3
    assert set(bad["manual_review"]) == {
        "line_mismatch", "transcript_disagreement", "local.disagreement", "local.mismatch",
        "retake.disagreement", "retake.uncertain",
    }
    assert unclear["reviews"]["甲"]["cer"] is None
    assert unclear["reviews"]["乙"]["cer"] == 1
    assert "unclear" in unclear["manual_review"]
    shutil.copyfile(plan.parent / "1947/reference.mkv", plan.parent / "1947/local.mkv")
    with pytest.raises(SystemExit):
        main()
    assert "1947/local: candidate changed" in capsys.readouterr().err


@requires_media
def test_dialogue_rejects_incomplete_or_unbound_reviews(comparison_file):
    from realizer.film_lsp_dialogue import summarize_dialogue

    root = comparison_file.parent
    path = root / "dialogue.json"

    def reject(ledger, message):
        path.write_text(json.dumps(ledger))
        with pytest.raises(ValueError, match=message):
            summarize_dialogue(comparison_file, root, path)

    ledger = dialogue_ledger(comparison_file)
    reject(ledger, "1947: expected exactly one")
    reject(dict(ledger, comparison_sha256="0" * 64), "digest changed")
    reject(dict(ledger, expected=" ……"), "nonempty script")
    second = ledger["reviews"][1]
    second["playback_rate"] = 1.5
    reject(ledger, "playback_rate")
    second.update(playback_rate=1, reviewer="甲 ")
    reject(ledger, "duplicate reviewer")
    second["reviewer"] = "乙"
    second["runs"][0]["seed"] = 1948
    reject(ledger, "every seed exactly once")
