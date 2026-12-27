import asyncio
import json

import numpy as np
import pytest
from PIL import Image

from realizer import film
from realizer.config import Settings
from realizer.film_identity import export_actor, fit, similarity
from realizer.film_project import Project
from realizer.film_visemes import controls


def test_routes(tmp_path, monkeypatch):
    project = Project(
        title="test",
        actors={"M": {"appearance": "soldier"}},
        shots=[
            {
                "prompt": "close",
                "cast": {"M": {}},
                "camera": {"lens_mm": 85},
                "threshold": 0,
                "takes": 1,
            },
            {"prompt": "chase", "threshold": 0, "takes": 1},
            {"prompt": "empty plaza", "duration": 10, "threshold": 0, "takes": 1},
        ],
    )
    settings = Settings(
        data_dir=str(tmp_path / "files"),
        h3_provider="auto",
        film_backends=("h3", "omni", "sand"),
        h3_api_key="",
        sand_api_key="",
    )
    with pytest.raises(ValueError, match="API key"):
        asyncio.run(film.produce(project, tmp_path / "paid", settings))
    expected = ["h3", "omni", "sand"]
    asyncio.run(film.produce(project, tmp_path / "preview", settings, dry_run=True))

    def routes(name):
        return [
            s["backend"]
            for s in json.loads((tmp_path / name / "report.json").read_text())["shots"]
        ]

    assert routes("preview") == expected
    calls = []

    class Remote(film.MockH3):
        def __init__(self, settings):
            super().__init__(settings, delay=0)

        async def create(self, plan, **kwargs):
            calls.append(self.settings.h3_provider)
            if self.settings.h3_provider != "omni":
                assert "seed" not in kwargs
            return await super().create(plan, **kwargs)

    for client in ["H3Client", "SandArkClient", "OmniClient"]:
        monkeypatch.setattr(film, client, Remote)
    settings.h3_api_key = settings.sand_api_key = "test"
    asyncio.run(film.produce(project, tmp_path / "movie", settings))
    assert calls == expected == routes("movie")
    asyncio.run(film.produce(project, tmp_path / "movie", settings, resume=True))
    assert calls == expected
    assert (
        film._extract_unconfirmed_ledger(
            [{"backend": "sand", "takes": [{"status": "running"}]}]
        )["0"]["backend"]
        == "sand"
    )


def test_controls():
    commands = controls(
        [
            {"phone": "M", "start": 0, "end": 0.4},
            {"phone": "UW", "start": 0.4, "end": 0.8},
        ],
        24,
        24,
    )
    assert commands[3, 0] < 0 and commands[14, 1] > 0 and commands[-1, 1] == 0
    assert controls([], 24, 2).shape == (2, 2)


def test_appearance(tmp_path):
    samples = np.eye(576, dtype=np.float32)[:3]
    with pytest.raises(ValueError):
        fit(samples[:2])
    center, basis = fit(samples)
    assert similarity(center, center, basis) > similarity(-center, center, basis)
    Image.new("RGB", (150, 150)).save(tmp_path / "face.png")
    export_actor(
        tmp_path,
        "M",
        {"appearance": "test", "costume": "", "views": {"front": "face.png"}},
    )
    data = json.loads((tmp_path / "web-actor.json").read_text())
    assert data["format"] == "realizer-actor-1" and data["portraits"][0].startswith(
        "data:image/jpeg;base64,"
    )


def test_human_review(tmp_path):
    from realizer.experiments.human_review import GROUPS, build, summarize

    rows = []
    for i, g in enumerate(GROUPS):
        name = f"BLIND_{i:03}"
        (tmp_path / (name + ".mp4")).write_bytes(b"placeholder")
        rows.append(
            {"scene_id": "alley_umbrella", "seed": 12, "blind_id": name, "group": g}
        )
    key = tmp_path / "key.json"
    key.write_text(json.dumps(rows))
    build(key, tmp_path, tmp_path / "review")
    page = (tmp_path / "review/index.html").read_text()
    assert not any(g in page for g in GROUPS)
    votes = tmp_path / "votes.json"
    scores = {r["blind_id"]: i + 1 for i, r in enumerate(rows)}
    votes.write_text(json.dumps({"reviewer": "test", "scores": scores}))
    assert summarize(key, [votes])["holdout"]["C_over_B"] == 1
    with pytest.raises(ValueError, match="repeated"):
        summarize(key, [votes, votes])
    scores.pop("BLIND_001")
    votes.write_text(json.dumps({"reviewer": "test", "scores": scores}))
    with pytest.raises(ValueError, match="rating"):
        summarize(key, [votes])
