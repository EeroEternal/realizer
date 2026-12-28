"""Verify actor and sentence isolation without any real actor data."""

import json
from contextlib import nullcontext

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("safetensors")
from safetensors import safe_open

from realizer import film_crema


def test_crema_splits_and_grid_order(tmp_path, monkeypatch):
    names = [
        "1005_DFA_NEU_XX",
        "1005_DFA_HAP_XX",
        "1005_ITS_SAD_XX",
        "1005_ITS_ANG_XX",
        "1005_TIE_NEU_XX",
        "1005_TAI_DIS_XX",
        "1001_TIE_SAD_XX",
    ]
    for name in names:
        (tmp_path / (name + ".mkv")).touch()
    frames = [np.zeros((8, 8, 3), dtype=np.uint8)] * 24
    monkeypatch.setattr(film_crema, "read", lambda path: frames)
    monkeypatch.setattr(film_crema, "detector", nullcontext)
    monkeypatch.setattr(film_crema, "sface_encoder", lambda: None)
    monkeypatch.setattr(
        film_crema, "extract", lambda *args: (np.ones(128), "front", 1, None)
    )

    def prepare(row, reader, encoder, boxes):
        boxes.append([0.2, 0.3, 0.7, 0.9])
        n = 17 if "TAI" in row["video"] else 22
        return np.zeros((n, 1, 1, 2)), np.arange(n)

    monkeypatch.setattr(film_crema, "prepare", prepare)
    film_crema.build("1005", tmp_path)
    rows = json.loads((tmp_path / "clips.json").read_text())
    assert len(rows) == 4
    assert {r["video"] for r in rows} == {name + ".mkv" for name in names[1:5]}
    assert [r["split"] for r in rows] == ["train", "validation", "validation", "test"]
    with safe_open(tmp_path / "aligned.safetensors", framework="numpy") as f:
        assert json.loads(f.metadata()["clips"]) == [[r["video"], 1] for r in rows]
        assert f.get_tensor("indices3").shape == (22,)
