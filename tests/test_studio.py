"""Unit tests for the Astra-inspired Code-Driven + H3 Movie Studio module."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from realizer.config import Settings
from realizer.h3 import MockH3
from realizer.studio import (
    H3ContextIR,
    TimelineBeat,
    apply_tactical_hud_and_subtitle,
    assemble_master_movie,
    inspect_clip,
    produce_mission_impossible_extended,
    produce_mission_impossible_short,
    render_tactical_briefing_clip,
    synthesize_tactical_score,
)


def test_h3_context_ir_compiles_official_t2v_and_i2v_format():
    ir = H3ContextIR(
        beats=[
            TimelineBeat("Live-action, cinematic tracking shot across bridge."),
            TimelineBeat("a tight close-up with strong camera shake.", cut_at_s=2.5),
        ],
        overall_soundscape="Rain and distant gunfire.",
        non_diegetic_music="5/4 espionage percussion.",
    )

    t2v = ir.compile(mode="t2v", duration_s=5.0)
    assert t2v.startswith("integrated_multimodal_description: [Shot 1] Live-action")
    assert "[Shot 2] At 00:02.500, the camera cuts to a tight close-up" in t2v
    assert "overall_soundscape: Rain and distant gunfire." in t2v
    assert "non_diegetic_music: 5/4 espionage percussion." in t2v

    i2v = ir.compile(mode="i2v", duration_s=5.0)
    assert i2v.startswith(
        "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n"
    )

    fl2v = ir.compile(mode="fl2v", duration_s=5.0)
    assert "Picture 1 (from Shot 1) aligns with the 0.00-second mark" in fl2v
    assert "Picture 2 (from Shot 2) aligns with the 5.00-second mark" in fl2v


def test_h3_context_ir_rejects_invalid_cut_timestamps():
    ir = H3ContextIR(
        beats=[
            TimelineBeat("Opening shot."),
            TimelineBeat("Out-of-bounds cut.", cut_at_s=6.0),
        ],
        overall_soundscape="Ambient.",
        non_diegetic_music="Music.",
    )
    with pytest.raises(ValueError):
        ir.compile(mode="t2v", duration_s=5.0)


def test_code_driven_render_critic_hud_and_assembly(tmp_path: Path):
    wav = synthesize_tactical_score(tmp_path / "score.wav", duration_s=1.5)
    assert wav.exists() and wav.stat().st_size > 10_000

    clip1 = render_tactical_briefing_clip(
        tmp_path / "brief.mp4",
        duration_s=1.2,
        width=640,
        height=360,
        fps=12,
    )
    rep1 = inspect_clip(clip1, name="brief", contact_sheet_out=tmp_path / "sheet.jpg")
    assert rep1.passed
    assert rep1.width == 640 and rep1.height == 360
    assert Path(rep1.contact_sheet_path).exists()

    graded = apply_tactical_hud_and_subtitle(
        clip1,
        tmp_path / "graded.mp4",
        hud_tag="TEST // HUD",
        subtitle_cn="战术测试",
        subtitle_en="TACTICAL TEST",
        letterbox_px=24,
    )
    master = assemble_master_movie([clip1, graded], tmp_path / "master.mp4", crossfade_s=0.2)
    rep_master = inspect_clip(master, name="master")
    assert rep_master.passed
    assert rep_master.video_duration_s > 1.8


def test_produce_mission_impossible_short_with_mock_h3(tmp_path: Path, monkeypatch):
    settings = Settings(h3_provider="mock", data_dir=str(tmp_path / "data"))
    fast_mock = MockH3(settings, delay=0.0)
    monkeypatch.setattr("realizer.studio.build_h3", lambda _s: fast_mock)

    report = asyncio.run(produce_mission_impossible_short(settings, out_dir=tmp_path / "mi_out"))
    assert Path(report["master_movie"]).exists()
    assert report["master_report"]["passed"]
    assert len(report["shots"]) == 3


def test_produce_mission_impossible_extended_with_mock_h3(tmp_path: Path, monkeypatch):
    settings = Settings(h3_provider="mock", data_dir=str(tmp_path / "data"))
    fast_mock = MockH3(settings, delay=0.0)
    monkeypatch.setattr("realizer.studio.build_h3", lambda _s: fast_mock)

    report = asyncio.run(produce_mission_impossible_extended(settings, out_dir=tmp_path / "mi_ext_out"))
    assert Path(report["master_movie"]).exists()
    assert report["master_report"]["passed"]
    assert len(report["shots"]) == 9
    assert report["master_report"]["video_duration_s"] > 12.0
