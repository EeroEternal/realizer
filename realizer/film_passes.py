"""Select a Turbo take and reshoot its seed and visual anchors with H3 Base."""

import argparse
import asyncio
import json
from pathlib import Path

from .config import Settings
from .film import choose
from .film_project import Project
from .h3 import OmniClient
from .world import ShotPlan


def check_dialogue(record, model, *, align=False, vad_model=None):
    """Use original mixed audio only as a coarse timing gate for single-face dialogue."""
    from .film_performance import analyze, export_aligned

    valid = []
    for take in record["takes"]:
        if not take.get("eligible"):
            continue
        path = Path(take["path"])
        result = analyze(path, model, dialogue=path, lips=True, vad_model=vad_model)
        timing = result["lip_timing"]
        if align and timing["status"] == "check_offset":
            aligned = path.with_name(path.stem + "-aligned.mp4")
            take["original_timing"] = timing
            take["alignment"] = export_aligned(path, path, aligned, result)
            timing = analyze(
                aligned, model, dialogue=aligned, lips=True, vad_model=vad_model
            )["lip_timing"]
            if timing["status"] == "near_zero":
                take["original_path"] = str(path)
                take["path"] = str(aligned)
        take["timing"] = timing
        take["status"] = "alternate"
        if timing["status"] != "near_zero":
            take.update(eligible=False, status="rejected")
            take["notes"].append("dialogue timing unverified or offset exceeds 100 ms")
        else:
            valid.append(take)
    if not valid:
        record.pop("selected", None)
        raise ValueError("no candidate passed single-face dialogue timing")
    best = max(valid, key=lambda t: (t["score"], -abs(t["timing"]["audio_lag_ms"])))
    best["status"] = "selected"
    record["selected"] = best["name"]


def check_track(record, travel_m):
    from .film_camera_eval import measure, track_status

    def evaluate(path):
        try:
            result = measure(path, stride=1)
        except ValueError as exc:
            return {"reason": str(exc), "status": "inconclusive"}
        return {**result, "status": track_status(result, travel_m)}

    check_candidates(record, "track", evaluate, "matched", "lateral camera tracking")


def check_candidates(record, key, evaluate, required, description):
    valid = []
    for take in record["takes"]:
        if not take.get("eligible") or take.get("status") not in (
            "selected",
            "alternate",
        ):
            continue
        result = evaluate(take["path"])
        take[key] = result
        if result["status"] == required:
            valid.append(take)
            take["status"] = "alternate"
        else:
            take.update(eligible=False, status="rejected")
            take["notes"].append(f"{description}: {result['status']}")
    if not valid:
        record.pop("selected", None)
        raise ValueError(f"no candidate passed {description}")
    best = next((t for t in valid if t["name"] == record.get("selected")), None)
    if best is None:
        best = max(valid, key=lambda t: t["score"])
    best["status"] = "selected"
    record["selected"] = best["name"]
    record.pop("before_after", None)
    if best.get("before_after"):
        record["before_after"] = best["before_after"]


async def shoot(
    project,
    index,
    out,
    draft_url,
    base_url,
    *,
    tier="turbo4",
    vision=False,
    flow=False,
    base_steps=24,
    camera=False,
    verify_track=False,
    dialogue_model=None,
    vad_model=None,
    english_model=None,
    gait_model=None,
    align_audio=False,
):
    if not 1 <= index <= len(project.shots):
        raise ValueError("invalid shot number")
    if vad_model and (not dialogue_model or not vad_model.is_file()):
        raise ValueError("supply both a VAD file and a dialogue model")
    if align_audio and not dialogue_model:
        raise ValueError("audio alignment requires a dialogue model")
    if dialogue_model and not dialogue_model.is_file():
        raise FileNotFoundError(dialogue_model)
    shot = project.shots[index - 1]
    if gait_model is not None and not gait_model.is_file():
        raise FileNotFoundError(gait_model)
    if english_model is not None:
        from .film_dialogue_eval import check, compare_words, recognizer

        if (
            len(shot.native_dialogue) != 1
            or shot.native_dialogue[0].language != "English"
        ):
            raise ValueError("--english-model needs one English native dialogue line")
        expected = shot.native_dialogue[0].text
        compare_words(expected, "")
        reader = recognizer(english_model)
    if verify_track and shot.camera.path != "track":
        raise ValueError("--verify-track requires a track camera path")
    if shot.sources or not 5 <= shot.duration <= 14:
        raise ValueError("expected a generated 5–14 second H3 shot")
    refs = list(map(str, shot.reference_images))
    if bool(shot.first_frame) == bool(refs) or (refs and shot.last_frame):
        raise ValueError(
            "supply a first frame (optional last frame) or reference images exclusively"
        )
    if (shot.continue_previous or shot.resume_scene) and not shot.first_frame:
        raise ValueError("supply the previous shot's end frame explicitly")
    plan = ShotPlan(
        prompt=project.prompt(shot),
        mode="r2v" if refs else "i2v",
        reference_images=refs,
        first_frame=str(shot.first_frame) if shot.first_frame else None,
        last_frame=str(shot.last_frame) if shot.last_frame else None,
        duration=shot.duration,
        hard_cut=not (shot.continue_previous or shot.resume_scene),
    )
    if camera and refs:
        raise ValueError("camera adapter needs an explicit first frame")
    camera_rays = None
    if camera:
        from .film_previs import trajectory

        poses = trajectory(shot.camera.model_dump(), shot.duration * 24)
        camera_rays = {
            "lens_mm": shot.camera.lens_mm,
            "poses": [[t, *o, *a] for t, o, a in poses],
        }
    partition = "transformer_ref" if refs else "transformer"
    settings = Settings.from_env().model_copy(
        update={
            "h3_provider": "omni",
            "h3_model": "MiniMax-H3",
            "h3_max_duration": 14,
            "h3_poll_timeout": 1800,
            "data_dir": str(out.resolve()),
        }
    )
    seed = project.seed + 12 * (index - 1)
    report = {"shot": index, "partition": partition, "passes": []}

    def checkpoint():
        tmp = out / "report.tmp"
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        tmp.replace(out / "report.json")

    out.mkdir(parents=True, exist_ok=False)
    for quality, url in ((tier, draft_url), ("base", base_url)):
        folder = out / quality
        folder.mkdir()
        config = settings.model_copy(update={"omni_base_url": url})
        client = OmniClient(config)
        client.camera_rays = camera_rays
        try:
            steps, shift = await client.require_profile(partition, quality)
            if quality == "base":
                steps = base_steps
            record = {
                "seed_base": seed,
                "takes": [],
                "quality": quality,
                "steps": steps,
                "shift": shift,
            }
            report["passes"].append(record)
            current = plan.model_copy(
                update={"num_inference_steps": steps, "flow_shift": shift}
            )
            this_shot = shot.model_copy(
                update={"retakes": 0, **({"takes": 1} if quality == "base" else {})}
            )
            await choose(
                project,
                this_shot,
                client,
                current,
                folder,
                config,
                vision,
                record,
                checkpoint,
                {},
                {},
                shot_index=index,
                auto_flow_qa=flow,
            )
            if dialogue_model is not None:
                try:
                    check_dialogue(
                        record,
                        dialogue_model,
                        align=align_audio and quality == "base",
                        vad_model=vad_model,
                    )
                finally:
                    checkpoint()
            try:
                if english_model is not None:
                    check_candidates(
                        record,
                        "transcript",
                        lambda p: check(p, expected, reader),
                        "matched",
                        "English line verification",
                    )
                if gait_model is not None:
                    from .film_gait import analyze as gait

                    check_candidates(
                        record,
                        "gait",
                        lambda p: gait(p, gait_model),
                        "measured",
                        "visible alternating steps",
                    )
                if verify_track:
                    check_track(record, shot.camera.travel_m)
            finally:
                checkpoint()
            selected = next(
                t for t in record["takes"] if t["name"] == record["selected"]
            )
            seed = selected["seed"]
            report["selected" if quality == "base" else "draft"] = selected["path"]
            checkpoint()
        finally:
            await client.aclose()
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("--index", type=int, default=1)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--draft-url", required=True)
    cli.add_argument("--base-url", required=True)
    cli.add_argument("--tier", choices=("turbo4", "turbo8"), default="turbo4")
    cli.add_argument("--base-steps", choices=(24, 32, 50), type=int, default=24)
    cli.add_argument("--vision", action="store_true")
    cli.add_argument(
        "--vad-model", type=Path, help="optional Silero VAD for mixed dialogue"
    )
    cli.add_argument(
        "--english-model",
        type=Path,
        help="offline Zipformer folder for an exact English line check",
    )
    cli.add_argument(
        "--gait-model",
        type=Path,
        help="MediaPipe pose.task for a full-length profile walk",
    )
    cli.add_argument("--camera", action="store_true")
    cli.add_argument(
        "--verify-track",
        action="store_true",
        help="Require dominant lateral background motion in the intended direction",
    )
    cli.add_argument(
        "--dialogue-model",
        type=Path,
        help="MediaPipe face.task for a single speaking face",
    )
    cli.add_argument(
        "--align-audio",
        action="store_true",
        help="Shift the entire Base audio mix and recheck the result",
    )
    cli.add_argument("--flow", action="store_true")
    args = vars(cli.parse_args())
    args["project"] = Project.load(args["project"])
    print(asyncio.run(shoot(**args))["selected"])


if __name__ == "__main__":
    main()
