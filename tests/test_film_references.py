"""Reference-image generation/review tests for the agent film pipeline."""

import asyncio
import io
from pathlib import Path

import pytest
from PIL import Image

from realizer.config import Settings
from realizer.scene import PlanCharacter, PlanScene, PlanShot, ScriptPlan
from realizer.film_references import (
    CharacterReferencePlan,
    ImageReview,
    ImageStageError,
    ImageStagePaused,
    KeyframePlan,
    ReferenceAsset,
    ReferenceImageSpec,
    ReferencePlan,
    SceneReferencePlan,
    generate_reference_images,
    generate_shot_keyframes,
    keyframe_size,
)

def image_bytes(image_format: str = "PNG", *, color: str = "navy") -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (12, 8), color=color).save(output, format=image_format)
    return output.getvalue()


PNG_BYTES = image_bytes("PNG")
JPEG_BYTES = image_bytes("JPEG", color="maroon")


def accepted(score: float = 90) -> ImageReview:
    return ImageReview(accepted=True, score=score)


def rejected(score: float, feedback: str | None = None) -> ImageReview:
    return ImageReview(accepted=False, score=score, feedback=feedback)


class FakeSeedream:
    """Return scripted results and record every generation call."""

    def __init__(self, *responses: bytes | Exception) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    def _result(self):
        item = self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return item

    def generate(self, prompt: str, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        return self._result()


class AsyncFakeSeedream(FakeSeedream):
    async def generate(self, prompt: str, **kwargs):
        return super().generate(prompt, **kwargs)


class FakeDirector:
    """Return scripted reviews and record every review call."""

    def __init__(self, *reviews: ImageReview | Exception) -> None:
        self.reviews = list(reviews)
        self.calls: list[dict] = []

    def _result(self):
        item = self.reviews[min(len(self.calls) - 1, len(self.reviews) - 1)]
        if isinstance(item, Exception):
            raise item
        return item

    def review_image(self, **kwargs):
        self.calls.append(kwargs)
        return self._result()


class AsyncFakeDirector(FakeDirector):
    async def review_image(self, **kwargs):
        return super().review_image(**kwargs)


def run_generation(
    plan,
    seedream,
    director,
    out_dir,
    *,
    threshold=80,
    max_attempts=3,
    script_plan=None,
):
    kwargs = dict(
        plan=plan,
        director=director,
        seedream=seedream,
        out_dir=out_dir,
        threshold=threshold,
        max_attempts=max_attempts,
    )
    if script_plan is not None:
        kwargs["script_plan"] = script_plan
    return asyncio.run(generate_reference_images(**kwargs))


def two_character_two_scene_plan() -> ReferencePlan:
    return ReferencePlan(
        characters=[
            CharacterReferencePlan(
                character_id="lin",
                views=[
                    ReferenceImageSpec(id="front", prompt="lin front portrait"),
                    ReferenceImageSpec(
                        id="side",
                        prompt="lin side portrait",
                        reference_ids=["character:lin:front"],
                    ),
                ],
            ),
            CharacterReferencePlan(
                character_id="zhou",
                views=[ReferenceImageSpec(id="front", prompt="zhou front portrait")],
            ),
        ],
        scenes=[
            SceneReferencePlan(
                scene_index=0,
                images=[
                    ReferenceImageSpec(id="wide", prompt="alley wide shot"),
                    ReferenceImageSpec(
                        id="close",
                        prompt="alley close shot",
                        reference_ids=["scene:0:wide"],
                    ),
                ],
            ),
            SceneReferencePlan(
                scene_index=1,
                images=[ReferenceImageSpec(id="street", prompt="street shot")],
            ),
        ],
    )


def single_view_plan(prompt: str = "hero portrait") -> ReferencePlan:
    return ReferencePlan(
        characters=[
            CharacterReferencePlan(
                character_id="lin",
                views=[ReferenceImageSpec(id="front", prompt=prompt)],
            )
        ]
    )


def test_generate_reference_images_generates_in_plan_order_with_references(
    tmp_path: Path,
):
    plan = two_character_two_scene_plan()
    seedream = FakeSeedream(*([PNG_BYTES] * 6))
    director = FakeDirector(*([accepted()] * 6))
    out_dir = tmp_path / "references"

    assets = run_generation(plan, seedream, director, out_dir)

    expected_ids = [
        "character:lin:front",
        "character:lin:side",
        "character:zhou:front",
        "scene:0:wide",
        "scene:0:close",
        "scene:1:street",
    ]
    assert [asset.id for asset in assets] == expected_ids
    assert [call["prompt"] for call in seedream.calls] == [
        "lin front portrait",
        "lin side portrait",
        "zhou front portrait",
        "alley wide shot",
        "alley close shot",
        "street shot",
    ]
    assert [len(call["images"]) for call in seedream.calls] == [0, 1, 0, 0, 1, 0]
    assert all("size" not in call for call in seedream.calls)

    front_path = Path(assets[0].path)
    wide_path = Path(assets[3].path)
    assert front_path.parent == out_dir
    assert front_path.name.startswith("character-lin-front-")
    assert front_path.suffix == ".png"
    assert wide_path.name.startswith("scene-0-wide-")
    assert seedream.calls[1]["images"] == [front_path]
    assert seedream.calls[4]["images"] == [wide_path]

    for asset in assets:
        path = Path(asset.path)
        assert path.parent == out_dir
        assert path.is_file()
        assert path.read_bytes() == PNG_BYTES

    assert assets[1].references == ["character:lin:front"]
    assert assets[4].references == ["scene:0:wide"]
    assert assets[0].kind == "character"
    assert assets[0].owner == "lin"
    assert assets[3].kind == "scene"
    assert assets[3].owner == "0"

    assert len(director.calls) == 6
    side_review = director.calls[1]
    assert side_review["image_path"].parent == out_dir
    assert "attempt-01" in side_review["image_path"].name
    assert side_review["image_path"] != Path(assets[1].path)
    assert side_review["prompt"] == "lin side portrait"
    assert side_review["references"] == [front_path]
    assert side_review["kind"] == "character"
    assert side_review["attempt"] == 1
    assert side_review["policy"] == {"accept_score_min": 80}
    assert side_review["context"]["character_id"] == "lin"
    assert "attempt-01" in director.calls[4]["image_path"].name
    assert director.calls[4]["references"] == [wide_path]
    assert director.calls[3]["kind"] == "scene"


def test_generate_reference_images_includes_source_character_and_scene_context(
    tmp_path: Path,
):
    script_plan = ScriptPlan(
        characters=[
            PlanCharacter(
                id="lin",
                name="Lin",
                age="32",
                gender="female",
                appearance="short black hair and a scar",
                costume="green wool coat",
            )
        ],
        scenes=[
            PlanScene(
                heading="INT. ARCHIVE - NIGHT",
                location="underground archive",
                weather="storm",
                objects=["brass lamp"],
                shots=[
                    PlanShot(
                        id="shot_1",
                        beat="Lin searches",
                        characters=["lin"],
                        continuity="hard_cut",
                    )
                ],
            )
        ],
    )
    plan = ReferencePlan(
        characters=[
            CharacterReferencePlan(
                character_id="lin",
                views=[ReferenceImageSpec(id="front", prompt="Lin portrait")],
            )
        ],
        scenes=[
            SceneReferencePlan(
                scene_index=0,
                images=[ReferenceImageSpec(id="wide", prompt="Archive wide")],
            )
        ],
    )

    run_generation(
        plan,
        FakeSeedream(PNG_BYTES, PNG_BYTES),
        director := FakeDirector(accepted(), accepted()),
        tmp_path,
        script_plan=script_plan,
    )

    assert director.calls[0]["context"]["character"] == script_plan.characters[
        0
    ].model_dump(mode="json")
    assert director.calls[1]["context"]["scene"] == script_plan.scenes[0].model_dump(
        mode="json"
    )


@pytest.mark.parametrize("target", ["owner", "view"])
@pytest.mark.parametrize(
    "component", ["../escape", "front/back", "front\\back", ".", "..", ".hidden"]
)
def test_generate_reference_images_rejects_unsafe_id_components_before_generation(
    tmp_path: Path, target: str, component: str
):
    plan = ReferencePlan(
        characters=[
            CharacterReferencePlan(
                character_id=component if target == "owner" else "lin",
                views=[
                    ReferenceImageSpec(
                        id=component if target == "view" else "front",
                        prompt="portrait",
                    )
                ],
            )
        ]
    )
    seedream = FakeSeedream(PNG_BYTES)

    with pytest.raises(ImageStageError):
        run_generation(plan, seedream, FakeDirector(accepted()), tmp_path)

    assert seedream.calls == []


def test_reference_filenames_do_not_collapse_distinct_global_ids(tmp_path: Path):
    plan = ReferencePlan(
        characters=[
            CharacterReferencePlan(
                character_id="a-b",
                views=[ReferenceImageSpec(id="c", prompt="first")],
            ),
            CharacterReferencePlan(
                character_id="a",
                views=[ReferenceImageSpec(id="b-c", prompt="second")],
            ),
        ]
    )

    second_png = image_bytes("PNG", color="maroon")
    assets = run_generation(
        plan,
        FakeSeedream(PNG_BYTES, second_png),
        FakeDirector(accepted(), accepted()),
        tmp_path,
    )

    assert assets[0].id == "character:a-b:c"
    assert assets[1].id == "character:a:b-c"
    assert assets[0].path != assets[1].path
    assert Path(assets[0].path).read_bytes() == PNG_BYTES
    assert Path(assets[1].path).read_bytes() == second_png


def test_reference_output_collisions_are_rejected_before_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    plan = ReferencePlan(
        characters=[
            CharacterReferencePlan(
                character_id="a-b",
                views=[ReferenceImageSpec(id="c", prompt="first")],
            ),
            CharacterReferencePlan(
                character_id="a",
                views=[ReferenceImageSpec(id="b-c", prompt="second")],
            ),
        ]
    )
    seedream = FakeSeedream(PNG_BYTES, PNG_BYTES)
    monkeypatch.setattr("realizer.film_references._safe_id", lambda _image_id: "same")

    with pytest.raises(ImageStageError, match="collision"):
        run_generation(plan, seedream, FakeDirector(accepted(), accepted()), tmp_path)

    assert seedream.calls == []


@pytest.mark.parametrize(
    "payload",
    [b"<html>upstream error</html>", PNG_BYTES[:20], b"\xff\xd8\xff truncated"],
)
def test_non_image_payload_consumes_an_attempt_without_review_or_file(
    tmp_path: Path, payload: bytes
):
    seedream = FakeSeedream(payload, PNG_BYTES)
    director = FakeDirector(accepted())

    assets = run_generation(single_view_plan(), seedream, director, tmp_path)

    assert len(seedream.calls) == 2
    assert len(director.calls) == 1
    first_attempt = assets[0].attempts[0]
    assert "not a valid image" in first_attempt["error"]
    assert first_attempt["image_path"] is None
    assert assets[0].attempts[1]["error"] is None
    assert len(list(tmp_path.glob("*.html"))) == 0


def test_generate_reference_images_rejects_unknown_reference_before_generating(
    tmp_path: Path,
):
    plan = ReferencePlan(
        characters=[
            CharacterReferencePlan(
                character_id="lin",
                views=[
                    ReferenceImageSpec(
                        id="side",
                        prompt="lin side portrait",
                        reference_ids=["character:lin:front"],
                    )
                ],
            )
        ]
    )
    seedream = FakeSeedream(PNG_BYTES)
    director = FakeDirector(accepted())

    with pytest.raises(ImageStageError, match="character:lin:front"):
        run_generation(plan, seedream, director, tmp_path)

    assert seedream.calls == []
    assert director.calls == []


def test_generate_reference_images_rejects_forward_and_duplicate_reference_ids(
    tmp_path: Path,
):
    forward = ReferencePlan(
        characters=[
            CharacterReferencePlan(
                character_id="lin",
                views=[
                    ReferenceImageSpec(
                        id="front",
                        prompt="lin front",
                        reference_ids=["character:lin:side"],
                    ),
                    ReferenceImageSpec(id="side", prompt="lin side"),
                ],
            )
        ]
    )
    with pytest.raises(ImageStageError, match="character:lin:side"):
        run_generation(
            forward, FakeSeedream(PNG_BYTES), FakeDirector(accepted()), tmp_path
        )

    duplicate = ReferencePlan(
        characters=[
            CharacterReferencePlan(
                character_id="lin",
                views=[
                    ReferenceImageSpec(id="front", prompt="lin front"),
                    ReferenceImageSpec(
                        id="side",
                        prompt="lin side",
                        reference_ids=[
                            "character:lin:front",
                            "character:lin:front",
                        ],
                    ),
                ],
            )
        ]
    )
    with pytest.raises(ImageStageError, match="duplicate reference"):
        run_generation(
            duplicate, FakeSeedream(PNG_BYTES), FakeDirector(accepted()), tmp_path
        )


def test_generate_reference_images_rejects_duplicate_owners(tmp_path: Path):
    duplicate_character = ReferencePlan(
        characters=[
            CharacterReferencePlan(
                character_id="lin",
                views=[ReferenceImageSpec(id="front", prompt="lin front")],
            ),
            CharacterReferencePlan(
                character_id="lin",
                views=[ReferenceImageSpec(id="side", prompt="lin side")],
            ),
        ]
    )
    with pytest.raises(ImageStageError, match="duplicate character"):
        run_generation(
            duplicate_character,
            FakeSeedream(PNG_BYTES),
            FakeDirector(accepted()),
            tmp_path,
        )

    duplicate_scene = ReferencePlan(
        scenes=[
            SceneReferencePlan(
                scene_index=0,
                images=[ReferenceImageSpec(id="wide", prompt="wide")],
            ),
            SceneReferencePlan(
                scene_index=0,
                images=[ReferenceImageSpec(id="close", prompt="close")],
            ),
        ]
    )
    with pytest.raises(ImageStageError, match="duplicate scene"):
        run_generation(
            duplicate_scene, FakeSeedream(PNG_BYTES), FakeDirector(accepted()), tmp_path
        )


def test_generate_reference_images_rejects_empty_character_views(tmp_path: Path):
    # Pydantic enforces this on normal construction; the pipeline validates too.
    plan = ReferencePlan.model_construct(
        characters=[
            CharacterReferencePlan.model_construct(character_id="lin", views=[])
        ],
        scenes=[],
    )
    with pytest.raises(ImageStageError, match="at least one view"):
        run_generation(
            plan, FakeSeedream(PNG_BYTES), FakeDirector(accepted()), tmp_path
        )


def test_generate_reference_images_rejects_empty_scene_images(tmp_path: Path):
    plan = ReferencePlan.model_construct(
        characters=[],
        scenes=[SceneReferencePlan.model_construct(scene_index=0, images=[])],
    )
    with pytest.raises(ImageStageError, match="at least one image"):
        run_generation(
            plan, FakeSeedream(PNG_BYTES), FakeDirector(accepted()), tmp_path
        )


def test_generate_reference_images_applies_feedback_and_threshold_on_retry(
    tmp_path: Path,
):
    seedream = FakeSeedream(PNG_BYTES, PNG_BYTES, PNG_BYTES)
    director = FakeDirector(
        rejected(40, "fix the coat"),
        ImageReview(accepted=True, score=79, feedback="add rim light"),
        accepted(80),
    )

    assets = run_generation(
        single_view_plan("hero portrait"), seedream, director, tmp_path, threshold=80
    )

    assert len(seedream.calls) == 3
    assert len(director.calls) == 3
    assert [call["prompt"] for call in seedream.calls] == ["hero portrait"] * 3
    assert [call["attempt"] for call in director.calls] == [1, 2, 3]
    assert assets[0].review.accepted is True
    assert assets[0].review.score == 80  # exactly at the threshold is accepted
    assert len(assets[0].attempts) == 3
    assert assets[0].attempts[0]["review"]["score"] == 40
    assert assets[0].attempts[1]["review"]["score"] == 79
    attempt_paths = [Path(record["image_path"]) for record in assets[0].attempts]
    assert len(set(attempt_paths)) == 3
    assert all(path.is_file() for path in attempt_paths)
    assert all(path != Path(assets[0].path) for path in attempt_paths)
    assert Path(assets[0].path).read_bytes() == PNG_BYTES


def test_generate_reference_images_pauses_after_three_rejected_reviews(
    tmp_path: Path,
):
    seedream = FakeSeedream(PNG_BYTES, PNG_BYTES, PNG_BYTES)
    director = FakeDirector(
        rejected(40, "fix the coat"),
        rejected(50, "fix the face"),
        rejected(60, "fix the light"),
    )

    with pytest.raises(ImageStagePaused) as excinfo:
        run_generation(single_view_plan(), seedream, director, tmp_path)

    paused = excinfo.value
    assert paused.stage == "reference"
    assert paused.owner == "character:lin:front"
    assert paused.attempts == 3
    assert paused.review is not None
    assert paused.review.score == 60
    assert paused.review.feedback == "fix the light"
    assert len(paused.attempt_records) == 3
    assert paused.attempt_records[-1]["review"]["score"] == 60
    assert "fix the light" in paused.error
    assert len(seedream.calls) == 3
    assert len(director.calls) == 3
    assert [call["prompt"] for call in seedream.calls] == ["hero portrait"] * 3


def test_generate_reference_images_counts_generation_error_as_attempt(tmp_path: Path):
    seedream = FakeSeedream(RuntimeError("seedream exploded"), PNG_BYTES)
    director = FakeDirector(accepted())

    assets = run_generation(single_view_plan(), seedream, director, tmp_path)

    assert len(seedream.calls) == 2
    assert len(director.calls) == 1
    assert assets[0].review.accepted is True
    attempts = assets[0].attempts
    assert len(attempts) == 2
    assert attempts[0]["review"] is None
    assert attempts[0]["image_path"] is None
    assert "seedream exploded" in attempts[0]["error"]
    assert attempts[1]["error"] is None
    assert attempts[1]["review"]["accepted"] is True


def test_generate_reference_images_pauses_after_three_generation_errors(
    tmp_path: Path,
):
    seedream = FakeSeedream(
        RuntimeError("boom one"), RuntimeError("boom two"), RuntimeError("boom three")
    )
    director = FakeDirector(accepted())

    with pytest.raises(ImageStagePaused) as excinfo:
        run_generation(single_view_plan(), seedream, director, tmp_path)

    paused = excinfo.value
    assert paused.stage == "reference"
    assert paused.owner == "character:lin:front"
    assert paused.attempts == 3
    assert paused.review is None
    assert len(paused.attempt_records) == 3
    assert "boom one" in paused.attempt_records[0]["error"]
    assert "boom three" in paused.attempt_records[2]["error"]
    assert "boom three" in paused.error
    assert len(seedream.calls) == 3
    assert director.calls == []


def test_generate_reference_images_counts_review_error_as_attempt(tmp_path: Path):
    seedream = FakeSeedream(PNG_BYTES, PNG_BYTES)
    director = FakeDirector(RuntimeError("review timed out"), accepted())

    assets = run_generation(single_view_plan(), seedream, director, tmp_path)

    assert len(seedream.calls) == 2
    assert len(director.calls) == 2
    attempts = assets[0].attempts
    assert "review timed out" in attempts[0]["error"]
    assert attempts[0]["review"] is None
    assert attempts[0]["image_path"] is not None
    assert attempts[1]["error"] is None


def test_generate_reference_images_pauses_after_three_review_errors(tmp_path: Path):
    seedream = FakeSeedream(PNG_BYTES, PNG_BYTES, PNG_BYTES)
    director = FakeDirector(
        RuntimeError("review down one"),
        RuntimeError("review down two"),
        RuntimeError("review down three"),
    )

    with pytest.raises(ImageStagePaused) as excinfo:
        run_generation(single_view_plan(), seedream, director, tmp_path)

    paused = excinfo.value
    assert paused.attempts == 3
    assert paused.review is None
    assert len(paused.attempt_records) == 3
    assert "review down one" in paused.attempt_records[0]["error"]
    assert "review down three" in paused.attempt_records[2]["error"]
    assert "review down three" in paused.error
    assert len(seedream.calls) == 3
    assert len(director.calls) == 3


def test_generate_reference_images_supports_async_director_and_seedream(
    tmp_path: Path,
):
    seedream = AsyncFakeSeedream(PNG_BYTES)
    director = AsyncFakeDirector(accepted(88))

    assets = run_generation(single_view_plan(), seedream, director, tmp_path)

    assert len(seedream.calls) == 1
    assert len(director.calls) == 1
    assert assets[0].review.score == 88
    assert Path(assets[0].path).is_file()


def test_generate_reference_images_uses_jpg_for_valid_jpeg_bytes(tmp_path: Path):
    assets = run_generation(
        single_view_plan(), FakeSeedream(JPEG_BYTES), FakeDirector(accepted()), tmp_path
    )

    path = Path(assets[0].path)
    assert path.name.startswith("character-lin-front-")
    assert path.suffix == ".jpg"
    assert path.read_bytes() == JPEG_BYTES
    with Image.open(path) as decoded:
        assert decoded.format == "JPEG"


# ---------------------------------------------------------------------------
# Keyframes
# ---------------------------------------------------------------------------


def make_reference(
    image_id: str,
    path: Path,
    *,
    kind: str = "character",
    owner: str = "lin",
) -> ReferenceAsset:
    return ReferenceAsset(
        id=image_id,
        kind=kind,
        owner=owner,
        prompt=f"{image_id} prompt",
        references=[],
        path=str(path),
        review=accepted(),
    )


def keyframe_references(tmp_path: Path) -> list[ReferenceAsset]:
    refs_dir = tmp_path / "references"
    refs_dir.mkdir()
    character = refs_dir / "character-lin-front.png"
    character.write_bytes(PNG_BYTES)
    scene = refs_dir / "scene-0-wide.png"
    scene.write_bytes(PNG_BYTES)
    return [
        make_reference("character:lin:front", character),
        make_reference("scene:0:wide", scene, kind="scene", owner="0"),
    ]


def run_keyframes(
    *,
    tmp_path: Path,
    plan: KeyframePlan,
    references: list[ReferenceAsset],
    seedream,
    director,
    first_frame_source: str = "hard_cut",
    first_frame: Path | None = None,
    threshold: float = 80,
    size: str = "1344x768",
    max_attempts: int = 3,
    out_dir: Path | None = None,
    on_progress=None,
):
    kwargs = dict(
        shot_id="shot-001",
        plan=plan,
        shot_context={"scene_heading": "INT. ROOM - NIGHT", "beat": "lin turns"},
        references=references,
        first_frame_source=first_frame_source,
        first_frame=first_frame,
        out_dir=out_dir if out_dir is not None else tmp_path / "shot-001",
        director=director,
        seedream=seedream,
        threshold=threshold,
        size=size,
        max_attempts=max_attempts,
    )
    if on_progress is not None:
        kwargs["on_progress"] = on_progress
    return asyncio.run(generate_shot_keyframes(**kwargs))


def keyframe_plan(
    *,
    first_prompt: str | None,
    last_prompt: str = "lin stands in the hall",
    reference_ids: list[str] | None = None,
) -> KeyframePlan:
    return KeyframePlan(
        first_frame_prompt=first_prompt,
        last_frame_prompt=last_prompt,
        reference_image_ids=list(reference_ids or []),
    )


def test_generate_shot_keyframes_generates_both_frames_for_hard_cut(tmp_path: Path):
    references = keyframe_references(tmp_path)
    reference_ids = [asset.id for asset in references]
    reference_paths = [Path(asset.path) for asset in references]
    plan = keyframe_plan(
        first_prompt="lin opens the door",
        last_prompt="lin stands in the hall",
        reference_ids=reference_ids,
    )
    seedream = FakeSeedream(JPEG_BYTES, JPEG_BYTES)
    director = FakeDirector(accepted(90), accepted(85))
    out_dir = tmp_path / "shot-001"

    asset = run_keyframes(
        tmp_path=tmp_path,
        plan=plan,
        references=references,
        seedream=seedream,
        director=director,
    )

    assert asset.first_source == "generated"
    assert asset.last_source == "generated"
    assert "lin opens the door" in asset.first_prompt
    assert "lin stands in the hall" in asset.last_prompt
    assert "参考图信息" not in asset.first_prompt
    assert "参考图信息" not in asset.last_prompt
    assert asset.reference_image_ids == reference_ids

    first = Path(asset.first_frame)
    last = Path(asset.last_frame)
    assert first.parent == out_dir and first.name.startswith("first-")
    assert last.parent == out_dir and last.name.startswith("last-")
    assert first.is_file() and first.read_bytes() == JPEG_BYTES
    assert last.is_file() and last.read_bytes() == JPEG_BYTES

    assert [call["size"] for call in seedream.calls] == ["1344x768", "1344x768"]
    assert "lin opens the door" in seedream.calls[0]["prompt"]
    assert "lin stands in the hall" in seedream.calls[1]["prompt"]
    assert "参考图信息" not in seedream.calls[0]["prompt"]
    assert "参考图信息" not in seedream.calls[1]["prompt"]
    assert seedream.calls[0]["images"] == reference_paths
    assert seedream.calls[1]["images"] == [*reference_paths, first]

    assert [call["kind"] for call in director.calls] == ["first_frame", "last_frame"]
    assert all(call["policy"] == {"accept_score_min": 80} for call in director.calls)
    assert [call["image_path"].name for call in director.calls] == [
        "first-attempt-01.jpg",
        "last-attempt-01.jpg",
    ]
    assert all(call["image_path"].is_file() for call in director.calls)
    assert director.calls[0]["references"] == reference_paths
    assert director.calls[1]["references"] == [*reference_paths, first]
    assert director.calls[0]["context"]["frame"] == "first"
    assert director.calls[1]["context"]["frame"] == "last"
    assert director.calls[1]["context"]["first_frame"] == str(first)
    assert director.calls[0]["context"]["shot_id"] == "shot-001"

    assert [record["frame"] for record in asset.attempts] == ["first", "last"]
    assert all(record["review"]["accepted"] for record in asset.attempts)


def test_generate_shot_keyframes_both_frames_use_the_supplied_curated_catalog(
    tmp_path: Path,
):
    references = keyframe_references(tmp_path)
    extra_path = tmp_path / "references" / "character-lin-side.png"
    extra_path.write_bytes(PNG_BYTES)
    references.append(make_reference("character:lin:side", extra_path))
    selected_ids = [references[0].id, references[1].id]
    supplied_paths = [Path(asset.path) for asset in references]
    plan = keyframe_plan(
        first_prompt="lin opens the door",
        last_prompt="lin turns to the window",
        reference_ids=selected_ids,
    )
    seedream = FakeSeedream(JPEG_BYTES, JPEG_BYTES)
    director = FakeDirector(accepted(), accepted())

    asset = run_keyframes(
        tmp_path=tmp_path,
        plan=plan,
        references=references,
        seedream=seedream,
        director=director,
    )

    first = Path(asset.first_frame)
    # The runner supplies an already curated per-shot catalog. Both frames use
    # exactly that set; the last frame additionally receives the accepted first.
    assert seedream.calls[0]["images"] == supplied_paths
    assert director.calls[0]["references"] == supplied_paths
    assert seedream.calls[1]["images"] == [*supplied_paths, first]
    assert director.calls[1]["references"] == [*supplied_paths, first]
    assert asset.reference_image_ids == [item.id for item in references]

    assert [record["reference_ids"] for record in asset.attempts] == [
        [item.id for item in references],
        [item.id for item in references],
    ]


@pytest.mark.parametrize("source", ["previous", "from_shot"])
def test_generate_shot_keyframes_reuses_supplied_first_frame(
    tmp_path: Path, source: str
):
    references = keyframe_references(tmp_path)
    reference_paths = [Path(asset.path) for asset in references]
    previous_last = tmp_path / "previous-shot" / "last.jpg"
    previous_last.parent.mkdir()
    previous_last.write_bytes(JPEG_BYTES)
    out_dir = tmp_path / "shot-002"
    plan = keyframe_plan(
        first_prompt=None,
        last_prompt="lin reaches the stairwell",
        reference_ids=[asset.id for asset in references],
    )
    seedream = FakeSeedream(JPEG_BYTES)
    director = FakeDirector(accepted())

    asset = run_keyframes(
        tmp_path=tmp_path,
        plan=plan,
        references=references,
        seedream=seedream,
        director=director,
        first_frame_source=source,
        first_frame=previous_last,
        out_dir=out_dir,
    )

    assert asset.first_source == source
    assert asset.last_source == "generated"
    assert asset.first_prompt is None
    assert Path(asset.first_frame) == previous_last
    assert Path(asset.last_frame).parent == out_dir
    assert Path(asset.last_frame).name.startswith("last-")
    assert not list(out_dir.glob("first-*"))

    assert len(seedream.calls) == 1
    assert "lin reaches the stairwell" in seedream.calls[0]["prompt"]
    assert "参考图信息" not in seedream.calls[0]["prompt"]
    assert seedream.calls[0]["images"] == [*reference_paths, previous_last]
    assert seedream.calls[0]["size"] == "1344x768"
    assert len(director.calls) == 1
    assert director.calls[0]["context"]["frame"] == "last"
    assert [record["frame"] for record in asset.attempts] == ["last"]


@pytest.mark.parametrize("missing", ["none", "absent"])
def test_generate_shot_keyframes_requires_a_continuous_first_frame(
    tmp_path: Path, missing: str
):
    references = keyframe_references(tmp_path)
    plan = keyframe_plan(
        first_prompt=None,
        reference_ids=[asset.id for asset in references],
    )
    first_frame = None if missing == "none" else tmp_path / "missing.jpg"
    seedream = FakeSeedream(JPEG_BYTES)
    director = FakeDirector(accepted())

    with pytest.raises(ImageStageError, match="first frame"):
        run_keyframes(
            tmp_path=tmp_path,
            plan=plan,
            references=references,
            seedream=seedream,
            director=director,
            first_frame_source="previous",
            first_frame=first_frame,
            out_dir=tmp_path / "shot-003",
        )

    assert seedream.calls == []
    assert director.calls == []


def test_generate_shot_keyframes_requires_a_first_prompt_for_a_generated_frame(
    tmp_path: Path,
):
    references = keyframe_references(tmp_path)
    plan = keyframe_plan(
        first_prompt=None,
        reference_ids=[asset.id for asset in references],
    )
    seedream = FakeSeedream(JPEG_BYTES)
    director = FakeDirector(accepted())

    with pytest.raises(ImageStageError, match="first_frame_prompt"):
        run_keyframes(
            tmp_path=tmp_path,
            plan=plan,
            references=references,
            seedream=seedream,
            director=director,
        )

    assert seedream.calls == []
    assert director.calls == []


def test_generate_shot_keyframes_rejects_unknown_reference_before_generating(
    tmp_path: Path,
):
    references = keyframe_references(tmp_path)
    plan = keyframe_plan(
        first_prompt="lin opens the door",
        reference_ids=["character:ghost:front"],
    )
    seedream = FakeSeedream(JPEG_BYTES)
    director = FakeDirector(accepted())

    with pytest.raises(ImageStageError, match="character:ghost:front"):
        run_keyframes(
            tmp_path=tmp_path,
            plan=plan,
            references=references,
            seedream=seedream,
            director=director,
        )

    assert seedream.calls == []
    assert director.calls == []


def test_generate_shot_keyframes_pauses_after_three_rejected_first_frames(
    tmp_path: Path,
):
    references = keyframe_references(tmp_path)
    plan = keyframe_plan(
        first_prompt="lin opens the door",
        reference_ids=[asset.id for asset in references],
    )
    seedream = FakeSeedream(JPEG_BYTES, JPEG_BYTES, JPEG_BYTES)
    director = FakeDirector(
        rejected(30, "fix the door"),
        rejected(40, "fix the face"),
        rejected(50, "fix the light"),
    )

    with pytest.raises(ImageStagePaused) as excinfo:
        run_keyframes(
            tmp_path=tmp_path,
            plan=plan,
            references=references,
            seedream=seedream,
            director=director,
        )

    paused = excinfo.value
    assert paused.stage == "first_frame"
    assert paused.owner == "shot-001"
    assert paused.attempts == 3
    assert paused.review is not None
    assert paused.review.feedback == "fix the light"
    assert len(paused.attempt_records) == 3
    assert paused.partial_keyframes["first_frame"] is None
    assert paused.partial_keyframes["last_frame"] is None
    assert len(paused.partial_keyframes["attempts"]) == 3
    assert len(seedream.calls) == 3
    assert len(director.calls) == 3
    assert "fix the door" not in seedream.calls[1]["prompt"]
    assert "fix the face" not in seedream.calls[2]["prompt"]
    # The last frame is never generated when the first frame cannot be accepted.
    assert not list((tmp_path / "shot-001").glob("last-*"))


def test_generate_shot_keyframes_pauses_after_three_rejected_last_frames(
    tmp_path: Path,
):
    references = keyframe_references(tmp_path)
    plan = keyframe_plan(
        first_prompt="lin opens the door",
        reference_ids=[asset.id for asset in references],
    )
    seedream = FakeSeedream(*([JPEG_BYTES] * 4))
    director = FakeDirector(
        accepted(),
        rejected(30, "fix the hall"),
        rejected(40, "fix the coat"),
        rejected(50, "fix the framing"),
    )

    with pytest.raises(ImageStagePaused) as excinfo:
        run_keyframes(
            tmp_path=tmp_path,
            plan=plan,
            references=references,
            seedream=seedream,
            director=director,
        )

    paused = excinfo.value
    assert paused.stage == "last_frame"
    assert paused.owner == "shot-001"
    assert paused.attempts == 3
    assert paused.review is not None
    assert paused.review.feedback == "fix the framing"
    assert len(seedream.calls) == 4
    assert len(director.calls) == 4
    assert len(paused.attempt_records) == 4
    first_frame = Path(paused.partial_keyframes["first_frame"])
    assert first_frame.parent == tmp_path / "shot-001"
    assert first_frame.name.startswith("first-")
    assert paused.partial_keyframes["last_frame"] is None
    assert len(paused.partial_keyframes["attempts"]) == 4
    assert first_frame.is_file()
    assert not [
        path
        for path in (tmp_path / "shot-001").glob("last-*.jpg")
        if "attempt" not in path.name
    ]
    assert (tmp_path / "shot-001" / "last-attempt-03.jpg").is_file()


@pytest.mark.parametrize(
    "bad_review",
    [
        RuntimeError("review timed out"),
        {"accepted": "not-a-bool", "score": "bad"},
    ],
)
def test_generate_shot_keyframes_counts_bad_reviews_and_pauses(
    tmp_path: Path, bad_review
):
    references = keyframe_references(tmp_path)
    plan = keyframe_plan(
        first_prompt="lin opens the door",
        reference_ids=[asset.id for asset in references],
    )
    seedream = FakeSeedream(*([JPEG_BYTES] * 4))
    director = FakeDirector(accepted(), bad_review, bad_review, bad_review)

    with pytest.raises(ImageStagePaused) as excinfo:
        run_keyframes(
            tmp_path=tmp_path,
            plan=plan,
            references=references,
            seedream=seedream,
            director=director,
        )

    paused = excinfo.value
    assert paused.stage == "last_frame"
    assert paused.attempts == 3
    assert paused.review is None
    assert len(paused.attempt_records) == 4
    assert paused.attempt_records[-1]["error"]
    assert paused.error == paused.attempt_records[-1]["error"]
    assert len(seedream.calls) == 4
    assert len(director.calls) == 4


def test_generate_shot_keyframes_counts_generation_error_as_attempt(tmp_path: Path):
    references = keyframe_references(tmp_path)
    plan = keyframe_plan(
        first_prompt="lin opens the door",
        reference_ids=[asset.id for asset in references],
    )
    seedream = FakeSeedream(
        RuntimeError("seedream rejected size"),
        JPEG_BYTES,
        JPEG_BYTES,
    )
    director = FakeDirector(accepted(), accepted())

    asset = run_keyframes(
        tmp_path=tmp_path,
        plan=plan,
        references=references,
        seedream=seedream,
        director=director,
    )

    assert len(seedream.calls) == 3
    assert len(director.calls) == 2
    first_attempts = [
        record for record in asset.attempts if record["frame"] == "first"
    ]
    assert len(first_attempts) == 2
    assert first_attempts[0]["review"] is None
    assert first_attempts[0]["image_path"] is None
    assert "seedream rejected size" in first_attempts[0]["error"]
    assert first_attempts[1]["error"] is None
    assert Path(asset.first_frame).is_file()


def test_generate_shot_keyframes_rejects_non_null_prompt_for_reused_first(
    tmp_path: Path,
):
    references = keyframe_references(tmp_path)
    previous_last = tmp_path / "previous-last.jpg"
    previous_last.write_bytes(JPEG_BYTES)
    seedream = FakeSeedream(JPEG_BYTES)

    with pytest.raises(ImageStageError, match="must be null"):
        run_keyframes(
            tmp_path=tmp_path,
            plan=keyframe_plan(
                first_prompt="illegitimate replacement first",
                reference_ids=[asset.id for asset in references],
            ),
            references=references,
            seedream=seedream,
            director=FakeDirector(accepted()),
            first_frame_source="previous",
            first_frame=previous_last,
        )

    assert seedream.calls == []


def test_generate_shot_keyframes_enforces_request_reference_limit_before_spend(
    tmp_path: Path,
):
    references = keyframe_references(tmp_path)
    for index in range(8):
        path = tmp_path / "references" / f"extra-{index}.png"
        path.write_bytes(PNG_BYTES)
        references.append(make_reference(f"character:extra:view{index}", path))
    seedream = FakeSeedream(JPEG_BYTES)

    with pytest.raises(ImageStageError, match="at most 10"):
        run_keyframes(
            tmp_path=tmp_path,
            plan=keyframe_plan(
                first_prompt="first",
                reference_ids=[asset.id for asset in references],
            ),
            references=references,
            seedream=seedream,
            director=FakeDirector(accepted()),
        )

    assert seedream.calls == []


def test_generate_shot_keyframes_emits_partial_state_after_every_attempt(
    tmp_path: Path,
):
    references = keyframe_references(tmp_path)
    snapshots = []

    run_keyframes(
        tmp_path=tmp_path,
        plan=keyframe_plan(
            first_prompt="first", reference_ids=[asset.id for asset in references]
        ),
        references=references,
        seedream=FakeSeedream(JPEG_BYTES, JPEG_BYTES, JPEG_BYTES),
        director=FakeDirector(rejected(40, "fix"), accepted(), accepted()),
        on_progress=snapshots.append,
    )

    assert len(snapshots) == 3
    assert snapshots[0]["first_frame"] is None
    assert len(snapshots[0]["attempts"]) == 1
    assert snapshots[1]["first_frame"] is not None
    assert snapshots[1]["last_frame"] is None
    assert len(snapshots[1]["attempts"]) == 2
    assert snapshots[2]["last_frame"] is not None
    assert len(snapshots[2]["attempts"]) == 3
    assert len(snapshots[0]["attempts"]) == 1  # later updates did not mutate it


@pytest.mark.parametrize(
    ("resolution", "ratio", "expected"),
    [
        ("768P", "16:9", "1344x768"),
        ("768P", "9:16", "768x1344"),
        ("768P", "4:3", "1024x768"),
        ("768P", "1:1", "768x768"),
        ("768P", "21:9", "1696x768"),
        ("480P", "16:9", "832x480"),
        ("480P", "3:4", "480x640"),
        # "adaptive" means "let the frames decide"; keyframes still need a size.
        ("768P", "adaptive", "1344x768"),
        # MiniMax-H3 supports 2K; keyframes must not silently drop to 768P.
        ("2K", "16:9", "2560x1440"),
    ],
)
def test_keyframe_size_matches_h3_ratio_and_resolution(
    resolution: str, ratio: str, expected: str
):
    settings = Settings(h3_resolution=resolution, h3_ratio=ratio)

    assert keyframe_size(settings) == expected


@pytest.mark.parametrize(
    ("ratio", "expected"),
    [("16:9", "1920x1080"), ("9:16", "1080x1920"), ("1:1", "1080x1080")],
)
def test_keyframe_size_uses_sand_effective_1080p_dimensions(
    ratio: str, expected: str
):
    settings = Settings(
        h3_provider="sand", h3_resolution="768P", h3_ratio=ratio
    )

    assert keyframe_size(settings) == expected


def test_keyframe_size_uses_minimax_models_effective_resolution():
    settings = Settings(h3_model="MiniMax-H3-Highspeed", h3_resolution="2K")

    assert keyframe_size(settings) == "1344x768"


def test_keyframe_size_fails_clearly_when_no_dimension_mapping_exists():
    settings = Settings(h3_provider="seedance", h3_resolution="4K")

    with pytest.raises(ImageStageError, match="no keyframe size mapping"):
        keyframe_size(settings)


def test_generate_shot_keyframes_changes_accepted_paths_when_images_change(
    tmp_path: Path,
):
    references = keyframe_references(tmp_path)
    plan = keyframe_plan(
        first_prompt="lin opens the door",
        last_prompt="lin stands in the hall",
        reference_ids=[asset.id for asset in references],
    )
    out_dir = tmp_path / "shot-001"
    first_asset = run_keyframes(
        tmp_path=tmp_path,
        plan=plan,
        references=references,
        seedream=FakeSeedream(JPEG_BYTES, JPEG_BYTES),
        director=FakeDirector(accepted(), accepted()),
        out_dir=out_dir,
    )
    second_asset = run_keyframes(
        tmp_path=tmp_path,
        plan=plan,
        references=references,
        seedream=FakeSeedream(JPEG_BYTES, PNG_BYTES),
        director=FakeDirector(accepted(), accepted()),
        out_dir=out_dir,
    )

    assert Path(first_asset.first_frame).name.startswith("first-")
    assert Path(first_asset.last_frame).name.startswith("last-")
    assert Path(second_asset.first_frame) == Path(first_asset.first_frame)
    assert Path(second_asset.last_frame) != Path(first_asset.last_frame)
