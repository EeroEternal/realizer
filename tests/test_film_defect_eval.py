import hashlib
import json
import sys

import httpx
import pytest

from realizer import film_defect_eval as scoring
from realizer import film_gemini as movie

BOX = {"left": 0.25, "top": 0.0, "right": 0.75, "bottom": 1.0}
TRUTH = {
    "category": "identity",
    "evidence": "脸部斑点",
    "start_s": 0,
    "end_s": 2,
    "box": BOX,
}
PRED = dict(TRUTH, severity="major", suggestion="复查", confidence=0.7, uncertain=False)
SHA = hashlib.sha256(b"original").hexdigest()


def response(findings):
    text = json.dumps({"summary": "复查", "findings": findings})
    return {
        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": text}]}}]
    }


def review(*predictions):
    return [
        dict(
            movie.parse_response(response(predictions), 4, localize=True),
            video="sample.mp4",
            video_sha256=SHA,
            duration_s=4,
            model="gemini-test",
        )
    ]


def truth(*annotations):
    return {"video_sha256": SHA, "findings": list(annotations)}


def test_localized_review_and_offline_cli(monkeypatch, tmp_path, capsys):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"original")
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(movie, "preview", lambda _: (b"silent", 4.0))

    def send(request):
        body = json.loads(request.content)
        schema = body["generationConfig"]["responseJsonSchema"]
        fields = schema["$defs"]["LocalizedFinding"]["required"]
        assert {"box", "confidence", "uncertain"} <= set(fields)
        assert body["contents"][0]["parts"][0]["inlineData"]["data"] == "c2lsZW50"
        return httpx.Response(
            200,
            json=response(
                [PRED, dict(PRED, confidence=0.69), dict(PRED, uncertain=True)]
            ),
        )

    row = movie.review(
        clip, "scene", localize=True, transport=httpx.MockTransport(send)
    )
    assert row["video_sha256"] == SHA
    assert row["manual_review"] == [1, 2]
    html = tmp_path / "check.html"
    movie.write_report(html, [(clip, row)])
    assert html.read_text().count("转人工复核") == 2

    source, labels = tmp_path / "review.json", tmp_path / "labels.json"
    source.write_text(json.dumps([dict(row, video=str(clip))]))
    labels.write_text(json.dumps(truth(TRUTH)))
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setattr(sys, "argv", ["eval", str(source), str(labels)])
    scoring.main()
    result = json.loads(capsys.readouterr().out)
    assert result["manual_review"] == [1, 2]
    assert result["false_positives"] == [1, 2]
    assert result["false_negatives"] == []


@pytest.mark.parametrize(
    "bad",
    [
        {"box": dict(BOX, left=0.75)},
        {"box": dict(BOX, bottom=1.1)},
        {"box": dict(BOX, top=-1)},
        {"box": None},
        {"confidence": True},
        {"confidence": 1.1},
        {"uncertain": "yes"},
        {"end_s": 0},
        {"end_s": 4.01},
    ],
)
def test_invalid_location(bad):
    with pytest.raises(ValueError):
        review(dict(PRED, **bad))


def test_matching_maximizes_count_before_overlap():
    # The first prediction can cover either annotation. The second only covers #0.
    result = scoring.evaluate(
        review(PRED, dict(PRED, end_s=1)),
        truth(TRUTH, dict(TRUTH, start_s=1, end_s=2, box=dict(BOX, right=0.5))),
    )
    assert result["matches"] == [
        {"prediction": 1, "annotation": 0, "time_iou": 0.5, "box_iou": 1},
        {"prediction": 0, "annotation": 1, "time_iou": 0.5, "box_iou": 0.5},
    ]


def test_misses_and_manual_review_are_independent():
    result = scoring.evaluate(
        review(
            dict(PRED, category="props"),
            dict(PRED, start_s=2, end_s=4),
            dict(PRED, box=dict(BOX, left=0.75, right=1)),
            dict(PRED, confidence=0.3),
        ),
        truth(TRUTH),
    )
    assert result["false_positives"] == [0, 1, 2]
    assert result["manual_review"] == [3]
    assert result["matches"][0]["prediction"] == 3
    assert scoring.evaluate(review(), truth(TRUTH))["false_negatives"] == [0]
    assert scoring.evaluate(review(PRED), truth())["false_positives"] == [0]


@pytest.mark.parametrize(
    "change",
    [
        {"status": "unverified"},
        {"status": "no_findings"},
        {"video_sha256": "0" * 64},
        {"manual_review": [0]},
        {"duration_s": 1},
    ],
)
def test_reject_misleading_reports(change):
    with pytest.raises(ValueError):
        scoring.evaluate([dict(review(PRED)[0], **change)], truth(TRUTH))


def test_threshold_and_best_overlap():
    weak = dict(PRED, end_s=1)
    assert scoring.evaluate(review(weak, PRED), truth(TRUTH))["false_positives"] == [0]
    result = scoring.evaluate(review(weak), truth(TRUTH), threshold=0.51)
    assert result["matches"] == []
    assert result["false_negatives"] == [0]
    with pytest.raises(ValueError):
        scoring.evaluate(review(), truth(), threshold=0)


def test_plain_review_does_not_require_or_emit_location():
    plain = {
        k: v for k, v in PRED.items() if k not in {"box", "confidence", "uncertain"}
    }
    parsed = movie.parse_response(response([plain]), 4)
    assert parsed["findings"] == [plain]
    assert "manual_review" not in parsed
    with pytest.raises(ValueError):
        review(plain)
