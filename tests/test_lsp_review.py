import hashlib
import json
import sys

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from realizer.film_lsp_review import DefectReview, main, score


def box(start, stop, left=0):
    return dict(start=start, stop=stop, left=left, top=0, right=left + 2, bottom=2)


def review(**changes):
    data = dict(
        video_sha256="a" * 64, reviewer="test", defect="斑点", evidence="脸颊有黑点",
        confidence=0.8, uncertain=False, spans=[],
    )
    return DefectReview.model_validate({**data, **changes})


def test_moving_target_occlusion_and_outside_window():
    labels = np.zeros((6, 4, 8), np.uint8)
    labels[:2, :2, :2] = 1  # frame 0 is outside the annotation window
    labels[2] = 3
    labels[3, :2, 6:] = 1
    labels[3, :2, 5] = 2
    labels[4, :2, :2] = 1
    labels[5, 0, 0] = 1
    result = score(review(spans=[box(0, 3), box(3, 5, 5)]), labels, start=1, stop=6)
    assert result["temporal_iou"] == 3 / 6
    assert result["region_iou"] == 6 / (4 + 6 + 8)
    assert result["false_positive_frames"] == 3
    assert result["missed_frames"] == 2
    assert result["false_positive_pixels"] == 14
    assert result["missed_pixels"] == 7
    assert result["manual_review"] is False


@pytest.mark.parametrize("truth,pred,expected", [(0, 0, None), (0, 1, 0), (1, 0, 0), (1, 1, 1)])
def test_empty_or_exact(truth, pred, expected):
    labels = np.full((2, 2, 2), truth, np.uint8)
    result = score(review(spans=[box(0, 2)] * pred), labels, start=0, stop=2)
    assert result["temporal_iou"] == expected
    assert result["region_iou"] == (1 if truth and pred else None)
    assert result["false_positive_frames"] == 2 * pred * (1 - truth)
    assert result["missed_frames"] == 2 * truth * (1 - pred)


@pytest.mark.parametrize("changes", [{"uncertain": True}, {"confidence": 0.79}])
def test_manual_review_retains_errors(changes):
    result = score(review(spans=[box(0, 1)], **changes), np.zeros((1, 2, 2), np.uint8),
                   start=0, stop=1)
    assert result["manual_review"]
    assert result["false_positive_frames"] == 1


@pytest.mark.parametrize("changes", [
    {"confidence": float("nan")}, {"confidence": 1.1}, {"uncertain": "false"},
    {"evidence": " "}, {"unknown": True}, {"video_sha256": "bad"},
    {"spans": [box(0, 2), box(1, 3)]}, {"spans": [box(1, 1)]},
    {"spans": [box(False, 2)]}, {"spans": [box(0, 2, -1)]},
    {"spans": [{**box(0, 1), "bottom": 0}]},
])
def test_invalid_review(changes):
    with pytest.raises(ValueError):
        review(**changes)


@pytest.mark.parametrize("span", [box(0, 3), box(0, 2, 1)])
def test_out_of_bounds(span):
    with pytest.raises(ValueError, match="bounds"):
        score(review(spans=[span]), np.zeros((2, 2, 2), np.uint8), start=0, stop=2)


def test_cli(tmp_path, monkeypatch, capsys):
    video, labels, source = [tmp_path / name for name in ("ref.avi", "mask.npy", "review.json")]
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"FFV1"), 25, (16, 16))
    if not writer.isOpened():
        pytest.skip("needs FFV1")
    writer.write(np.zeros((16, 16, 3), np.uint8))
    writer.release()
    digest = hashlib.sha256(video.read_bytes()).hexdigest()
    source.write_text(review(video_sha256=digest).model_dump_json())
    np.save(labels, np.zeros((1, 16, 16), np.uint8))
    monkeypatch.setattr(sys, "argv", ["review", str(video), str(labels), str(source),
                                      "--start", "0", "--stop", "1", "--min-confidence", ".9"])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["manual_review"] and result["fps"] == 25
    assert result["review"]["video_sha256"] == digest
    assert result["labels_sha256"] == hashlib.sha256(labels.read_bytes()).hexdigest()
    for shape in [(2, 16, 16), (1, 16, 15)]:
        np.save(labels, np.zeros(shape, np.uint8))
        with pytest.raises(SystemExit):
            main()
        assert "does not match labels" in capsys.readouterr().err
    source.write_text(review().model_dump_json())
    with pytest.raises(SystemExit):
        main()
    assert "hash mismatch" in capsys.readouterr().err
