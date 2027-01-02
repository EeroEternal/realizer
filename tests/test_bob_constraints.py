import json

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from realizer.film_bob_arm import arm_field, bend_arm
from realizer.film_bob_objects import compose, mesh_ids, paired_offsets


def test_grip_translation_and_bone_lengths():
    arm = np.array([[40.0, 8.0], [40.0, 40.0], [40.0, 72.0]])
    shift = np.array([0.0, 32.0])
    goal = bend_arm(arm, shift)
    np.testing.assert_allclose(goal[0], arm[0])
    np.testing.assert_allclose(goal[-1], arm[-1] - shift)
    np.testing.assert_allclose(np.linalg.norm(np.diff(goal, axis=0), axis=1), [32, 32])
    assert goal[1, 0] < 40
    flow, weights = arm_field(arm, shift, (96, 128))
    np.testing.assert_allclose(flow[0, 2], 0, atol=1e-6)
    np.testing.assert_allclose(flow[2, 2], shift / 16)
    assert weights[2, 2] == 1 and weights[2, -1] == 0
    np.testing.assert_allclose(bend_arm(arm, np.zeros(2)), arm)
    with pytest.raises(ValueError):
        bend_arm(np.zeros_like(arm), shift)


def test_two_directions_with_reordered_mesh_ids():
    meta = {"props": ["cart", "case"], "objects": {"5": "prop_0", "7": "prop_1"}}
    assert mesh_ids(meta, ["case", "cart"]) == [7, 5]
    for names in ([], ["unknown"], ["cart", "cart"]):
        with pytest.raises(ValueError):
            mesh_ids(meta, names)
    a = np.zeros((64, 128), int)
    b = a.copy()
    a[:32, :32] = 1
    a[32:, 96:] = 2
    b[:32, 16:48] = 7
    b[32:, 80:112] = 5
    depth = np.where(b > 0, 5.0, 10.0)
    src = {"object_id": a}
    dst = {"object_id": b, "depth": depth}
    result = compose(src, dst, [(1, 7), (2, 5)])
    np.testing.assert_allclose(result[0, 1], [-1, 0])
    np.testing.assert_allclose(result[3, 5], [1, 0])
    np.testing.assert_array_equal(result, compose(src, dst, [(2, 5), (1, 7)]))
    # A nearer actor covers an old case cell. A different mesh occludes the donor.
    b[8, 8] = 9
    depth[8, 8] = 3
    a[8, 24] = 9
    result = compose(src, dst, [(1, 7), (2, 5)])
    np.testing.assert_allclose(result[0, 0], 0)
    np.testing.assert_allclose(result[0, 2], 0)
    np.testing.assert_allclose(compose(src, dst, [(12, 13)]), 0)


def test_reject_camera_mismatch(tmp_path):
    for i in (0, 1):
        p = tmp_path / str(i)
        p.mkdir()
        (p / "geometry.json").write_text(
            json.dumps(
                {
                    "frames": 124,
                    "height": 384,
                    "width": 640,
                    "K": [1],
                    "world_to_camera": [i],
                }
            )
        )
    with pytest.raises(ValueError, match="camera"):
        paired_offsets(tmp_path / "0", tmp_path / "1", ["case"])


def test_guard_fades_by_visible_separation():
    from realizer.film_bob_objects import separation_factor

    labels = np.zeros((120, 160), np.uint16)
    labels[20, 20] = 1
    for x, expected in [(48, 0), (68, 0.5), (90, 1)]:
        current = labels.copy()
        current[20, x] = 2
        assert separation_factor(current, 1, [2]) == pytest.approx(expected)
    assert separation_factor(labels, 1, [2]) == 1


def test_guard_suppresses_corrections_on_crossing():
    a = np.zeros((64, 128), int)
    b = a.copy()
    a[:32, :48] = 1
    a[32:, 48:96] = 2
    b[:32, 16:64] = 7
    b[32:, 32:80] = 5
    src = {"object_id": a}
    dst = {"object_id": b, "depth": np.where(b > 0, 5.0, 10.0)}
    assert np.any(compose(src, dst, [(1, 7), (2, 5)]))
    assert not np.any(compose(src, dst, [(1, 7), (2, 5)], guard=True))


def test_grip_score_reports_missing_samples():
    from examples.eval_bob_grip import compare

    reference = np.zeros((101, 2))
    measured = reference + [3, 4]
    measured[35] = np.nan
    result = compare(reference, measured)
    assert result["mean_px"] == pytest.approx(5.0)
    assert result["measured"] == result["grip_frames"] - 1


def test_courier_center_tracks_vertical_offset():
    from examples.eval_bob_courier import mask_center

    mask = np.zeros((15, 18), dtype=bool)
    mask[5:9, 2:7] = True
    assert mask_center(mask) == pytest.approx([4, 6.5])
    raised = np.roll(mask, -3, axis=0)
    assert mask_center(raised) - mask_center(mask) == pytest.approx([0, -3])
    with pytest.raises(ValueError, match="nonempty"):
        mask_center(np.zeros_like(mask))


def test_crossing_rank_protects_each_prop_and_window():
    from examples.eval_bob_crossing import rank_takes

    def take(case, crossing, cart):
        return {
            "case": {"iou": case, "crossing_iou": crossing},
            "cart": {"iou": cart, "crossing_iou": cart},
        }

    results = {
        "lost": take(0.99, 0.01, 0.99),
        "steady": take(0.4, 0.4, 0.4),
        "better": take(0.4, 0.5, 0.6),
    }
    ordered = rank_takes(results)
    assert [row["video"] for row in ordered] == ["better", "steady", "lost"]
    assert ordered[-1]["weakest"] == "case.crossing_iou"
    with pytest.raises(ValueError, match="finite"):
        rank_takes({"bad": take(1.0, float("nan"), 0.5)})
    results["better"]["case"]["multiple_candidate_streak"] = 3
    results["steady"]["case"]["multiple_candidate_streak"] = 2
    ordered = rank_takes(results)
    assert ordered[0]["video"] == "steady"
    assert ordered[-1]["review_duplicates"]


def test_crossing_frame_requires_visible_sustained_pass():
    from examples.eval_bob_crossing import crossing_frame

    assert crossing_frame([-3, -2, -1, 0, 1, 2]) == 4
    assert crossing_frame([-3, -2, -1, np.nan, 1, 2, 3]) is None
    assert crossing_frame([-3, -2, -1, 1, -1, -1]) is None


def test_cart_spill_distinguishes_occlusion_reflection_and_trails():
    from examples.eval_bob_crossing import cart_extent, cart_spill

    mask = np.zeros((80, 160), np.uint8)
    mask[20:60, 20:80] = 255
    occluded = mask.copy()
    occluded[:, 40:60] = 0
    extent = cart_extent([mask] * 20 + [occluded], 255)
    assert extent.tolist() == [60, 40, 2400]
    with pytest.raises(ValueError, match="invisible"):
        cart_extent([mask], 5)
    bright = np.full_like(mask, 200)
    assert not cart_spill(occluded, bright, extent)
    assert not cart_spill(np.zeros_like(mask), bright, extent)
    detached = mask.copy()
    detached[25:45, 105:125] = 255
    assert cart_spill(detached, bright, extent)
    bright[:, 105:] = 95
    assert not cart_spill(detached, bright, extent)
    mask[25:45, 78:131] = 255
    assert cart_spill(mask, bright, extent)


def test_cart_streak_demotes_even_high_overlap():
    from examples.eval_bob_crossing import rank_takes

    results = {
        key: {name: {"iou": value, "crossing_iou": value} for name in ("case", "cart")}
        for key, value in (("trail", 0.9), ("normal", 0.5))
    }
    results["trail"]["cart"]["spill_streak"] = 3
    results["normal"]["cart"]["spill_streak"] = 2
    ranked = rank_takes(results)
    assert [row["video"] for row in ranked] == ["normal", "trail"]
    assert ranked[1]["review_cart"] and not ranked[1]["review_duplicates"]


def test_crossing_frame_map_preserves_endpoints_and_local_speed():
    from examples.finish_bob_crossing import frame_map

    for delta in (-12, -3, 0, 6, 12):
        idx = frame_map(124, 62, 62 + delta)
        assert idx[0] == 0 and idx[-1] == 123
        assert set(np.diff(idx)) <= {0, 1, 2}
        assert np.array_equal(idx[53:70], np.arange(53, 70) + delta)
        assert (np.diff(idx) == 0).sum() == abs(delta)
    assert frame_map(124, 62, None) is None
    assert frame_map(124, 62, 95) is None
    assert frame_map(124, 5, 6) is None


def test_crossing_finish_rejects_spatial_regression_and_bad_timing():
    from examples.finish_bob_crossing import select

    def take(cart, error=0):
        return {
            "case": {"iou": 0.4, "crossing_iou": 0.3},
            "cart": {"iou": 0.4, "crossing_iou": cart},
            "timing": {"error_frames": error},
        }

    baseline = {"slip": take(0.42), "late": take(0.3), "ok": take(0.2)}
    edited = {"slip": take(0.32), "late": take(0.3, 3), "ok": take(0.19)}
    rows, winner = select(edited, baseline)
    assert winner == "ok"
    assert rows[0]["regressions"] == ["cart.crossing_iou"]
    edited["ok"]["cart"]["spill_streak"] = 5
    assert select(edited, baseline)[1] is None
    assert select({}, {}) == ([], None)


def test_local_edit_limits_affected_range():
    from examples.finish_bob_crossing import frame_map

    frames = np.arange(124)
    for shift in (-8, -1, 0, 3, 12):
        mapped = frame_map(124, 62, 62 + shift, local=True)
        radius = 3 + max(6, 3 * abs(shift))
        outside = np.abs(frames - 61) >= radius
        assert np.array_equal(mapped[outside], frames[outside])
        assert np.array_equal(mapped[58:65], frames[58:65] + shift)
        assert set(np.diff(mapped)) <= {0, 1, 2}


def test_shared_crop_is_bounded_and_robust_to_bad_detections():
    from examples.bob_crossing_crop import fit_crop, reframe

    seen = np.tile([[300.0, 190.0], [339.0, 193.0]], (16, 1, 1))
    target = seen + [80, -40]
    target[2] = 0
    crop = fit_crop(target, seen, (640, 384), limit=0.08)
    assert crop["zoom"] == 0.08
    assert crop["pan"] == pytest.approx([319.5 * 0.08, -191.5 * 0.08])
    assert fit_crop(target[:7], seen[:7], (640, 384)) is None
    with pytest.raises(ValueError):
        fit_crop(target, seen, (640, 384), limit=0.3)
    image = np.zeros((384, 640, 3), dtype=np.uint8)
    image[:, 319:321] = 255
    assert reframe(image, 0, 124, crop) is image
    assert reframe(image, 123, 124, crop) is image
    middle = reframe(image, 54, 124, crop)
    assert np.array_equal(middle, reframe(image, 69, 124, crop))
    assert np.argmax(middle[0, :, 0]) == pytest.approx(345, abs=1)


def test_crop_choice_retains_baseline_if_candidates_fail():
    from examples.finish_bob_crossing import choose_crop

    def take(iou, spill):
        return {
            "case": {"iou": iou, "crossing_iou": iou},
            "cart": {"iou": iou, "crossing_iou": iou, "spill_frames": spill},
            "timing": {"error_frames": 0},
        }

    options = {"base": take(0.05, []), "crop": take(0.2, [])}
    assert choose_crop(options, take(0.3, [])) == "base"
    assert choose_crop(options, take(0.1, [])) == "crop"
    options["base"] = take(0.15, [])
    options["crop"]["cart"]["spill_frames"] = [40]
    assert choose_crop(options, take(0.1, [])) == "base"
