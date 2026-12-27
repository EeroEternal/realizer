import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")
from realizer.film_camera_eval import motion


@pytest.mark.parametrize("direction", [-1, 1])
def test_pan_sign(direction):
    img = np.random.default_rng(12).integers(0, 256, (192, 320), dtype=np.uint8)
    result = motion(np.roll(img, direction * i, axis=1) for i in (0, 4, 8))
    assert result["x_pct"] == pytest.approx(direction * 2.5, abs=0.1)
    assert abs(result["y_pct"]) < 0.1
    assert abs(result["zoom_pct"]) < 0.1
    assert result["inlier_pct"] > 90


def test_blank():
    with pytest.raises(ValueError, match="features"):
        motion([np.zeros((192, 320), np.uint8)] * 2)
