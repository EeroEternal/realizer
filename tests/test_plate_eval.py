import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from realizer.film_plate_eval import plate_motion


def test_compare_only_dynamic_interior(monkeypatch):
    image = np.random.default_rng(40).integers(0, 256, (96, 192, 3), dtype=np.uint8)

    class Capture:
        def __init__(self, name):
            self.frames = iter(
                [np.roll(image, i * int(name), axis=1) for i in range(4)]
            )

        def read(self):
            return True, next(self.frames)

        def release(self):
            pass

        def get(self, key):
            return 4 if key == cv2.CAP_PROP_FRAME_COUNT else 24

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    coverage = np.ones((2, 3, 6))
    coverage[:, :, 3:] = 0
    match = plate_motion("4", "4", coverage)
    frozen = plate_motion("4", "0", coverage)
    assert match["mean_flow_error_px"] == 0
    assert frozen["samples"] == match["samples"]
    assert 0 < frozen["samples"] <= 3 * 48 * 48
    assert frozen["mean_flow_error_px"] == pytest.approx(4, abs=0.5)
    assert plate_motion("4", "4", coverage * 0)["mean_flow_error_px"] is None
    with pytest.raises(ValueError, match="coverage"):
        plate_motion("4", "4", coverage * 2)
    with pytest.raises(ValueError, match="grid"):
        plate_motion("4", "4", coverage[:, :, :2])
