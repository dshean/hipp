"""A random-sample fit that fails is "no random-sample model", never a crash.

``_fit_seam`` compares the deterministic seam estimate with skimage's ``ransac`` and keeps the one with
more inliers. When ``ransac`` cannot fit a model it returns ``None`` on older scikit-image, and on
scikit-image 0.26 it can return a ``FailedEstimation`` object, together with an inlier mask. That object
is not None, and reading its ``params`` raises, which used to crash the whole merge. Both forms must give
the deterministic estimate.
"""

import numpy as np
import pytest

pytest.importorskip("rasterio")
pytest.importorskip("cv2")

import hipp.kh9pc.mosaic as mosaic  # noqa: E402


def _matches(n: int = 40, outliers: int = 5) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    b = rng.uniform(0, 3000, size=(n, 2))
    a = b + np.array([27000.0, 5.0])
    a[:outliers] += rng.uniform(200, 900, size=(outliers, 2))
    return a, b


def _failed_estimation():
    """The failure object the installed scikit-image produces, or skip when it has none."""
    from skimage.transform import EuclideanTransform

    if not hasattr(EuclideanTransform, "from_estimate"):
        pytest.skip("this scikit-image returns None, not a failure object")
    same = np.zeros((3, 2))
    out = EuclideanTransform.from_estimate(same, same + np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]))
    if out:
        pytest.skip("this scikit-image did not report a failed estimation for degenerate input")
    return out


@pytest.mark.parametrize("model", ["failed", "none"])
def test_failed_random_sample_fit_returns_the_deterministic_estimate(monkeypatch, model) -> None:
    a, b = _matches()
    det_rel, det_inl = mosaic.robust_seam_transform(a, b, 3.0)
    failed = _failed_estimation() if model == "failed" else None
    # more "inliers" than the deterministic fit, so the random-sample result would be preferred
    monkeypatch.setattr(mosaic, "ransac", lambda *args, **kwargs: (failed, np.ones(len(a), dtype=bool)))
    rel, inl, n = mosaic._fit_seam(a, b, 3.0, 100)
    assert n == int(det_inl.sum()) == 35
    assert np.allclose(rel, det_rel) and np.array_equal(inl, det_inl)
