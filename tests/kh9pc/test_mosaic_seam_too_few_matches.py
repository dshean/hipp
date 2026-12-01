"""A seam with too few matches is a visible fallback, never a silent identity.

With fewer than 3 consistent matches no seam transform can be fitted and the seam fit returns the
identity, which pastes the section on top of its neighbor. When the frame has at least one trustworthy
seam, ``validate_seams`` already replaces such a seam by the frame's median step. When it has none, the
mosaic is left as measured, and the identity seam must then carry ``fallback=True`` and a reason that
says "too few matches", so a caller can see it. Seams with enough matches keep their fit.
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rasterio")
pytest.importorskip("cv2")

from hipp.kh9pc.mosaic import ImageAlignment, validate_seams  # noqa: E402


def _seam(name: str, n_inliers: int, tx: float, ty: float = 0.0, rot_deg: float = 0.0) -> ImageAlignment:
    th = np.radians(rot_deg)
    rel = np.array([[np.cos(th), -np.sin(th), tx], [np.sin(th), np.cos(th), ty], [0.0, 0.0, 1.0]])
    if n_inliers < 3:
        rel = np.eye(3)
        tx = ty = rot_deg = 0.0
    return ImageAlignment(image_path=Path(name), relative_transform=rel, absolute_transform=np.eye(3),
                          n_matches=max(n_inliers, 2), n_inliers=n_inliers, tx=tx, ty=ty, rot_deg=rot_deg)


def _first() -> ImageAlignment:
    return ImageAlignment(image_path=Path("s0.tif"), relative_transform=np.eye(3), absolute_transform=np.eye(3),
                          n_matches=0, n_inliers=0)


def test_identity_seam_without_any_trustworthy_seam_is_flagged() -> None:
    # no seam has >= 30 inliers with a small rotation: nothing to take a median step from
    al = [_first(), _seam("s1.tif", 12, 27000.0, 5.0, 0.8), _seam("s2.tif", 0, 0.0), _seam("s3.tif", 2, 0.0)]
    out = validate_seams(al)
    assert [a.fallback for a in out[1:]] == [False, True, True]
    for a in out[2:]:
        assert "too few matches" in a.reason, a.reason
    # the seam that had matches keeps its measured fit
    assert out[1].reason == "" and np.allclose(out[1].relative_transform, al[1].relative_transform)


def test_identity_seam_with_a_median_step_names_too_few_matches() -> None:
    al = [_first(), _seam("s1.tif", 4000, 27000.0, 5.0), _seam("s2.tif", 0, 0.0), _seam("s3.tif", 3500, 27010.0, 3.0)]
    out = validate_seams(al)
    assert [a.fallback for a in out[1:]] == [False, True, False]
    assert "too few matches" in out[2].reason, out[2].reason
    assert abs(out[2].tx - 27005.0) < 1e-6                      # replaced by the median step, as before
