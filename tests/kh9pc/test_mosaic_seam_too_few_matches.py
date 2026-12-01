"""A seam that fails the trust test is a visible fallback, never a silent one.

A seam is trusted when it has at least ``min_inliers`` consistent matches and a rotation within
``max_rot_deg``. When the frame has at least one trustworthy seam, ``validate_seams`` replaces every
seam that fails the test by the frame's median step. When it has none, there is no step to use: the
mosaic is left as measured, and every regular seam must then carry ``fallback=True`` and a reason that
names the test it failed, so a caller can see it. A seam with fewer than 3 consistent matches is named
"too few matches ... for a seam fit to be trusted" (the seam fit returns the identity, or a fit of 2
points). Transforms are never changed in that case, and a relocated seam keeps its state.
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rasterio")
pytest.importorskip("cv2")

from hipp.kh9pc.mosaic import ImageAlignment, validate_seams  # noqa: E402

NO_STEP = "no trustworthy seam in this frame to take a step from; transform left as measured"


def _seam(name: str, n_inliers: int, tx: float, ty: float = 0.0, rot_deg: float = 0.0,
          relocated: bool = False, reason: str = "") -> ImageAlignment:
    th = np.radians(rot_deg)
    rel = np.array([[np.cos(th), -np.sin(th), tx], [np.sin(th), np.cos(th), ty], [0.0, 0.0, 1.0]])
    if n_inliers < 3:
        rel = np.eye(3)
        tx = ty = rot_deg = 0.0
    return ImageAlignment(image_path=Path(name), relative_transform=rel, absolute_transform=np.eye(3),
                          n_matches=max(n_inliers, 2), n_inliers=n_inliers, tx=tx, ty=ty, rot_deg=rot_deg,
                          relocated=relocated, reason=reason)


def _first() -> ImageAlignment:
    return ImageAlignment(image_path=Path("s0.tif"), relative_transform=np.eye(3), absolute_transform=np.eye(3),
                          n_matches=0, n_inliers=0)


def test_every_untrusted_seam_is_flagged_when_no_seam_is_trustworthy() -> None:
    al = [_first(),
          _seam("s1.tif", 12, 27000.0, 5.0, 0.8),           # too few inliers AND too much rotation
          _seam("s2.tif", 0, 0.0),                           # identity: no match agreed
          _seam("s3.tif", 2, 0.0),
          _seam("s4.tif", 80, 26990.0, 2.0, 0.5),            # enough inliers, rotation too large
          _seam("s5.tif", 7, 13000.0, 4.0, 0.1, relocated=True, reason="relocated by coarse correlation")]
    out = validate_seams(al)
    assert [a.fallback for a in out[1:]] == [True, True, True, True, False]
    assert out[1].reason == f"inliers 12 < 30; rot 0.800 deg > 0.3 deg; {NO_STEP}"
    assert out[2].reason == ("too few matches (0 consistent of 2) for a seam fit to be trusted; inliers 0 < 30; "
                             + NO_STEP)
    assert out[3].reason.startswith("too few matches (2 consistent of 2) for a seam fit to be trusted;")
    assert out[4].reason == f"rot 0.500 deg > 0.3 deg; {NO_STEP}"
    assert out[5].reason == "relocated by coarse correlation"     # a relocated seam keeps its state
    # no transform changes in this branch
    for a, b in zip(al[1:], out[1:]):
        assert np.array_equal(a.relative_transform, b.relative_transform)
        assert (a.tx, a.ty, a.rot_deg) == (b.tx, b.ty, b.rot_deg)


def test_frame_with_a_trustworthy_seam_is_unchanged() -> None:
    """Same flags, transforms and reasons as before this change, apart from the reworded too-few text."""
    al = [_first(), _seam("s1.tif", 4000, 27000.0, 5.0), _seam("s2.tif", 0, 0.0), _seam("s3.tif", 3500, 27010.0, 3.0),
          _seam("s4.tif", 12, 26000.0, 4.0, 0.8)]
    out = validate_seams(al)
    assert [a.fallback for a in out[1:]] == [False, True, False, True]
    assert out[2].reason == ("too few matches (0 consistent of 2) for a seam fit to be trusted; inliers 0 < 30; "
                             "tx 0 vs median step 27005 [median step; measured tx 0 ty 0 rot 0.000]")
    assert out[4].reason == "inliers 12 < 30; rot 0.800 deg [median step; measured tx 26000 ty 4 rot 0.800]"
    for i in (2, 4):                                                # replaced by the median step, as before
        assert (out[i].tx, out[i].ty, out[i].rot_deg) == (27005.0, 4.0, 0.0)
        assert np.array_equal(out[i].relative_transform, [[1, 0, 27005.0], [0, 1, 4.0], [0, 0, 1]])
    for i in (1, 3):
        assert out[i].reason == "" and np.array_equal(out[i].relative_transform, al[i].relative_transform)
