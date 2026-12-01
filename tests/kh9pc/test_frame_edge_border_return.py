"""The optional border-return rule of the frame-edge detector (``FrameEdgeParams.border_return``).

The pairing takes, per column block, the top / bottom candidates whose separation is closest
to the nominal frame height. On a frame shorter than nominal, a printed mark row in the top
border can be closer to that height than the true pair. With the rule on, a candidate whose
inside falls back to its own outside level (the rows went back to the border) is not offered
for pairing. The rule is OFF by default and must then change nothing.

The block statistics are built directly (median and spread per decimated row and column
block, as ``margin_block_stats`` returns them), so no raster is needed except for the
switch-off check on the existing synthetic frame of ``test_frame_edge.py``.
"""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hipp.kh9pc.restitution.frame_edge import FrameEdgeParams, detect_frame_edges, fit_frame_edges

RASTER_H = 26000  # source rows
TOP = 2000.0  # true top image edge, source rows
NB = 120  # column blocks
DEPTH = 6000  # searched depth, source rows
BORDER, BORDER_SD = 30.0, 0.6  # flat unexposed border: row median and spread
ON = FrameEdgeParams(border_return=True)


def _stats(
    short_px: float = 0.0,
    mark: bool = True,
    strip_px: float = 0.0,
    dark_px: float = 0.0,
    dark_frac: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Block statistics of both margins. The frame is ``short_px`` shorter than nominal; with
    ``mark`` a 24 px bright mark row sits 130 px outside the top edge in every block. With
    ``dark_px``, in the first ``dark_frac`` of the blocks the image starts with ``strip_px``
    rows of scene and then ``dark_px`` rows at the border level and spread."""
    p = FrameEdgeParams()
    d = p.dec
    bot_edge = TOP + p.frame_height_px - short_px
    rows = DEPTH // d
    rng = np.random.default_rng(0)
    med = np.empty((2, NB, rows), np.float32)
    sd = np.empty((2, NB, rows), np.float32)
    r = (np.arange(rows) + 0.5) * d  # distance from the raster edge, source px
    for side in (0, 1):
        edge = TOP if side == 0 else RASTER_H - bot_edge
        for b in range(NB):
            m = np.full(rows, BORDER)
            s = np.full(rows, BORDER_SD)
            img = r >= edge
            m[img] = 90.0 + 10.0 * rng.standard_normal(img.sum())
            s[img] = 12.0
            if side == 0 and dark_px and b < int(dark_frac * NB):
                dk = (r >= edge + strip_px) & (r < edge + strip_px + dark_px)
                m[dk] = BORDER + 0.3 * rng.standard_normal(dk.sum())
                s[dk] = BORDER_SD
            if side == 0 and mark:
                mk = (r >= edge - 130 - 12) & (r < edge - 130 + 12)
                m[mk], s[mk] = 140.0, 20.0
            med[side, b], sd[side, b] = m, s
    xc = 1000 + (np.arange(NB) + 0.5) * d * p.block
    return med, sd, xc, bot_edge


def _edges(fit, xc: np.ndarray) -> tuple[float, float]:
    return float(np.median(fit.top_model.predict(xc))), float(np.median(fit.bottom_model.predict(xc)))


def test_short_frame_mark_row_is_taken_with_the_rule_off_and_dropped_with_it_on() -> None:
    med, sd, xc, bot_edge = _stats(short_px=110.0)
    off = fit_frame_edges(med, sd, xc, DEPTH, RASTER_H, params=FrameEdgeParams())
    assert off is not None
    top, _ = _edges(off, xc)
    assert abs(top - (TOP - 130.0)) < 30  # the mark row, with a passing fit: the defect
    assert min(off.top_inlier_ratio, off.bottom_inlier_ratio) > 0.9
    assert off.border_return_blocks == (0, 0)

    on = fit_frame_edges(med, sd, xc, DEPTH, RASTER_H, params=ON)
    assert on is not None
    top, bot = _edges(on, xc)
    assert abs(top - TOP) < 8 and abs(bot - bot_edge) < 8
    assert on.border_return_blocks == (NB, 0)  # the mark row dropped in every block, nothing at the bottom


@pytest.mark.parametrize("n_rows", [4, 8, 16])
def test_mark_row_drop_does_not_depend_on_the_run_length(n_rows: int) -> None:
    med, sd, xc, _ = _stats(short_px=110.0)
    on = fit_frame_edges(med, sd, xc, DEPTH, RASTER_H, params=replace(ON, border_return_rows=n_rows))
    assert on is not None
    top, _ = _edges(on, xc)
    assert abs(top - TOP) < 8


def test_image_starting_at_the_border_level_is_not_touched_by_the_rule() -> None:
    """The image starts with 200 px at the border's own level and spread (ocean, black clip):
    there is no transition at the true edge, so the rule has nothing to drop. Both settings put
    the edge where the scene starts, 200 px inside (the detector's behavior without the rule)."""
    med, sd, xc, _ = _stats(mark=False, dark_px=200.0)
    off = fit_frame_edges(med, sd, xc, DEPTH, RASTER_H, params=FrameEdgeParams())
    on = fit_frame_edges(med, sd, xc, DEPTH, RASTER_H, params=ON)
    assert off is not None and on is not None
    assert on.border_return_blocks == (0, 0)
    assert np.array_equal(off.top_points, on.top_points) and np.array_equal(off.bottom_points, on.bottom_points)
    assert abs(_edges(on, xc)[0] - (TOP + 200.0)) < 8


def test_scene_strip_then_border_level_band_in_some_blocks_keeps_the_edge() -> None:
    """In 30 % of the blocks the image starts with a 16 px strip of scene and then 400 px at
    the border level: the rule drops the true edge there, the next candidate inward is not at
    the frame height or is a RANSAC outlier, and the fit stays on the true edge. The drop is
    visible in the inlier ratio and in ``border_return_blocks``."""
    med, sd, xc, _ = _stats(mark=False, strip_px=16.0, dark_px=400.0, dark_frac=0.3)
    on = fit_frame_edges(med, sd, xc, DEPTH, RASTER_H, params=ON)
    assert on is not None
    assert abs(_edges(on, xc)[0] - TOP) < 8
    assert on.border_return_blocks[0] == int(0.3 * NB)
    assert on.top_inlier_ratio < 0.75


def test_scene_strip_then_border_level_band_everywhere_fails_or_moves_inward() -> None:
    """The same strip and band in EVERY block. With the band 400 px deep the next candidate
    pairs outside ``pair_tol`` and there is no fit (a visible failure). With the band 200 px
    deep the next candidate is still within ``pair_tol``: the rule takes it, 216 px inside the
    true edge, with full inliers. That is a wrong edge that only ``border_return_blocks``
    (every block) reports; a frame-height check against the block would catch it. Without the
    rule the same frame also gets a wrong edge (98 px outside), placed on the texture step."""
    med, sd, xc, _ = _stats(mark=False, strip_px=16.0, dark_px=400.0)
    assert fit_frame_edges(med, sd, xc, DEPTH, RASTER_H, params=ON) is None

    med, sd, xc, _ = _stats(mark=False, strip_px=16.0, dark_px=200.0)
    on = fit_frame_edges(med, sd, xc, DEPTH, RASTER_H, params=ON)
    assert on is not None
    assert on.border_return_blocks[0] == NB
    assert abs(_edges(on, xc)[0] - (TOP + 216.0)) < 12
    off = fit_frame_edges(med, sd, xc, DEPTH, RASTER_H, params=FrameEdgeParams())
    assert off is not None and abs(_edges(off, xc)[0] - TOP) > 50


def _frame_module():
    spec = importlib.util.spec_from_file_location("_frame_edge_cases", Path(__file__).with_name("test_frame_edge.py"))
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def test_rule_is_off_by_default_and_off_changes_nothing(tmp_path: Path) -> None:
    """On the textured frame of ``test_frame_edge.py`` (marks and a glint in the border): the
    default is off, an explicit off gives the identical fit, and the rule on keeps the edges."""
    fe = _frame_module()
    p = tmp_path / "frame.tif"
    fe._write_frame(p, border_dn=40)
    assert FrameEdgeParams().border_return is False
    a = detect_frame_edges(str(p), 0, fe.W, params=fe.PARAMS)
    b = detect_frame_edges(str(p), 0, fe.W, params=replace(fe.PARAMS, border_return=False))
    assert a is not None and b is not None
    assert np.array_equal(a.top_points, b.top_points) and np.array_equal(a.bottom_points, b.bottom_points)
    assert a.separation_px == b.separation_px and a.border_return_blocks == (0, 0)
    fe._check(a)
    on = detect_frame_edges(str(p), 0, fe.W, params=replace(fe.PARAMS, border_return=True))
    fe._check(on)
