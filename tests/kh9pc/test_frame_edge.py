"""Image-frame edge detection (``hipp.kh9pc.restitution.frame_edge``).

The scans show, from outside the film inward: scanner background, the unexposed film
border, the image. A fixed DN threshold finds the image edge only where the border is
darker than the threshold; with a brighter border its first crossing is the OUTER film
edge. These tests build that case and the dark-image case, and check that the detector
returns the image edges, that the outer film edges are not selected, and that a line
pair which does not sit at the image edges is refused as collimation lines.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from rasterio.windows import Window

from hipp.image import SubImage
from hipp.kh9pc.restitution.base import detect_ruptures, fit_ransac_poly
from hipp.kh9pc.restitution.collimation_strategy import CollimationResult, CollimationStrategy
from hipp.kh9pc.restitution.frame_edge import (FrameEdgeParams, detect_frame_edges, fit_frame_edges,
                                               transition_candidates)

H, W = 6400, 8192
FILM_TOP, FILM_BOT = 300, 6100  # outer film edges
FRAME_H = 4200  # image height
PARAMS = FrameEdgeParams(block=16, depth_px=2800, frame_height_px=float(FRAME_H))


def _edge_top(x: np.ndarray) -> np.ndarray:
    """True top image edge: tilted and curved, as on a scanned frame."""
    u = x / W
    return 1000.0 + 120.0 * u - 160.0 * u * u


def _write_frame(path: Path, *, border_dn: int, image: str = "textured", marks: bool = True) -> None:
    rng = np.random.default_rng(1)
    img = np.zeros((H, W), np.uint8)  # scanner background
    img[FILM_TOP:FILM_BOT] = np.clip(rng.normal(border_dn, 2.0, size=(FILM_BOT - FILM_TOP, W)), 0, 255).astype(np.uint8)
    rows = np.arange(H)[:, None]
    top = _edge_top(np.arange(W, dtype=float))[None, :]
    inside = (rows >= top) & (rows < top + FRAME_H)
    if image == "textured":
        # scene texture at a scale of tens of px, which survives the 4 x 4 block average
        coarse = rng.integers(40, 230, size=(H // 32 + 1, W // 32 + 1)).astype(np.float32)
        scene = np.kron(coarse, np.ones((32, 32), np.float32))[:H, :W]
    else:  # a dark, featureless scene only slightly brighter than the border
        scene = np.full((H, W), border_dn + 12.0, np.float32)
    scene = np.clip(scene + rng.normal(0, 3.0, size=(H, W)), 0, 255)
    img[inside] = scene[inside].astype(np.uint8)
    if marks:  # a bright mark row inside the border and a glint on the film edge
        img[FILM_TOP + 250 : FILM_TOP + 290, ::7] = 230
        img[FILM_TOP : FILM_TOP + 6] = 200
    with rasterio.open(path, "w", driver="GTiff", width=W, height=H, count=1, dtype="uint8", tiled=True) as dst:
        dst.write(img, 1)


def _check(fit, tol_px: float = 12.0) -> None:
    assert fit is not None
    x = np.linspace(200, W - 200, 50)
    top = fit.top_model.predict(x.reshape(-1, 1))
    bot = fit.bottom_model.predict(x.reshape(-1, 1))
    assert np.abs(top - _edge_top(x)).max() < tol_px
    assert np.abs(bot - (_edge_top(x) + FRAME_H)).max() < tol_px
    assert abs(fit.separation_px - FRAME_H) < tol_px
    assert min(fit.top_inlier_ratio, fit.bottom_inlier_ratio) > 0.6


@pytest.mark.parametrize("border_dn", [4, 18, 40, 60])
def test_frame_edges_do_not_depend_on_the_border_level(tmp_path: Path, border_dn: int) -> None:
    p = tmp_path / "frame.tif"
    _write_frame(p, border_dn=border_dn)
    _check(detect_frame_edges(str(p), 0, W, params=PARAMS))


def test_bright_border_puts_a_fixed_threshold_on_the_outer_film_edge(tmp_path: Path) -> None:
    """The case the detector exists for: border DN 40 against the DN-20 threshold rule."""
    p = tmp_path / "frame.tif"
    _write_frame(p, border_dn=40, marks=False)
    with rasterio.open(p) as src:
        col = src.read(1, window=Window(W // 2, 0, 1, 2800)).ravel().astype(float)
    first = int(detect_ruptures(col, 20, reverse_scan=True)[0])  # the production rule, scanning in from the top
    assert abs(first - FILM_TOP) < 10  # the outer film edge, 700 px outside the image
    _check(detect_frame_edges(str(p), 0, W, params=PARAMS))


def test_dark_featureless_image_is_found_by_its_level(tmp_path: Path) -> None:
    p = tmp_path / "frame.tif"
    _write_frame(p, border_dn=30, image="flat", marks=False)
    _check(detect_frame_edges(str(p), 0, W, params=PARAMS))


def _margin_stats(water_blocks: int, step_water: float, border_sd: float = 2.7, nb: int = 40, seed: int = 3):
    """Block statistics of both margins as ``margin_block_stats`` returns them (64 averaged columns per block,
    rows from the raster edge inward, 4x decimation) for a 24000-row raster whose image is 21984 rows high (the
    default frame height at sy = 1). The first ``water_blocks`` blocks hold a flat image only ``step_water`` DN
    above a grainy border on both margins (open water on a scan session with a noisy border, ops234 F003 / F004,
    2026-12-05: border spread 2.2 to 2.9 DN, edge step 9 to 17 DN); the others a textured image 40 DN above it.
    Returns (med, sd, xc, depth, raster height, true top row per block, true bottom row per block)."""
    rng = np.random.default_rng(seed)
    nr, bw, height = 1500, 64, 24000
    xc = (np.arange(nb) + 0.5) * 4 * bw
    top_true = 1002.0 + 0.8 * np.arange(nb)  # source rows, a slight tilt
    bot_true = top_true + 21984.0
    med = np.empty((2, nb, nr), np.float32)
    sd = np.empty((2, nb, nr), np.float32)
    for side, edge in ((0, top_true), (1, height - bot_true)):
        for b in range(nb):
            a = np.zeros((nr, bw))
            a[60:] = 55.0 + rng.normal(0, border_sd, size=(nr - 60, bw))  # film border from decimated row 60
            r = int(round(edge[b] / 4 - 0.5))
            if b < water_blocks:
                a[r:] += step_water
            else:
                a[r:] += 40.0 + rng.normal(0, 15.0, size=(nr - r, bw))
            med[side, b], sd[side, b] = np.median(a, axis=1), a.std(axis=1)
    return med, sd, xc, 4 * nr, height, top_true, bot_true


@pytest.mark.parametrize("step_dn, water_blocks, nb", [(12.0, 24, 40), (14.0, 24, 40), (12.0, 35, 60)])
def test_flat_image_edge_on_a_grainy_border_is_fitted(step_dn: float, water_blocks: int, nb: int) -> None:
    """More than half of the column blocks hold a flat image only 12 to 14 DN above a border of 2.7 DN spread. The
    level threshold of the first pass is 6 x that spread (16 DN) and misses it, so the first pass has no fit (16
    pairs of 40) or one below the acceptance (25 of 60); the second pass in the unpaired blocks finds the edge, the
    frame is accepted, and the edges sit on the true ones."""
    med, sd, xc, depth, height, top_true, bot_true = _margin_stats(water_blocks=water_blocks, step_water=step_dn, nb=nb)
    fit = fit_frame_edges(med, sd, xc, depth, height)
    assert fit is not None
    assert min(fit.top_inlier_ratio, fit.bottom_inlier_ratio) >= 0.9
    assert fit.relaxed_pairs >= water_blocks - 2
    assert np.abs(fit.top_model.predict(xc.reshape(-1, 1)) - top_true).max() < 8
    assert np.abs(fit.bottom_model.predict(xc.reshape(-1, 1)) - bot_true).max() < 8


def test_border_grain_alone_is_no_transition() -> None:
    """With no step at all, the relaxed threshold does not reach into the border grain: the only candidate is the
    film edge."""
    med, sd, *_ = _margin_stats(water_blocks=40, step_water=0.0)
    pr = FrameEdgeParams(lev_noise=FrameEdgeParams().relaxed_lev_noise)
    pos = transition_candidates(med[0], sd[0], pr)
    assert np.allclose(pos[:, 0], 60, atol=3)
    assert np.isnan(pos[:, 1:]).all()


@pytest.mark.parametrize("water_blocks", [0, 12])
def test_a_frame_the_first_pass_accepts_is_untouched(water_blocks: int) -> None:
    """A frame the first pass accepts (paired everywhere, or 28 of 40 blocks with 12 flat-water blocks unpaired) is
    fitted exactly as without the second pass, which does not run."""
    med, sd, xc, depth, height, *_ = _margin_stats(water_blocks=water_blocks, step_water=12.0)
    on = fit_frame_edges(med, sd, xc, depth, height)
    off = fit_frame_edges(med, sd, xc, depth, height, params=FrameEdgeParams(relaxed_lev_noise=None))
    assert on is not None and off is not None
    assert on.paired_fraction == off.paired_fraction == pytest.approx((40 - water_blocks) / 40)
    assert on.relaxed_pairs == 0
    x = xc.reshape(-1, 1)
    assert np.array_equal(on.top_model.predict(x), off.top_model.predict(x))
    assert np.array_equal(on.bottom_model.predict(x), off.bottom_model.predict(x))


def test_outer_film_edge_is_a_candidate_but_never_the_pair(tmp_path: Path) -> None:
    """With a border brighter than the background the film edge is a transition too; only the
    pair at the frame height is kept."""
    p = tmp_path / "frame.tif"
    _write_frame(p, border_dn=40, marks=False)
    fit = detect_frame_edges(str(p), 0, W, params=PARAMS)
    assert fit is not None and fit.candidates_per_block[0] > 1.5
    assert abs(fit.separation_px - (FILM_BOT - FILM_TOP)) > 1000


def test_no_pair_at_the_frame_height_is_no_fit(tmp_path: Path) -> None:
    p = tmp_path / "frame.tif"
    _write_frame(p, border_dn=40)
    wrong = FrameEdgeParams(block=16, depth_px=2800, frame_height_px=3000.0)
    assert detect_frame_edges(str(p), 0, W, params=wrong) is None


def test_transition_candidates_are_ordered_from_outside() -> None:
    nb, nr = 8, 600
    med = np.zeros((nb, nr))
    sd = np.zeros((nb, nr))
    med[:, 100:] = 40.0  # film border from row 100
    sd[:, 100:] = 0.5
    med[:, 300:] = 150.0  # image from row 300
    sd[:, 300:] = 20.0
    pos = transition_candidates(med, sd, FrameEdgeParams())
    assert np.allclose(pos[:, 0], 100, atol=3) and np.allclose(pos[:, 1], 300, atol=3)
    assert np.isnan(pos[:, 2]).all()


def test_line_pair_away_from_the_image_edges_is_not_collimation_lines(tmp_path: Path) -> None:
    """Two lines at the right spacing but 600 px off the image edges (the false pair found on
    film without edge lines) fail the fit; lines 100 px inside the edges pass."""
    p = tmp_path / "frame.tif"
    _write_frame(p, border_dn=40, marks=False)
    fit = detect_frame_edges(str(p), 0, W, params=PARAMS)
    assert fit is not None
    x_cols = (np.arange(100) + 0.5) * W / 100

    def strategy(shift: float) -> CollimationStrategy:
        with rasterio.open(p) as src:
            sub = SubImage(src, Window(0, 0, W, 300), out_shape=(1, 30, 100))
        z = np.zeros((100, 2))

        def line(rows: np.ndarray) -> CollimationResult:
            m = fit_ransac_poly(x_cols, rows, degree=2, residual_threshold=80, max_trials=100)
            return CollimationResult(z.astype(int), z.astype(int), z, 1.0, m, sub)

        s = CollimationStrategy(scan_pitch_um=(7.0, 7.0))
        s._results = {"top": line(_edge_top(x_cols) + 100 + shift), "bottom": line(_edge_top(x_cols) + FRAME_H - 100 + shift)}
        s._separation_ok = True
        s.poly_strategy = SimpleNamespace(  # type: ignore[assignment]
            frame_edge_fit_=fit, is_failed=False, vertical_detector=SimpleNamespace(edges_=(0, W)))
        s._check_lines_against_frame(p)
        return s

    good = strategy(0.0)
    assert good._frame_inset_ok and good.frame_inset_px_ is not None
    assert abs(good.frame_inset_px_[0] - 100) < 15 and abs(good.frame_inset_px_[1] - 100) < 15
    bad = strategy(600.0)
    assert not bad._frame_inset_ok and bad.is_failed
