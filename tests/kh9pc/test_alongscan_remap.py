"""Synthetic tests for the along-scan column remap and its composition.

Three layers, all with a known truth and no real frame:

  * the pure map (identity, round trip, sign per sensor, the design constants, the
    fleet-shape numbers measured on real blocks);
  * an independent implementation of the same remap, when one is available
    (``HIPP_TEST_OPTICALBAR_V3=<path to opticalbar_v3.py>``; skipped otherwise);
  * the composed warp on a synthetic film strip that carries a scan-angle ladder
    drawn with the film's curve: after ONE resampling the ladder is uniform, and the
    row mapping is the base warp's.
"""

import dataclasses
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hipp.kh9pc.restitution.alongscan_remap import (
    ColumnRemap,
    compose_column_remap,
    full_content_canvas,
    kh9_column_remap,
)
from hipp.kh9pc.restitution.base import Transformation, tps_from_estimate
from hipp.kh9pc.restitution.mark_geometry import (
    CAMERA_SIGN,
    DISTORTION_SHAPE,
    film_modulation_sin2_px,
    nominal_px_per_deg,
)

PPD = nominal_px_per_deg()          # 3799.83 px/deg at 7 um
X00 = 171123.4                      # an arbitrary, non-integer 00 column


def _affine_residual(alpha, values):
    """What a per-frame phase and scale cannot absorb."""
    return values - np.polyval(np.polyfit(alpha, values, 1), alpha)


# ----------------------------------------------------------------------------- constants
def test_the_design_constants_give_the_published_numbers():
    # 1524 mm / 7 um x pi / 180; notes that quote 3799.81 carry a rounding slip (5e-6, 0.9 px at 45 deg)
    assert PPD == pytest.approx(3799.831, abs=0.001)
    k = film_modulation_sin2_px()
    assert k == pytest.approx(296.3, abs=0.1)
    assert k * np.sin(np.deg2rad(45.0)) ** 2 == pytest.approx(148.0, abs=0.5)
    # curvature a2 of K sin^2(a), a in degrees: 0.0903 px/deg^2 (7 um, f = 1524 mm, t = 10 deg)
    assert round(k * (np.pi / 180.0) ** 2, 4) == 0.0903                 # 0.090251
    # ... and the same number read off the remap itself by a second difference
    r = kh9_column_remap("F", 0.0, form="physical")
    h = 0.05
    a2 = float(r.shape_px(h) - 2 * r.shape_px(0.0) + r.shape_px(-h)) / (2 * h * h)
    assert round(a2, 4) == -0.0903
    # the quartic term of the expansion, against the fleet's fitted a4 (8.9e-6 F / 7.3e-6 A)
    assert k / 3.0 * (np.pi / 180.0) ** 4 == pytest.approx(9.2e-6, abs=1e-7)


# ----------------------------------------------------------------------------- the pure map
def test_identity_changes_no_column():
    x = np.linspace(0.0, 342246.0, 1001)
    for r in (ColumnRemap(x00=X00, px_per_deg=PPD), kh9_column_remap("A", X00, form="none")):
        assert r.is_identity
        assert np.array_equal(r.film_from_ideal(x), x) or np.allclose(r.film_from_ideal(x), x, atol=1e-9, rtol=0)
        assert np.allclose(r.ideal_from_film(x), x, atol=1e-9, rtol=0)
    assert not kh9_column_remap("F", X00).is_identity
    assert not kh9_column_remap("F", X00, form="none", scale=1e-4).is_identity
    assert not ColumnRemap(x00=X00, px_per_deg=PPD, x00_out=X00 + 3).is_identity
    assert kh9_column_remap("F", X00, shape_gain=0.0).is_identity


@pytest.mark.parametrize("sensor", ["F", "A"])
@pytest.mark.parametrize("form", ["fleet", "physical", "physical+cubic"])
@pytest.mark.parametrize("sector", [(-45.0, 45.0), (30.0, 60.0), (-60.0, -30.0)])
@pytest.mark.parametrize("scale", [0.0, 0.00221, -0.0005])
def test_round_trip_is_far_inside_a_hundredth_of_a_pixel(sensor, form, sector, scale):
    r = kh9_column_remap(sensor, X00, form=form, scale=scale)
    ideal = X00 + PPD * np.linspace(sector[0] - 0.6, sector[1] + 0.6, 20001)
    film = r.film_from_ideal(ideal)
    assert np.all(np.diff(film) > 0)
    back = r.ideal_from_film(film)
    assert np.abs(back - ideal).max() < 1e-4            # stated requirement: < 0.01 px
    assert np.abs(r.film_from_ideal(r.ideal_from_film(ideal)) - ideal).max() < 1e-4
    assert r.is_monotonic(ideal[0], ideal[-1])


def test_scalars_and_empty_arrays_pass_through():
    r = kh9_column_remap("F", X00)
    assert np.ndim(r.film_from_ideal(X00)) == 0 and float(r.film_from_ideal(X00)) == X00
    assert float(r.ideal_from_film(X00)) == pytest.approx(X00, abs=1e-9)
    assert r.ideal_from_film(np.empty(0)).shape == (0,)


def test_sign_convention_per_sensor():
    """Camera-frame curve is negative on both sensors; the aft image is stored rotated.

    Forward: the film column falls SHORT of the ideal one on both sides of 00.
    Aft: it OVERSHOOTS on both sides.  The cubic keeps its sign in the image frame.
    """
    f, a = kh9_column_remap("F", X00), kh9_column_remap("A", X00)
    for ang in (-45.0, -20.0, 20.0, 45.0):
        assert float(f.shape_px(ang)) < 0 < float(a.shape_px(ang))
        assert float(f.correction_px(ang)) > 0 > float(a.correction_px(ang))
    # mirror identity: image-frame shape(alpha) = sign * camera-frame shape(sign * alpha)
    for s in "FA":
        a2, a3, a4 = DISTORTION_SHAPE[s]
        sg = CAMERA_SIGN[s]
        ang = np.linspace(-45, 45, 91)
        cam = lambda A: a2 * A**2 + a3 * A**3 + a4 * A**4       # noqa: E731
        assert np.allclose(kh9_column_remap(s, 0.0).shape_px(ang), sg * cam(sg * ang), atol=1e-9)
    # the physical form is the same camera-frame curve on both sensors
    pf, pa = kh9_column_remap("F", 0.0, form="physical"), kh9_column_remap("A", 0.0, form="physical")
    assert np.allclose(pf.shape_px(ang), -pa.shape_px(ang))
    assert float(pf.shape_px(45.0)) == pytest.approx(-148.1, abs=0.2)


def test_a_wrong_sensor_sign_doubles_the_curve():
    """The one way a correction is worse than none (audit guard)."""
    ang = np.linspace(-45, 45, 181)
    film = kh9_column_remap("F", X00).film_from_ideal(X00 + PPD * ang)       # truth: a forward frame
    right = kh9_column_remap("F", X00).ideal_from_film(film)
    wrong = dataclasses.replace(kh9_column_remap("F", X00), sign=-1.0).ideal_from_film(film)
    none = _affine_residual(ang, film - X00 - PPD * ang)
    assert np.abs(right - (X00 + PPD * ang)).max() < 1e-4
    r_wrong = _affine_residual(ang, wrong - (X00 + PPD * ang))
    assert np.sqrt((r_wrong**2).mean()) > 1.8 * np.sqrt((none**2).mean())


def test_unknown_inputs_are_refused():
    with pytest.raises(ValueError):
        kh9_column_remap("X", X00)
    with pytest.raises(ValueError):
        kh9_column_remap("F", X00, form="spline")
    with pytest.raises(ValueError, match="FRACTION"):
        kh9_column_remap("A", X00, scale=1.00221)            # a ratio passed where a fraction is meant
    with pytest.raises(ValueError):
        ColumnRemap(x00=X00, px_per_deg=PPD, sign=0.5)
    with pytest.raises(ValueError):
        ColumnRemap(x00=X00, px_per_deg=-1.0)
    # a curve strong enough to fold the film is refused by the inverse, never returned
    folded = ColumnRemap(x00=0.0, px_per_deg=10.0, shape=(-1.0, 0.0, 0.0))
    assert not folded.is_monotonic(-500.0, 500.0)
    with pytest.raises(ValueError):
        folded.ideal_from_film(np.array([-400.0, 0.0, 30.0]))


# ----------------------------------------------------------------------------- measured numbers
@pytest.mark.parametrize("sensor", ["F", "A"])
def test_the_fleet_shape_reproduces_the_measured_block_numbers(sensor):
    """Measured by a private pipeline's camera-model review of 2026-11-11.

    Residual after a per-frame linear fit: 90 deg blocks 43-46 px rms / 142-157 px peak
    to peak; centred 30 deg 5.2 / 19; one-sided 0..30 deg 3.5-5.5 / 11-18; 30..60 deg
    2.4-2.9 / 8-11.
    """
    r = kh9_column_remap(sensor, 0.0)

    def stats(lo, hi):
        a = np.linspace(lo, hi, 2001)
        res = _affine_residual(a, r.film_offset(a))
        return float(np.sqrt((res**2).mean())), float(np.ptp(res))

    rms, pp = stats(-45, 45)
    assert 42.0 < rms < 47.0 and 140.0 < pp < 160.0, (rms, pp)
    rms, pp = stats(-15, 15)
    assert 4.5 < rms < 6.0 and 15.0 < pp < 21.0, (rms, pp)
    rms, pp = stats(0, 30)
    assert 3.5 < rms < 6.5 and 11.0 < pp < 21.0, (rms, pp)
    rms, pp = stats(30, 60)
    assert 2.0 < rms < 3.0 and 8.0 < pp < 11.0, (rms, pp)
    rms, pp = stats(-27, 45)                      # the short aft sweeps of one 90 deg block: 25 / 101
    assert 24.0 < rms < 30.0 and 95.0 < pp < 104.0, (rms, pp)


def test_the_audit_correction_table_is_reproduced():
    """File 06: correction (ideal - film), native px, at -45 / -22.5 / 0 / +22.5 / +45 deg."""
    ang = np.array([-45.0, -22.5, 0.0, 22.5, 45.0])
    f010 = kh9_column_remap("F", X00, scale=3801.86 / PPD - 1.0)
    a010 = kh9_column_remap("A", X00, scale=3808.19 / PPD - 1.0)
    assert np.allclose(f010.correction_px(ang), [249, 91, 0, -4, 46], atol=1.5)
    assert np.allclose(a010.correction_px(ang), [211, 144, 0, -228, -502], atol=1.5)
    # ... and the same numbers through the Newton inverse
    got = a010.ideal_from_film(a010.film_from_ideal(X00 + PPD * ang)) - a010.film_from_ideal(X00 + PPD * ang)
    assert np.allclose(got, a010.correction_px(ang), atol=1e-6)


def test_the_design_law_alone_is_close_to_the_fleet_shape():
    """File 06: sin^2 law alone leaves 1.4 (F) / 3.2 (A) px rms over 90 deg after an affine."""
    a = np.linspace(-45, 45, 2001)
    for s, expect in (("F", 1.4), ("A", 3.2)):
        d = kh9_column_remap(s, 0.0).shape_px(a) - kh9_column_remap(s, 0.0, form="physical").shape_px(a)
        res = _affine_residual(a, d)
        assert np.sqrt((res**2).mean()) == pytest.approx(expect, abs=0.6)


# ----------------------------------------------------------------------------- independent oracle
def _load_v3():
    path = os.environ.get("HIPP_TEST_OPTICALBAR_V3")
    if not path or not Path(path).is_file():
        pytest.skip("HIPP_TEST_OPTICALBAR_V3 does not name an opticalbar_v3.py")
    try:
        spec = importlib.util.spec_from_file_location("_opticalbar_v3_oracle", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception as exc:                                   # noqa: BLE001
        pytest.skip(f"could not import {path}: {exc!r}")
    if not hasattr(mod, "ColumnRemap"):
        pytest.skip(f"{path} has no ColumnRemap")
    return mod


@pytest.mark.parametrize("mode,form,scale", [("K", "fleet", None), ("C", "fleet", dict(F=0.00054, A=0.00221)),
                                             ("S", "none", dict(F=0.00054, A=0.00221))])
def test_agreement_with_an_independent_observation_remap(mode, form, scale):
    """Same remap, written separately for sub16 observations (pixel-centre convention).

    A sub-N pixel centre c sits at native column N c + (N - 1) / 2 (box pyramid).
    """
    v3 = _load_v3()
    sub = 16
    cam = SimpleNamespace(pitch=0.007 * sub, f=1524.0, image_size=(21610, 1400), center_px=(10805.0, 700.0))
    oracle = v3.ColumnRemap(mode, cam, scale=scale)
    half = (sub - 1) / 2.0
    cols = np.linspace(40.0, 21570.0, 4001)
    pix = np.column_stack([cols, np.full_like(cols, 512.0)])
    for sensor in "FA":
        want, _ = oracle(pix, f"{sensor}010")
        mine = kh9_column_remap(sensor, oracle.x00, form=form, scale=(scale or {}).get(sensor, 0.0))
        got = (mine.ideal_from_film(sub * cols + half) - half) / sub
        assert np.abs(got - want[:, 0]).max() < 1e-6
        assert np.array_equal(want[:, 1], pix[:, 1])


# ----------------------------------------------------------------------------- composition
SX = 0.9950            # scan pitch / canvas pitch: source px * SX = canvas px
S_PPD = 40.0           # synthetic px per degree
S_X00 = 1987.3         # 00 column in the base product's OUTPUT columns
CROP = (37.0, 20.0)    # base crop offset (canvas px)
OUT = (4000, 150)      # base output size
ROWS = {"top": 32.0, "bottom": 118.0}      # output rows of the two synthetic rails
HALF = 24              # half window of the centroid measurement, px
MARK_DEG = 5.0
KK = np.arange(-9, 10)


def _synthetic_remap(sign=1.0, scale=0.002):
    # about 20 px of curve at 45 deg on a 40 px/deg canvas, with a cubic and a quartic
    return ColumnRemap(x00=S_X00, px_per_deg=S_PPD, sign=sign, shape=(-0.011, 1.2e-5, 5e-7), scale=scale,
                       label="synthetic")


def _base_transformation(path):
    """A warp built the way Collimation/PolyStrategy build theirs: a thin-plate spline
    from two curved lines to two straight rows, destination x = source x * SX."""
    xs = np.linspace(0.0, 4300.0, 30)
    top_src = 45.0 + 7.0 * np.sin(xs / 600.0)
    bot_src = 162.0 + 5.0 * np.cos(xs / 900.0)
    src = np.column_stack([np.concatenate([xs, xs]), np.concatenate([top_src, bot_src])])
    dst = np.column_stack([np.concatenate([xs, xs]) * SX,
                           np.concatenate([np.full_like(xs, 40.0), np.full_like(xs, 150.0)])])
    return Transformation(Path(path), tps_from_estimate(dst, src), crop_offset=CROP, output_size=OUT)


def _draw_film(path, base, remap):
    """A float film strip with a Gaussian mark at every 5 deg of the film's own curve."""
    import rasterio

    h, w = 220, 4400
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    img = np.zeros((h, w))
    film_cols = remap.x00 + remap.film_offset(KK * MARK_DEG)          # base OUTPUT columns
    truth = {}
    for side, row in ROWS.items():
        out_xy = np.column_stack([film_cols, np.full_like(film_cols, row)]).astype(np.float32)
        src_xy = base.inverse_remap(out_xy)
        truth[side] = src_xy
        for x, y in src_xy:
            sl = (slice(int(y) - 30, int(y) + 31), slice(int(x) - 30, int(x) + 31))
            img[sl] += 1000.0 * np.exp(-((xx[sl] - x) ** 2 + (yy[sl] - y) ** 2) / (2 * 5.0**2))
    with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=1, dtype="float32") as dst:
        dst.write(img.astype(np.float32), 1)
    return film_cols


def _centroid(img, col, row, col0=0, row0=0):
    """Intensity-weighted centroid in a window about (col, row); img starts at (col0, row0)."""
    x0, y0 = int(round(col)) - HALF - col0, int(round(row)) - HALF - row0
    win = img[y0:y0 + 2 * HALF + 1, x0:x0 + 2 * HALF + 1].astype(np.float64)
    yy, xx = np.mgrid[y0:y0 + win.shape[0], x0:x0 + win.shape[1]]
    return float((win * xx).sum() / win.sum()) + col0, float((win * yy).sum() / win.sum()) + row0


def _centroids(path, cols, row):
    import rasterio

    with rasterio.open(path) as src:
        img = src.read(1)
    return np.array([_centroid(img, c, row) for c in cols])


def _exact_centroids(film_path, tf, cols, row):
    """The same marks through ``tf`` with an exact resampler (spline, float64 map).

    This isolates the GEOMETRY of the transformation from ``cv2.remap``'s bicubic,
    which by itself biases a centroid by up to about 0.05 px (see the product test).
    """
    import rasterio
    from scipy.ndimage import map_coordinates

    with rasterio.open(film_path) as src:
        film = src.read(1).astype(np.float64)
    out = []
    for c in cols:
        c0, r0 = int(round(c)) - HALF, int(round(row)) - HALF
        yy, xx = np.mgrid[r0:r0 + 2 * HALF + 1, c0:c0 + 2 * HALF + 1]
        m = tf.inverse_remap(np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float64))
        win = map_coordinates(film, [m[:, 1].reshape(xx.shape), m[:, 0].reshape(xx.shape)], order=3)
        out.append(_centroid(win, c, row, c0, r0))
    return np.array(out)


@pytest.fixture(scope="module", params=[1.0, -1.0], ids=["scan+x", "scan-x"])
def composed_products(request, tmp_path_factory):
    pytest.importorskip("rasterio")
    from hipp.image import remap_tif_blockwise

    d = tmp_path_factory.mktemp("alongscan")
    remap = _synthetic_remap(sign=request.param)
    base = _base_transformation(d / "film.tif")
    film_cols = _draw_film(d / "film.tif", base, remap)
    tf = compose_column_remap(base, remap)
    kw = dict(block_size=1024, lowres_step=64)          # the production call uses 2**13 / 100
    remap_tif_blockwise(base.raster_filepath, d / "base.tif", base.inverse_remap, base.output_size, **kw)
    remap_tif_blockwise(tf.raster_filepath, d / "composed.tif", tf.inverse_remap, tf.output_size, **kw)
    return SimpleNamespace(dir=d, remap=remap, base=base, tf=tf, film_cols=film_cols)


def test_none_and_identity_return_the_base_itself(tmp_path):
    base = _base_transformation(tmp_path / "x.tif")
    assert compose_column_remap(base, None) is base
    assert compose_column_remap(base, ColumnRemap(x00=S_X00, px_per_deg=S_PPD)) is base
    assert compose_column_remap(base, kh9_column_remap("F", S_X00, form="none")) is base
    # a different width with no remap changes the width and nothing else
    wide = compose_column_remap(base, None, output_width=4100)
    assert wide.output_size == (4100, OUT[1]) and wide.deformation is base.deformation
    assert wide.crop_offset == base.crop_offset
    with pytest.raises(ValueError):
        compose_column_remap(None, None)


def test_the_composed_map_is_the_base_map_read_at_the_film_column(tmp_path):
    """Rows: exactly the base's.  Columns: the base's, at the film column."""
    base = _base_transformation(tmp_path / "x.tif")
    remap = _synthetic_remap()
    tf = compose_column_remap(base, remap)
    assert tf.crop_offset == base.crop_offset and tf.output_size == base.output_size
    rng = np.random.default_rng(0)
    out = np.column_stack([rng.uniform(0, OUT[0] - 1, 500), rng.uniform(0, OUT[1] - 1, 500)])
    film = np.column_stack([remap.film_from_ideal(out[:, 0]), out[:, 1]])
    assert np.allclose(tf.inverse_remap(out), base.inverse_remap(film), atol=1e-9, rtol=0)
    # the base is a pure scale in x, so the composed source column is film / SX exactly
    got = tf.inverse_remap(out)
    assert np.abs(got[:, 0] - (film[:, 0] + CROP[0]) / SX).max() < 1e-3      # spline arithmetic
    # an extended window (rails above and below: crop row moved, height grown) stays consistent
    ext = dataclasses.replace(tf, crop_offset=(CROP[0], CROP[1] - 15), output_size=(OUT[0], OUT[1] + 30))
    shifted = out + np.array([0.0, 15.0])
    assert np.allclose(ext.inverse_remap(shifted), tf.inverse_remap(out), atol=1e-9, rtol=0)


def test_a_second_correction_and_a_folded_map_are_refused(tmp_path):
    base = _base_transformation(tmp_path / "x.tif")
    tf = compose_column_remap(base, _synthetic_remap())
    assert tf.deformation.column_remap == _synthetic_remap()
    with pytest.raises(ValueError, match="twice"):
        compose_column_remap(tf, _synthetic_remap())
    assert compose_column_remap(tf, None) is tf
    with pytest.raises(ValueError, match="monotonic"):
        compose_column_remap(base, ColumnRemap(x00=S_X00, px_per_deg=S_PPD, shape=(-0.5, 0.0, 0.0)))


def test_marks_are_equally_spaced_by_the_composed_transformation(composed_products):
    """The geometry, with an exact resampler: uniform ladder to <= 0.05 px, rows as the base."""
    p = composed_products
    ideal = p.remap.x00 + S_PPD * MARK_DEG * KK              # the 00 column did not move
    film = p.dir / "film.tif"
    for side, row in ROWS.items():
        b = _exact_centroids(film, p.base, p.film_cols, row)
        c = _exact_centroids(film, p.tf, ideal, row)
        # control: without the remap the ladder is where the film put it, up to ~20 px off
        assert np.abs(b[:, 0] - p.film_cols).max() < 0.01
        assert np.abs(_affine_residual(KK.astype(float), b[:, 0] - ideal)).max() > 5.0
        # composed: every mark on its designed column, uniformly spaced
        assert np.abs(c[:, 0] - ideal).max() <= 0.01, (side, np.abs(c[:, 0] - ideal).max())
        assert np.abs(np.diff(c[:, 0]) - S_PPD * MARK_DEG).max() <= 0.01
        # y: the rail is as straight, and on the same row, as through the base alone
        assert np.abs(c[:, 1] - b[:, 1]).max() <= 0.01
        assert np.abs(c[:, 1] - row).max() <= 0.01


def test_marks_in_the_written_product_after_one_resampling(composed_products):
    """The same check on files written by ``remap_tif_blockwise`` (coarse map grid + cv2 bicubic).

    The tolerance is the RESAMPLER's, not the remap's: ``cv2.remap`` INTER_CUBIC alone moves a
    centroid by up to about 0.05 px (measured here on the base product, no remap involved), so
    the written ladder is held to 0.1 px absolute and to the base product's own error level.
    """
    p = composed_products
    ideal = p.remap.x00 + S_PPD * MARK_DEG * KK
    for side, row in ROWS.items():
        b = _centroids(p.dir / "base.tif", p.film_cols, row)
        c = _centroids(p.dir / "composed.tif", ideal, row)
        floor = max(np.abs(b[:, 0] - p.film_cols).max(), np.abs(b[:, 1] - row).max())
        assert floor < 0.08                                  # the resampler's own bias
        assert np.abs(_affine_residual(KK.astype(float), b[:, 0] - ideal)).max() > 5.0
        assert np.abs(c[:, 0] - ideal).max() <= 0.1, (side, np.abs(c[:, 0] - ideal).max())
        assert np.abs(np.diff(c[:, 0]) - S_PPD * MARK_DEG).max() <= 0.1
        assert np.abs(c[:, 0] - ideal).max() <= floor + 0.03
        assert np.abs(c[:, 1] - b[:, 1]).max() <= 0.05
        assert np.abs(c[:, 1] - row).max() <= 0.1


# ----------------------------------------------------------------------------- canvas bookkeeping
def test_canvas_bookkeeping_for_a_full_width_forward_and_aft_frame():
    """What happens to the width and to x00.

    Default (same width, x00 kept): the 00 column is unchanged, so a placement about
    00 stays valid; content moves by the correction, and what crosses an edge is lost.
    ``full_content_canvas`` pads on the left by a whole number of columns and widens,
    and reports the new 00 column.
    """
    w = 342247
    x00 = w / 2.0 + 310.0
    for sensor, scale in (("F", 0.00054), ("A", 0.00221)):
        r = kh9_column_remap(sensor, x00, scale=scale)
        assert r.x00_ideal == x00
        assert float(r.ideal_from_film(x00)) == pytest.approx(x00, abs=1e-9)
        lo, hi = r.ideal_span(0.0, w - 1.0)
        # ideal extent of the frame's own columns: narrower by the scale, shifted by the curve
        assert abs((hi - lo) - (w - 1.0) / (1.0 + scale)) < 60.0
        r2, w2 = full_content_canvas(r, w)
        pad = r2.x00_ideal - x00
        assert pad == int(pad) and pad >= 0
        lo2, hi2 = r2.ideal_span(0.0, w - 1.0)
        assert 0.0 <= lo2 and hi2 <= w2 - 1
        assert lo2 < 1.0 + max(0.0, lo) and w2 - 1 - hi2 < 1.0
        assert float(r2.ideal_from_film(x00)) == pytest.approx(x00 + pad, abs=1e-9)
    # forward, curve only, 00 kept: the content at BOTH ends moves toward larger columns (the
    # curve is even in angle), so the left end moves in and the right end moves out
    f = kh9_column_remap("F", x00)
    assert float(f.correction_px(-45.0)) > 0 and float(f.correction_px(45.0)) > 0
    lo, hi = f.ideal_span(x00 - 45 * PPD, x00 + 45 * PPD)
    assert lo > x00 - 45 * PPD and hi > x00 + 45 * PPD
