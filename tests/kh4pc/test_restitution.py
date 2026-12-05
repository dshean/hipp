"""Restitution of a panoramic frame (``hipp.kh4pc.restitution``).

The parallel datum is checked on drawn rows (shape, separation, outliers, a curve missing over
half the frame). The warp is checked on the synthetic frame of ``test_frame_limits``: the drawn
format edge, tilted and bowed in the scan, must land on one canvas row, the drawn center of
format on the canvas center, the canvas must have the size of the specification and the
delivered image must hold no film margin and no trace.
"""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import rasterio

from hipp.kh4pc import (
    KH4A,
    KH4B,
    FilmProfiles,
    compute_film_profiles,
    fit_parallel_datum,
    frame_datum,
    frame_restitution,
    measure_frame,
    restitute_frame,
)
from test_frame_limits import PARAMS, PITCH_UM, RAMP_PX, SPEC_A, SPEC_B, _top_edge, _write_frame

#: the synthetic scan is at 14 um: a canvas at the same pitch keeps the test raster small
SPEC_B14 = dataclasses.replace(SPEC_B, canvas_pitch_um=PITCH_UM)
SPEC_A14 = dataclasses.replace(SPEC_A, canvas_pitch_um=PITCH_UM)

#: the thin-plate spline of scikit-image calls a SciPy function deprecated in SciPy 1.18
tps_warning = pytest.mark.filterwarnings("ignore:.*deprecated in favor of .scipy.spatial.distance.*:DeprecationWarning")


def _rows(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.arange(128.0, 60000.0, 256.0)
    u = (x - 30000.0) / 30000.0
    mid = 5000.0 - 40.0 * u + 60.0 * (1 - u * u) + 8.0 * u**3 - 5.0 * u**5
    top = mid - 4000.0 + rng.normal(0, 0.5, len(x))
    bot = mid + 4000.0 + rng.normal(0, 0.5, len(x))
    return x, top, bot, mid


def test_parallel_datum_recovers_shape_and_separation() -> None:
    x, top, bot, mid = _rows()
    d = fit_parallel_datum(x, top, bot, "traces")
    assert d is not None
    assert abs(d.separation_px - 8000.0) < 0.2
    assert np.max(np.abs(d.mid_row(x) - mid)) < 0.5
    assert d.rms_top_px < 0.8 and d.rms_bottom_px < 0.8
    assert np.allclose(d.bottom_row(x) - d.top_row(x), d.separation_px)
    assert 50.0 < d.bow_px() < 75.0


def test_parallel_datum_ignores_outliers_and_bridges_a_missing_curve() -> None:
    x, top, bot, mid = _rows(1)
    top[10:14] += 30.0  # a mark read as the trace
    bot[::17] -= 12.0
    bot[: len(x) // 2] = np.nan  # the bottom curve is missing on the left half of the frame
    d = fit_parallel_datum(x, top, bot, "traces")
    assert d is not None
    assert d.n_rejected >= 4
    assert abs(d.separation_px - 8000.0) < 0.5
    # the bottom curve is supported on the left half by the shape of the top one
    assert np.max(np.abs(d.bottom_row(x) - (mid + 4000.0))) < 1.0


def test_parallel_datum_needs_support() -> None:
    x, top, bot, _ = _rows()
    bot[5:] = np.nan
    assert fit_parallel_datum(x, top, bot, "traces") is None


@pytest.fixture(scope="module")
def scan_b(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, FilmProfiles, dict[str, float]]:
    path = tmp_path_factory.mktemp("kh4b_restit") / "frame.tif"
    truth = _write_frame(path, SPEC_B)
    return path, compute_film_profiles(path, PARAMS), truth


def test_canvas_size_is_a_property_of_the_specification() -> None:
    assert KH4B.canvas_size() == (106396, 7742)
    assert KH4A.canvas_size() == (106396, 7836)
    with pytest.raises(ValueError):
        dataclasses.replace(KH4B, image_height_mm=0.0).canvas_size()


@tps_warning
def test_frame_is_straightened_onto_the_canvas(scan_b: tuple[Path, FilmProfiles, dict[str, float]], tmp_path: Path) -> None:
    path, prof, t = scan_b
    m = measure_frame(prof, SPEC_B14, PITCH_UM)
    datum = frame_datum(m)
    assert datum is not None and datum.source == "traces"
    assert datum.rms_top_px < 1.0 and datum.rms_bottom_px < 1.0
    fr = frame_restitution(m, path)
    w, h = fr.canvas_size
    assert (w, h) == SPEC_B14.canvas_size()
    assert fr.scale == pytest.approx(1.0)
    assert fr.warp_residual_px < 0.05
    assert fr.transformation.warp_mode == "rotate"
    assert not fr.problems
    # the drawn format edges, tilted and bowed in the scan, are two canvas rows
    x = np.linspace(t["x_center"] - 0.45 * w, t["x_center"] + 0.45 * w, 60)
    top = _top_edge(x, t)
    ct = fr.canvas_points(np.column_stack([x, top]))
    cb = fr.canvas_points(np.column_stack([x, top + t["fmt"]]))
    assert np.ptp(top) > 20.0  # the scan is not straight
    assert np.ptp(ct[:, 1]) < 1.5 and np.ptp(cb[:, 1]) < 1.5
    # the canvas is centered on the format and lies inside both half-height edges
    assert abs(0.5 * (np.median(ct[:, 1]) + np.median(cb[:, 1])) - (h - 1) / 2.0) < 3.0
    assert np.median(ct[:, 1]) < 0.0 and np.median(cb[:, 1]) > h - 1.0
    # the drawn center of format is the canvas center column
    c0 = fr.canvas_points(np.array([[t["x_center"], float(_top_edge(np.array([t["x_center"]]), t)[0]) + 0.5 * t["fmt"]]]))
    assert abs(c0[0, 0] - (w - 1) / 2.0) < 3.0
    # the two directions of the warp agree inside the frame
    grid = np.array([[cx, cy] for cx in np.linspace(0, w - 1, 9) for cy in np.linspace(0, h - 1, 5)])
    back = fr.canvas_points(fr.source_points(grid))
    assert np.max(np.abs(back - grid)) < 0.5
    # the delivered image: the size of the canvas, exposed everywhere, no trace inside
    out = tmp_path / "restituted.tif"
    restitute_frame(fr, out, block_size=1024, lowres_step=50)
    with rasterio.open(out) as src:
        assert (src.width, src.height) == (w, h)
        a = src.read(1).astype(np.float32)
    inner = float(np.median(a[100:-100]))
    inside = (0.5 * h - 0.5 * t["fmt"]) / (2 * RAMP_PX) + 0.5  # drawn level of the outermost canvas row
    for edge in (a[:3], a[-3:]):
        level = float(np.median(edge)) / inner
        assert level > 0.75 * min(inside, 1.0), level  # image, not film (the film is at 0.12 of the plateau)
        assert level < 1.15  # and not a trace
    # a row is one film cross-section: the column medians of an outer row do not step along the frame
    blocks = np.array([np.median(a[:3, i : i + 512]) for i in range(0, w - 512, 512)])
    assert blocks.min() > 0.5 * inner


@tps_warning
def test_frame_without_a_zero_is_refused(scan_b: tuple[Path, FilmProfiles, dict[str, float]]) -> None:
    path, prof, _ = scan_b
    m = measure_frame(prof, SPEC_B14, PITCH_UM)
    m.center_x = float("nan")
    with pytest.raises(ValueError, match="scan-angle zero"):
        frame_restitution(m, path)


@tps_warning
def test_edge_datum_camera(tmp_path: Path) -> None:
    path = tmp_path / "frame_a.tif"
    t = _write_frame(path, SPEC_A, traces=False, holes=False, notch=True)
    m = measure_frame(compute_film_profiles(path, PARAMS), SPEC_A14, PITCH_UM)
    fr = frame_restitution(m, path)
    assert fr.datum.source == "format_edges"
    assert fr.canvas_size == SPEC_A14.canvas_size()
    assert abs(fr.datum.separation_px - t["fmt"]) < 4.0
    x = np.linspace(t["x_center"] - 0.4 * fr.canvas_size[0], t["x_center"] + 0.4 * fr.canvas_size[0], 40)
    ct = fr.canvas_points(np.column_stack([x, _top_edge(x, t)]))
    assert np.ptp(ct[:, 1]) < 4.0
    rec = fr.to_dict()
    assert rec["datum"]["source"] == "format_edges" and rec["warp_mode"] == "rotate"
