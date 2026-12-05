"""Frame limits and film marks of a panoramic frame (``hipp.kh4pc``).

The fixture draws what a scan of one frame shows: scanner bed, film, a tilted and bowed
image format with SOFT top and bottom edges, a thin trace beside each edge, a rail-hole
ladder in each margin with a second hole at the center of format, soft exposure ends, and a
second (auxiliary) exposure beyond clear film at one end. A scaled camera (short focal
length, coarse scan pitch) keeps the raster small; every length is drawn from the spec, so
the detectors are run exactly as on a real frame.

The checks are against the drawn truth: format edges, traces and their constant separation,
exposure ends with the auxiliary exposure kept out, the hole pitch and the center pair, the
datum and the scan-angle zero chosen, and what the record says when a mark is missing.
"""

import dataclasses
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import rasterio

from hipp.kh4pc import (
    KH4A,
    KH4B,
    FilmProfileParams,
    FilmProfiles,
    PanoramicFilmSpec,
    compute_film_profiles,
    measure_frame,
)
from hipp.kh4pc.frame_limits import detect_exposure_ends, detect_format_edges

PITCH_UM = 14.0
#: a short-focal-length copy of each camera: same format across the film, short frame
SPEC_B = dataclasses.replace(KH4B, focal_length_mm=100.0)
SPEC_A = dataclasses.replace(KH4A, focal_length_mm=100.0)
PARAMS = FilmProfileParams(block=128, chunk=1024)

BED_ROWS = 60
FILM_DN, BED_DN, IMAGE_DN = 14.0, 8.0, 120.0
RAMP_PX = 24.0  # half width of the soft format edge
X_LEFT = 700.0  # left end of the exposure
TILT = -0.004  # rows per column
BOW_PX = 30.0
HOLE_SCALE = 1.0012  # along-film scale of the hole ladder against the design pitch


def _mm(spec: PanoramicFilmSpec, v: float) -> float:
    return spec.px(v, PITCH_UM)


def _truth(spec: PanoramicFilmSpec) -> dict[str, float]:
    exp = _mm(spec, spec.exposed_length_mm)
    x_right = X_LEFT + exp
    aux0 = x_right + _mm(spec, 4.7)
    aux1 = aux0 + _mm(spec, spec.auxiliary_format_mm)
    width = int(np.ceil((aux1 + 500) / PARAMS.chunk) * PARAMS.chunk)
    film_h = _mm(spec, spec.film_width_mm)
    fmt = _mm(spec, spec.format_height_mm)
    height = int(film_h + 2 * BED_ROWS + 40)
    top0 = BED_ROWS + 20 + _mm(spec, 0.272 * 25.4)
    return dict(
        x_left=X_LEFT, x_right=x_right, aux0=aux0, aux1=aux1, width=width, height=height, top0=top0, fmt=fmt,
        x_center=0.5 * (X_LEFT + x_right), film_top=BED_ROWS + 20.0, film_bot=BED_ROWS + 20.0 + film_h,
    )  # fmt: skip


def _top_edge(x: np.ndarray, t: dict[str, float]) -> np.ndarray:
    """Half-height row of the top format edge: tilted and bowed along the film."""
    u = (x - t["x_center"]) / (0.5 * (t["x_right"] - t["x_left"]))
    return t["top0"] + TILT * (x - t["x_center"]) + BOW_PX * (1.0 - u * u)


def _dot(img: np.ndarray, x: float, y: float, sigma: float, amp: float) -> None:
    r = int(4 * sigma) + 2
    xi, yi = int(round(x)), int(round(y))
    yy, xx = np.mgrid[yi - r : yi + r + 1, xi - r : xi + r + 1]
    img[yi - r : yi + r + 1, xi - r : xi + r + 1] += amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))


def _write_frame(
    path: Path,
    spec: PanoramicFilmSpec,
    *,
    traces: bool = True,
    holes: bool = True,
    center_pair: bool = True,
    notch: bool = False,
    auxiliary: bool = True,
) -> dict[str, float]:
    t = _truth(spec)
    h, w = int(t["height"]), int(t["width"])
    rng = np.random.default_rng(3)
    x = np.arange(w, dtype=np.float64)
    rows = np.arange(h, dtype=np.float64)[:, None]
    top = _top_edge(x, t)[None, :]
    bot = top + t["fmt"]
    img = np.full((h, w), BED_DN, np.float32)
    img[int(t["film_top"]) : int(t["film_bot"])] = FILM_DN
    # scene: texture at tens of px, on a plateau well above the film
    coarse = rng.normal(0.0, 1.0, size=(h // 16 + 2, w // 16 + 2)).astype(np.float32)
    scene = IMAGE_DN + 22.0 * cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    # soft format edges (linear ramp of +-RAMP_PX about the half-height row) and soft ends
    across = np.clip((rows - top) / (2 * RAMP_PX) + 0.5, 0, 1) * np.clip((bot - rows) / (2 * RAMP_PX) + 0.5, 0, 1)
    if notch:  # a V-shaped cut-out of the top format edge at the center of format
        depth, half = _mm(spec, 1.2), _mm(spec, 0.9)
        v = np.clip(1.0 - np.abs(x - t["x_center"]) / half, 0, 1) * depth
        across = np.clip((rows - (top - v[None, :])) / (2 * RAMP_PX) + 0.5, 0, 1) * np.clip(
            (bot - rows) / (2 * RAMP_PX) + 0.5, 0, 1
        )
    end = 60.0
    along = np.clip((x - t["x_left"]) / (2 * end) + 0.5, 0, 1) * np.clip((t["x_right"] - x) / (2 * end) + 0.5, 0, 1)
    if auxiliary:
        along = along + ((x >= t["aux0"]) & (x < t["aux1"])).astype(np.float64)
    weight = (across * along[None, :]).astype(np.float32)
    img = img + weight * (scene - img)
    exposed = (x > t["x_left"]) & (x < t["x_right"])
    if traces:  # a narrow line 0.010 in outside the top edge and 0.040 in outside the bottom edge
        for row0, amp in ((top - _mm(spec, 0.254), 70.0), (bot + _mm(spec, 1.016), 40.0)):
            line = amp * np.exp(-((rows - row0) ** 2) / (2 * 1.5**2))
            img += (line * exposed[None, :]).astype(np.float32)
        t["trace_top_offset"], t["trace_bot_offset"] = _mm(spec, 0.254), _mm(spec, 1.016)
    if holes:
        pitch = _mm(spec, spec.rail_hole_pitch_mm) * HOLE_SCALE
        gap = _mm(spec, spec.center_pair_gap_mm)
        t["hole_pitch"] = pitch
        for side, dist in (("top", -_mm(spec, 4.1)), ("bottom", t["fmt"] + _mm(spec, 6.5))):
            skew = -3.0 if side == "top" else 3.0  # the two rails are not at one column
            t[f"pair_{side}"] = t["x_center"] + skew
            n = int((t["x_right"] - t["x_left"]) / pitch / 2)
            for k in range(-n, n + 1):
                xh = t["x_center"] + skew + k * pitch
                if not (t["x_left"] + 40 < xh < t["x_right"] - 40):
                    continue
                yh = float(_top_edge(np.array([xh]), t)[0]) + dist
                _dot(img, xh, yh, 2.6, 90.0)
                if k == 0 and center_pair:
                    _dot(img, xh, yh - gap, 2.6, 90.0)
        for _ in range(60):  # dust: dots anywhere on the film margins
            _dot(img, rng.uniform(300, w - 300), rng.uniform(t["film_top"] + 30, t["top0"] - 80), 2.0, 60.0)
    img += rng.normal(0.0, 1.3, size=img.shape).astype(np.float32)
    with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=1, dtype="uint8", tiled=True) as dst:
        dst.write(np.clip(img, 0, 255).astype(np.uint8), 1)
    return t


@pytest.fixture(scope="module")
def frame_b(tmp_path_factory: pytest.TempPathFactory) -> tuple[FilmProfiles, dict[str, float]]:
    path = tmp_path_factory.mktemp("kh4b") / "frame.tif"
    truth = _write_frame(path, SPEC_B)
    return compute_film_profiles(path, PARAMS), truth


@pytest.fixture(scope="module")
def frame_a(tmp_path_factory: pytest.TempPathFactory) -> tuple[FilmProfiles, dict[str, float]]:
    path = tmp_path_factory.mktemp("kh4a") / "frame.tif"
    truth = _write_frame(path, SPEC_A, traces=False, holes=False, notch=True)
    return compute_film_profiles(path, PARAMS), truth


def test_spec_lengths_match_the_drawing() -> None:
    assert KH4B.usable_length_mm / 25.4 == pytest.approx(29.323, abs=0.005)
    assert KH4B.exposed_length_mm / 25.4 == pytest.approx(29.741, abs=0.005)
    assert KH4B.px(10.0, 7.0) == pytest.approx(1428.571, abs=1e-3)
    assert KH4B.deg_per_px(7.0) * KH4B.px(KH4B.usable_length_mm, 7.0) == pytest.approx(70.0, abs=1e-9)
    assert KH4B.datum == "traces" and KH4A.datum == "format_edges"
    assert not KH4A.traces and KH4A.rail_hole_pitch_mm == 0 and KH4A.edge_notches
    with pytest.raises(dataclasses.FrozenInstanceError):
        KH4B.format_height_mm = 1.0  # type: ignore[misc]


def test_profiles_shapes_and_round_trip(frame_b: tuple[FilmProfiles, dict[str, float]], tmp_path: Path) -> None:
    prof, t = frame_b
    h, w = int(t["height"]), int(t["width"])
    assert (prof.height, prof.width) == (h, w)
    assert prof.row_med.shape == (w // PARAMS.block, h)
    assert prof.col_mean.shape == (h // PARAMS.band_rows, w // PARAMS.cell_cols)
    assert prof.dec8.shape == (h // 8, w // 8)
    assert prof.blobs.shape[1] == 7 and len(prof.blobs) > 20
    prof.save(tmp_path / "p.npz")
    back = FilmProfiles.load(tmp_path / "p.npz")
    assert np.array_equal(back.row_med, prof.row_med) and np.array_equal(back.dec8, prof.dec8)
    assert np.allclose(back.blobs, prof.blobs, atol=0.01)
    with pytest.raises(ValueError):
        compute_film_profiles(tmp_path / "none.tif", FilmProfileParams(block=100, chunk=1024))


def test_format_edges_are_the_half_height_rows(frame_b: tuple[FilmProfiles, dict[str, float]]) -> None:
    prof, t = frame_b
    edges = detect_format_edges(prof, SPEC_B, PITCH_UM)
    assert edges is not None
    x = np.linspace(t["x_left"] + 400, t["x_right"] - 400, 40)
    assert np.max(np.abs(edges.top_row(x) - _top_edge(x, t))) < 3.0
    assert np.max(np.abs(edges.bottom_row(x) - (_top_edge(x, t) + t["fmt"]))) < 3.0
    assert edges.separation_px == pytest.approx(t["fmt"], abs=2.0)
    # the film edges are 28 % farther apart than the format: they must not be the pair
    assert edges.separation_px < 0.9 * (t["film_bot"] - t["film_top"])
    # the soft edge is reported: 10 % and 90 % of the drawn +-RAMP_PX ramp
    assert edges.ramp_top is not None and edges.ramp_bottom is not None
    for ramp in (edges.ramp_top, edges.ramp_bottom):
        assert ramp.foot_px == pytest.approx(-0.8 * RAMP_PX, abs=5.0)
        assert ramp.full_px == pytest.approx(0.8 * RAMP_PX, abs=5.0)


def test_traces_are_the_datum_and_keep_their_separation(frame_b: tuple[FilmProfiles, dict[str, float]]) -> None:
    prof, t = frame_b
    m = measure_frame(prof, SPEC_B, PITCH_UM)
    top, bot = m.traces["top"], m.traces["bottom"]
    assert top is not None and bot is not None and m.datum == "traces"
    assert top.offset_px == pytest.approx(t["trace_top_offset"], abs=2.0)
    assert bot.offset_px == pytest.approx(t["trace_bot_offset"], abs=2.0)
    assert top.support > 0.8 and bot.support > 0.8  # the blocks of the auxiliary exposure carry no trace
    x = np.linspace(t["x_left"] + 400, t["x_right"] - 400, 40)
    assert np.max(np.abs(top.row(x) - (_top_edge(x, t) - t["trace_top_offset"]))) < 1.0
    sep = bot.row(x) - top.row(x)
    assert np.ptp(sep) < 1.5
    assert np.median(sep) == pytest.approx(t["fmt"] + t["trace_top_offset"] + t["trace_bot_offset"], abs=1.0)
    # the traces carry the bow of the frame, so a datum on them removes it
    rec = m.to_dict()
    assert rec["traces"]["top"]["bow_px"] == pytest.approx(BOW_PX, abs=3.0)
    assert rec["trace_separation"]["measured_p02_p98_px"] < 1.5
    assert rec["trace_separation"]["blocks_with_both"] > 60
    d_top, d_bot = m.datum_rows(x)
    assert np.allclose(d_top, top.row(x)) and np.allclose(d_bot, bot.row(x))


def test_exposure_ends_exclude_the_auxiliary_exposure(frame_b: tuple[FilmProfiles, dict[str, float]]) -> None:
    prof, t = frame_b
    m = measure_frame(prof, SPEC_B, PITCH_UM)
    assert m.ends is not None
    assert m.ends.left == pytest.approx(t["x_left"], abs=12.0)
    assert m.ends.right == pytest.approx(t["x_right"], abs=12.0)
    assert m.ends.right < t["aux0"] - 100
    assert len(m.ends.auxiliary) == 1
    a0, a1, _ = m.ends.auxiliary[0]
    assert a0 == pytest.approx(t["aux0"], abs=80.0) and a1 == pytest.approx(t["aux1"], abs=80.0)
    # the usable format is the design sector about the zero: shorter than the exposure at both ends
    u0, u1 = m.usable_columns()
    oof = SPEC_B.px(SPEC_B.out_of_focus_end_mm, PITCH_UM)
    assert u0 - m.ends.left == pytest.approx(oof, abs=25.0)
    assert m.ends.right - u1 == pytest.approx(oof, abs=25.0)


def test_rail_holes_give_pitch_and_zero(frame_b: tuple[FilmProfiles, dict[str, float]]) -> None:
    prof, t = frame_b
    m = measure_frame(prof, SPEC_B, PITCH_UM)
    for side in ("top", "bottom"):
        holes = m.holes[side]
        assert holes is not None, side
        assert holes.pitch_px == pytest.approx(t["hole_pitch"], rel=3e-4)
        assert holes.center_x == pytest.approx(t[f"pair_{side}"], abs=1.5)
        assert holes.n_missing <= 1 and holes.scatter_px < 1.0
    assert m.center_source == "rail_holes"
    assert m.center_x == pytest.approx(t["x_center"], abs=1.5)
    assert m.along_scale() == pytest.approx(HOLE_SCALE, rel=3e-4)
    assert not m.problems


def test_missing_marks_are_reported_not_hidden(tmp_path: Path) -> None:
    truth = _write_frame(tmp_path / "f.tif", SPEC_B, traces=False, center_pair=False, auxiliary=False)
    m = measure_frame(compute_film_profiles(tmp_path / "f.tif", PARAMS), SPEC_B, PITCH_UM)
    assert m.traces == {"top": None, "bottom": None}
    assert m.datum == "format_edges"
    assert any("traces not found" in p for p in m.problems)
    assert m.center_source == "exposure_center"
    assert any("no center mark" in p for p in m.problems)
    assert m.center_x == pytest.approx(truth["x_center"], abs=15.0)
    assert m.ends is not None and m.ends.auxiliary == []
    # the ladder itself is still measured without a center pair
    assert m.holes["top"] is not None and np.isnan(m.holes["top"].center_x)
    json.dumps(m.to_dict())  # the record is serializable with missing parts


def test_edge_notch_camera(frame_a: tuple[FilmProfiles, dict[str, float]]) -> None:
    prof, t = frame_a
    m = measure_frame(prof, SPEC_A, PITCH_UM)
    assert m.edges is not None and m.datum == "format_edges"
    assert m.edges.separation_px == pytest.approx(t["fmt"], abs=2.0)
    assert m.traces == {"top": None, "bottom": None} and m.holes == {"top": None, "bottom": None}
    assert m.center_source == "edge_notch"
    assert m.center_x == pytest.approx(t["x_center"], abs=8.0)
    assert [q.side for q in m.notches] == ["top"]
    assert not m.problems
    rec = m.to_dict()
    assert rec["sensor"] == "KH-4A" and rec["center_source"] == "edge_notch"


def test_wrong_format_height_is_refused(frame_b: tuple[FilmProfiles, dict[str, float]]) -> None:
    """A spec whose format height is the FILM width must not pair the film edges silently."""
    prof, t = frame_b
    wrong = dataclasses.replace(SPEC_B, format_height_mm=SPEC_B.film_width_mm * 1.2)
    edges = detect_format_edges(prof, wrong, PITCH_UM)
    if edges is not None:
        assert abs(edges.separation_px - t["fmt"]) > 0.05 * t["fmt"]
    m = measure_frame(prof, wrong, PITCH_UM)
    assert m.edges is None or m.problems or abs(m.edges.separation_px - t["fmt"]) > 0.05 * t["fmt"]
    assert detect_exposure_ends(prof, SPEC_B, PITCH_UM, detect_format_edges(prof, SPEC_B, PITCH_UM)) is not None  # type: ignore[arg-type]
