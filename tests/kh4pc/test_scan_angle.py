"""Scan-angle zero and column scale from the film marks (``hipp.kh4pc.scan_angle``).

On the synthetic frames of ``test_frame_limits`` the center pair of each rail is drawn at a known
raster column of a TILTED film, so the zero on the film midline is that column carried along the
film cross-section: the two rails then differ by the drawn skew plus the tilt times their
distance, and the mean of the two is the drawn center.
"""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

import test_frame_limits as T
from hipp.kh4pc import compute_film_profiles, frame_restitution, measure_frame, scan_angle_zero
from test_restitution import SPEC_A14, SPEC_B14, tps_warning


def _measure(tmp_path: Path, spec_draw, spec, **kw):  # type: ignore[no-untyped-def]
    path = tmp_path / "frame.tif"
    t = T._write_frame(path, spec_draw, **kw)
    return path, measure_frame(compute_film_profiles(path, T.PARAMS), spec, T.PITCH_UM), t


def _rail_distance(t: dict[str, float], spec, side: str) -> float:  # type: ignore[no-untyped-def]
    """Signed distance of a hole row from the middle of the format (negative = top)."""
    mm = (lambda v: spec.px(v, T.PITCH_UM))
    return -(0.5 * t["fmt"] + mm(4.1)) if side == "top" else 0.5 * t["fmt"] + mm(6.5) - 0.0


def test_zero_is_the_mean_of_the_two_rails_on_the_midline(tmp_path: Path) -> None:
    _, m, t = _measure(tmp_path, T.SPEC_B, SPEC_B14)
    z = scan_angle_zero(m)
    assert z.source == "center_pairs" and not z.flags
    # each pair carried along the cross-section of the tilted film
    top = t["pair_top"] + T.TILT * _rail_distance(t, T.SPEC_B, "top")
    bot = t["pair_bottom"] + T.TILT * _rail_distance(t, T.SPEC_B, "bottom")
    assert abs(z.rails["top"].pair_x - top) < 2.5 and abs(z.rails["bottom"].pair_x - bot) < 2.5
    assert abs(z.x00 - 0.5 * (top + bot)) < 2.0
    assert abs(z.rail_difference_px - (top - bot)) < 3.0
    assert 0.0 < z.sigma_x00_px < 3.0
    # the ladder, without its pair, gives the same column on each rail
    for r in z.rails.values():
        assert abs(r.ladder_x - r.pair_x) < 3.0
    # the exposure is drawn symmetric about the center, with the out-of-focus ends
    half = 0.5 * T.SPEC_B.usable_sector_deg + np.degrees(T.SPEC_B.out_of_focus_end_mm / T.SPEC_B.focal_length_mm)
    assert abs(z.extent_left_deg - half) < 0.15 and abs(z.extent_right_deg - half) < 0.15
    assert abs(z.exposure_mid_offset_px) < 12.0
    rec = z.to_dict()
    assert rec["source"] == "center_pairs" and set(rec["rails"]) == {"top", "bottom"}


def test_scale_is_the_ladder_pitch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # a straight film: on a bent one the outer rail is longer in the raster, and the synthetic
    # frame draws both ladders at one raster pitch
    monkeypatch.setattr(T, "BOW_PX", 0.0)
    _, m, t = _measure(tmp_path, T.SPEC_B, SPEC_B14)
    z = scan_angle_zero(m)
    nominal = np.radians(1.0) * T.SPEC_B.focal_length_mm * 1000.0 / T.PITCH_UM
    assert z.nominal_px_per_degree == pytest.approx(nominal)
    assert abs(z.scale_ratio - T.HOLE_SCALE) < 2e-4
    assert z.px_per_degree == pytest.approx(z.scale_ratio * nominal)
    assert 0.0 < z.sigma_px_per_degree < 3e-4 * nominal
    assert abs(z.rails["top"].pitch_px - t["hole_pitch"]) < 0.05


def test_one_rail_needs_the_camera_rail_difference(tmp_path: Path) -> None:
    _, m, _ = _measure(tmp_path, T.SPEC_B, SPEC_B14)
    both = scan_angle_zero(m)
    bottom = m.holes["bottom"]
    assert bottom is not None
    m.holes["bottom"] = dataclasses.replace(bottom, center_x=float("nan"), center_index=-1)
    alone = scan_angle_zero(m)
    assert alone.source == "center_pair_one_rail" and alone.flags
    assert not np.isfinite(alone.sigma_x00_px) and not np.isfinite(alone.rail_difference_px)
    assert abs(alone.x00 - both.rails["top"].pair_x) < 1e-6
    fixed = scan_angle_zero(m, rail_difference_px=both.rail_difference_px)
    assert abs(fixed.x00 - both.x00) < 1e-6 and np.isfinite(fixed.sigma_x00_px)
    # two pairs that disagree with the camera are flagged, the zero is still their mean
    m.holes["bottom"] = bottom
    odd = scan_angle_zero(m, rail_difference_px=both.rail_difference_px + 40.0)
    assert odd.source == "center_pairs" and any("rail difference" in f for f in odd.flags)


@tps_warning
def test_notch_camera_and_the_zero_of_the_canvas(tmp_path: Path) -> None:
    path, m, t = _measure(tmp_path, T.SPEC_A, SPEC_A14, traces=False, holes=False, notch=True)
    z = scan_angle_zero(m)
    assert z.source == "edge_notch"
    assert not np.isfinite(z.px_per_degree) and not np.isfinite(z.sigma_x00_px)
    # the notch is cut in the top format edge: carried along the cross-section of the tilted film
    want = t["x_center"] - T.TILT * 0.5 * t["fmt"]
    assert abs(z.x00 - want) < 6.0
    assert abs(z.x00 - m.center_x) > 3.0  # not the raster column of the notch
    # a restitution given this zero puts it on the canvas center column
    fr = frame_restitution(m, path, center_x=z.x00)
    c = fr.canvas_points(np.array([[z.x00, float(fr.datum.mid_row(z.x00))]]))
    assert abs(c[0, 0] - (fr.canvas_size[0] - 1) / 2.0) < 1e-3
    assert m.center_x != z.x00  # the measurement itself is not changed
