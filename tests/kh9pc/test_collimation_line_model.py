"""Line model option of ``CollimationStrategy`` (``line_model``; ``_apply_line_model``).

The delivered model is the joint parallel pair (one shared quadratic + a per-line offset). Measured on
the stored fits of 254 frames of 13 blocks (2026-12-04), the lines carry a common shape the quadratic
cannot follow and, on a few frames, a spacing change; one smooth curve per line follows both. These
tests run the real per-side fit, joint refit and line model on synthetic detector bands (no raster):

- a common cubic shape: the per-line model follows it, the shared quadratic does not;
- a spacing change (the lines not parallel): the per-line model follows it on both lines;
- a contaminated end on one line (a lone pair of picks off the line after a gap, as on one stored
  frame's top line): that line falls back to the shared-smooth curve, loudly, and is not dragged;
- too few kept picks on one line: falls back;
- the default ("shared_poly2") leaves the joint models untouched (the same objects).
"""

import logging
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from hipp.image import SubImage
from hipp.kh9pc.restitution.collimation_strategy import (
    CollimationStrategy,
    _ParallelLineModel,
    _SmoothLineModel,
)

W = 340_000.0           # strip width, source px (a 90-degree frame)
NC = 100                # detector columns (grid_shape[0])
SC = W / NC             # source px per detector column
RS = 10.0               # source rows per band row (stride)
HB = 400                # band rows (4000 source rows)
TOP0 = 1500.0
SEP = 21770.0


def _u(x):
    return (np.asarray(x, float) - W / 2) / (W / 2)


def _side(y_true, row_off, rng, present=None, override=None):
    """Synthetic detector band of one line + the detector's quantized picks (local rows).
    ``present``: columns where the line is visible; ``override``: {col: true row} of a feature that
    replaces the line in that column (contamination)."""
    sub = object.__new__(SubImage)
    sub._scale = np.array([SC, RS])
    sub._offset = np.array([0.0, row_off])
    cols = np.arange(NC)
    xc = sub.to_global_center(np.column_stack([cols, np.zeros(NC)]).astype(float))[:, 0]
    yt = np.asarray(y_true(xc), float)
    band = 60.0 + rng.normal(0, 1.0, (HB, NC))
    rows = np.arange(HB)[:, None]
    present = np.ones(NC, bool) if present is None else present
    override = override or {}
    picks = np.full(NC, np.nan)
    for c in cols:
        yrow = override.get(int(c), yt[c] if present[c] else None)
        if yrow is None:
            continue
        loc = (yrow - row_off - (RS - 1) / 2) / RS
        band[:, c] += 120.0 * np.exp(-0.5 * ((rows[:, 0] - loc) / 2.5) ** 2)
        picks[c] = np.rint(loc)
    sub.band = np.clip(band, 0, 255).astype(np.uint8)
    return sub, np.column_stack([cols, picks]).astype(float), xc, yt


def _strategy(top_fn, bot_fn, mode, seed=0, top_present=None, top_override=None, **kw):
    rng = np.random.default_rng(seed)
    s = CollimationStrategy(line_model=mode, **kw)
    s.poly_strategy = SimpleNamespace(vertical_detector=SimpleNamespace(edges_=(0.0, W)))
    sub_t, pk_t, xc, yt = _side(top_fn, 1000.0, rng, top_present, top_override)
    sub_b, pk_b, _, yb = _side(bot_fn, 1000.0 + SEP, rng)
    s._results["top"] = s._fit_side(sub_t, pk_t)
    s._results["bottom"] = s._fit_side(sub_b, pk_b)
    s._separation_ok = True
    s._joint_parallel_refit()
    assert s._joint_refit_ok
    joint = {k: s._results[k].model for k in ("top", "bottom")}
    s._apply_line_model()
    s._validate_separation()
    return s, xc, yt, yb, joint


def _err(model, xc, ytrue):
    return np.asarray(model.predict(xc.reshape(-1, 1)), float).ravel() - ytrue


def test_common_cubic_shape_followed_by_per_line_not_by_shared_quadratic():
    shape = lambda x: 30.0 * _u(x) ** 3          # noqa: E731  +-30 px at the strip ends
    top = lambda x: TOP0 + shape(x)              # noqa: E731
    bot = lambda x: TOP0 + SEP + shape(x)        # noqa: E731
    s, xc, yt, yb, joint = _strategy(top, bot, "per_line_smooth")
    assert s.line_model_used_ == {"top": "per_line_smooth", "bottom": "per_line_smooth"}
    for side, ytrue in (("top", yt), ("bottom", yb)):
        new = np.abs(_err(s._results[side].model, xc, ytrue))
        old = np.abs(_err(joint[side], xc, ytrue))
        assert new.max() < 2.0, (side, new.max())
        assert old.max() > 8.0, (side, old.max())
        rep = s.line_model_report_[side]
        assert rep["fallback_reason"] is None
        assert rep["rms_model_px"] < rep["rms_shared_poly2_px"]
    assert s._separation_ok


def test_spacing_change_followed_on_both_lines():
    top = lambda x: TOP0 + 0.0 * _u(x)           # noqa: E731
    bot = lambda x: TOP0 + SEP + 30.0 * _u(x)    # noqa: E731  spacing changes by 60 px along the strip
    s, xc, yt, yb, joint = _strategy(top, bot, "per_line_smooth")
    assert s.line_model_used_ == {"top": "per_line_smooth", "bottom": "per_line_smooth"}
    sp_new = (s.bottom_.model.predict(xc.reshape(-1, 1)) - s.top_.model.predict(xc.reshape(-1, 1)))
    sp_old = joint["bottom"].predict(xc.reshape(-1, 1)) - joint["top"].predict(xc.reshape(-1, 1))
    sp_true = yb - yt
    assert np.abs(sp_new - sp_true).max() < 2.5
    assert np.abs(sp_old - sp_true).max() > 25.0          # the parallel pair has one constant spacing
    for side, ytrue in (("top", yt), ("bottom", yb)):
        assert np.abs(_err(s._results[side].model, xc, ytrue)).max() < 2.0
    assert s._separation_ok


def test_contaminated_end_falls_back_to_shared_shape(caplog):
    shape = lambda x: 20.0 * _u(x) ** 3          # noqa: E731
    top = lambda x: TOP0 + shape(x)              # noqa: E731
    bot = lambda x: TOP0 + SEP + shape(x)        # noqa: E731
    present = np.ones(NC, bool)
    present[83:98] = False                       # the top line is not visible near the right end ...
    xc_ = (np.arange(NC) + 0.5) * SC
    override = {c: float(top(xc_[c])) + 30.0 for c in (98, 99)}   # ... and the last two picks sit 30 px off
    with caplog.at_level(logging.WARNING, logger="hipp.kh9pc.restitution.collimation_strategy"):
        s, xc, yt, yb, joint = _strategy(top, bot, "per_line_smooth", top_present=present, top_override=override)
    assert s.line_model_used_["top"] == "shared_smooth"
    assert s.line_model_used_["bottom"] == "per_line_smooth"
    assert "supported by" in s.line_model_report_["top"]["fallback_reason"]
    assert any("FALLS BACK" in r.getMessage() for r in caplog.records)
    # the contaminated picks did not drag the top line: it keeps the shared shape to the end
    e_top = np.abs(_err(s.top_.model, xc, yt))
    assert e_top.max() < 3.0, e_top.max()
    assert np.abs(_err(s.bottom_.model, xc, yb)).max() < 2.0
    assert s._separation_ok


def test_too_few_kept_picks_falls_back():
    shape = lambda x: 20.0 * _u(x) ** 3          # noqa: E731
    top = lambda x: TOP0 + shape(x)              # noqa: E731
    bot = lambda x: TOP0 + SEP + shape(x)        # noqa: E731
    # a sparse but clean line (every other column: 50 picks) keeps its own curve: the floor is on the
    # line's own picks, not on the detector columns
    present = np.zeros(NC, bool)
    present[::2] = True
    s, xc, yt, yb, _ = _strategy(top, bot, "per_line_smooth", top_present=present)
    assert s.line_model_used_ == {"top": "per_line_smooth", "bottom": "per_line_smooth"}
    # 15 picks: fewer than line_min_kept -> falls back
    present = np.zeros(NC, bool)
    present[10:85:5] = True
    s, xc, yt, yb, _ = _strategy(top, bot, "per_line_smooth", top_present=present)
    assert s.line_model_used_ == {"top": "shared_smooth", "bottom": "per_line_smooth"}
    assert "kept 15 of 15 picks" in s.line_model_report_["top"]["fallback_reason"]
    assert np.abs(_err(s.top_.model, xc, yt)).max() < 3.0


def test_default_leaves_joint_models_untouched():
    shape = lambda x: 30.0 * _u(x) ** 3          # noqa: E731
    top = lambda x: TOP0 + shape(x)              # noqa: E731
    bot = lambda x: TOP0 + SEP + shape(x)        # noqa: E731
    s, xc, yt, yb, joint = _strategy(top, bot, "shared_poly2")
    assert CollimationStrategy().line_model == "shared_poly2"
    for side in ("top", "bottom"):
        assert s._results[side].model is joint[side]             # the same object: nothing refitted
        assert isinstance(s._results[side].model, _ParallelLineModel)
    assert s.line_model_used_ == {"top": "shared_poly2", "bottom": "shared_poly2"}
    with pytest.raises(ValueError):
        CollimationStrategy(line_model="cubic")


def test_smooth_model_pickles():
    shape = lambda x: 30.0 * _u(x) ** 3          # noqa: E731
    s, xc, *_ = _strategy(lambda x: TOP0 + shape(x), lambda x: TOP0 + SEP + shape(x), "per_line_smooth")
    m = s.top_.model
    assert isinstance(m, _SmoothLineModel)
    m2 = pickle.loads(pickle.dumps(m))
    assert np.array_equal(m.predict(xc.reshape(-1, 1)), m2.predict(xc.reshape(-1, 1)))
