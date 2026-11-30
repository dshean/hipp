"""Ranking of the (left, right) exposure-edge pair: ``vertical_detector.best_edge_pair``.

The fixtures are the pair-eligible candidates the detector listed on four real merged frames (column, signed step
strength z, as_left, as_right, single_left, single_right), with that frame's expected width, hard tolerance and
prior sigma. On each frame the right exposure edge was read off the image at near-native resolution.

Two of them are frames where a prior centred on the nominal width chose a weak step about 700 to 850 px INSIDE the
image (D3C1203-400512F002, D3C1213-400979F007). The other two are frames where the detector was right and a
recentred prior ALONE would move the edge onto a stronger step beyond the exposure that is not a strict single edge
(D3C1210-200323A025, D3C1217-200395A008). The rule has to get all four.
"""
import numpy as np
import pytest

from hipp.kh9pc.restitution.vertical_detector import VerticalDetector, best_edge_pair

FRAMES = {
    # entity: (expected, tol, sigma, candidates, real left column, real right column)
    "D3C1203-400512F002": (343025.7, 2744.0, 700.0, [
        (1728, 146.1, 1, 0, 1, 0), (2832, -6.9, 1, 0, 0, 0), (3856, -7.0, 1, 0, 0, 0), (20608, -6.7, 1, 0, 0, 0),
        (30032, 6.6, 0, 1, 0, 0), (48800, 6.0, 0, 1, 0, 0), (66720, -7.5, 0, 1, 0, 0), (141888, -7.9, 1, 0, 0, 0),
        (182720, 6.5, 0, 1, 0, 0), (183600, 9.0, 0, 1, 0, 0), (191744, -6.2, 1, 0, 0, 0), (209792, -6.9, 0, 1, 0, 0),
        (344624, 6.3, 0, 1, 0, 1), (345312, -43.9, 0, 1, 0, 1)], 1728, 345312),
    "D3C1213-400979F007": (114357.4, 1500.0, 700.0, [
        (5200, 27.6, 1, 0, 1, 0), (120208, -7.5, 0, 1, 0, 1), (121040, -89.5, 0, 1, 0, 1)], 5200, 121040),
    "D3C1210-200323A025": (342814.6, 2743.0, 700.0, [
        (1280, 93.7, 1, 0, 0, 0), (19840, -6.5, 0, 1, 0, 0), (56832, -6.1, 0, 1, 0, 0), (57888, -7.4, 0, 1, 0, 0),
        (245552, -7.4, 0, 1, 0, 0), (295392, -6.1, 0, 1, 0, 0), (344704, -58.3, 0, 1, 0, 1),
        (345616, -280.7, 0, 1, 0, 0)], 1280, 344704),
    "D3C1217-200395A008": (114382.3, 1500.0, 700.0, [
        (3920, 23.4, 1, 0, 1, 0), (119216, -60.8, 0, 1, 0, 1), (119792, -243.5, 0, 1, 0, 0)], 3920, 119216),
}


def _pick(entity, overscan, single_first=True):
    expected, tol, sigma, cands, _, _ = FRAMES[entity]
    val = [dict(as_left=bool(a), as_right=bool(b), single_left=bool(c) and single_first, single_right=bool(d) and single_first)
           for _, _, a, b, c, d in cands]
    x = np.array([c[0] for c in cands], float)
    strength = np.abs(np.array([c[1] for c in cands], float))
    best = best_edge_pair(x, strength, val, expected, tol, sigma, overscan)
    return None if best is None else (int(x[best[1]]), int(x[best[2]]))


@pytest.mark.parametrize("entity", sorted(FRAMES))
def test_the_real_edges_are_chosen_with_the_default_overscan(entity):
    overscan = float(VerticalDetector().width_overscan_px)
    assert _pick(entity, overscan) == FRAMES[entity][4:6]


@pytest.mark.parametrize("overscan", [640.0, 800.0, 1000.0])
def test_the_choice_does_not_depend_on_the_exact_overscan(overscan):
    for entity, f in FRAMES.items():
        assert _pick(entity, overscan) == f[4:6], (entity, overscan)


def test_a_prior_centred_on_the_nominal_width_cuts_the_wide_frames_short():
    """What the detector did before: on the two wide frames the interior step wins."""
    assert _pick("D3C1203-400512F002", 0.0)[1] == 344624
    assert _pick("D3C1213-400979F007", 0.0)[1] == 120208


def test_the_recentred_prior_alone_overshoots_onto_a_step_that_is_not_a_single_edge():
    """Why strict single edges rank first: without that, the recentred prior moves two correct frames."""
    assert _pick("D3C1210-200323A025", 800.0, single_first=False)[1] == 345616
    assert _pick("D3C1217-200395A008", 800.0, single_first=False)[1] == 119792


def test_no_pair_inside_the_tolerance_returns_none():
    val = [dict(as_left=True, as_right=False, single_left=True, single_right=False),
           dict(as_left=False, as_right=True, single_left=False, single_right=True)]
    assert best_edge_pair([0.0, 100000.0], [50.0, 50.0], val, 114000.0, 1500.0, 700.0, 800.0) is None
    assert best_edge_pair([0.0, 114500.0], [50.0, 50.0], val, 114000.0, 1500.0, 700.0, 800.0)[1:] == (0, 1)
    # the order matters: a right-eligible step left of the left-eligible one is not a pair
    assert best_edge_pair([114500.0, 0.0], [50.0, 50.0], val, 114000.0, 1500.0, 700.0, 800.0) is None


def test_the_derived_side_uses_the_overscan_where_it_is_finally_set():
    """A frame with one measured edge gets the other from the width. The coarse assignment is overwritten after the
    refinement, so that later line is the one that has to carry the overscan (the first version of this change edited
    only the coarse assignment and moved no frame). Pinned on the source: _fit needs a raster to run."""
    import inspect

    src = inspect.getsource(VerticalDetector._fit)
    tail = src[src.index("the derived side follows the refined anchor"):]
    assert "right = left + int(round(expected + self.width_overscan_px))" in tail
    assert "left = right - int(round(expected + self.width_overscan_px))" in tail
    assert "left + int(round(expected))" not in src and "right - int(round(expected))" not in src
