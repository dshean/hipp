"""Seam fit of the section merge: deterministic estimate, and a section that is not where the fixed strip assumes.

Background: a scanned frame arrives as overlapping sections. The merge compared the last ``overlap_width`` columns of
one section with the first ``overlap_width`` of the next and fitted a Euclidean transform by random sampling. Two
failures were found on real frames: a measurable seam missed by the random draws (15 % true matches), and a last
section that overlaps its neighbour by half a section, where the fixed strips share no ground at all. Both became a
guessed step. These tests pin the two repairs on synthetic data.
"""
import warnings

import cv2
import numpy as np
import pytest
import rasterio

from hipp.kh9pc.mosaic import coarse_section_step, compute_sequential_alignments, robust_seam_transform


def _matches(n, frac, rot_deg, t, seed, noise=0.7):
    """n putative matches, a fraction ``frac`` of them true under rotation rot_deg and shift t (b -> a)."""
    rng = np.random.default_rng(seed)
    b = np.column_stack([rng.uniform(0, 3000, n), rng.uniform(0, 24000, n)])
    th = np.radians(rot_deg)
    r = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    a = b @ r.T + np.asarray(t, float) + rng.normal(0, noise, (n, 2))
    false = rng.random(n) >= frac
    a[false] = np.column_stack([rng.uniform(34000, 37000, false.sum()), rng.uniform(0, 24000, false.sum())])
    return a, b, ~false


@pytest.mark.parametrize("frac", [0.5, 0.15, 0.05, 0.02])
def test_deterministic_fit_recovers_a_seam_with_few_true_matches(frac):
    a, b, true = _matches(7000, frac, 0.12, (33625.0, 81.0), seed=3)
    m, inl = robust_seam_transform(a, b, residual_threshold=3.0)
    assert abs(m[0, 2] - 33625.0) < 0.5 and abs(m[1, 2] - 81.0) < 0.5, m
    assert abs(np.degrees(np.arctan2(m[1, 0], m[0, 0])) - 0.12) < 0.005
    assert inl.sum() >= 0.9 * true.sum()
    m2, inl2 = robust_seam_transform(a, b, residual_threshold=3.0)        # the same answer on every call
    assert np.array_equal(m, m2) and np.array_equal(inl, inl2)


def test_deterministic_fit_reports_no_seam_when_no_matches_agree():
    a, b, _ = _matches(6000, 0.0, 0.0, (0.0, 0.0), seed=5)
    _, inl = robust_seam_transform(a, b, residual_threshold=3.0)
    assert inl.sum() < 30            # the merge's own minimum for a measured seam


def _film(width, height, seed):
    """Texture with corners at several scales, uint8, never 0 (0 is nodata on a mosaic canvas)."""
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width), np.float32)
    for sigma, amp in ((2, 40), (6, 50), (20, 60)):
        img += amp * cv2.GaussianBlur(rng.standard_normal((height, width)).astype(np.float32), (0, 0), sigma) * sigma
    for _ in range(width * height // 4000):
        x, y = int(rng.integers(0, width - 12)), int(rng.integers(0, height - 12))
        img[y:y + int(rng.integers(3, 12)), x:x + int(rng.integers(3, 12))] += float(rng.uniform(-80, 80))
    img = (img - img.min()) / (img.max() - img.min())
    return (1 + 254 * img).astype(np.uint8)


def _write_sections(tmp_path, film, starts, width, row_shifts=None):
    paths = []
    for k, x0 in enumerate(starts):
        dy = (row_shifts or [0] * len(starts))[k]
        sec = np.roll(film, -dy, axis=0)[:, x0:x0 + width]
        p = tmp_path / f"sec_{chr(97 + k)}.tif"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with rasterio.open(p, "w", driver="GTiff", height=sec.shape[0], width=sec.shape[1], count=1, dtype="uint8") as ds:
                ds.write(sec, 1)
        paths.append(p)
    return paths


COARSE = dict(strip_px=600, strip_off_px=100, decim=4, margin_rows=100)


def test_a_last_section_with_half_a_section_of_overlap_is_found_and_measured(tmp_path):
    """Steps 1600, 1600, then 700: the last section overlaps its neighbour by 1300 of 2000 columns. The fixed
    400-column strips of that seam share no ground; before the repair the seam took the median step (1600)."""
    film = _film(7000, 900, seed=11)
    paths = _write_sections(tmp_path, film, starts=[0, 1600, 3200, 3900], width=2000, row_shifts=[0, 7, -5, 12])
    al = compute_sequential_alignments(paths, overlap_width=400, bloc_height=300, nfeature_per_block=500,
                                       coarse_kwargs=COARSE)
    steps = [round(a.tx, 1) for a in al[1:]]
    assert [a.fallback for a in al[1:]] == [False, False, False], [(a.tx, a.reason) for a in al[1:]]
    assert [a.relocated for a in al[1:]] == [False, False, True]
    for got, want in zip(steps, [1600, 1600, 700]):
        assert abs(got - want) < 1.5, steps
    # a section written with its content moved UP by dy holds film row r + dy at its row r: ty = dy_b - dy_a
    for a, want in zip(al[1:], [7, -12, 17]):
        assert abs(a.ty - want) < 1.5, [x.ty for x in al[1:]]
    assert "relocated by coarse correlation" in al[3].reason and al[3].coarse_ncc > 0.5


def test_a_section_that_is_not_on_this_film_is_not_relocated(tmp_path):
    """Unrelated content in the last section: the coarse search must refuse (no peak), and the seam stays a
    FALLBACK that the caller can see -- never a confident wrong placement."""
    film = _film(6000, 900, seed=11)
    paths = _write_sections(tmp_path, film, starts=[0, 1600, 3200], width=2000)
    other = _film(2000, 900, seed=99)
    p = tmp_path / "sec_d.tif"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(p, "w", driver="GTiff", height=900, width=2000, count=1, dtype="uint8") as ds:
            ds.write(other, 1)
    assert coarse_section_step(paths[-1], p, **COARSE) is None
    al = compute_sequential_alignments([*paths, p], overlap_width=400, bloc_height=300, nfeature_per_block=500,
                                       coarse_kwargs=COARSE)
    assert al[3].fallback and not al[3].relocated
    assert [a.fallback for a in al[1:3]] == [False, False]
