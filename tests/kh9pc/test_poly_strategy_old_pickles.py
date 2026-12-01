"""A PolyStrategy pickled by an older library loads, re-fits with its own detector and recomputes.

- Pickled before ``edge_detector`` existed: it was fitted with the rupture-scan edges, so it loads with
  ``edge_detector = "rupture"`` and a re-fit uses that detector, not the frame-edge one.
- Pickled before ``_edge_class_`` existed: it loads with an empty record, which every path of
  ``_compute_transformation`` fills before reading, so a recompute does not raise.
"""

import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("cv2")

import hipp.kh9pc.restitution.poly_strategy as ps  # noqa: E402
from hipp.kh9pc.restitution.poly_strategy import PolyStrategy  # noqa: E402

# skimage's thin-plate spline calls a scipy function deprecated in newer scipy (as in test_datum_control_points)
pytestmark = pytest.mark.filterwarnings("ignore:.*is deprecated in favor of.*scipy.spatial.distance.*:DeprecationWarning")


def _old_pickle(*missing: str) -> PolyStrategy:
    s = PolyStrategy(scan_pitch_um=(7.0, 7.0))
    for name in missing:
        del s.__dict__[name]                 # what a strategy pickled by the older library looks like
    return pickle.loads(pickle.dumps(s))


def _raster(tmp_path: Path, name: str, width: int = 400, height: int = 400) -> Path:
    p = tmp_path / name
    with rasterio.open(p, "w", driver="GTiff", width=width, height=height, count=1, dtype="uint8") as d:
        d.write(np.full((height, width), 60, np.uint8), 1)
    return p


class _Line:
    def __init__(self, row0: float, slope: float = 1.4e-3):
        self.row0, self.slope = row0, slope

    def predict(self, X):
        return self.row0 + self.slope * np.asarray(X, dtype=float).ravel()


def test_missing_edge_detector_loads_as_rupture() -> None:
    assert vars(_old_pickle("edge_detector"))["edge_detector"] == "rupture"
    assert vars(_old_pickle())["edge_detector"] == "frame"            # a strategy that carries it keeps it


def test_refit_of_an_old_pickle_uses_the_rupture_detector(tmp_path: Path, monkeypatch) -> None:
    p = _raster(tmp_path, "frame.tif")
    old = _old_pickle("edge_detector")
    old.vertical_detector = SimpleNamespace(is_fitted=True, raster_filepath_=p, edges_=(0, 400), detected_width_=400)

    def frame_detector(*args, **kwargs):
        raise AssertionError("the frame-edge detector ran on a strategy fitted with the rupture detector")

    monkeypatch.setattr(ps, "margin_block_stats", frame_detector)
    monkeypatch.setattr(PolyStrategy, "_process_side", lambda self, sub, side: f"rupture scan {side}")
    old._fit(p)
    assert old._results == {"top": "rupture scan top", "bottom": "rupture scan bottom"}


def test_recompute_without_edge_classes_does_not_raise(tmp_path: Path, monkeypatch) -> None:
    for k in ("POLY_EDGE_CLASS_POLICY", "POLY_ALLOW_MIXED_EDGE_CLASS", "POLY_EDGE_SEP_TOL_PX", "KH9_SECTOR_WIDTH_PX"):
        monkeypatch.delenv(k, raising=False)
    p = _raster(tmp_path, "D3C1205-200251A055.tif", width=8, height=8)
    old = _old_pickle("_edge_class_")
    old._FittingClass__raster_filepath_ = p
    old.vertical_detector = SimpleNamespace(edges_=(1500, 118500), detected_width_=117000, crop_center_=60000.0)
    old._results = {"top": SimpleNamespace(model=_Line(1200.0)), "bottom": SimpleNamespace(model=_Line(23190.0))}
    tf = old._compute_transformation()
    assert tf.output_size[1] > 0
    assert old._edge_class_ == {"top": "rupture", "bottom": "rupture"}  # filled by the recompute itself
