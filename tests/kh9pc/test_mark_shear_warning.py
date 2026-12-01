"""The mark strategies say when they deliver a tilted frame sheared.

MarkStrategy and MarkPolyStrategy use the column ("shear") datum warp, so on a frame whose datum has
slope ``s`` the top of the frame is displaced along the scan against the bottom by ``s`` times the frame
height. Each transformation computation logs one warning when that exceeds 2 px, with the number of px.
The parent fits are replaced by stubs here: only the delivered datum models matter.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("rasterio")
pytest.importorskip("cv2")

import numpy as np  # noqa: E402

from hipp.kh9pc.restitution.collimation_strategy import CollimationStrategy  # noqa: E402
from hipp.kh9pc.restitution.mark_strategy import MarkPolyStrategy, MarkStrategy  # noqa: E402
from hipp.kh9pc.restitution.poly_strategy import PolyStrategy  # noqa: E402

TOP0, SEP, WIDTH = 1000.0, 21771.0, 20000.0


class _Line:
    def __init__(self, row0: float, slope: float):
        self.row0, self.slope = row0, slope

    def predict(self, X):
        return self.row0 + self.slope * np.asarray(X, dtype=float).ravel()


def _strategy(cls, monkeypatch, slope: float):
    top, bot = _Line(TOP0, slope), _Line(TOP0 + SEP, slope)
    s = cls(scan_pitch_um=(7.0, 7.0))
    s._FittingClass__raster_filepath_ = Path("D3C1217-200742F004.tif")
    s.mark_warp_ = object()
    base = object()
    if cls is MarkStrategy:
        s._results = {"top": SimpleNamespace(model=top), "bottom": SimpleNamespace(model=bot)}
        s.poly_strategy = SimpleNamespace(vertical_detector=SimpleNamespace(edges_=(0, int(WIDTH))))
        monkeypatch.setattr(CollimationStrategy, "_compute_transformation", lambda self: base)
    else:
        s.vertical_detector = SimpleNamespace(edges_=(0, int(WIDTH)))

        def parent(self):
            self._delivered_models_ = {"top": top, "bottom": bot}
            return base
        monkeypatch.setattr(PolyStrategy, "_compute_transformation", parent)
    monkeypatch.setattr(cls, "_compose_transformation", lambda self, b: b)
    monkeypatch.setattr(cls, "_note_output_width", lambda self: None)
    return s, base


@pytest.mark.parametrize("cls", [MarkStrategy, MarkPolyStrategy])
def test_tilted_frame_warns_with_the_shear(cls, monkeypatch, caplog) -> None:
    s, base = _strategy(cls, monkeypatch, 1.4e-3)
    with caplog.at_level("WARNING"):
        assert s._compute_transformation() is base
    warns = [r for r in caplog.records if r.levelname == "WARNING" and "sheared" in r.getMessage()]
    assert len(warns) == 1, [r.getMessage() for r in caplog.records]
    assert s.mark_datum_shear_px_ == pytest.approx(1.4e-3 * SEP, rel=1e-3)      # 30.5 px
    assert "30.5 px" in warns[0].getMessage()


@pytest.mark.parametrize("cls", [MarkStrategy, MarkPolyStrategy])
def test_level_frame_does_not_warn(cls, monkeypatch, caplog) -> None:
    s, _ = _strategy(cls, monkeypatch, 5e-5)                                  # 1.1 px
    with caplog.at_level("WARNING"):
        s._compute_transformation()
    assert not [r for r in caplog.records if "sheared" in r.getMessage()]
    assert s.mark_datum_shear_px_ == pytest.approx(5e-5 * SEP, rel=1e-3)
