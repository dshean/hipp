"""PolyStrategy options are arguments first, environment variables second, and older pickles still load.

The edge-class policy, the mixed-class escape and the edge-separation tolerance used to be read only from
the environment. They are now constructor arguments; the environment variable is the fallback when an
argument is not given, and the value that was used is recorded on the strategy. A strategy pickled by a
library that had no ``frame_edge_params`` gets the default parameters when it is loaded.
"""

import pickle

import pytest

pytest.importorskip("rasterio")
pytest.importorskip("cv2")

from hipp.kh9pc.restitution.frame_edge import FrameEdgeParams  # noqa: E402
from hipp.kh9pc.restitution.poly_strategy import PolyStrategy  # noqa: E402

ENV = ("POLY_EDGE_CLASS_POLICY", "POLY_ALLOW_MIXED_EDGE_CLASS", "POLY_EDGE_SEP_TOL_PX")


@pytest.fixture
def clean_env(monkeypatch):
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def test_defaults_without_arguments_or_environment(clean_env) -> None:
    s = PolyStrategy()
    assert s._resolve_options() == ("frame", False, 1500.0)
    assert (s.edge_class_policy_, s.allow_mixed_edge_class_, s.edge_sep_tol_px_) == ("frame", False, 1500.0)


def test_environment_is_the_fallback(clean_env) -> None:
    clean_env.setenv("POLY_EDGE_CLASS_POLICY", "oracle")
    clean_env.setenv("POLY_ALLOW_MIXED_EDGE_CLASS", "1")
    clean_env.setenv("POLY_EDGE_SEP_TOL_PX", "900")
    assert PolyStrategy()._resolve_options() == ("oracle", True, 900.0)


def test_arguments_win_over_the_environment(clean_env) -> None:
    clean_env.setenv("POLY_EDGE_CLASS_POLICY", "oracle")
    clean_env.setenv("POLY_ALLOW_MIXED_EDGE_CLASS", "1")
    clean_env.setenv("POLY_EDGE_SEP_TOL_PX", "900")
    s = PolyStrategy(edge_class_policy="promote", allow_mixed_edge_class=False, edge_sep_tol_px=2000.0)
    assert s._resolve_options() == ("promote", False, 2000.0)
    assert s.edge_class_policy_ == "promote"


def test_unknown_policy_is_refused(clean_env) -> None:
    with pytest.raises(ValueError, match="edge_class_policy"):
        PolyStrategy(edge_class_policy="nearest")._resolve_options()
    clean_env.setenv("POLY_EDGE_CLASS_POLICY", "nearest")
    with pytest.raises(ValueError, match="POLY_EDGE_CLASS_POLICY"):
        PolyStrategy()._resolve_options()


def test_strategy_pickled_without_frame_edge_params_loads_with_the_default() -> None:
    s = PolyStrategy()
    del s.__dict__["frame_edge_params"]          # what a strategy pickled by the older library looks like
    old = pickle.loads(pickle.dumps(s))
    assert old.frame_edge_params == FrameEdgeParams()
    # a strategy that carries its own parameters keeps them
    s2 = PolyStrategy(frame_edge_params=FrameEdgeParams(block=16))
    assert pickle.loads(pickle.dumps(s2)).frame_edge_params.block == 16
