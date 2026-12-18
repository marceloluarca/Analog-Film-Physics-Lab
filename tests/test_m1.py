import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from filmlab import ingest, color
from filmlab.dng import GainMap


def test_demosaic_constant_field_is_constant():
    cfa = np.array([[0, 1], [1, 2]])
    x = np.full((64, 64), 0.37, np.float32)
    rgb = ingest.demosaic_mhc(x, cfa)
    assert np.allclose(rgb[8:-8, 8:-8], 0.37, atol=1e-5)


def test_demosaic_keeps_negative_values():
    cfa = np.array([[0, 1], [1, 2]])
    x = np.full((32, 32), -0.01, np.float32)
    assert ingest.demosaic_mhc(x, cfa)[8:-8, 8:-8].max() < 0


def test_gainmap_constant_and_corner_interp():
    g = np.array([[1.0, 2.0], [3.0, 4.0]])[:, :, None]
    gm = GainMap(0, 0, 10, 10, 2, 2, (1.0, 1.0), (0.0, 0.0), g)
    out = ingest.apply_gain_maps(np.ones((10, 10), np.float32), type("I", (), {"gain_maps": [gm]})())
    assert abs(out[0, 0] - 1.0) < 1e-6 and abs(out[0, 8] - 1.0 - (8 / 9)) < 1e-5


def test_gamut_compress_no_nan_no_negative_and_identity_in_gamut():
    rng = np.random.default_rng(0)
    inside = rng.uniform(0.2, 1.0, (1000, 3)).astype(np.float32)
    assert np.allclose(color.gamut_compress(inside), inside, atol=1e-6)
    bad = np.array([[0.5, 0.1, -0.2], [0.0, 0.0, 0.0], [1.0, -0.5, 0.2], [-0.1, -0.1, -0.1]], np.float32)
    out = color.gamut_compress(bad)
    assert np.isfinite(out).all() and (out > 0).all()


def test_warp_identity_when_k_is_identity():
    img = np.random.default_rng(1).uniform(0, 1, (40, 60, 3)).astype(np.float32)
    w = {"planes": 1, "kr": np.array([[1.0, 0, 0, 0]]), "kt": np.zeros((1, 2)), "center": (0.5, 0.5)}
    assert np.allclose(color.warp_rectilinear(img, w), img, atol=1e-4)
