import dataclasses
import numpy as np
import pytest
from filmlab.halation import HalationProfile
from filmlab import sensitometry as sm, stocks, pipeline, color
from filmlab.sensitometry import HDCurve

C = HDCurve(gamma=0.6, dmin=0.25, dr=2.2, x_t=-1.88, kt=0.15, ks=0.25)


def test_curve_monotone_bounded_and_slope():
    x = np.linspace(sm.LOGE_MIN, sm.LOGE_MAX, 5000)
    d = C.density(x)
    assert np.all(np.diff(d) > 0)
    # the soft toe undershoots fog by ks*exp(-dr/ks) ~ 4e-5 density: negligible, bounded here
    assert d.min() >= C.dmin - 1e-4 and d.max() <= C.dmin + C.dr + 1e-4
    xm = -0.3                                              # inside the straight region (gray is at -0.745)
    mid = (C.density(xm + 0.01) - C.density(xm - 0.01)) / 0.02
    assert abs(mid - C.gamma) < 0.05 * C.gamma, (xm, mid)


def test_lut_error_small_and_clamped():
    lut = sm.build_lut(C)
    x = np.random.default_rng(0).uniform(sm.LOGE_MIN, sm.LOGE_MAX, 20000).astype(np.float32)
    assert np.abs(sm.apply_lut(x, lut) - C.density(x)).max() < 2e-4
    assert sm.apply_lut(np.array([-50.0, 50.0], np.float32), lut).tolist() == [lut[0], lut[-1]]


def test_soft_shoulder_properties():
    x = np.linspace(0, 20, 4001, dtype=np.float32)
    y = sm.soft_shoulder(x, 0.8)
    assert np.all(np.diff(y) >= 0) and y.max() <= 1.0
    assert np.allclose(y[x <= 0.8], x[x <= 0.8])
    i = np.searchsorted(x, 0.8)
    assert abs((y[i + 1] - y[i]) / (x[i + 1] - x[i]) - 1) < 0.01     # slope ~1 at the knee (C1)


@pytest.mark.parametrize("name", ["portra400", "cinestill800t"])
def test_profile_matrices_preserve_neutrals(name):
    s = stocks.STOCKS[name].sensitometry
    assert np.allclose(np.asarray(s.layer_matrix).sum(1), 1.0)
    assert np.allclose(np.asarray(s.crosstalk).sum(1), 1.0)


@pytest.mark.parametrize("name", ["portra400", "cinestill800t"])
def test_mid_gray_maps_to_mid_gray(name):
    # halation off: it adds red energy to a flat field by design, which would (correctly) shift the gray
    st = dataclasses.replace(stocks.STOCKS[name], halation=HalationProfile(k=(0.0, 0.0, 0.0)))
    g = np.full((8, 8, 3), 0.18, np.float32)
    _, stages = pipeline.develop(g, 4032, st, return_stages=True)
    assert np.allclose(stages["positive"], 0.18, atol=1e-4)


def test_neutral_ramp_stays_neutral_with_identical_curves():
    c = C
    s = sm.SensitometryProfile(layer_matrix=((1, 0, 0), (0, 1, 0), (0, 0, 1)), curves=(c, c, c),
                               crosstalk=((1, 0, 0), (0, 1, 0), (0, 0, 1)))
    ramp = (0.18 * 2.0 ** np.linspace(-6, 4, 200, dtype=np.float32))[None, :, None] * np.ones((1, 1, 3), np.float32)
    D = sm.develop_density(ramp, s)
    pos = sm.scan_invert(D, s, sm.gray_density(s))
    assert np.allclose(pos[..., 0], pos[..., 1]) and np.allclose(pos[..., 1], pos[..., 2])
    assert np.all(np.diff(pos[0, :, 0]) >= 0)


def test_straight_line_reproduces_gamma_one():
    # inside the straight region a 1-stop step in the scene is a 1-stop step in the positive (scan_contrast = 1)
    s = stocks.PORTRA_400.sensitometry
    E = np.array([[[0.18, 0.18, 0.18], [0.36, 0.36, 0.36]]], np.float32)
    pos = sm.scan_invert(sm.develop_density(E, s), s, sm.gray_density(s))
    assert abs(np.log2(pos[0, 1, 1] / pos[0, 0, 1]) - 1.0) < 0.1


@pytest.mark.parametrize("name", ["portra400", "cinestill800t"])
def test_extreme_inputs_are_finite(name):
    st = stocks.STOCKS[name]
    rng = np.random.default_rng(1)
    img = rng.uniform(color.FLOOR, 1.0, (64, 64, 3)).astype(np.float32)
    img[:8] = 1e-9                                   # below the floor
    img[8:16] = 50.0                                 # far above clip
    img[16:24, :, 0] = color.FLOOR                   # saturated primary, other channels bright
    out = pipeline.develop(img, 4032, st)
    assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1.0


def test_halation_enters_layer_exposure_before_density():
    st = stocks.CINESTILL_800T
    img = np.full((128, 128, 3), 1e-3, np.float32)
    img[60:68, 60:68] = 20.0
    _, a = pipeline.develop(img, 4032, st, return_stages=True)
    assert (a["layer_E_halated"][..., 0] >= a["layer_E"][..., 0]).all()
    assert np.allclose(a["layer_E_halated"][..., 2], a["layer_E"][..., 2])       # k_b = 0
