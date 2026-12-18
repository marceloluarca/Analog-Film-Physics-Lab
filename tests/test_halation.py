import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from filmlab import halation as hl

SIG = [6.0, 18.0, 60.0]       # px, small version of the real 11/34/112 px profile
WTS = np.array([0.5, 0.3, 0.2])


def _points(shape=(768, 1024)):
    S = np.zeros(shape, np.float32)
    for (y, x), a in {(384, 512): 1000.0, (300, 700): 250.0, (500, 300): 40.0}.items():
        S[y, x] = a
    return S


def test_energy_conservation_both_methods():
    S = _points()
    for H, _ in ((hl.halation_mip(S, SIG, WTS)[0], 0), (hl.halation_physical(S, SIG, WTS), 0)):
        assert abs(H.sum() / S.sum() - 1.0) < 0.005


def test_linearity():
    S = _points()
    H1 = hl.halation_mip(S, SIG, WTS)[0]
    H2 = hl.halation_mip(2 * S, SIG, WTS)[0]
    assert np.allclose(H2, 2 * H1, rtol=1e-5, atol=1e-6)


def test_mip_close_to_physical_on_point_sources():
    S = _points()
    Hp = hl.halation_physical(S, SIG, WTS)
    # worst case (isolated 1 px points). Full-resolution start (min_level=0): below 1% of the peak halation value.
    assert np.abs(hl.halation_mip(S, SIG, WTS, min_level=0)[0] - Hp).max() / Hp.max() < 0.01


def test_default_half_resolution_start_meets_the_5_percent_gate_at_real_sigmas():
    # real-scale sigmas (0.1 mm = 11.2 px on the Pixel): the default min_level=1 (mobile budget) measured 3.7% of peak
    sig, w = [11.2, 33.6, 70.0], np.array([0.5, 0.3, 0.2])
    S = np.zeros((1100, 1500), np.float32)
    S[550, 750] = 1.0
    Hp = hl.halation_physical(S, sig, w)
    assert np.abs(hl.halation_mip(S, sig, w)[0] - Hp).max() / Hp.max() < 0.05


def test_mip_close_to_physical_on_extended_sources():
    S = np.full((768, 1024), 0.02, np.float32)
    S[300:420, 400:520] = 8.0                                   # bright window
    yy, xx = np.mgrid[0:768, 0:1024]
    S[np.hypot(yy - 200, xx - 800) < 14] = 20.0                 # bright disc
    Hm = hl.halation_mip(S, SIG, WTS)[0]
    Hp = hl.halation_physical(S, SIG, WTS)
    assert np.percentile(np.abs(Hm - Hp) / Hp, 99) < 0.02
    assert np.abs(Hm - Hp).max() / Hp.max() < 0.005


def test_blue_channel_untouched_and_no_threshold():
    rng = np.random.default_rng(0)
    img = rng.uniform(0.0, 0.2, (128, 192, 3)).astype(np.float32)   # nothing bright: halation must still be present
    out, H = hl.apply_halation(img, 4032, hl.HalationProfile(sigmas_mm=(0.1, 0.2, 0.4)), return_map=True)
    assert np.array_equal(out[..., 2], img[..., 2])
    assert (out[..., 0] > img[..., 0]).all() and (H > 0).all()
