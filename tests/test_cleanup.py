import os, sys, warnings
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from filmlab import color, devices, ingest
from filmlab.dng import DngInfo, GainMap

CM_A = np.array([[1.2, -0.5, 0.0], [-0.3, 1.1, 0.2], [0.0, 0.1, 0.7]])      # fictitious but invertible camera matrices
CM_D = np.array([[1.0, -0.4, -0.1], [-0.3, 1.2, 0.1], [0.0, 0.2, 0.6]])
FM_A = np.array([[0.40, 0.45, 0.10], [0.15, 0.80, 0.05], [0.05, 0.00, 0.75]])
FM_D = np.array([[0.38, 0.43, 0.14], [0.18, 0.77, 0.05], [0.07, 0.00, 0.74]])
# A real ForwardMatrix maps camera [1,1,1] (the white-balanced neutral) onto the D50 white, so its rows sum to it.
FM_A *= (color.D50_XYZ / FM_A.sum(axis=1))[:, None]
FM_D *= (color.D50_XYZ / FM_D.sum(axis=1))[:, None]


def make_info(illuminants=(17, 21), swap=False, forward=True, cc=None, width=4032, model="Google Pixel 6a"):
    cms, fms = (CM_A, CM_D), (FM_A, FM_D)
    ill = illuminants
    if swap:  # same physical data, but with the matrix sets listed in the opposite order (D65 first)
        cms, fms, ill = cms[::-1], fms[::-1], ill[::-1]
    cc = cc or (np.eye(3), np.eye(3))
    return DngInfo(path="x", width=width, height=100, cfa_pattern=np.array([[0, 1], [1, 2]]),
                   black_level=np.zeros((2, 2)), white_level=1.0, as_shot_neutral=np.array([0.5, 1.0, 0.65]),
                   color_matrix=cms, forward_matrix=fms if forward else None, camera_calibration=cc,
                   illuminants=ill, baseline_exposure=0.0, noise_profile=np.zeros((3, 2)),
                   default_crop_origin=(0, 0), default_crop_size=(width, 100), orientation=1,
                   unique_camera_model=model)


def test_illuminant_order_does_not_change_the_result():
    a, cct_a = color.camera_to_xyz_d50(make_info())
    b, cct_b = color.camera_to_xyz_d50(make_info(swap=True))          # (21, 17) order, as on many Motorola DNGs
    assert np.allclose(a, b, atol=1e-9) and abs(cct_a - cct_b) < 1e-6


def test_illuminant_order_with_camera_calibration():
    cc_a, cc_d = np.diag([1.3, 1.0, 1.6]), np.diag([1.9, 1.0, 1.2])
    a, _ = color.camera_to_xyz_d50(make_info(cc=(cc_a, cc_d)))
    b, _ = color.camera_to_xyz_d50(make_info(swap=True, cc=(cc_d, cc_a)))
    assert np.allclose(a, b, atol=1e-9)


def test_colormatrix_only_path_maps_neutral_to_d50_white():
    info = make_info(forward=False)
    m, _ = color.camera_to_xyz_d50(info)
    xyz = m @ info.as_shot_neutral
    assert abs(xyz[1] - 1.0) < 1e-9                                    # scaled so the neutral has Y = 1
    assert np.allclose(xyz / xyz[1], color.D50_XYZ, atol=1e-6)         # and it lands on the D50 white


def test_forwardmatrix_path_maps_neutral_to_d50_white():
    info = make_info()
    m, _ = color.camera_to_xyz_d50(info)
    xyz = m @ info.as_shot_neutral
    assert np.allclose(xyz, color.D50_XYZ, atol=1e-9)


def test_px_per_mm_comes_from_the_sensor_not_the_delivered_crop():
    zoom = make_info(width=2016)                                       # 2x digital-zoom DNG
    assert devices.active_array_width_px(zoom) == 4032
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert devices.active_array_width_px(make_info(width=4000, model="Unknown Phone")) == 4000
        assert len(w) == 1 and "Unknown camera model" in str(w[0].message)


def test_gainmap_only_touches_its_own_area_and_sites():
    g = np.full((2, 2, 1), 3.0)
    gm = GainMap(top=2, left=2, bottom=8, right=8, row_pitch=2, col_pitch=2, spacing=(1.0, 1.0), origin=(0.0, 0.0),
                 gains_all=g)
    info = type("I", (), {"gain_maps": [gm]})()
    out = ingest.apply_gain_maps(np.ones((12, 12), np.float32), info)
    assert (out[2:8:2, 2:8:2] == 3.0).all()                            # inside the area, on this CFA site
    assert (out[8:, :] == 1.0).all() and (out[:, 8:] == 1.0).all()     # beyond the opcode's bottom/right edge
    assert (out[3:8:2, 2:8:2] == 1.0).all()                            # other CFA site untouched


def test_warp_three_identical_planes_equals_one_plane_and_tangential_zero_is_identity():
    img = np.random.default_rng(2).uniform(0, 1, (40, 60, 3)).astype(np.float32)
    kr = np.array([0.99, 0.04, -0.06, 0.02])
    one = {"planes": 1, "kr": kr[None], "kt": np.zeros((1, 2)), "center": (0.5, 0.5)}
    three = {"planes": 3, "kr": np.tile(kr, (3, 1)), "kt": np.zeros((3, 2)), "center": (0.5, 0.5)}
    assert np.allclose(color.warp_rectilinear(img, one), color.warp_rectilinear(img, three))
    shifted = dict(one, kt=np.array([[0.01, 0.0]]))
    assert not np.allclose(color.warp_rectilinear(img, one), color.warp_rectilinear(img, shifted))
