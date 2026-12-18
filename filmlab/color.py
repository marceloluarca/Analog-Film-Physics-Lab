"""Camera RGB -> linear Rec.2020 (D65) via the DNG ForwardMatrix path, gamut compression, lens warp (plan v3.1 §5.1)."""
from __future__ import annotations
import numpy as np
from scipy import ndimage
from .dng import DngInfo

BRADFORD_D50_D65 = np.array([[0.9555766, -0.0230393, 0.0631636],
                             [-0.0282895, 1.0099416, 0.0210077],
                             [0.0122982, -0.0204830, 1.3299098]])
XYZ_TO_REC2020 = np.array([[1.7166512, -0.3556708, -0.2533663],
                           [-0.6666844, 1.6164812, 0.0157685],
                           [0.0176399, -0.0427706, 0.9421031]])
XYZ_TO_SRGB = np.array([[3.2404542, -1.5371385, -0.4985314],
                        [-0.9692660, 1.8760108, 0.0415560],
                        [0.0556434, -0.2040259, 1.0572252]])
REC2020_TO_XYZ = np.linalg.inv(XYZ_TO_REC2020)
FLOOR = 2.0 ** -16


def _cct_mccamy(xy):
    n = (xy[0] - 0.3320) / (xy[1] - 0.1858)
    return -449 * n**3 + 3525 * n**2 - 6823.3 * n + 5520.33


# EXIF LightSource code -> correlated colour temperature (K) used for the DNG matrix interpolation
ILLUMINANT_CCT = {1: 5500.0, 3: 2850.0, 9: 5500.0, 10: 6500.0, 11: 7500.0, 17: 2856.0, 18: 4874.0, 19: 6774.0,
                  20: 5503.0, 21: 6504.0, 22: 7504.0, 23: 5003.0, 24: 3200.0}
D50_XYZ = np.array([0.9642, 1.0, 0.8249])
BRADFORD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])


def illuminant_ccts(info: DngInfo):
    """CCTs of matrix sets 1 and 2 from the file's CalibrationIlluminant tags (order preserved, either order is valid)."""
    t = [ILLUMINANT_CCT.get(c) for c in info.illuminants]
    if None in t:  # unknown light-source code: assume the usual tungsten-then-daylight pair
        return 2856.0, 6504.0
    return float(t[0]), float(t[1])


def _interp(m1, m2, cct, t1, t2):
    """DNG-spec interpolation between matrix set 1 (illuminant CCT t1) and set 2 (t2), weights linear in 1/CCT.
    Works for either order of t1, t2; CCT is clamped to the range spanned by the two illuminants."""
    if abs(t1 - t2) < 1.0:
        return m1
    cct = np.clip(cct, min(t1, t2), max(t1, t2))
    w = (1 / cct - 1 / t2) / (1 / t1 - 1 / t2)   # 1 at t1, 0 at t2
    return w * m1 + (1 - w) * m2


def bradford_adapt(src_xyz, dst_xyz=D50_XYZ):
    """Bradford chromatic adaptation matrix taking colours seen under white src_xyz to white dst_xyz."""
    s, d = BRADFORD @ np.asarray(src_xyz, float), BRADFORD @ np.asarray(dst_xyz, float)
    return np.linalg.inv(BRADFORD) @ np.diag(d / s) @ BRADFORD


def camera_to_xyz_d50(info: DngInfo):
    """DNG spec: iterate CCT from AsShotNeutral, then
       ForwardMatrix path:  XYZ_D50 = FM * D * CC^-1 * cam   (AnalogBalance = 1 here)
       ColorMatrix path (files without ForwardMatrix): XYZ = (CC*CM)^-1 * cam, Bradford-adapted to D50.
    Returns (3x3 matrix, estimated CCT)."""
    t1, t2 = illuminant_ccts(info)
    cm1, cm2 = info.color_matrix
    cc1, cc2 = info.camera_calibration
    neutral = info.as_shot_neutral
    cct = 5000.0
    for _ in range(30):
        xyz = np.linalg.solve(_interp(cc1, cc2, cct, t1, t2) @ _interp(cm1, cm2, cct, t1, t2), neutral)
        cct = _cct_mccamy(xyz[:2] / xyz.sum())
    cc = _interp(cc1, cc2, cct, t1, t2)
    if info.forward_matrix is not None:
        fm = _interp(info.forward_matrix[0], info.forward_matrix[1], cct, t1, t2)
        d = np.diag(1.0 / np.linalg.solve(cc, neutral))
        return fm @ d @ np.linalg.inv(cc), float(cct)
    cm = _interp(cm1, cm2, cct, t1, t2)
    to_xyz = np.linalg.inv(cc @ cm)                 # camera -> XYZ under the scene illuminant
    white = to_xyz @ neutral
    m = bradford_adapt(white / white[1]) @ to_xyz
    return m / (m @ neutral)[1], float(cct)         # scale so the neutral has Y = 1, as in the ForwardMatrix path


def camera_to_rec2020(rgb_cam: np.ndarray, info: DngInfo, apply_baseline_exposure=True):
    m_xyz50, cct = camera_to_xyz_d50(info)
    m = XYZ_TO_REC2020 @ BRADFORD_D50_D65 @ m_xyz50
    out = rgb_cam @ m.T.astype(np.float32)
    if apply_baseline_exposure:
        out = out * np.float32(2.0 ** info.baseline_exposure)
    return out, cct, m


def gamut_compress(rgb: np.ndarray, threshold=0.8, power=1.2):
    """Smooth compression of out-of-gamut (negative) channel distances toward the achromatic axis
    (ACES RGC-style: per-pixel distance d = (max - c)/max; values beyond `threshold` are compressed so that
    d = 1.0 maps to the gamut boundary only asymptotically for the compressed range)."""
    mx = np.max(rgb, axis=-1, keepdims=True)
    safe = np.maximum(mx, FLOOR)
    d = (mx - rgb) / safe
    dmax = 1.2  # distances up to 1.2 map to 1.0 (boundary)
    # scale so that d = dmax maps exactly to 1.0 (ACES RGC parameterisation)
    s = (dmax - threshold) / ((((1.0 - threshold) / (dmax - threshold)) ** -power - 1.0) ** (1.0 / power))
    over = d > threshold
    x = np.where(over, d - threshold, 0.0)
    comp = threshold + x / np.power(1.0 + np.power(x / s, power), 1.0 / power)
    d2 = np.where(over, comp, d)
    out = mx - d2 * safe
    return np.maximum(out, FLOOR).astype(np.float32)


def warp_rectilinear(rgb: np.ndarray, warp: dict):
    """DNG WarpRectilinear, dst -> src mapping, cubic resampling. Radial terms per plane (planes == 3 gives per-channel
    chromatic-aberration correction; planes == 1 applies the same warp to all channels) plus the tangential terms."""
    h, w, _ = rgb.shape
    cx, cy = warp["center"]
    x0, y0 = cx * (w - 1), cy * (h - 1)
    rmax = np.hypot(max(x0, w - 1 - x0), max(y0, h - 1 - y0))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = (xx - x0) / rmax, (yy - y0) / rmax
    r2 = dx * dx + dy * dy
    out = np.empty_like(rgb)
    cache = {}
    for c in range(3):
        p = min(c, warp["planes"] - 1)
        if p not in cache:
            kr, kt = warp["kr"][p], warp["kt"][p]
            f = kr[0] + kr[1] * r2 + kr[2] * r2**2 + kr[3] * r2**3
            dxt = kt[0] * 2 * dx * dy + kt[1] * (r2 + 2 * dx * dx)
            dyt = kt[1] * 2 * dx * dy + kt[0] * (r2 + 2 * dy * dy)
            cache[p] = (y0 + (dy * f + dyt) * rmax, x0 + (dx * f + dxt) * rmax)
        sy, sx = cache[p]
        out[..., c] = ndimage.map_coordinates(rgb[..., c], [sy, sx], order=3, mode="nearest")
    return out
