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


def _interp(m1, m2, cct, t1=2856.0, t2=6504.0):
    cct = np.clip(cct, t1, t2)
    w = (1 / cct - 1 / t2) / (1 / t1 - 1 / t2)
    return w * m1 + (1 - w) * m2


def camera_to_xyz_d50(info: DngInfo):
    """DNG spec: iterate CCT from AsShotNeutral, then XYZ = FM * D * CC^-1 * cam (AnalogBalance = 1 here)."""
    cm1, cm2 = info.color_matrix
    cc1, cc2 = info.camera_calibration
    fm1, fm2 = info.forward_matrix
    neutral = info.as_shot_neutral
    cct = 5000.0
    for _ in range(30):
        xyz = np.linalg.solve(_interp(cc1, cc2, cct) @ _interp(cm1, cm2, cct), neutral)
        cct = _cct_mccamy(xyz[:2] / xyz.sum())
    cc = _interp(cc1, cc2, cct)
    fm = _interp(fm1, fm2, cct)
    d = np.diag(1.0 / np.linalg.solve(cc, neutral))
    return fm @ d @ np.linalg.inv(cc), float(cct)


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
    """DNG WarpRectilinear (radial terms; tangential ignored, they are 0 on Pixel). dst -> src mapping, cubic."""
    h, w, _ = rgb.shape
    cx, cy = warp["center"]
    kr = warp["kr"][0]
    x0, y0 = cx * (w - 1), cy * (h - 1)
    rmax = np.hypot(max(x0, w - 1 - x0), max(y0, h - 1 - y0))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = (xx - x0) / rmax, (yy - y0) / rmax
    r2 = dx * dx + dy * dy
    f = kr[0] + kr[1] * r2 + kr[2] * r2**2 + kr[3] * r2**3
    sx, sy = x0 + dx * f * rmax, y0 + dy * f * rmax
    out = np.empty_like(rgb)
    for c in range(3):
        out[..., c] = ndimage.map_coordinates(rgb[..., c], [sy, sx], order=3, mode="nearest")
    return out
