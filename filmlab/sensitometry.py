"""Sensitometry (plan v3.2 §5.2 steps 1, 2, 4, 6, 7b, 8): exposure -> layer matrix -> log exposure -> H&D LUT ->
dye cross-talk (density space) -> scan inversion -> display output.

Halation (step 3) lives in `halation.py`, grain (step 5) is a pass-through here (M3).
All numeric values in `stocks.py` are PLACEHOLDERS until fitted to published datasheet curves.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from . import color

LOGE_MIN, LOGE_MAX, LUT_SIZE = -6.0, 3.0, 4096     # log10 relative exposure; >= 4096 entries (plan §5.5)
MID_GRAY = 0.18


@dataclass(frozen=True)
class HDCurve:
    """Characteristic curve of one layer: density vs log10 exposure, with a straight line of slope `gamma`.

    D(x) = dmin + dr - softplus_ks(dr - softplus_kt(gamma * (x - x_t)))
    x_t is where the straight line (extrapolated) crosses zero density above fog. kt / ks (in density units) set
    how soft the toe and shoulder are. D is strictly increasing, with asymptotes dmin and dmin + dr.
    """
    gamma: float
    dmin: float        # base + fog density
    dr: float          # density range above fog
    x_t: float
    kt: float
    ks: float

    def density(self, logE: np.ndarray) -> np.ndarray:
        y = self.gamma * (np.asarray(logE, np.float64) - self.x_t)
        lo = self.kt * np.logaddexp(0.0, y / self.kt)
        return self.dmin + self.dr - self.ks * np.logaddexp(0.0, (self.dr - lo) / self.ks)


def build_lut(curve: HDCurve) -> np.ndarray:
    x = np.linspace(LOGE_MIN, LOGE_MAX, LUT_SIZE)
    return curve.density(x).astype(np.float32)


def apply_lut(logE: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Linear interpolation, clamped at the table ends (same rule the shader will use)."""
    f = (np.asarray(logE, np.float32) - LOGE_MIN) * ((LUT_SIZE - 1) / (LOGE_MAX - LOGE_MIN))
    f = np.clip(f, 0.0, LUT_SIZE - 1.0)
    i = np.minimum(f.astype(np.int32), LUT_SIZE - 2)
    t = f - i
    return lut[i] * (1.0 - t) + lut[i + 1] * t


def soft_shoulder(x: np.ndarray, knee: float = 0.8) -> np.ndarray:
    """Identity below `knee`, then tanh roll-off that reaches 1.0 asymptotically (C1 continuous, monotone)."""
    x = np.asarray(x, np.float32)
    span = 1.0 - knee
    return np.where(x <= knee, x, knee + span * np.tanh(np.maximum(x - knee, 0.0) / span)).astype(np.float32)


@dataclass(frozen=True)
class SensitometryProfile:
    layer_matrix: tuple        # 3x3, working RGB -> R/G/B layer exposure (rows sum to 1 keeps neutrals neutral)
    curves: tuple              # (HDCurve R, G, B)
    crosstalk: tuple           # 3x3 on density above fog, rows sum to 1 keeps neutrals neutral
    scan_contrast: float = 1.0  # overall positive contrast; 1.0 = scan gamma equals the negative's measured gamma
    scan_knee: float = 0.8
    scan_base_subtract: bool = True   # map unexposed film (the base) to black in every channel


def expose(rgb: np.ndarray, ev: float = 0.0) -> np.ndarray:
    """Step 1: scene-linear exposure compensation in stops (EI vs box speed). BaselineExposure is already in `rgb`."""
    return rgb * np.float32(2.0 ** ev)


def layer_exposure(rgb: np.ndarray, p: SensitometryProfile) -> np.ndarray:
    return rgb @ np.asarray(p.layer_matrix, np.float32).T


def _luts(p):
    return [build_lut(c) for c in p.curves]


def develop_density(layer_E: np.ndarray, p: SensitometryProfile, luts=None) -> np.ndarray:
    """Steps 4 + 6: log exposure -> per-layer H&D -> cross-talk. Returns density above fog, shape (H, W, 3), >= 0."""
    luts = luts or _luts(p)
    logE = np.log10(np.maximum(layer_E, np.float32(color.FLOOR)))
    D = np.stack([apply_lut(logE[..., c], luts[c]) - np.float32(p.curves[c].dmin) for c in range(3)], axis=-1)
    D = D @ np.asarray(p.crosstalk, np.float32).T
    return np.maximum(D, 0.0)       # negative cross-talk terms must not push a layer below its base density


def gray_density(p: SensitometryProfile, luts=None) -> np.ndarray:
    """Density (above fog, after cross-talk, before clamping) of an 18% gray patch: the scan neutral point."""
    g = layer_exposure(np.full((1, 1, 3), MID_GRAY, np.float32), p)
    return develop_density(g, p, luts)[0, 0]


def scan_calibration(p: SensitometryProfile, luts=None):
    """Per-channel scan neutralisation points, measured on the developed neutral axis (after cross-talk):
    d_mid = density of an 18% gray patch, slope = its density slope per log10 exposure (the real Status M gamma, which
    cross-talk makes different from each layer's own gamma), floor = what the inversion gives for unexposed film."""
    luts = luts or _luts(p)
    d_mid = gray_density(p, luts)
    h = 0.1                                                    # +-0.1 log10 around gray
    g = lambda s: develop_density(layer_exposure(np.full((1, 1, 3), MID_GRAY * 10.0 ** s, np.float32), p), p, luts)[0, 0]
    slope = (g(h) - g(-h)) / (2 * h)
    floor = MID_GRAY * np.power(10.0, -d_mid / (slope / p.scan_contrast))
    return d_mid.astype(np.float32), slope.astype(np.float32), floor.astype(np.float32)


def scan_invert(D: np.ndarray, p: SensitometryProfile, calib) -> np.ndarray:
    """Step 7b: invert density to a positive linear image, neutralised per channel.
    calib = scan_calibration(p). Gray (18%) maps to 0.18 in every channel; scan gamma = measured gamma / contrast, so the
    straight-line region reproduces tones with gamma = contrast in every channel. With `scan_base_subtract` the film base
    (zero density above fog, i.e. unexposed film) maps to zero in every channel, like a scanner's base/orange-mask
    calibration; gray stays at 0.18."""
    d_mid, slope, floor = calib
    lin = MID_GRAY * np.power(np.float32(10.0), (D - d_mid) / (slope / np.float32(p.scan_contrast)))
    if p.scan_base_subtract:
        lin = MID_GRAY * (lin - floor) / (np.float32(MID_GRAY) - floor)
    return soft_shoulder(np.maximum(lin, 0.0), p.scan_knee)


def to_display(lin2020: np.ndarray) -> np.ndarray:
    """Step 8: linear Rec.2020 -> sRGB primaries -> sRGB OETF, float in [0, 1]."""
    xyz = lin2020 @ color.REC2020_TO_XYZ.T.astype(np.float32)
    s = np.clip(xyz @ color.XYZ_TO_SRGB.T.astype(np.float32), 0.0, 1.0)
    return np.where(s <= 0.0031308, 12.92 * s, 1.055 * np.power(s, 1 / 2.4) - 0.055).astype(np.float32)
