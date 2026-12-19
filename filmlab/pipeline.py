"""Deterministic reference film chain (plan §5.2, grain = identity): linear Rec.2020 in, display sRGB float out."""
from __future__ import annotations
import numpy as np
from . import halation, sensitometry as sm
from .stocks import FilmStock


def develop(rec2020: np.ndarray, active_array_width_px: int, stock: FilmStock, halation_method: str = "mip",
            return_stages: bool = False):
    """rec2020: linear scene image (H, W, 3), already positive-floored by the ingest."""
    s = stock.sensitometry
    luts = [sm.build_lut(c) for c in s.curves]
    E = sm.layer_exposure(sm.expose(rec2020, stock.ev), s)                        # steps 1-2
    E_h = halation.apply_halation(E, active_array_width_px, stock.halation, halation_method)  # step 3
    D = sm.develop_density(E_h, s, luts)                                           # steps 4, (5 = identity), 6
    pos = sm.scan_invert(D, s, sm.scan_calibration(s, luts))                       # step 7b
    out = sm.to_display(pos)                                                       # step 8
    return (out, {"layer_E": E, "layer_E_halated": E_h, "density": D, "positive": pos}) if return_stages else out
