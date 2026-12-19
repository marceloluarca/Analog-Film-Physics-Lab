"""Film Stock Profile v1 (plan §5.5, decision D5).

FITTED to the Kodak datasheets (see scripts/digitize_kodak.py and scripts/fit_stocks.py, data/kodak_digitized.json):
  * H&D curves (toe, straight line, shoulder where the plot shows one) for each layer;
  * layer exposure matrix from the layers' spectral sensitivities;
  * dye cross-talk (CineStill 800T-class only; Portra's sheet has no separate dye curves, so it is identity).
Not fitted, still PLACEHOLDERS: halation (k, sigmas, weights) and grain. The datasheets say nothing about halation.

Stocks:
  portra400      KODAK PROFESSIONAL PORTRA 400, publication E-4050 (Jan 2025).
  cinestill800t  KODAK VISION3 500T 5219/7219, publication H-1-5219t (Jul 2015) with the remjet layer removed (that is
                 what CineStill 800T is). The sheet describes a stock WITH remjet, so the 800T halation values here are
                 a judgment call, not data.
"""
from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
from .halation import HalationProfile
from .sensitometry import HDCurve, SensitometryProfile

_FITTED = json.loads((Path(__file__).with_name("fitted_stocks.json")).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class FilmStock:
    name: str
    sensitometry: SensitometryProfile
    halation: HalationProfile
    ev: float = 0.0        # exposure compensation applied before the layer matrix (0 = the datasheet's "normal" exposure)


def _sens(key: str) -> SensitometryProfile:
    f = _FITTED[key]
    curves = tuple(HDCurve(**{k: c[k] for k in ("gamma", "dmin", "dr", "x_t", "kt", "ks")}) for c in f["curves"])
    return SensitometryProfile(layer_matrix=tuple(map(tuple, f["layer_matrix"])), curves=curves,
                               crosstalk=tuple(map(tuple, f["crosstalk"])), scan_contrast=1.0)


# Halation: PLACEHOLDERS. Portra has an anti-halation layer (weak halos); the 800T-class has none (remjet removed),
# so it gets stronger red/orange halation with a narrower tail (Antigravity review of D5).
PORTRA_400 = FilmStock("portra400 (curves fitted to E-4050; halation placeholder)", _sens("portra400"), HalationProfile())
CINESTILL_800T = FilmStock(
    "cinestill800t (curves fitted to H-1-5219t; halation placeholder)", _sens("cinestill800t"),
    HalationProfile(source_weights=(0.7, 0.3, 0.0), k=(0.25, 0.08, 0.0),
                    sigmas_mm=(0.10, 0.30, 0.60), weights=(0.55, 0.33, 0.12)))

STOCKS = {"portra400": PORTRA_400, "cinestill800t": CINESTILL_800T}
