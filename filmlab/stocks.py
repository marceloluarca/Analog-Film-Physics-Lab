"""Film Stock Profile v0 (plan §5.5, decision D5). EVERY NUMBER HERE IS A PLACEHOLDER.

They are plausible magnitudes for a Portra 400-class and a CineStill 800T-class colour negative, chosen so the
pipeline can be exercised end to end. They are NOT fitted to Kodak/CineStill datasheets: replace them with values
read from the published sensitometric curves and spectral sensitivities before judging the look.
"""
from __future__ import annotations
from dataclasses import dataclass
from .halation import HalationProfile
from .sensitometry import HDCurve, SensitometryProfile


@dataclass(frozen=True)
class FilmStock:
    name: str
    sensitometry: SensitometryProfile
    halation: HalationProfile
    ev: float = 0.0        # exposure compensation applied before the layer matrix


def _curve(gamma, x_t):
    return HDCurve(gamma=gamma, dmin=0.25, dr=2.2, x_t=x_t, kt=0.15, ks=0.25)


# x_t puts 18% gray about 0.7 density above fog: ~2 stops of toe below it, ~5 stops of straight line above it.
_PORTRA_SENS = SensitometryProfile(
    layer_matrix=((0.88, 0.10, 0.02), (0.05, 0.90, 0.05), (0.02, 0.08, 0.90)),
    curves=(_curve(0.60, -1.88), _curve(0.62, -1.88), _curve(0.64, -1.88)),
    crosstalk=((1.06, -0.04, -0.02), (-0.05, 1.10, -0.05), (-0.02, -0.06, 1.08)),
    scan_contrast=1.0,
)

_CINE_SENS = SensitometryProfile(
    layer_matrix=((0.90, 0.08, 0.02), (0.04, 0.92, 0.04), (0.02, 0.06, 0.92)),
    curves=(_curve(0.64, -1.84), _curve(0.66, -1.84), _curve(0.68, -1.84)),
    crosstalk=((1.05, -0.03, -0.02), (-0.04, 1.08, -0.04), (-0.02, -0.05, 1.07)),
    scan_contrast=1.0,
)

PORTRA_400 = FilmStock("portra400-class (placeholder)", _PORTRA_SENS, HalationProfile())
# 800T-class: no remjet layer, so stronger red/orange halation with a narrower tail than the generic default (Antigravity review, D5).
CINESTILL_800T = FilmStock(
    "cinestill800t-class (placeholder)", _CINE_SENS,
    HalationProfile(source_weights=(0.7, 0.3, 0.0), k=(0.25, 0.08, 0.0),
                    sigmas_mm=(0.10, 0.30, 0.60), weights=(0.55, 0.33, 0.12)))

STOCKS = {"portra400": PORTRA_400, "cinestill800t": CINESTILL_800T}
