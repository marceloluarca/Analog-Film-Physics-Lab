"""Halation (plan v3.1 §5.2.3, §5.4): linear, energy-normalised, no threshold, radii in mm of film.

Two implementations of the SAME model:
  * halation_mip      - algorithmic reference: the mip-pyramid design the Vulkan engine will run.
  * halation_physical - full-resolution FFT convolution; used only to measure the mip approximation error.

Model:  S = w . L (layer exposure, mostly red-penetrating light);  H = S * PSF  (sum(PSF) = 1);
        L_r += k_r * H ;  L_g += k_g * H ;  L_b unchanged.
All parameter values in DEFAULT_PROFILE are PLACEHOLDERS until a Film Stock Profile is fitted (decision D5).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import ndimage, fft

FORMAT_WIDTH_MM = 36.0  # virtual 35 mm full frame (plan §1.3)


@dataclass(frozen=True)
class HalationProfile:
    source_weights: tuple = (0.7, 0.3, 0.0)   # w: R, G, B contribution to the scatter source (blue absorbed by the yellow layer)
    k: tuple = (0.10, 0.03, 0.0)              # fraction of source energy added back into R, G, B
    sigmas_mm: tuple = (0.10, 0.30, 1.00)     # PSF = sum of isotropic Gaussians, sigma in mm on the virtual format
    weights: tuple = (0.5, 0.3, 0.2)          # component weights (normalised internally)


DEFAULT_PROFILE = HalationProfile()


def px_per_mm(active_array_width_px: int) -> float:
    """Pixels per mm of virtual film, from the sensor's FULL native width (not the delivered crop), plan §1.3."""
    return active_array_width_px / FORMAT_WIDTH_MM


def _norm_weights(profile):
    w = np.asarray(profile.weights, np.float64)
    return w / w.sum()


def source(rgb: np.ndarray, profile: HalationProfile) -> np.ndarray:
    return rgb @ np.asarray(profile.source_weights, np.float32)


def _box_down(a: np.ndarray) -> np.ndarray:
    h, w = a.shape
    return a.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))


def _resample_variance(n: int) -> float:
    """Extra per-axis variance (in full-res px^2) added by n-times box downsampling + linear upsampling."""
    return (n * n - 1) / 12.0 + n * n / 6.0


def halation_mip(S: np.ndarray, sigmas_px, weights, max_level: int = 5, min_sigma_level: float = 6.0,
                 compensate: bool = True, min_level: int = 1):
    """Mean-preserving mip pyramid. Each Gaussian runs at the coarsest level where its sigma is still >= min_sigma_level
    px, but never finer than `min_level`. With `compensate`, the variance added by the box-down / linear-up resampling
    is subtracted from the blur sigma.

    min_level = 1 (default) keeps the whole pass at half resolution or coarser: that is what the mobile memory and
    bandwidth budget assumes (plan §6.1). min_level = 0 lets the narrowest Gaussian run at full resolution, which is
    more accurate on point sources but costs a ~110-tap blur per pixel at full resolution on the phone."""
    H0, W0 = S.shape
    m = 2 ** max_level
    ph, pw = (-H0) % m, (-W0) % m
    base = np.pad(S.astype(np.float32), ((0, ph), (0, pw)))          # zero light outside the frame
    levels = [base]
    for _ in range(max_level):
        levels.append(_box_down(levels[-1]))
    out = np.zeros_like(base)
    plan = []
    for s, wt in zip(sigmas_px, weights):
        L = int(np.clip(np.floor(np.log2(max(s, 1e-6) / min_sigma_level)), min_level, max_level))
        n = 2 ** L
        var = s * s - (_resample_variance(n) if (compensate and L > 0) else 0.0)
        sig_l = np.sqrt(max(var, 0.0)) / n
        blurred = ndimage.gaussian_filter(levels[L], sig_l, mode="constant", truncate=5.0) if sig_l > 0 else levels[L]
        up = blurred if L == 0 else ndimage.zoom(blurred, n, order=1, grid_mode=True, mode="nearest")
        out += np.float32(wt) * up.astype(np.float32)
        plan.append((float(s), L, float(sig_l)))
    return out[:H0, :W0], plan


def halation_physical(S: np.ndarray, sigmas_px, weights):
    """Exact full-resolution Gaussian-sum convolution in the frequency domain (zero padding, no wrap-around)."""
    H0, W0 = S.shape
    pad = int(np.ceil(4 * max(sigmas_px)))
    shape = (fft.next_fast_len(H0 + 2 * pad), fft.next_fast_len(W0 + 2 * pad))
    F = fft.rfft2(S.astype(np.float64), s=shape, workers=-1)
    fy = fft.fftfreq(shape[0])[:, None]
    fx = fft.rfftfreq(shape[1])[None, :]
    f2 = fy * fy + fx * fx
    tf = sum(wt * np.exp(-2.0 * np.pi ** 2 * s * s * f2) for s, wt in zip(sigmas_px, weights))
    return fft.irfft2(F * tf, s=shape, workers=-1)[:H0, :W0].astype(np.float32)


def apply_halation(rgb: np.ndarray, active_array_width_px: int, profile: HalationProfile = DEFAULT_PROFILE,
                   method: str = "mip", return_map: bool = False):
    """rgb: linear layer-exposure image (H, W, 3). Returns rgb with halation added (and optionally H)."""
    ppm = px_per_mm(active_array_width_px)
    sigmas = [s * ppm for s in profile.sigmas_mm]
    w = _norm_weights(profile)
    S = source(rgb, profile)
    if method == "mip":
        Hmap, _ = halation_mip(S, sigmas, w)
    elif method == "physical":
        Hmap = halation_physical(S, sigmas, w)
    else:
        raise ValueError(method)
    out = rgb + Hmap[..., None] * np.asarray(profile.k, np.float32)[None, None, :]
    return (out, Hmap) if return_map else out
