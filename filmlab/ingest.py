"""CFA preparation + float demosaic (plan v3.1 §5.1 steps 1-3, 6). Option-B style: our own FP32 demosaic."""
from __future__ import annotations
import numpy as np
from scipy import ndimage
from .dng import DngInfo, GainMap


def black_subtract(cfa_u16: np.ndarray, info: DngInfo) -> np.ndarray:
    """Per-CFA-site fractional black subtraction in FP32. Negatives are kept (signed)."""
    x = cfa_u16.astype(np.float32)
    for dy in range(2):
        for dx in range(2):
            x[dy::2, dx::2] -= np.float32(info.black_level[dy, dx])
    return x


def clip_mask(cfa_u16: np.ndarray, info: DngInfo) -> np.ndarray:
    """Per-2x2-cell saturation flag on RAW values, computed BEFORE any gain (§5.1.6)."""
    sat = cfa_u16 >= (info.white_level - 2)
    h, w = sat.shape
    return sat[: h // 2 * 2, : w // 2 * 2].reshape(h // 2, 2, w // 2, 2).any(axis=(1, 3))


def _interp_map(gm: GainMap, n_rows: int, n_cols: int, first_row: int, first_col: int) -> np.ndarray:
    """Evaluate the (V,H) gain grid at every pixel of one CFA site, bilinear (separable)."""
    mv, mh = gm.gains.shape
    ys_pts = gm.origin[0] + np.arange(mv) * gm.spacing[0]
    xs_pts = gm.origin[1] + np.arange(mh) * gm.spacing[1]
    area_h = gm.bottom - gm.top
    area_w = gm.right - gm.left
    ys = (first_row + gm.row_pitch * np.arange(n_rows) - gm.top) / max(area_h - 1, 1)
    xs = (first_col + gm.col_pitch * np.arange(n_cols) - gm.left) / max(area_w - 1, 1)
    # interpolate along columns then rows
    tmp = np.empty((mv, n_cols))
    for i in range(mv):
        tmp[i] = np.interp(xs, xs_pts, gm.gains[i])
    out = np.empty((n_rows, n_cols))
    for j in range(n_cols):
        out[:, j] = np.interp(ys, ys_pts, tmp[:, j])
    return out.astype(np.float32)


def apply_gain_maps(x: np.ndarray, info: DngInfo) -> np.ndarray:
    """OpcodeList2 GainMap lens-shading correction applied on the black-subtracted CFA."""
    out = x.copy()
    h, w = x.shape
    for gm in info.gain_maps:
        r0, c0 = gm.top, gm.left
        r1, c1 = min(gm.bottom, h), min(gm.right, w)          # the opcode's own area, not the whole image
        sub = out[r0:r1:gm.row_pitch, c0:c1:gm.col_pitch]
        if sub.size == 0:
            continue
        g = _interp_map(gm, sub.shape[0], sub.shape[1], r0, c0)
        out[r0:r1:gm.row_pitch, c0:c1:gm.col_pitch] = sub * g
    return out


def hot_pixel_mask(x: np.ndarray, white: float, k: float = 0.04) -> np.ndarray:
    """Same-colour 3x3 outlier test: a sample far above ALL 8 same-colour neighbours (stride 2)."""
    h, w = x.shape
    pad = np.pad(x, 2, mode="reflect")
    nmax = np.full_like(x, -np.inf)
    for dy in (-2, 0, 2):
        for dx in (-2, 0, 2):
            if dy == 0 and dx == 0:
                continue
            nmax = np.maximum(nmax, pad[2 + dy: 2 + dy + h, 2 + dx: 2 + dx + w])
    return (x - nmax) > k * white


def fix_hot_pixels(x: np.ndarray, white: float):
    m = hot_pixel_mask(x, white)
    if m.any():
        pad = np.pad(x, 2, mode="reflect")
        h, w = x.shape
        stack = np.stack([pad[2 + dy: 2 + dy + h, 2 + dx: 2 + dx + w]
                          for dy in (-2, 0, 2) for dx in (-2, 0, 2) if not (dy == 0 and dx == 0)])
        med = np.median(stack, axis=0)
        x = np.where(m, med, x)
    return x, int(m.sum())


# Malvar-He-Cutler 5x5 kernels (/8). Reference: Malvar, He, Cutler, ICASSP 2004.
_G_AT_RB = np.array([[0, 0, -1, 0, 0], [0, 0, 2, 0, 0], [-1, 2, 4, 2, -1], [0, 0, 2, 0, 0], [0, 0, -1, 0, 0]], np.float32) / 8
_RB_AT_G_ROW = np.array([[0, 0, .5, 0, 0], [0, -1, 0, -1, 0], [-1, 4, 5, 4, -1], [0, -1, 0, -1, 0], [0, 0, .5, 0, 0]], np.float32) / 8
_RB_AT_G_COL = _RB_AT_G_ROW.T
_RB_AT_BR = np.array([[0, 0, -1.5, 0, 0], [0, 2, 0, 2, 0], [-1.5, 0, 6, 0, -1.5], [0, 2, 0, 2, 0], [0, 0, -1.5, 0, 0]], np.float32) / 8


def demosaic_mhc(x: np.ndarray, cfa: np.ndarray) -> np.ndarray:
    """Malvar-He-Cutler on FP32 signed data. Returns (H, W, 3) camera RGB (unity WB)."""
    h, w = x.shape
    cv = lambda k: ndimage.convolve(x, k, mode="reflect")
    g_rb, rb_gr, rb_gc, rb_br = cv(_G_AT_RB), cv(_RB_AT_G_ROW), cv(_RB_AT_G_COL), cv(_RB_AT_BR)
    colour = np.tile(cfa, (h // 2, w // 2))
    rr, cc = np.mgrid[0:h, 0:w]
    out = np.zeros((h, w, 3), np.float32)
    isR, isB, isG = colour == 0, colour == 2, colour == 1
    # row neighbours of a G site are R when the G's row also holds R
    g_in_r_row = isG & np.where(cc % 2 == 0, np.roll(colour, -1, axis=1) == 0, np.roll(colour, 1, axis=1) == 0)
    g_in_b_row = isG & ~g_in_r_row
    # G plane
    out[..., 1] = np.where(isG, x, g_rb)
    # R plane
    out[..., 0] = np.where(isR, x, np.where(g_in_r_row, rb_gr, np.where(g_in_b_row, rb_gc, rb_br)))
    # B plane
    out[..., 2] = np.where(isB, x, np.where(g_in_b_row, rb_gr, np.where(g_in_r_row, rb_gc, rb_br)))
    return out
