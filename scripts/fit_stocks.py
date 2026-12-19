"""Fit the Film Stock Profiles to the digitized Kodak datasheet data (data/kodak_digitized.json).
usage: uv run python scripts/fit_stocks.py [data/kodak_digitized.json] [filmlab/fitted_stocks.json]

What is fitted, per stock:
  gray anchor   Portra 400: logE where Status M red density = 0.82 (middle of the 0.77-0.87 sheet value for a normally
                exposed KODAK Gray Card). 500T: camera-stop axis, stop 0 (18% gray).
  layer matrix  integral of each layer's spectral sensitivity over Gaussian-line models of the Rec.2020 primaries
                (467/532/630 nm, FWHM 40 nm), rows normalised to sum 1 (neutral stays neutral; the scan stage
                neutralises the illuminant, so the tungsten balance of 500T is not baked into the matrix).
  cross-talk A  500T only: A[i][j] = dye_j(lambda_i) / dye_j(lambda_j) at the Status M channel wavelengths
                (440 / 545 / 645 nm, point sampled). Portra's sheet only gives the midscale-neutral dye curve, so A = I.
  H&D curves    the Status M curves (density above fog) are A @ d_pure; d_pure = A^-1 @ D is fitted per layer with
                a soft toe + straight line + soft shoulder. dr and ks are NOT constrained by the sheet (the plotted
                curves end on the straight line); they are fixed so the shoulder starts above the plotted range.
NOT fitted (still placeholders): halation (k, sigma, weights), grain.
"""
import json, sys
import numpy as np
from scipy.optimize import least_squares

HERE = __file__.rsplit("scripts", 1)[0]
SRC = sys.argv[1] if len(sys.argv) > 1 else HERE + "data/kodak_digitized.json"
DST = sys.argv[2] if len(sys.argv) > 2 else HERE + "filmlab/fitted_stocks.json"
MID = 0.18
LAYER_TO_CH = {"cyan": 0, "magenta": 1, "yellow": 2}      # R, G, B channel <-> layer / dye
PRIMARIES_NM = (630.0, 532.0, 467.0)                       # Rec.2020 R, G, B
STATUS_M_NM = (645.0, 545.0, 440.0)                        # approximate Status M R, G, B band centres


def curve_density(x, gamma, x_t, kt, dr, ks):
    y = gamma * (x - x_t)
    lo = kt * np.logaddexp(0.0, y / kt)
    return dr - ks * np.logaddexp(0.0, (dr - lo) / ks)


def layer_matrix(spec, fwhm):
    lam = np.arange(350.0, 751.0)
    S = np.zeros((3, lam.size))
    for name, c in LAYER_TO_CH.items():
        a = np.array(spec[name])
        inside = (lam >= a[0, 0]) & (lam <= a[-1, 0])
        S[c, inside] = 10 ** np.interp(lam[inside], a[:, 0], a[:, 1])
    M = np.zeros((3, 3))
    for p, mu in enumerate(PRIMARIES_NM):
        g = np.exp(-0.5 * ((lam - mu) / (fwhm / 2.355)) ** 2) if fwhm > 0 else (np.abs(lam - mu) < 0.5).astype(float)
        g /= g.sum()
        M[:, p] = S @ g
    return M / M.sum(axis=1, keepdims=True)


def dye_matrix(dyes):
    A = np.eye(3)
    for name, j in LAYER_TO_CH.items():
        a = np.array(dyes[name])
        own = np.interp(STATUS_M_NM[j], a[:, 0], a[:, 1])
        for i in range(3):
            A[i, j] = np.interp(STATUS_M_NM[i], a[:, 0], a[:, 1]) / own
    return A


def fit_stock(name, s, gray_logE, A):
    hd = {c: np.array(s["hd"][c]) for c in "RGB"}
    x = np.linspace(max(a[0, 0] for a in hd.values()), min(a[-1, 0] for a in hd.values()), 200)
    D = np.stack([np.interp(x, hd[c][:, 0], hd[c][:, 1]) for c in "RGB"], axis=1)
    dmin = D[:6].mean(axis=0)                                 # flat toe: base + fog
    d_pure = (D - dmin) @ np.linalg.inv(A).T
    x_model = x - gray_logE + np.log10(MID)                   # model coordinates: 18% gray -> log10(0.18)
    curves, resid = [], []
    for c, ch in enumerate("RGB"):
        sel = d_pure[:, c]
        top = sel > 0.5 * sel.max()
        slope0 = np.polyfit(x_model[top], sel[top], 1)
        # shoulder present in the data? compare the slope over the last 0.4 log with the slope over the upper-middle range
        tail = x_model > x_model[-1] - 0.4
        mid = (x_model > x_model[-1] - 1.6) & (x_model <= x_model[-1] - 0.6)
        has_shoulder = np.polyfit(x_model[tail], sel[tail], 1)[0] < 0.8 * np.polyfit(x_model[mid], sel[mid], 1)[0]
        dr0, ks0 = float(sel.max()) + 1.5, 0.35               # no shoulder in the plot: assume one starting above the range
        p0 = [slope0[0], -slope0[1] / slope0[0], 0.2]
        lo, hi = [0.2, -6, 0.03], [1.5, 0, 1.0]
        if has_shoulder:
            p0 += [float(sel.max()) + 0.5, 0.3]
            lo += [float(sel.max()) + 0.05, 0.08]
            hi += [float(sel.max()) + 3.0, 1.0]
            f = lambda p: curve_density(x_model, p[0], p[1], p[2], p[3], p[4]) - sel
        else:
            f = lambda p: curve_density(x_model, p[0], p[1], p[2], dr0, ks0) - sel
        r = least_squares(f, p0, bounds=(lo, hi))
        gamma, x_t, kt = r.x[:3]
        dr, ks = (float(r.x[3]), float(r.x[4])) if has_shoulder else (dr0, ks0)
        curves.append({"gamma": float(gamma), "dmin": 0.0, "dr": dr, "x_t": float(x_t), "kt": float(kt), "ks": ks,
                       "shoulder_fitted": bool(has_shoulder)})
    # residual in the quantity the sheet actually plots: Status M density above fog = A @ d_pure
    model = np.stack([curve_density(x_model, cv["gamma"], cv["x_t"], cv["kt"], cv["dr"], cv["ks"]) for cv in curves], axis=1) @ A.T
    err = model - (D - dmin)
    return curves, dmin, err, x_model


def main():
    data = json.load(open(SRC, encoding="utf-8"))
    out = {"_provenance": data["_sources"], "_fwhm_nm_primaries": 40.0}
    # ---- gray anchors
    pr = np.array(data["portra400"]["hd"]["R"])
    gray_p = float(np.interp(0.82, pr[:, 1], pr[:, 0]))
    gray_v = float(data["vision3_500t"]["gray_logE"])
    stocks = {
        "portra400": (data["portra400"], gray_p, np.eye(3)),
        "cinestill800t": (data["vision3_500t"], gray_v, dye_matrix(data["vision3_500t"]["dyes"])),
    }
    for key, (s, gray, A) in stocks.items():
        curves, dmin, err, xm = fit_stock(key, s, gray, A)
        M = layer_matrix(s["spectral_sensitivity"], 40.0)
        sens = {f: layer_matrix(s["spectral_sensitivity"], f) for f in (0.0, 20.0, 60.0)}
        spread = max(float(np.abs(sens[f] - M).max()) for f in sens)
        # lowest points: only fit-quality where the film is in its useful range (above toe floor)
        rms = np.sqrt((err ** 2).mean(axis=0))
        print(f"\n== {key}: gray anchor logE {gray:.3f} (fit coordinates shift {np.log10(MID) - gray:+.3f})")
        print("  base+fog density R/G/B:", np.round(dmin, 3).tolist())
        print("  cross-talk A:\n", np.round(A, 3))
        print("  layer matrix (rows layer R,G,B; cols Rec.2020 R,G,B):\n", np.round(M, 3))
        print(f"  layer-matrix sensitivity to primary width (FWHM 0/20/60 vs 40 nm): max |delta| = {spread:.3f}")
        for ch, cv, r, e in zip("RGB", curves, rms, err.T):
            print(f"  {ch}: gamma {cv['gamma']:.3f} x_t {cv['x_t']:.3f} kt {cv['kt']:.3f} dr {cv['dr']:.2f} ks {cv['ks']:.2f} ({'shoulder fitted' if cv['shoulder_fitted'] else 'shoulder assumed'}) | fit RMS {r:.4f}, max |err| {np.abs(e).max():.4f} density")
        out[key] = {"gray_logE_datasheet": gray, "base_density": dmin.tolist(), "layer_matrix": M.tolist(),
                    "crosstalk": A.tolist(), "curves": curves,
                    "fit_rms_density": rms.tolist(), "fit_max_density": np.abs(err).max(axis=0).tolist(),
                    "layer_matrix_width_sensitivity": spread}
    with open(DST, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("\nwrote", DST)


if __name__ == "__main__":
    main()
