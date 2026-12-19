"""Digitize the vector plots in the Kodak datasheets into data/kodak_digitized.json.

usage (PDFs are NOT in the repo; pass local copies):
  uv run --with pymupdf python -I -X utf8 scripts/digitize_kodak.py E4050.pdf H-1-5219t.pdf data/kodak_digitized.json

Sources: KODAK PROFESSIONAL PORTRA 400 Film, Publication E-4050 (Jan 2025), page 4;
         KODAK VISION3 500T Color Negative Film 5219/7219, Publication H-1-5219t (Jul 2015), pages 4 and 5.
The plots are vector paths, so values are read from path coordinates, not from pixels. Axis calibrations below were
taken from tick marks and tick labels in the PDFs and are asserted against drawing extents.
"""
import json, sys
import numpy as np
import pymupdf


def poly(d, per_bezier=8):
    pts = []
    for it in d["items"]:
        if it[0] == "l":
            seg = [(it[1].x, it[1].y), (it[2].x, it[2].y)]
        elif it[0] == "c":
            p = np.array([[q.x, q.y] for q in it[1:5]])
            t = np.linspace(0, 1, per_bezier + 1)[:, None]
            seg = ((1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t ** 2 * p[2] + t ** 3 * p[3]).tolist()
        else:
            continue
        for q in seg:
            if not pts or (abs(pts[-1][0] - q[0]) > 1e-6 or abs(pts[-1][1] - q[1]) > 1e-6):
                pts.append(tuple(q))
    return np.array(pts)


def convert(pts, fx, fy):
    return np.stack([fx(pts[:, 0]), fy(pts[:, 1])], axis=1)


def thin(a, n=60):
    """Resample a monotone-in-x curve to n evenly spaced x values (linear interpolation)."""
    a = a[np.argsort(a[:, 0], kind="stable")]
    x = np.linspace(a[0, 0], a[-1, 0], n)
    return np.stack([x, np.interp(x, a[:, 0], a[:, 1])], axis=1)


def out(a, nd=4):
    return [[round(float(u), nd), round(float(v), nd)] for u, v in a]


def drawing(page, idx, rect_expect, tol=1.5):
    d = page.get_drawings()[idx]
    r = d["rect"]
    assert all(abs(a - b) < tol for a, b in zip((r.x0, r.y0, r.x1, r.y1), rect_expect)), (idx, r, rect_expect)
    return d


def main(portra_pdf, v3_pdf, dst):
    res = {"_sources": {
        "portra400": "KODAK PROFESSIONAL PORTRA 400 Film, Kodak Publication E-4050, Jan 2025, p.4 (curves) and p.3 (gray card density)",
        "vision3_500t": "KODAK VISION3 500T Color Negative Film 5219/7219/SO-219, Kodak Publication H-1-5219t, Jul 2015, pp.4-5"},
        "_note": "Digitized from vector paths; x calibration of the 500T H&D plot is linear between the panel edges (-4..+1 log lux-s), "
                 "its printed tick marks are irregular by up to ~0.05 log."}

    # ---------------- Portra 400
    p = pymupdf.open(portra_pdf)[3]
    fx = lambda x: (x - 228.7) / 36.9                        # log exposure (lux-s): ticks at 118.0(-3) .. 228.7(0)
    fy = lambda y: (287.4 - y) / 46.1                         # density: 0 at 287.4, 1.0 at 241.3, 3.0 at 149.0
    hd = {}
    for ch, idx, rect in (("B", 34, (101.8, 146.7, 249.4, 247.4)), ("G", 35, (101.8, 173.9, 249.4, 257.6)), ("R", 36, (101.8, 194.4, 249.4, 277.3))):
        hd[ch] = out(thin(convert(poly(drawing(p, idx, rect)), fx, fy), 50))
    spec = {}
    fx = lambda x: 250 + (x - 76.2) / 0.4008                  # wavelength nm: 250 at left edge, 750 at 276.7
    fy = lambda y: (494.6 - y) / 37.875                       # log sensitivity: 0 at 494.6, 4.0 at 343.1
    for name, idx, rect in (("yellow", 52, (128.3, 395.4, 184.5, 484.0)), ("cyan", 53, (172.5, 395.4, 248.6, 480.1)), ("magenta", 54, (132.3, 398.4, 216.5, 469.4))):
        spec[name] = out(thin(convert(poly(drawing(p, idx, rect)), fx, fy), 60), 3)
    res["portra400"] = {"hd": hd, "spectral_sensitivity": spec, "reference": "Daylight, Status M, 1/50 s",
                        "log_h_ref": -1.44, "gray_card_red_density_range": [0.77, 0.87]}

    # ---------------- Vision3 500T
    doc = pymupdf.open(v3_pdf)
    p = doc[3]
    fx = lambda x: -4.0 + (x - 353.6) / (538.2 - 353.6) * 5.0  # log exposure: panel edges are -4.0 and +1.0
    fy = lambda y: (306.8 - y) / 61.5                         # density: 0 at 306.8, 1.0 at 245.3, 2.0 at 183.8
    hd = {}
    for ch, idx, rect in (("G", 93, (353.6, 149.2, 538.2, 270.8)), ("B", 94, (353.6, 138.0, 538.2, 255.1)), ("R", 95, (353.6, 192.3, 538.2, 295.1))):
        hd[ch] = out(thin(convert(poly(drawing(p, idx, rect)), fx, fy), 50))
    gray_logE = -4.0 + (445.9 - 353.6) / (538.2 - 353.6) * 5.0   # camera-stop axis, stop 0 (18% gray) at x = 445.9
    spec = {}
    fx = lambda x: 250 + (x - 352.7) / 0.4008
    fy = lambda y: (669.8 - y) / 37.875
    for name, idx, rect in (("yellow", 110, (400.8, 548.6, 464.9, 644.1)), ("magenta", 111, (432.8, 564.1, 493.0, 641.7)), ("cyan", 112, (456.9, 576.7, 525.1, 646.7))):
        spec[name] = out(thin(convert(poly(drawing(p, idx, rect)), fx, fy), 60), 3)
    p5 = doc[4]
    fx = lambda x: 400 + (x - 81.6) / 0.4608
    fy = lambda y: (321.5 - y) / 92.3
    dyes = {}
    for name, idx in (("midscale_neutral", 31), ("minimum_density", 32)):
        d = p5.get_drawings()[idx]
        dyes[name] = out(thin(convert(poly(d), fx, fy), 80), 3)
    # the three peak-normalised dye curves: #28/#29/#30, identified by the wavelength of their maximum
    cands = {}
    for idx in (28, 29, 30):
        a = convert(poly(p5.get_drawings()[idx]), fx, fy)
        cands[idx] = (float(a[np.argmax(a[:, 1]), 0]), a)
    order = sorted(cands, key=lambda i: cands[i][0])           # yellow (~450 nm) < magenta (~540) < cyan (~680)
    for name, idx in zip(("yellow", "magenta", "cyan"), order):
        dyes[name] = out(thin(cands[idx][1], 80), 3)
        print(f"dye {name}: peak at {cands[idx][0]:.0f} nm (drawing #{idx})")
    res["vision3_500t"] = {"hd": hd, "spectral_sensitivity": spec, "dyes": dyes, "gray_logE": round(gray_logE, 3),
                           "reference": "3200K tungsten 1/50 s, ECN-2, ECN-2 densitometry"}
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("wrote", dst)


if __name__ == "__main__":
    main(*sys.argv[1:4])
