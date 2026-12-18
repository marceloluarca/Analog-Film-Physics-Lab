"""M1 prototype driver: DNG -> linear Rec.2020 float image + validation report.
usage: python run_m1.py OUTDIR file1.dng [file2.dng ...]"""
import sys, os, time
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from filmlab import dng, ingest, color


def srgb_preview(lin2020, path, ev=0.0, maxside=1400):
    xyz = lin2020 @ color.REC2020_TO_XYZ.T.astype(np.float32)
    s = np.clip(xyz @ color.XYZ_TO_SRGB.T.astype(np.float32) * 2 ** ev, 0, 1)
    s = np.where(s <= 0.0031308, 12.92 * s, 1.055 * np.power(s, 1 / 2.4) - 0.055)
    im = Image.fromarray((s * 255 + 0.5).astype(np.uint8))
    im.thumbnail((maxside, maxside))
    im.save(path, quality=90)


def region_mean(a, frac_y, frac_x, size=0.06):
    h, w = a.shape[:2]
    y, x = int(frac_y * h), int(frac_x * w)
    hh, ww = max(int(size * h), 2), max(int(size * w), 2)
    return a[max(y - hh, 0): y + hh, max(x - ww, 0): x + ww].reshape(-1, *a.shape[2:]).mean(0)


def run(path, outdir):
    name = os.path.basename(path).split(".")[0]
    t = {}
    tic = time.time()
    info = dng.read_dng(path)
    cfa_u16 = dng.read_cfa(path)
    t["decode"] = time.time() - tic
    print(f"\n=== {name}  {info.width}x{info.height}  pattern={info.cfa_pattern.tolist()} "
          f"black={np.round(info.black_level, 2).tolist()} white={info.white_level:.0f}")

    tic = time.time()
    cmask = ingest.clip_mask(cfa_u16, info)                      # before gain
    x_bl = ingest.black_subtract(cfa_u16, info)
    neg_frac = float((x_bl < 0).mean())
    x_gm = ingest.apply_gain_maps(x_bl, info)
    # Hot-pixel detector is REPORT-ONLY: on foliage it flags real detail (see M1 notes); needs a dark frame.
    n_hot = int(ingest.hot_pixel_mask(x_gm, info.white_level).sum())
    x_norm = x_gm / np.float32(info.white_level - info.black_level.mean())
    t["cfa_prep"] = time.time() - tic

    tic = time.time()
    cam = ingest.demosaic_mhc(x_norm, info.cfa_pattern)
    t["demosaic"] = time.time() - tic
    # Same pipeline but WITHOUT gain map, for the vignetting comparison
    cam_nogm = ingest.demosaic_mhc(x_bl / np.float32(info.white_level - info.black_level.mean()), info.cfa_pattern)

    tic = time.time()
    rec, cct, m = color.camera_to_rec2020(cam, info)
    rec_nogm, _, _ = color.camera_to_rec2020(cam_nogm, info)
    neg_before = float((rec < 0).any(-1).mean())
    nonfinite = int((~np.isfinite(rec)).sum())
    rec = color.gamut_compress(rec)
    t["color"] = time.time() - tic

    tic = time.time()
    if info.warp is not None:
        rec = color.warp_rectilinear(rec, info.warp)
        rec_nogm = color.warp_rectilinear(rec_nogm, info.warp)
    ox, oy = info.default_crop_origin
    cw, ch = info.default_crop_size
    rec = rec[oy: oy + ch, ox: ox + cw]
    rec_nogm = rec_nogm[oy: oy + ch, ox: ox + cw]
    # positive floor AFTER the cubic warp (its overshoot can go below zero)
    rec = np.maximum(rec, color.FLOOR)
    rec_nogm = np.maximum(rec_nogm, color.FLOOR)
    # EXIF orientation 6 = rotate 90 deg clockwise for display
    k = {1: 0, 6: -1, 8: 1, 3: 2}.get(info.orientation, 0)
    if k:
        rec, rec_nogm = np.rot90(rec, k), np.rot90(rec_nogm, k)
    t["warp+crop"] = time.time() - tic

    # ---- validation ----
    lum = rec @ np.array([0.2627, 0.6780, 0.0593], np.float32)
    lum_n = rec_nogm @ np.array([0.2627, 0.6780, 0.0593], np.float32)
    # applied gain per region (raw CFA, pixels well above black so the ratio is stable)
    valid = x_bl > 200
    g_ratio = np.where(valid, x_gm / np.where(valid, x_bl, 1), np.nan)
    H, W = g_ratio.shape
    def gmean(fy, fx, s=0.04):
        y, x = int(fy * H), int(fx * W)
        win = g_ratio[max(y - int(s * H), 0): y + int(s * H), max(x - int(s * W), 0): x + int(s * W)]
        return np.nanmean(win) if np.isfinite(win).any() else float("nan")   # dark corner: no valid pixels
    print(f"  CCT = {cct:.0f} K | baseline exposure {info.baseline_exposure:+.2f} EV | hot-pixel candidates (not fixed) = {n_hot}")
    print(f"  samples below black (pre-clamp) = {neg_frac*100:.3f}% | clipped 2x2 cells = {cmask.mean()*100:.4f}%")
    print(f"  pixels with a negative Rec.2020 channel before gamut compression = {neg_before*100:.4f}%")
    print(f"  NaN/Inf after matrix = {nonfinite} | after compression: min = {rec.min():.3e}, NaN = {int(np.isnan(rec).sum())}")
    print(f"  float range of output: max = {rec.max():.3f}, 99.99 pct = {np.percentile(lum, 99.99):.3f}")
    print(f"  applied GainMap gain: centre = {gmean(0.5, 0.5):.3f}, corners (TL,TR,BL,BR) = "
          f"{[round(float(gmean(a, b)), 2) for a, b in ((0.02, 0.02), (0.02, 0.98), (0.98, 0.02), (0.98, 0.98))]}")
    print("  timings (s): " + ", ".join(f"{k}={v:.1f}" for k, v in t.items()))
    os.makedirs(outdir, exist_ok=True)
    srgb_preview(rec, os.path.join(outdir, f"{name}_m1_rec2020_to_srgb.jpg"))
    srgb_preview(rec_nogm, os.path.join(outdir, f"{name}_m1_NOGAINMAP.jpg"))
    np.save(os.path.join(outdir, f"{name}_m1_linear_rec2020_half.npy"), rec[::2, ::2].astype(np.float16))
    return rec


if __name__ == "__main__":
    for p in sys.argv[2:]:
        run(p, sys.argv[1])
