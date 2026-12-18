"""M2 (halation only) on a DNG: M1 ingest/colour -> halation (mip + physical reference) -> report + preview crops.
usage: python run_m2.py OUTDIR file.dng [file.dng ...]"""
import io, os, sys, time, contextlib
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import run_m1
from filmlab import color, halation as hl, dng, devices


def to_srgb8(lin2020, ev=0.0):
    xyz = lin2020 @ color.REC2020_TO_XYZ.T.astype(np.float32)
    s = np.clip(xyz @ color.XYZ_TO_SRGB.T.astype(np.float32) * 2 ** ev, 0, 1)
    s = np.where(s <= 0.0031308, 12.92 * s, 1.055 * np.power(s, 1 / 2.4) - 0.055)
    return (s * 255 + 0.5).astype(np.uint8)


def best_crop(L_before, added, size=700, stride=350):
    """Window where halation changes the red channel most, relative to the local red level."""
    H, W = added.shape
    best, pos = -1, (0, 0)
    for y in range(0, H - size + 1, stride):
        for x in range(0, W - size + 1, stride):
            sc = added[y:y + size, x:x + size].mean() / (L_before[y:y + size, x:x + size].mean() + 1e-4)
            if sc > best:
                best, pos = sc, (y, x)
    return pos


def run(path, outdir, profile=hl.DEFAULT_PROFILE):
    name = os.path.basename(path).split(".")[0]
    info = dng.read_dng(path)
    with contextlib.redirect_stdout(io.StringIO()):           # silence the M1 report
        rec = run_m1.run(path, outdir)
    # NB: run_m1 rotates for display; halation is isotropic so rotation does not matter for the physics
    aaw = devices.active_array_width_px(info)                 # full sensor width, not the delivered (maybe cropped) width
    ppm = hl.px_per_mm(aaw)
    print(f"\n=== {name}: {rec.shape[1]}x{rec.shape[0]} px delivered, sensor width {aaw} px -> {ppm:.1f} px/mm  "
          f"(1 px = {1000/ppm:.2f} um on the 36 mm virtual frame)")
    sig = [s * ppm for s in profile.sigmas_mm]
    print(f"  PSF sigmas = {profile.sigmas_mm} mm = {[round(s, 1) for s in sig]} px, weights = {profile.weights}, k = {profile.k}")

    t = time.time()
    out_m, Hm = hl.apply_halation(rec, aaw, profile, "mip", return_map=True)
    t_mip = time.time() - t
    t = time.time()
    out_p, Hp = hl.apply_halation(rec, aaw, profile, "physical", return_map=True)
    t_phys = time.time() - t

    S = hl.source(rec, profile)
    added_r = Hm * profile.k[0]
    print(f"  source S: mean = {S.mean():.4f}, max = {S.max():.3f}; added red: mean = {added_r.mean():.5f} "
          f"({added_r.mean() / rec[..., 0].mean() * 100:.2f}% of mean red), max = {added_r.max():.4f}")
    # energy: total added = k * sum(H); H integrates to sum(S) minus the part scattered outside the frame
    print(f"  energy: sum(H)/sum(S) = {Hm.sum() / S.sum():.4f} (mip) vs {Hp.sum() / S.sum():.4f} (physical); "
          f"<1.0 because light scattered past the frame edge is lost in both")
    e_h = np.abs(Hm - Hp)
    rel = e_h / np.maximum(Hp, 1e-9)
    # photographic error proxy: stops of difference in the final red channel, mip vs physical
    stops = np.abs(np.log2(out_m[..., 0] / out_p[..., 0]))
    print(f"  mip vs physical: max|dH|/max(H) = {e_h.max() / Hp.max() * 100:.4f}%, P99 rel = {np.percentile(rel, 99) * 100:.3f}%")
    print(f"  final red channel difference (stops): P99 = {np.percentile(stops, 99):.5f}, max = {stops.max():.5f}  (visible threshold ~0.02-0.05)")
    print(f"  NaN/Inf in output = {int((~np.isfinite(out_m)).sum())} | min = {out_m.min():.3e}")
    print(f"  time (numpy, desktop): mip {t_mip:.1f}s, physical FFT {t_phys:.1f}s")

    # preview crop: before | after | (after - before) x 16
    y, x = best_crop(rec[..., 0], added_r)
    sz = 700
    b, a = rec[y:y + sz, x:x + sz], out_m[y:y + sz, x:x + sz]
    ev = -0.3 if rec.max() > 2 else 0.0
    tiles = [to_srgb8(b, ev), to_srgb8(a, ev), to_srgb8(np.clip((a - b) * 16, 0, None), 0)]
    os.makedirs(outdir, exist_ok=True)
    Image.fromarray(np.concatenate(tiles, axis=1)).save(os.path.join(outdir, f"{name}_m2_halation_crop.jpg"), quality=92)
    print(f"  crop at (y={y}, x={x}) {sz}x{sz} px saved: before | after | difference x16")
    # same crop with an exaggerated profile (k x4) to make the spatial character visible
    strong = hl.HalationProfile(source_weights=profile.source_weights, k=tuple(4 * v for v in profile.k),
                                sigmas_mm=profile.sigmas_mm, weights=profile.weights)
    a4 = out_m[y:y + sz, x:x + sz] + (Hm[y:y + sz, x:x + sz, None] * (np.asarray(strong.k, np.float32) - np.asarray(profile.k, np.float32)))
    Image.fromarray(np.concatenate([to_srgb8(b, ev), to_srgb8(a4, ev)], axis=1)).save(
        os.path.join(outdir, f"{name}_m2_halation_crop_k4.jpg"), quality=92)
    return out_m


if __name__ == "__main__":
    for p in sys.argv[2:]:
        run(p, sys.argv[1])
