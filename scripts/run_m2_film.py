"""M2 full deterministic chain on DNGs: ingest/colour -> halation -> H&D -> scan -> sRGB, for each stock.
usage: python run_m2_film.py OUTDIR file.dng [file.dng ...]   (stock profiles are PLACEHOLDERS, see filmlab/stocks.py)"""
import io, os, sys, time, contextlib
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import run_m1
from filmlab import dng, devices, pipeline, stocks


def run(path, outdir):
    name = os.path.basename(path).split(".")[0]
    info = dng.read_dng(path)
    with contextlib.redirect_stdout(io.StringIO()):
        rec = run_m1.run(path, outdir)
    aaw = devices.active_array_width_px(info)
    print(f"\n=== {name}: {rec.shape[1]}x{rec.shape[0]}, sensor width {aaw} px")
    os.makedirs(outdir, exist_ok=True)
    for key, st in stocks.STOCKS.items():
        t = time.time()
        out, stages = pipeline.develop(rec, aaw, st, return_stages=True)
        dt = time.time() - t
        D = stages["density"]
        print(f"  {key}: {dt:.1f}s | density above fog min/max per layer "
              f"{[round(float(D[..., c].min()), 2) for c in range(3)]} / {[round(float(D[..., c].max()), 2) for c in range(3)]} "
              f"| positive max {stages['positive'].max():.3f} | NaN/Inf {int((~np.isfinite(out)).sum())} "
              f"| display mean {out.mean():.3f}")
        im = Image.fromarray((out * 255 + 0.5).astype(np.uint8))
        im.thumbnail((1600, 1600))
        im.save(os.path.join(outdir, f"{name}_m2_{key}.jpg"), quality=92)


if __name__ == "__main__":
    for p in sys.argv[2:]:
        run(p, sys.argv[1])
