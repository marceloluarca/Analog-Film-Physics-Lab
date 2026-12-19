# Analog Film Physics Lab

Physically based analog-film emulation for phone RAW photos. The goal is a single Vulkan 1.1 compute engine on Android, first on a **Google Pixel 6a** and then on a **Motorola Moto G 5G (2023)**. It is checked against a Python reference pipeline that runs on a Colab GPU. Film effects are modelled in physical units (halation in mm of film, grain in µm) rather than as a look-up-table filter.

> **Status: early research / planning.** Only the first milestone prototype (M1: RAW ingest and colour) exists. There is no film model, grain, or Android code yet.

## What exists today

| Area | State |
| :--- | :--- |
| Project plan | v3.1 in [`docs/plans/`](docs/plans/analog_film_physics_lab_plan_3.txt) (v1 and v2 kept for history) |
| M1 prototype (`filmlab/`) | DNG metadata, per-site fractional black level, GainMap lens shading, FP32 Malvar–He–Cutler demosaic, DNG-spec ForwardMatrix → linear Rec.2020, gamut compression, lens warp. Validated only on two Pixel 6a daylight DNGs |
| Halation (`filmlab/halation.py`, M2 in progress) | Linear, energy-normalised, no threshold, radii in mm of film. Mip-pyramid version (the one the phone will run) plus a full-resolution FFT reference. Parameters are **placeholders** until a film stock is chosen (D5) |
| Sensitometry (`filmlab/sensitometry.py`, `stocks.py`, `pipeline.py`) | Layer exposure matrix, parametric H&D curves baked into 4096-entry LUTs, dye cross-talk in density space, scan inversion with 18% gray neutralisation, sRGB output. Run with `scripts/run_m2_film.py`. The H&D curves, layer matrices and (800T only) dye cross-talk are **fitted to the Kodak datasheets** (E-4050 for Portra 400, H-1-5219t for Vision3 500T, which is what CineStill 800T is without its remjet layer): `scripts/digitize_kodak.py` reads the vector plots into `data/kodak_digitized.json`, `scripts/fit_stocks.py` fits `filmlab/fitted_stocks.json`. Fit error is ≤ 0.019 density. **Halation and grain parameters are still placeholders**: the datasheets don't cover them |
| Grain | Planned (M3); the deterministic chain treats it as identity |
| Android / Vulkan engine | Planned (M4 onward) |

Decisions and open questions are tracked in [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Plan in one paragraph

Three reference tiers: `kjerk/silvergrain` is only a statistical oracle for grain; our own `filmlab` package is the golden reference and runs the exact algorithms the phone runs (same mip-pyramid halation, same integer-only PRNG, LUT-based curves); the Vulkan engine is the target. All parameters live in one versioned Film Stock Profile. Pipeline order: linear ingest → layer exposure → halation (linear, no threshold) → negative H&D → per-layer grain → dye cross-talk → print/scan → display transform. Read the full plan for the physics, memory budgets, verification gates, milestones and risks.

## Run the M1 prototype

Requires Python ≥ 3.12 and [`uv`](https://docs.astral.sh/uv/). From the repo root:

```powershell
uv run --with pytest --with-editable . pytest -q
uv run --with-editable . python scripts/run_m1.py out path\to\file.dng
```

`scripts/run_m2.py out file.dng` runs the same ingest, then halation with both the mip and the physical reference, prints their agreement, and saves a before / after / difference crop.

`run_m1.py` writes a preview JPEG and a half-resolution FP16 `.npy` of the linear Rec.2020 result into `out/`, and prints a validation report (clipping, negative values, NaN count, applied lens-shading gain, timings).

## Data

DNG files and generated reference images are **not** stored in git (see `.gitignore`); they live in a private Google Drive folder. To reproduce results you need your own RAW captures. Pixel 6a captures from Google Camera are 16:9 HDR+ merged DNGs, so set the camera to 4:3 for the full 12 MP. The plan's §4.1 lists the capture scenes (daylight, night lights, skin tones, colour chart, flat field).

## Halation design result (M2)

Mip pyramid vs. full-resolution reference, 36 mm virtual frame at 112 px/mm, PSF σ = 0.1 / 0.3 / 1.0 mm. Each Gaussian runs at the coarsest level where its σ, in that level's own pixels, is still ≥ 6 px, but never finer than level 1 (half resolution; levels 1, 2, 4). Error against the exact FFT reference: ≤ 0.04% of peak on extended sources, ≈ 0.26% on foliage-like speckle, 3.7% on an isolated 1 px impulse (plan gate: ≤ 5%). Starting at full resolution (`min_level=0`) cuts the impulse error to 0.18% but costs a ~110-tap blur on every full-resolution pixel, which is too heavy for the Moto's GPU, so it is optional. The original plan rule (σ ≥ 1.5 px) gave up to 9% of peak near sources. Total added energy matches the reference to 0.01%. See D10 in [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Known limitations of the M1 and M2 prototypes

- Halation strength (`k`), source weights and PSF are placeholders, not fitted to a real film stock (target stocks: Portra 400-class and CineStill 800T-class, decision D5).
- The device table in `filmlab/devices.py` only knows the Pixel 6a; for other cameras px/mm falls back to the delivered width with a warning. Add the Moto's profile once its DNG has been inspected.
- The warp's centre uses `(w-1)` rather than `w`, which may shift the correction by about half a pixel at the edges; not yet checked against the DNG spec.
- Clipped highlights are not yet extrapolated (the plan's β heuristic is not implemented). The daylight samples have almost none, so this needs the night scenes.
- Daylight scenes are not a good test of the look: halation mainly shows up as a faint red lift in shadows next to bright sky.

- The hot-pixel detector is report-only; on foliage it flags real detail, so nothing is replaced yet.
- Absolute colour accuracy and the lens-warp direction have not been checked against a ColorChecker or the DNG spec's reference.
- Timings are for a desktop numpy run and say nothing about phone performance.

## License

[MIT](LICENSE). Third-party code (`kjerk/silvergrain`, the Newson et al. reference code, LibRaw) has its own licenses and is reviewed before anything is ported; see [`docs/DECISIONS.md`](docs/DECISIONS.md).
