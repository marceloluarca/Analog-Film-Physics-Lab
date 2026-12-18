# Analog Film Physics Lab

Physically based analog-film emulation for phone RAW photos. The goal is a single Vulkan 1.1 compute engine on Android, first on a **Google Pixel 6a** and then on a **Motorola Moto G 5G (2023)**. It is checked against a Python reference pipeline that runs on a Colab GPU. Film effects are modelled in physical units (halation in mm of film, grain in µm) rather than as a look-up-table filter.

> **Status: early research / planning.** Only the first milestone prototype (M1: RAW ingest and colour) exists. There is no film model, grain, or Android code yet.

## What exists today

| Area | State |
| :--- | :--- |
| Project plan | v3.1 in [`docs/plans/`](docs/plans/analog_film_physics_lab_plan_3.txt) (v1 and v2 kept for history) |
| M1 prototype (`filmlab/`) | DNG metadata, per-site fractional black level, GainMap lens shading, FP32 Malvar–He–Cutler demosaic, DNG-spec ForwardMatrix → linear Rec.2020, gamut compression, lens warp. Validated only on two Pixel 6a daylight DNGs |
| Film model (halation, H&D curves, grain) | Planned (M2, M3) |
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

`run_m1.py` writes a preview JPEG and a half-resolution FP16 `.npy` of the linear Rec.2020 result into `out/`, and prints a validation report (clipping, negative values, NaN count, applied lens-shading gain, timings).

## Data

DNG files and generated reference images are **not** stored in git (see `.gitignore`); they live in a private Google Drive folder. To reproduce results you need your own RAW captures. Pixel 6a captures from Google Camera are 16:9 HDR+ merged DNGs, so set the camera to 4:3 for the full 12 MP. The plan's §4.1 lists the capture scenes (daylight, night lights, skin tones, colour chart, flat field).

## Known limitations of the M1 prototype

- The hot-pixel detector is report-only; on foliage it flags real detail, so nothing is replaced yet.
- Absolute colour accuracy and the lens-warp direction have not been checked against a ColorChecker or the DNG spec's reference.
- Timings are for a desktop numpy run and say nothing about phone performance.

## License

[MIT](LICENSE). Third-party code (`kjerk/silvergrain`, the Newson et al. reference code, LibRaw) has its own licenses and is reviewed before anything is ported; see [`docs/DECISIONS.md`](docs/DECISIONS.md).
