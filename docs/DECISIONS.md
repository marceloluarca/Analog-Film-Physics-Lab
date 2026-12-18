# Decision log

Seeded from §10 of the project plan (v3.2). Update this file when a decision changes.

| ID | Decision | Status |
| :--- | :--- | :--- |
| D1 | Working space = linear Rec.2020, D65 (avoids an extra adaptation step compared with ACEScg/D60) | Decided (v3) |
| D2 | Demosaic: LibRaw NDK (Option A) vs. own FP32 Malvar–He–Cutler (Option B), per device | Leaning B: the M1 prototype handles signed and above-1.0 values without workarounds, and the cross-review concurs. **Condition before locking:** a slanted-edge zipper/moiré comparison against LibRaw AHD/DCB. LibRaw is still needed on Android to decode the lossless-JPEG tiles. Final call after Phase 0 micro-benchmarks |
| D3 | Grain engine and Monte Carlo N per device × preset | Pending Stage 1A cost model (M3) |
| D4 | Code hosting: git on local disk with a GitHub remote; Google Drive for data only | Decided: this repository (`marceloluarca/Analog-Film-Physics-Lab`), public |
| D5 | Target film stocks and default virtual format | Decided (owner, 2026-12-18): Portra 400-class + CineStill 800T-class, 35 mm virtual format (36 × 24 mm) |
| D6 | Print/scan model: scan-inversion first, print-film emulation as a stretch goal | Decided (v3), revisit after M2 |
| D7 | Gallery output: sRGB JPEG vs. Display P3 HEIF on Pixel | Pending M5 |
| D8 | Track 1 input source: import Google Camera HDR+ DNGs (Phase 2A′) vs. own Camera2 capture (2B) | Leaning to 2A′ as primary and 2B for brackets and long exposures. Confirm after an HDR+ vs. single-frame noise comparison |
| D9 | Repository license and visibility | Decided: MIT, public |
| D10 | Halation mip start level | Decided (measured): each Gaussian runs where its σ in that level's own pixels is still ≥ 6 px, but never finer than level 1 (half resolution). Extended sources ≤ 0.04% of peak error, foliage-like speckle ≈ 0.26%, isolated 1 px impulse 3.7% (gate ≤ 5%). Level 0 (full-resolution narrow component) gives 0.18% on the impulse but needs a ~110-tap blur on every full-resolution pixel on the phone, so it stays optional (`min_level=0`) for a high-quality or tiled mode |

## Open parameters (not decisions yet)

- Halation profile (`k`, source weights, σ, component weights) is a placeholder. Review feedback: the 1.0 mm tail at weight 0.2 adds a broad veil over dark areas; fit CineStill 800T with a smaller tail weight (0.05–0.10) or σ ≈ 0.5–0.7 mm.
- Clipped-source extrapolation (β) is not implemented; it needs the night street-light captures (Scene B).

## Licensing to resolve before porting code

This repository is MIT-licensed (D9). Review `kjerk/silvergrain`, the Newson et al. reference code, and LibRaw (LGPL-2.1 / CDDL) before copying or porting anything from them, since their terms may not be compatible with MIT redistribution. The owner has said licensing will be handled incrementally as the work progresses.
