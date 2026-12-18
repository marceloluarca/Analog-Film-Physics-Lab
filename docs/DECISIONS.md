# Decision log

Seeded from §10 of the project plan (v3.1). Update this file when a decision changes.

| ID | Decision | Status |
| :--- | :--- | :--- |
| D1 | Working space = linear Rec.2020, D65 (avoids an extra adaptation step compared with ACEScg/D60) | Decided (v3) |
| D2 | Demosaic: LibRaw NDK (Option A) vs. own GPU/FP32 Malvar–He–Cutler (Option B), per device | Pending Phase 0 micro-benchmarks. The M1 prototype uses Option B and handles signed and above-1.0 values without workarounds, which favours B |
| D3 | Grain engine and Monte Carlo N per device × preset | Pending Stage 1A cost model (M3) |
| D4 | Code hosting: git on local disk with a GitHub remote; Google Drive for data only | Decided: this repository (`marceloluarca/Analog-Film-Physics-Lab`), public |
| D5 | Target film stocks and default virtual format | Needs owner choice (proposed: Portra 400-class + CineStill 800T-class, 35 mm) |
| D6 | Print/scan model: scan-inversion first, print-film emulation as a stretch goal | Decided (v3), revisit after M2 |
| D7 | Gallery output: sRGB JPEG vs. Display P3 HEIF on Pixel | Pending M5 |
| D9 | Repository license and visibility | Decided: MIT, public |
| D8 | Track 1 input source: import Google Camera HDR+ DNGs (Phase 2A′) vs. own Camera2 capture (2B) | Leaning to 2A′ as primary and 2B for brackets and long exposures. Confirm after an HDR+ vs. single-frame noise comparison |

## Licensing to resolve before porting code

This repository is MIT-licensed (D9). Review `kjerk/silvergrain`, the Newson et al. reference code, and LibRaw (LGPL-2.1 / CDDL) before copying or porting anything from them, since their terms may not be compatible with MIT redistribution.
