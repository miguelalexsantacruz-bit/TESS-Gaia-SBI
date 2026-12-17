# Sub-Pixel Star-Level Eclipse Attribution in TESS (`SpatioTemporalGaiaAttr v4.0.0`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25308923.svg)](https://doi.org/10.5281/zenodo.25308923)

Code, reproducible Google Colab notebooks, trained multi-camera five-seed checkpoints (`M11-v4-7x7` and `M11-v4-11x11`), cryptographically sealed 542-star blind real-sky lockbox manifest, and audited validation artifacts for:

> **Sub-Pixel Star-Level Eclipse Attribution in TESS Using Spatiotemporal Pixel Cubes Conditioned on Gaia DR4 Astrometric Graphs**  
> Miguel Alexander Santa Cruz Carrión (Universidad Nacional Mayor de San Marcos, Lima, Peru; ORCID: `0009-0002-6970-1211`)

---

## Headline Verified Results (`v4.0.0`)

### 1. Blind 542-Star Real-Sky Lockbox (16 Unseen TESS Sectors, All 4 Cameras; SHA-256 Sealed)

| Method | C1 ROC-AUC | C1 Recall | FP → C1 (Ctrl / Var / S21) | Sub-21" Rec. C2 | C0 → C2 Drift ($\downarrow$) | Sub-21" Top-1 ($n=209$) | Detached ($m<0.5$) / Contact ($m\ge 0.5$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Nearest Neighbor` | — | — | — | — | — | 54.5% [47.8–61.2%] | 43.9% / 48.7% |
| `Phys-PSF (BLS)` | **0.858** | 74.4% | **0.0% / 0.0% / 19.6%** | 52.6% | **0.7%** | 70.8% [64.3–76.6%] | 54.4% / **81.3%** |
| `TESS-Localize (Blind)` | 0.811 | 64.8% | 0.0% / 1.3% / **16.7%** | 51.7% | 1.3% | 69.4% [62.8–75.2%] | 56.1% / 78.0% |
| `TESS-Localize (CatP*)` | — | 76.0% | 0.0% / 1.3% / 23.9% | 71.8% | 1.3% | 70.3% [63.8–76.1%] | 57.0% / 78.7% |
| `M11-S41 (v3, 1-sec)` | 0.826 | 63.2% | 5.2% / 3.9% / 28.2% | 36.8% | 44.4% | 67.5% [60.8–73.5%] | — |
| **`M11-v4-7x7 (TempSc)`** | 0.843 | 72.8% | 1.3% / 2.6% / 24.4% | 49.8% | 7.2% | 69.9% [63.3–75.7%] | **71.1%** / 64.0% |
| **`M11-v4-11x11 (Cal)`** | 0.853 | **77.6%** | 3.9% / 10.5% / 28.2% | 47.4% | 14.4% | **70.8%** [64.3–76.6%] | **74.6%** / 62.7% |

- **Physical complementarity:** `M11-v4-11x11` outperforms `Phys-PSF (BLS)` by **+20.2 pp** and blind `TESS-Localize` by **+18.5 pp** on narrow, transit-like detached binaries ($m < 0.5$, $n = 114$), while analytical fitters excel on continuous contact/semi-detached binaries ($m \ge 0.5$, $n = 150$) and retain lower unthresholded false-positive rates.
- **Sixfold real-sky drift reduction:** Multi-camera training with 116 real non-EB hard negatives and validation temperature scaling compresses real-sky `C0 → C2` drift from `44.4%` (`v3`) to `7.2%` (`TempSc`) and `0.7%` (`TempVec`).

### 2. Sector 41 Benchmark (10 Seeds, 4-Fold Spatial CV & Full Branch Ablations)

- **10-seed `M11-v4-S41` (460,466 params, no RealNVP):** `Macro-F1 = 0.7530 ± 0.0173` (ensemble `0.7741`), `Vet. PR-AUC = 0.9835`, `Top-1 C2 = 73.5%`, `Non-EB Rej. = 90.6%`.
- **4-Fold Spatial CV:** `Macro-F1 = 0.7372 ± 0.0122`, `FP = 4.43% ± 2.59%`, `Top-1 = 68.8%`.
- **Branch Ablations:** `grid_sample` (`-0.103` F1, `-26.7 pp` Top-1) and per-pixel `TCN` (`-0.066` F1) dominate; `GNN` is statistically neutral once two-pass detrending is applied.

---

## Integrity Verification

```bash
sha256sum -c CHECKSUMS_SHA256.txt
```

## Citation

```bibtex
@software{santa_cruz_carrion_2026_zenodo_v4,
  author    = {Santa Cruz Carri{\'o}n, Miguel Alexander},
  title     = {{TESS-Gaia-SBI (v4.0.0): Sub-Pixel Star-Level Eclipse Attribution in TESS}},
  year      = 2026,
  publisher = {Zenodo},
  version   = {v4.0.0},
  doi       = {10.5281/zenodo.25308923},
  url       = {https://doi.org/10.5281/zenodo.25308923}
}
```
