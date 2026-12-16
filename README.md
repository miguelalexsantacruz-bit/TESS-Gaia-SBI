# Sub-Pixel Star-Level Eclipse Attribution in TESS (`SpatioTemporalGaiaAttr`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25308923.svg)](https://doi.org/10.5281/zenodo.25308923)

Code, reproducible Google Colab notebooks, trained multi-seed model weights, and audited validation artifacts for:

> **Sub-Pixel Star-Level Eclipse Attribution in TESS Using Spatiotemporal Pixel Cubes Conditioned on Gaia DR4 Astrometric Graphs**  
> Miguel Alexander Santa Cruz Carrión (Universidad Nacional Mayor de San Marcos, Lima, Peru; ORCID: `0009-0002-6970-1211`)

---

## Overview

In crowded Galactic fields, TESS's $21''\,\mathrm{pixel}^{-1}$ plate scale blends multiple stars into a single photometric aperture, causing background eclipsing binaries (BEBs) to mimic on-target eclipses. `SpatioTemporalGaiaAttr` performs **blind, star-level sub-pixel eclipse attribution** without requiring a pre-computed 1D ephemeris by fusing:

- Per-pixel $5 \times 5$ high-frequency-normalized time series via a multi-scale dilated **Temporal Convolutional Network (TCN)**.
- 7-channel $7 \times 7$ spatial difference and downward-asymmetry maps via a **2D CNN**.
- Differentiable sub-pixel feature projection (**`F.grid_sample`**) evaluated at exact continuous **Gaia DR4** stellar coordinates.
- Two **Edge-Conditioned GNN** attention layers over local Gaia DR4 stellar graphs (up to 32 nearest stars, 17 clean astrometric/photometric node features with `non_single_star` excluded by design).
- A **33-class star-level attribution head** ($32$ Gaia DR4 nodes + $1$ null class trained with synthetic non-eclipsing rotators and pulsators) paired with an auxiliary Conditional RealNVP normalizing flow.

---

## Key Verified Results (v2.0.0)

### 1. Blind Spatial Test Benchmark (Sector 41 Cygnus–Kepler, $N_{\mathrm{test}} = 351$, 117 Host Clusters)

| Model | Macro-F1 | Vet. PR-AUC | Sub-px ROC | FP C2 → C1 ($\downarrow$) | Recall C2 | Top-1 C2 Star | Non-EB Rej. ($N=234$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1D-BLS` (26 features + XGBoost) | 0.6044 | 0.8748 | 0.8894 | 21.37% | 35.90% | — | — |
| `Spatial-XGB` (40 features, Blind) | 0.6347 | 0.9131 | 0.9163 | 10.26% | 51.28% | — | — |
| `Phys-PSF` (Calibrated S41 PSF, Blind) | 0.5253 | 0.7407 | 0.8554 | 23.93% | 52.99% | 42.7% | — |
| `Phys-PSF` (Oracle Ephemeris Ceiling) | 0.7986 | 0.9794 | 0.9903 | 2.56% | 62.39% | 78.6% | — |
| **`M11` (3-seed mean: 42, 123, 777)** | **0.7058 ± 0.0045** | **0.9519 ± 0.0013** | **0.9608 ± 0.0063** | **2.28% ± 1.31%** | **49.57% ± 1.48%** | **59.3% ± 1.0%** | **84.6% ± 1.5%** |
| **`M11` (3-seed ensemble)** | **0.7146** | **0.9586** | **0.9648** | **1.71% (2/117)** | **52.14% (61/117)** | **62.4%** | **85.5%** |

*Balanced $2 \times 2$ ablation (host-clustered bootstrap, Holm–Bonferroni across 47 tests):* `grid_sample` drives neighbor false-positive suppression (`-6.27 pp`, $p_{\mathrm{Holm}} < 2 \times 10^{-4}$), GNN message passing adds a significant Macro-F1 gain (`+0.0272`, $p_{\mathrm{Holm}} = 0.0304$) and reduces cross-seed variance $5\times$, while the formal $2 \times 2$ interaction term and auxiliary RealNVP regularization (`M11` vs. `M11-NoSBI`) are not statistically significant.

### 2. Zero-Shot Multi-Field Real-Sky Validation (Puppis + Perseus, $N = 238$)

Evaluated strictly zero-shot with frozen Sector 41 weights across two independent fields (Puppis, $N=142$; Perseus, $N=96$) including **unbiased field controls** (no `ruwe` or multiplicity filtering) and **real cataloged Gaia DR3 rotators/pulsators**:

- **On-target vetting:** $\mathrm{ROC\text{-}AUC} = 0.9166$, $\mathrm{PR\text{-}AUC} = 0.8037$ (Puppis: `0.9137`; Perseus: `0.9248`).
- **Target EB recall:** `37/49` (`75.5%`, 95% Wilson CI: `[61.9%, 85.4%]`).
- **On-target FP rates:** `7/95` (`7.4%`) on unbiased field controls; `7/76` (`9.2%`) on real rotators/pulsators.
- **Exact-star real attribution:** `5/8` (`62.5%`) Top-1 among flagged neighbor contaminants (`11/18 = 61.1%` Top-2 overall); in Cygnus, Node 12 (`p = 0.687`) pinpoints the exact $48.39''$ ($2.30\;\mathrm{px}$) PSF-wing contaminant (`Gaia DR4 2125844438833660288`).
- **Current limitations:** `45/171` (`26.3%`) real non-EB stars still trigger Class 2 flags under unseen sector systematics, and zero-shot SBI period recovery reaches `51.4%` (including $P/2, 2P$ harmonics).

---

## Repository Structure

```text
├── forward_engine.py                              # Physical eccentric EB forward simulator
├── v3_core.py                                     # SpatioTemporalGaiaAttr (33-class, 17 features) + rotator/pulsator engine
├── CHECKSUMS_SHA256.txt                           # SHA-256 verification hashes for key artifacts
├── models/
│   └── e12_factorial_3seeds_v2/
│       ├── M11_Grid_GNN_seed42_best.pt            # Trained V3 checkpoint (seed 42)
│       ├── M11_Grid_GNN_seed123_best.pt           # Trained V3 checkpoint (seed 123)
│       └── M11_Grid_GNN_seed777_best.pt           # Trained V3 checkpoint (seed 777)
├── results/
│   ├── E10_physical_psf_and_A2_40feat.json        # Analytical Phys-PSF (Blind/Oracle) & 40-feature Spatial-XGB
│   ├── E11_v3_node_attribution_metrics.json       # V3 33-class attribution + 234-cube non-EB stress test
│   ├── E12_factorial_3seeds_sbi_ablation.json     # 3-seed 2x2 factorial ablation + Holm-Bonferroni tests
│   ├── E13_real_sky_attribution_multifield.json   # Puppis + Perseus (N=238) + Cygnus cross-match
│   ├── E13_independent_multifield_v3_zeroshot.csv # Per-star zero-shot predictions (Puppis & Perseus)
│   └── E13_cygnus_s41_v3_real_catalog.csv         # Per-star predictions on 800 real Cygnus targets
└── paper/
    ├── fig1_baselines_and_factorial.png
    ├── fig2_real_cygnus_node12.png
    ├── fig3_multifield_real_attribution.png
    └── fig4_cross_sector_s054.png
```
## Citation

If you use this code, model weights, or validation benchmark, please cite:

```bibtex
@software{santa_cruz_carrion_2026_zenodo,
  author    = {Santa Cruz Carri{\'o}n, Miguel Alexander},
  title     = {{TESS-Gaia-SBI (v2.0.0): Sub-Pixel Star-Level Eclipse Attribution in TESS}},
  year      = 2026,
  publisher = {Zenodo},
  version   = {v2.0.0},
  doi       = {10.5281/zenodo.25308923},
  url       = {[https://doi.org/10.5281/zenodo.25308923](https://doi.org/10.5281/zenodo.25308923)}
}
```
