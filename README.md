# Sub-Pixel Star-Level Eclipse Attribution in TESS (`SpatioTemporalGaiaAttr`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25308923.svg)](https://doi.org/10.5281/zenodo.25308923)

Code, reproducible Google Colab notebooks, trained three-seed model checkpoints (`M11-S41` and `M11-MultiSec`), and audited validation artifacts for:

> **Sub-Pixel Star-Level Eclipse Attribution in TESS Using Spatiotemporal Pixel Cubes Conditioned on Gaia DR4 Astrometric Graphs**  
> Miguel Alexander Santa Cruz Carrión (Universidad Nacional Mayor de San Marcos, Lima, Peru; ORCID: `0009-0002-6970-1211`)

---

## Key Verified Results (`v3.0.0`)

### 1. Sector 41 Blind Spatial Test Benchmark ($N_{\mathrm{test}} = 351$, 117 Host Clusters) & Non-EB Stress Test ($N = 234$)

| Model | Macro-F1 | Vet. PR-AUC | Sub-px ROC | FP C2 → C1 ($\downarrow$) | Recall C2 | Top-1 C2 | Non-EB Rej. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1D-BLS` (26f + XGBoost) | 0.6044 | 0.8748 | 0.8894 | 21.37% | 35.90% | — | 45.7% |
| `Spatial-XGB` (40f, Blind) | 0.6347 | 0.9131 | 0.9163 | 10.26% | 51.28% | — | 42.7% |
| `Phys-PSF` (Blind, Bottom-2%) | 0.5227 | 0.7404 | 0.8554 | 23.93% | 52.14% | 42.7% | 19.7% |
| `Phys-PSF` (BLS, SPOC-DV style) | 0.6685 | 0.9467 | 0.9583 | 6.84% | 40.17% | 55.6% | 47.0% |
| **`M11-S41` (3-seed mean ± SD)** | **0.7058 ± 0.0045** | **0.9519 ± 0.0013** | **0.9608 ± 0.0063** | **2.28% ± 1.31%** | **49.57% ± 1.48%** | **59.3% ± 1.0%** | **84.6% ± 1.5%** |
| **`M11-S41` (3-seed ensemble)** | **0.7146** | **0.9586** | **0.9662** | **1.71%** | **52.14%** | **62.4%** | **85.5%** |
| **`M11-MultiSec` (4-sector ens.)** | **0.6986** | **0.9467** | **0.9521** | **1.71%** | **52.14%** | **60.7%** | **84.2%** |
| `Phys-PSF` (Oracle Ephemeris Ceiling) | 0.7986 | 0.9794 | 0.9903 | 2.56% | 62.39% | 78.6% | — |

### 2. Unified Cross-Sector Transfer (Sector 41 → Sector 54)

- **Synthetic zero-shot S54 ($N = 297$, 99 blind hosts):** `M11-MultiSec` eliminates single-sector degradation (`Macro-F1: 0.6614 → 0.7227`, `FP: 3.03% → 2.02%`, `PR-AUC: 0.9638 → 0.9705`).
- **Real-sky S41 → S54 stability ($N = 305$ blind Cygnus targets):** `M11-MultiSec` raises agreement (`54.8% → 68.9%`), more than doubles Cohen's $\kappa$ (`0.126 → 0.273`), and boosts rank correlations ($\rho_{C1}: 0.579 \to 0.715$, $\rho_{C2}: 0.355 \to 0.555$).

### 3. Zero-Shot Four-Field Real-Sky Validation (Puppis, Perseus, Vela, Norma; $N = 364$)

- **Level 1 (On-Target Vetting):** `ROC-AUC = 0.920`, `ECE = 0.041`, Recall `72.3%` (`47/65`), unbiased-control FP `5.4%` (`10/185`). On Vela+Norma, `M11-MultiSec` cuts control FP threefold (`3.3% → 1.1%`).
- **Level 2 (Neighbor Detection & Abstention):** Unthresholded `C0 → C2` drift (`32.6%`) is compressed to `5.9%` (`30.4%` precision) at $P(\mathrm{C2}) \ge 0.75$ and `0.7%` (`71.4%` precision) at $P(\mathrm{C2}) \ge 0.95$; on Vela+Norma, `M11-MultiSec` reaches `100.0%` precision (`3/3`, `0.0%` drift) at $P(\mathrm{C2}) \ge 0.85$.
- **Level 3 (Exact-Star Localization):** `50.0%` (`13/26`) unconditioned Top-1 (`69.2%` Top-2), `69.2%` (`9/13`) among flagged neighbors, and `100.0%` (`7/7`) at $P(\mathrm{C2}) \ge 0.75$.

---

## Integrity Verification

```bash
sha256sum -c CHECKSUMS_SHA256.txt
```

## Citation

```bibtex
@software{santa_cruz_carrion_2026_zenodo,
  author    = {Santa Cruz Carri{\'o}n, Miguel Alexander},
  title     = {{TESS-Gaia-SBI (v3.0.0): Sub-Pixel Star-Level Eclipse Attribution in TESS}},
  year      = 2026,
  publisher = {Zenodo},
  version   = {v3.0.0},
  doi       = {10.5281/zenodo.25308923},
  url       = {https://doi.org/10.5281/zenodo.25308923}
}
```
