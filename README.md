# Sub-Pixel Star-Level Eclipse Attribution in TESS Pixel Cubes (`v4.1.0`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25308923.svg)](https://doi.org/10.5281/zenodo.25308923)

Code, reproducible Google Colab notebooks, trained multi-camera five-seed checkpoints (`M11-v4-7x7` and `M11-v4-11x11`), cryptographically sealed 542-star blind real-sky lockbox manifest, and audited validation artifacts for:

> **Sub-Pixel Star-Level Eclipse Attribution in TESS Pixel Cubes Conditioned on Gaia DR4 Astrometry**  
> Miguel Alexander Santa Cruz Carrión (Universidad Nacional Mayor de San Marcos, Lima, Peru; ORCID: `0009-0002-6970-1211`)

---

## Verified Headline Results (`v4.1.0`)

### Blind 542-Star Real-Sky Lockbox (16 Unseen TESS Sectors, All 4 Cameras; Independent Vela+Norma Calibration)

| Method | C1 ROC / AP | C1 Recall | FP → C1 (Ctrl / Var / S21) | Sub-21" Rec. C2 | C0 → C2 Drift ($\downarrow$) | Sub-21" Top-1 ($n=209$) | Detached ($m<0.5$) / Contact ($m\ge 0.5$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Nearest Neighbor` | — | — | — | — | — | 54.5% [47.8–61.2%] | 43.9% / 48.7% |
| `Brightest Nb` ($\le 25''$, no vetting) | — | — | — | — | — | 96.7% [93.2–98.4%] | 80.7% / 84.7% |
| `Phys-PSF (BLS)` | **0.892** / 0.649 | 74.4% | **0.0% / 0.0% / 19.6%** | 52.6% | **0.7%** | 70.8% [64.3–76.6%] | 54.4% / **81.3%** |
| `TESS-Localize (Blind)` | 0.811 / — | 64.8% | 0.0% / 1.3% / **16.7%** | 51.7% | 1.3% | 69.4% [62.8–75.2%] | 56.1% / 78.0% |
| `TESS-Localize (CatP*)` | — | 76.0% | 0.0% / 1.3% / 23.9% | 71.8% | 1.3% | 70.3% [63.8–76.1%] | 57.0% / 78.7% |
| `M11-S41 (v3, 1-sec)` | 0.815 / 0.621 | 64.8% | 5.2% / 5.3% / 28.2% | 36.4% | 44.4% | 68.9% [62.3–74.8%] | — |
| **`M11-v4-7x7 (TempSc)`** | 0.843 / 0.722 | 72.8% | 1.3% / 2.6% / 24.4% | 49.8% | 7.2% | 69.9% [63.3–75.7%] | **71.1%** / 64.0% |
| **`M11-v4-11x11 (TempSc)`** | 0.855 / **0.743** | **77.6%** | 3.9% / 13.2% / 30.1% | 48.3% | 15.0% | **70.8%** [64.3–76.6%] | **74.6%** / 62.7% |

- **TOST equivalence without periodograms:** `M11-v4-11x11` matches `Phys-PSF (BLS)` within $\pm 5.7\;\mathrm{pp}$ ($\Delta = 0.00\;\mathrm{pp}$, 90% CI $[-5.74, +5.74]\;\mathrm{pp}$) and `M11-v4-7x7` matches blind `TESS-Localize` within $\pm 6.7\;\mathrm{pp}$.
- **Morphology complementarity & ephemeris-free hybrid:** In post-hoc subgroup stratification, `M11-v4-11x11` leads narrow detached binaries ($m<0.5$, $n=114$) by **+20.2 pp** ($p < 2\times 10^{-4}$), whereas physical fitters lead contact binaries ($m\ge 0.5$, $n=150$). Routing by observable downward flux asymmetry (`asym_3x3 > 0.50`, zero tuning) achieves **73.5%** Top-1 across all 264 blends.
- **Brightness-contrast disclosure:** 184/209 Prša et al. (2022) lockbox contaminants are brighter than the target ($\Delta T < 0$); faint BEBs ($\Delta T \ge 1.5$, $n=5$) remain under-sampled.

---

## Integrity Verification

```bash
sha256sum -c CHECKSUMS_SHA256.txt
```

## Citation

```bibtex
@software{santa_cruz_carrion_2026_zenodo_v4_1,
  author    = {Santa Cruz Carri{\'o}n, Miguel Alexander},
  title     = {{TESS-Gaia-SBI (v4.1.0): Sub-Pixel Star-Level Eclipse Attribution in TESS Pixel Cubes}},
  year      = 2026,
  publisher = {Zenodo},
  version   = {v4.1.0},
  doi       = {10.5281/zenodo.25308923},
  url       = {https://doi.org/10.5281/zenodo.25308923}
}
```
