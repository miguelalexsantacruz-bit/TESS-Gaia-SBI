# Sub-Pixel Star-Level Eclipse Attribution in TESS Pixel Cubes (`v4.5.0`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25367270.svg)](https://doi.org/10.5281/zenodo.25367270) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25367270.svg)](https://doi.org/10.5281/zenodo.25399812)

Definitive manuscript release (**`v4.5.0`**) accompanying:

> **Sub-Pixel Star-Level Eclipse Attribution in TESS Pixel Cubes Conditioned on Gaia DR4 Astrometry**  
> Miguel Alexander Santa Cruz Carrión (Universidad Nacional Mayor de San Marcos, Lima, Peru; ORCID: `0009-0002-6970-1211`)

> **Version Map:** `v4.5.0` (`v4_core.py`, `scripts/`, `models/e20_v4_models/`, `results/E20`–`E27`) is the definitive manuscript version. Earlier prototypes (`v2.0.0`, `v3.0.0`, `v3_core.py`, `models/e12_*`, `models/e16_*`) are archived strictly as historical baselines for the `v3 → v4` progression reported in the paper.

---

## Reproducing Paper Tables & Integrity Checks (Clean Environment)

```bash
pip install numpy pandas scikit-learn
sha256sum -c CHECKSUMS_SHA256.txt
python scripts/reproduce_paper_tables.py
```

---

## Verified Headline Results (`v4.5.0` — Held-Out Real-Sky Benchmark, $N = 542$, 16 Unseen Sectors)

| Method | C1 ROC / AP | C1 Recall | FP → C1 (Ctrl / Var / S21) | Sub-21" Rec. C2 | C0 → C2 Drift ($\downarrow$) | Sub-21" Top-1 ($n=209$) | Detached ($m<0.5$) / Contact ($m\ge 0.5$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Nearest Neighbor` | — | — | — | — | — | 54.5% [47.8–61.2%] | 43.9% / 48.7% |
| `Brightest Nb` ($\le 25''$, no vetting) | — | — | — | — | — | 96.7% [93.2–98.4%] | 80.7% / 84.7% |
| `Phys-PSF (BLS)` | **0.892** / 0.649 | 74.4% | **0.0% / 0.0% / 19.6%** | 52.6% | **0.7%** | 70.8% [64.3–76.6%] | 54.4% / **81.3%** |
| `TESS-Localize (Blind)` | 0.811 / — | 64.8% | 0.0% / 1.3% / **16.7%** | 51.7% | 1.3% | 69.4% [62.8–75.2%] | 56.1% / 78.0% |
| `TESS-Localize (CatP*)` | — | 76.0% | 0.0% / 1.3% / 23.9% | 71.8% | 1.3% | 70.3% [63.8–76.1%] | 57.0% / 78.7% |
| `M11-S41 (v3, 1-sector)` | 0.815 / 0.621 | 64.8% | 5.2% / 5.3% / 28.2% | 36.4% | 44.4% | 68.9% [62.3–74.8%] | — |
| `M11-v4-7x7 (Raw)` | 0.844 / 0.726 | 72.0% | 1.3% / 2.6% / 24.4% | **51.7%** | 13.7% | 69.9% [63.3–75.7%] | 71.1% / 64.0% |
| **`M11-v4-7x7 (TempSc, Primary)`** | 0.843 / 0.722 | 72.8% | 1.3% / 2.6% / 24.4% | 49.8% | 7.2% | 69.9% [63.3–75.7%] | **71.1%** / 64.0% |
| `M11-v4-11x11 (TempSc)` | 0.855 / **0.743** | **77.6%** | 3.9% / 13.2% / 30.1% | 48.3% | 15.0% | **70.8%** [64.3–76.6%] | **74.6%** / 62.7% |

- **Throughput:** 5-seed `M11-v4-7x7` runs in **7.1 ms/star** end-to-end on NVIDIA A100 (`0.86 ms` GPU forward + `6.2 ms` CPU preprocessing) vs. **164.9 ms/star** for `Phys-PSF (BLS)` (**23.4× faster model-specific / 12.4× incl. shared WCS**; 1-seed CPU-only is 4.4× faster).
- **Morphological complementarity (post-hoc):** `M11-v4-7x7` (`71.1%`) and `M11-v4-11x11` (`74.6%`) outperform physical fitters (`54.4%–57.0%`) on narrow detached binaries ($m<0.5$, $n=114$), whereas physical fitters lead contact binaries ($m\ge 0.5$, $n=150$: `78.0%–81.3%`) and retain lower unthresholded false-positive rates (`16.7%–19.6%` vs. `24.4%` `FP C2→C1`).
- **Key disclosed limits:** Brightness bias in Prša et al. (2022) (`184/209` brighter than target; only `5` faint blends $\Delta T \ge 1.5$), `7.7%` C2 recall under simultaneous two-variable blends, and `80` ingestion exclusions (`78` field controls across five cones S1/S2/S4/S16) from the initial 622-star manifest.

## Citation

```bibtex
@software{santa_cruz_carrion_2026_zenodo_v4_5,
  author    = {Santa Cruz Carri{\'o}n, Miguel Alexander},
  title     = {{TESS-Gaia-SBI (v4.5.0): Sub-Pixel Star-Level Eclipse Attribution in TESS Pixel Cubes}},
  year      = 2026,
  publisher = {Zenodo},
  version   = {v4.5.0},
  doi       = {10.5281/zenodo.25367270},
  url       = {https://doi.org/10.5281/zenodo.25367270}
}
```
