# Spatiotemporal Multimodal SBI for Sub-Pixel TESS Eclipsing Binaries (`TESS-Gaia-SBI`)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![arXiv](https://img.shields.io/badge/arXiv-2612.XXXXX-b31b1b.svg)](https://arxiv.org/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.XXXXXXX-blue.svg)](https://doi.org/)

Official code, forward-modeling engine, and audited benchmark artifacts for:

> **Breaking the $21''$ Blending Barrier: Spatiotemporal Multimodal Simulation-Based Inference with TESS Pixel Cubes and Gaia DR4 Graphs for Sub-Pixel Eclipsing Binary Vetting**  
> *Miguel Alexander Santa Cruz Carrión* (Universidad Nacional Mayor de San Marcos)

---

## Overview

Wide-field TESS Full Frame Images (FFIs) have a coarse plate scale of $\approx 21''\,\mathrm{pixel}^{-1}$. In crowded Galactic fields, multiple stars routinely share a single detector pixel, allowing unresolved background eclipsing binaries (BEBs) to mimic on-target signals in standard 1D light-curve pipelines.

`SpatioTemporalGaiaSBI` reformulates sub-pixel binary vetting as a forward-modeled multimodal inverse problem by fusing:
1. **Per-Pixel SNR Spatiotemporal Cubes ($5 \times 5 \times 1024$):** Multi-scale dilated Temporal Convolutional Network (TCN) over local-noise-normalized pixel light curves, aperture flux, and dynamic $5 \times 5$ centroid shifts $(\Delta X(t), \Delta Y(t))$.
2. **Spatial Difference & Asymmetry Maps ($7 \times 7 \times 7$):** 2D CNN preserving exact sub-pixel detector geometry.
3. **Differentiable Sub-Pixel Projection (`F.grid_sample`) + Gaia DR4 GNN:** Each local Gaia DR4 star samples the learned 2D CNN feature maps at its continuous sub-pixel coordinate $(x_k, y_k)$ and exchanges geometric/photometric messages via edge-conditioned graph attention and cross-attention fusion.
4. **Amortized Simulation-Based Inference (SBI):** A 6-layer Conditional RealNVP normalizing flow estimating the joint 4D posterior $p(\log_{10} P,\, \log_{10}(L_2/L_1),\, \log_{10}\mathrm{depth},\, \cos i \mid \mathbf{D}_{\mathrm{obs}}, \mathcal{G}_{\mathrm{Gaia}})$.

---

## Key Audited Results (Cygnus–Kepler $1^\circ \times 1^\circ$ Benchmark)

All models were evaluated on a spatially disjoint quadrant test set ($N_{\mathrm{test}} = 351$ cubes in Sector 41, Camera 2, CCD 3; $1:1:1$ class balance) and tested strictly **zero-shot** one year later on TESS Sector 54 (Camera 3, CCD 2; $\Delta\theta_{\mathrm{roll}} = -12.33^\circ$, $N_{\mathrm{test}} = 339$ cubes):

| Metric | E3 Baseline (1D + BLS + XGB) | E4 Multimodal SBI (S41 Test) | E7 Zero-Shot Transfer (S54) |
| :--- | :---: | :---: | :---: |
| **3-Class Macro-F1** | `0.5240` | **`0.7377`** | `0.6879` |
| **On-Target Vetting PR-AUC** | `0.8534` | **`0.9686`** | `0.9620` |
| **Recall @ 1% FPR** | `0.3419` | **`0.7949`** | `0.7168` |
| **Sub-Pixel ROC-AUC (1 vs 2)** | `0.8753` | **`0.9656`** | `0.9679` |
| **Sub-Pixel FP ($\le 21''$ Neighbor $\to$ Target)** | `25.64%` | **`3.42%`** | `7.08%` |
| **Calibration ECE ($\downarrow$)** | `0.0676` | **`0.0250`** | `0.0209` |
| **Joint 4D Posterior TARP MACE ($\downarrow$)** | — | **`0.0096`** | `0.0166` |
| **Marginal Latency / Star** | `282.5 ms` (CPU) | **`6.10 ms`** (GPU + 200 SBI draws) | `6.10 ms` |

* **Compute Break-Even:** $N^\star = 7{,}304$ stars ($\sim 3\%$ of a single TESS FFI sector).
* **Blind Real-Sky Discovery:** Independently resolves a real $P \approx 2.1\;\mathrm{d}$ PSF-wing contaminant pair in Cygnus across both Sector 41 and Sector 54 (`Gaia DR4 2125844438833660288` on-target vs. `Gaia DR4 2125844468894793472` at $48.39''$ / $2.30$ pixels separation).

---

## Repository Structure

```text
TESS-Gaia-SBI/
├── src/
│   └── forward_engine.py                  # Calibrated 2-component elliptical PSF & eccentric EB forward simulator
├── notebooks/
│   ├── 01_entregable_E1_ingesta_cygnus.ipynb
│   ├── 02_entregable_E2_motor_fisico.ipynb
│   ├── 03_entregable_E3_baseline_1d_bls_xgb.ipynb
│   ├── 04_entregable_E4_multimodal_sbi.ipynb
│   ├── 05_entregable_E5_rigor_ablacion_tarp.ipynb
│   ├── 06_entregable_E6_benchmark_final.ipynb
│   └── 07_validacion_cruzada_sector54.ipynb
├── results/
│   ├── E3_baseline_metrics.json
│   ├── E4_multimodal_sbi_metrics_official.json
│   ├── E5_rigor_ablation_metrics.json
│   ├── E5_real_cygnus_catalog_ranked.csv
│   ├── E6_economic_analysis.json
│   ├── E7_cross_sector_s054_metrics.json
│   └── *.png                              # 300 DPI publication figures
├── BITACORA.md                            # Chronological audit log of deliverables E1–E7
├── requirements.txt
└── README.md
