# Bitácora Científica — TESS + Gaia DR4 Spatiotemporal SBI

- **Inicio del proyecto:** 2026-12-15
- **Objetivo MVP:** Detectar y desmezclar estrellas binarias sub-píxel (< 21") en un parche controlado de 1°x1° de TESS frente al baseline 1D (BLS + XGBoost).

## Registro de Hitos
- [x] **Paso 0:** Prueba de humo (1 objetivo TESS + cruce Gaia DR4 + centroide).
- [x] **E1:** Ingestor de parche 1°x1° (500–1,000 estrellas).
- [x] **E2:** Simulador físico directo + auditor sim-to-real.
- [x] **E3:** Baseline tradicional (1D + BLS + XGBoost).
- [x] **E4:** Red espaciotemporal + GNN + SBI.
- [x] **E5:** Suite de rigor (TARP/SBC + ablación).
- [x] **E6:** Benchmark técnico-económico final.

### Nota 2026-12-15 — Cierre Paso 0
- Conexión verificada con TESSCut (TIC 199716496, Sector 16, 43 sectores disponibles) y `gaiadr4.gaia_source`.
- Confirmada mezcla sub-píxel real: 2 estrellas dentro de 21" (G=11.05 y vecina roja G=15.27 con `ruwe=NaN`).
- **Corrección técnica registrada para E1/E2:** usar `(shape - 1) / 2.0` como centro de grilla 0-indexada y calcular `sep_arcsec` contra las coordenadas exactas del objetivo TIC.

### Nota 2026-12-15 — Cierre Entregable E1 (mvp800)
- **Parche:** `cygnus_kepler_1deg` | Sector 41 (Cámara 2, CCD 3) | Cubos `(3658, 7, 7)`.
- **Archivo HDF5:** `cygnus_kepler_1deg_s041_mvp800.h5` (955.8 MB) con **800 objetivos**.
- **Partición espacial anti-fuga:** train=462, val=170, test=168.
- **Verdad terreno etiquetada:** Kepler EBs=0, TESS EBs=0, Gaia DR4 NSS=176.
- **Contaminación sub-píxel (radio <= 21"):** 708/800 objetivos (mediana 2.0 vecinas en 21", 37.0 en 7x7).
- **Auditoría:** NaNs=0, max_center_err=0.4998 px, self_sep=0.000000".

### Nota 2026-12-15 — Cierre Entregable E2 (Motor Físico Directo)
- **Módulo reutilizable:** `src/forward_engine.py` + calibración `data/sim/psf_s041_cam2_ccd3.npz`.
- **Calibración óptica (Sector 41, Cam 2, CCD 3):** FWHM=1.240×1.548 px, ZP_TESS=20.308±0.042 mag, VAL R²=0.9409 (7x7) / 0.9764 (núcleo 5x5).
- **Banco congelado oficial:** `e2_sim_s041_bench_official.h5` (48.6 MB, 212 cubos: train=140, val=30, test=42, 0 controles duplicados).
- **Auditoría Sim-to-Real (StratifiedGroupKFold):** Instrumental AUC=0.5666±0.0696 | Diagnóstico completo AUC=0.6665±0.0558.

### Nota 2026-12-15 — Cierre Entregable E3 (Baseline 1D + BLS + XGBoost)
- **Artefactos:** `models/e3_xgb_baseline_1d.json`, `results/E3_baseline_metrics.json`, `results/E3_test_predictions.csv`.
- **Test ciego (42 cubos, 1:1:1):** Macro-F1=0.5633 | Detección (1+2 vs 0) PR-AUC=0.8825 | Vetting Objetivo (1 vs 0+2) PR-AUC=0.8423, Recall@1%FPR=0.5000, ECE=0.1879.
- **Separación sub-píxel (1 vs 2):** ROC-AUC=0.8469 | Vecinas confundidas como Objetivo=28.6%.
- **Economía CPU ($0.048/vCPU-h):** CAPEX=64.6 vCPU-s ($0.00086) | OPEX=241.4 ms/estrella ($0.00322 USD / 1k estrellas).

### Nota 2026-12-15 — Cierre Entregable E4 (Multimodal 3D + Gaia GNN + SBI)
- **Banco E2 v2 / E3 v2 sincronizado:** 2,184 cubos (test=351, 0 controles duplicados, Sim-to-Real=0.5691±0.0118). E3 v2 TEST: Macro-F1=0.5240, Vetting PR-AUC=0.8534, Sub-píxel 1v2 ROC-AUC=0.8753, FP Vecina->Obj=25.6%.
- **Modelo E4 (Tesla T4, 1,085,013 params, 75,000 sims SBI):** Macro-F1=0.7377, Vetting PR-AUC=0.9686, Recall@1%FPR=0.7949, ECE=0.0250.
- **Separación sub-píxel (1v2):** ROC-AUC=0.9656 | FP Vecina->Obj=3.4%.
- **Economía GPU ($0.35/GPU-h):** CAPEX=312.3s ($0.03036) | OPEX=6.10 ms/estrella ($0.00059 USD / 1k estrellas).

### Nota 2026-12-15 — Cierre Entregable E5 (Suite de Rigor, Ablación y TARP)
- **Ablación controlada TEST (n=351, Macro-F1 / Sub-píxel ROC / FP C2->C1):** A(1D+BLS)=0.5240/0.8753/25.6% | B(1D DL)=0.6664/0.8928/16.2% | C(3D sin Gaia)=0.6852/0.9425/16.2% | D(3D+Gaia)=0.7377/0.9656/3.4%.
- **Calibración Bayesiana TARP 4D:** MACE=0.0096, KS p-med=0.5162, ECP@90%=92.0%.
- **Zero-Shot Real Cygnus (val+test ciego, n=338):** C1=6, C2=43, enriquecimiento Gaia DR4 NSS: C1=33.3% vs C0=20.1%.

### Nota 2026-12-15 — Cierre Entregable E6 (Benchmark Técnico-Económico Final)
- **Reporte final consolidado:** `results/benchmark_report.md`, `results/E6_economic_analysis.json`.
- **Figuras publicables (300 DPI):** `results/E6_fig1_ablacion_y_economia.png` y `results/E6_fig2_casos_reales_cygnus.png`.
- **Punto de equilibrio económico (cómputo puro):** N* = 7,304 estrellas (46.3x speedup, 6.4x menor OPEX, 6.5x más eficiente por hallazgo).
- **Verificación par real Cygnus:** Gaia 2125844438833660288 (C1) vs 2125844468894793472 (C2), separación=48.39", en grafo=True.
- **ESTADO DEL PROYECTO MVP:** COMPLETADO (6/6 entregables cerrados y auditados).

### Nota 2026-12-15 — Extensión E7: Validación Cruzada Zero-Shot (S41 -> S54)
- **Geometría S54:** Camera 3, CCD 2 | ΔRoll=-12.3° | PSF VAL R²=0.9827, ZP=20.381.
- **Stress Test Zero-Shot (n=339):** Macro-F1=0.6879, Vetting PR-AUC=0.9620, Sub-píxel ROC=0.9679, FP C2->C1=7.08%, TARP MACE=0.0166.
- **Consistencia Cielo Real (val+test, n=332):** Acuerdo=63.9%, κ=0.120, Spearman P(C1)=0.380 / P(C2)=0.161.
- **Subsección LaTeX generada:** `E7_cross_sector_s054_latex.tex` + figura `E7_fig3_cross_sector_s054.png`.

### Nota 2026-12-15 — Revisión E8 (Auditoría del Revisor)
- **Inferencia real sin fuga (`non_single_star = 0` en entrada):** Acuerdo=100.00% en val+test; enriquecimiento externo real de Gaia NSS: C1=33.3% vs C0=20.1%.
- **Bootstrap agrupado por `host_key` (117 clústeres, 5,000 réplicas):** D vs A Macro-F1=+0.2136 (p=0.0000), FP C2->C1=-0.2222 (p=0.0000).
- **Figuras regeneradas en inglés (300 DPI):** Guardadas en `results/` y `paper/`.
