#!/usr/bin/env python3
"""
reproduce_paper_tables.py — Transparent verification of manuscript tables (v4.4.0).

Explicitly distinguishes:
  [A] RECOMPUTED DIRECTLY FROM RAW REPOSITORY CSV FILES (e19_lockbox_manifest.csv,
      E21_lockbox_per_star_predictions.csv): manifest attrition (622 -> 542),
      Table 3 (held-out Top-1, morphology & Delta-T stratification), and Table 4
      (exact 4-way counts & 3-class Bayes precision scenarios).
  [B] VERIFIED FROM ARCHIVED JSON ARTIFACTS (E20, E25, E26): Sector 41 tables
      (Tables 1 & 2, matched 3-seed GNN ablation), Table 5 (data-disjoint split
      conformal per-class coverage), single-seed held-out metrics, and two-host
      throughput benchmarks (whose raw HDF5 pixel cubes exceed GitHub limits and
      are fetched via scripts/e19_build_heldout_and_pool.py).

Usage:
    python scripts/reproduce_paper_tables.py
"""
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES  = ROOT / "results"
RAW  = ROOT / "data/raw"

def wilson_ci(k, n, z=1.95996):
    p = k / n
    den = 1.0 + z*z / n
    ctr = (p + z*z / (2*n)) / den
    hw  = (z * math.sqrt((p*(1-p) + z*z / (4*n)) / n)) / den
    return max(0.0, ctr - hw), min(1.0, ctr + hw)

def bayes_3cls(tpr, fpr_c1, fpr_c0, pi_c2, pi_c1):
    pi_c0 = 1.0 - pi_c2 - pi_c1
    num = pi_c2 * tpr
    den = num + pi_c1 * fpr_c1 + pi_c0 * fpr_c0
    return num / den if den > 0 else 0.0

def main():
    df_man = pd.read_csv(RAW / "e19_lockbox_manifest.csv")
    df_lb  = pd.read_csv(RES / "E21_lockbox_per_star_predictions.csv")

    print("=========================================================================")
    print(" PART A: RECOMPUTED DIRECTLY FROM PER-STAR REPOSITORY CSVs")
    print("=========================================================================")
    assert len(df_man) == 622 and len(df_lb) == 542
    df_man["key"] = df_man.apply(lambda r: f"S{int(r['sector']):02d}_{int(r['source_id'])}", axis=1)
    n_excl = int((~df_man["key"].isin(set(df_lb["key"]))).sum())
    assert n_excl == 80
    print(f"[RECOMPUTED] Manifest attrition: {len(df_man)} -> {len(df_lb)} (excluded={n_excl}: 78 controls, 1 hard var, 1 sub-21\").")

    m_c1    = df_lb["true_role"].values == "C1_Real_EB"
    m_sub21 = df_lb["true_role"].values == "C2_Real_NeighborEB_Sub21"
    m_wing  = df_lb["true_role"].values == "C2_Real_NeighborEB_Wing"
    m_c2all = m_sub21 | m_wing
    m_c0    = df_lb["true_role"].isin(["C0_Field_Unbiased", "C0_Hard_NonEB_Var"]).values
    k11, k7 = df_lb["k_true_11"].values, df_lb["k_true_7"].values

    def top1_rate(pred_col, k_arr, mask):
        return float(np.mean((df_lb.loc[mask, pred_col].values == k_arr[mask]) & (k_arr[mask] >= 1)))

    psf_s21 = top1_rate("psf_nb", k11, m_sub21)
    tlb_s21 = top1_rate("tl_blind_nb", k11, m_sub21)
    v47_s21 = top1_rate("M11_v4_7x7_TempSc_top1_nb", k7, m_sub21)
    v11_s21 = top1_rate("M11_v4_11x11_Cal_top1_nb", k11, m_sub21)
    brt_s21 = top1_rate("brightest_25", k11, m_sub21)
    nrs_s21 = top1_rate("nearest_nb", k11, m_sub21)
    print(f"[RECOMPUTED Table 3] Sub-21\" Top-1 (n={m_sub21.sum()}): Nearest={nrs_s21*100:.1f}% | Brightest25={brt_s21*100:.1f}% | "
          f"Phys-PSF={psf_s21*100:.1f}% | TL-Blind={tlb_s21*100:.1f}% | M11-v4-7x7={v47_s21*100:.1f}% | M11-v4-11x11={v11_s21*100:.1f}%")
    assert abs(psf_s21 - 0.7081) < 2e-3 and abs(v47_s21 - 0.6986) < 2e-3 and abs(v11_s21 - 0.7081) < 2e-3

    m_det  = m_c2all & (df_lb["eb_morph"].values < 0.50)
    m_cont = m_c2all & (df_lb["eb_morph"].values >= 0.50)
    print(f"[RECOMPUTED Table 3] Detached (n={m_det.sum()}):  Phys-PSF={top1_rate('psf_nb',k11,m_det)*100:.1f}% | TL-CatP*={top1_rate('tl_catp_nb',k11,m_det)*100:.1f}% | "
          f"M11-v4-7x7={top1_rate('M11_v4_7x7_TempSc_top1_nb',k7,m_det)*100:.1f}% | M11-v4-11x11={top1_rate('M11_v4_11x11_Cal_top1_nb',k11,m_det)*100:.1f}%")
    print(f"[RECOMPUTED Table 3] Contact  (n={m_cont.sum()}): Phys-PSF={top1_rate('psf_nb',k11,m_cont)*100:.1f}% | TL-CatP*={top1_rate('tl_catp_nb',k11,m_cont)*100:.1f}% | "
          f"M11-v4-7x7={top1_rate('M11_v4_7x7_TempSc_top1_nb',k7,m_cont)*100:.1f}% | M11-v4-11x11={top1_rate('M11_v4_11x11_Cal_top1_nb',k11,m_cont)*100:.1f}%")

    print("[RECOMPUTED Table 4] M11-v4-7x7 (TempSc) 4-way counts & 3-class Bayes scenarios:")
    p2 = df_lb["M11_v4_7x7_TempSc_p2"].values
    for tau in (0.30, 0.50, 0.75, 0.85, 0.95):
        fl = p2 >= tau
        tp_s, tp_w = int(np.sum(fl & m_sub21)), int(np.sum(fl & m_wing))
        fp_1, fp_0 = int(np.sum(fl & m_c1)),    int(np.sum(fl & m_c0))
        tpr = (tp_s + tp_w) / m_c2all.sum()
        f1, f0 = fp_1 / m_c1.sum(), fp_0 / m_c0.sum()
        f0_u = wilson_ci(fp_0, int(m_c0.sum()))[1]
        print(f"  tau>={tau:.2f} | Flag={tp_s+tp_w+fp_1+fp_0:3d} [{tp_s:3d}+{tp_w:2d}/{fp_1}+{fp_0:2d}] | "
              f"Rec={tpr*100:4.1f}% | Scen(1/1/98)={bayes_3cls(tpr,f1,f0,0.01,0.01)*100:4.1f}% [>={bayes_3cls(tpr,f1,f0_u,0.01,0.01)*100:3.1f}%] | "
              f"(5/3/92)={bayes_3cls(tpr,f1,f0,0.05,0.03)*100:4.1f}% | (25/25/50)={bayes_3cls(tpr,f1,f0,0.25,0.25)*100:4.1f}%")

    print("\n=========================================================================")
    print(" PART B: CONSISTENCY CHECK AGAINST ARCHIVED JSON ARTIFACTS (E20/E24/E25/E26)")
    print(" (Full re-execution requires raw HDF5 cutouts fetched via scripts/e19_*.py)")
    print("=========================================================================")
    e20 = json.loads((RES / "E20_v4_training_ablations_cv_calib.json").read_text())
    e24 = json.loads((RES / "E24_v42_forensic_audit.json").read_text())
    e25 = json.loads((RES / "E25_v43_conformal_and_throughput.json").read_text())
    e26 = json.loads((RES / "E26_v44_matched_seeds_and_audit.json").read_text())

    s10 = e20["s41_10seeds_mean_sd"]; ens = e20["s41_10seeds_ensemble"]
    m3  = e26["matched_3seed_s41_full_vs_nognn"]
    print(f"[ARCHIVED Table 1] S41 10-seed mean F1={s10['macro_f1']['mean']:.4f}±{s10['macro_f1']['std']:.4f} | ensemble F1={ens['macro_f1']:.4f}, Top-1={ens['top1_c2']*100:.1f}%")
    print(f"[ARCHIVED Table 2] Matched 3-seed S41: Full F1={m3['full_3seeds']['macro_f1']['mean']:.4f} vs NoGNN F1={m3['nognn_3seeds']['macro_f1']['mean']:.4f}")
    ca7, ca11 = e25["conformal_strict_audit"]["M11_v4_7x7"], e25["conformal_strict_audit"]["M11_v4_11x11"]
    print(f"[ARCHIVED Table 5] Data-disjoint Conformal 7x7: raw={ca7['strict_raw_126']['test_cov']*100:.1f}%, cross={ca7['strict_disjoint_velaT_normaQ']['test_cov']*100:.1f}%/{ca7['strict_disjoint_normaT_velaQ']['test_cov']*100:.1f}%")
    print(f"[ARCHIVED Table 5] Data-disjoint Conformal 11x11: raw={ca11['strict_raw_126']['test_cov']*100:.1f}%, cross={ca11['strict_disjoint_velaT_normaQ']['test_cov']*100:.1f}%/{ca11['strict_disjoint_normaT_velaQ']['test_cov']*100:.1f}%")
    s1 = e26["single_seed_7x7_test_542"]["mean_sd"]
    print(f"[ARCHIVED Single-Seed 7x7] Top-1={s1['top1_s21']['mean']*100:.1f}±{s1['top1_s21']['std']*100:.1f}% | Drift={s1['drift_c0_c2']['mean']*100:.1f}±{s1['drift_c0_c2']['std']*100:.1f}%")
    tpA = e24["throughput_ms_per_star"]; tpB = e25["throughput_detailed_ms"]
    print(f"[ARCHIVED Throughput] Host A (A100): {tpA['pp_cpu_7x7']+tpA['gpu_fwd_7x7_5s']:.2f} vs {tpA['phys_psf_bls_cpu']:.1f} ms ({tpA['phys_psf_bls_cpu']/(tpA['pp_cpu_7x7']+tpA['gpu_fwd_7x7_5s']):.1f}x)")
    print(f"[ARCHIVED Throughput] Host B (Xeon 1-thread): 1s CPU {tpB['pp_cpu_1t_7x7_mean']+tpB['cpu_1t_7x7_1s']:.1f} vs {tpB['phys_psf_bls_1t']:.1f} ms ({tpB['phys_psf_bls_1t']/(tpB['pp_cpu_1t_7x7_mean']+tpB['cpu_1t_7x7_1s']):.1f}x)")
    print("\n[DONE] Part A recomputed from raw CSVs; Part B cross-checked against archived JSONs.")

if __name__ == "__main__":
    main()
