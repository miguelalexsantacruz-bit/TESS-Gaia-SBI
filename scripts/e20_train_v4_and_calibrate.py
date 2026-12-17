#!/usr/bin/env python3
"""
e20_train_v4_and_calibrate.py — Core training and independent validation calibration
logic for SpatioTemporalGaiaAttr v4.2.0 (uses v4_core.py):
- Loss: CE(z_33, k_true) + 0.40 * NLL(P_3, y_3), AdamW (lr=1.5e-3, wd=1e-4, cosine decay).
- Experiments:
  1) 10-seed M11-v4-S41 + complete branch ablations (NoGNN, NoCNN, NoGaia, NoTCN, NoGrid).
  2) 4-Fold Spatial CV rotating Cygnus S41 quadrants (Tiles 0-3).
  3) Diagnostic LOSO Sector 13 (trained strictly on {6,9,10,11,15}, evaluated on held-out S13).
  4) Production 5-seed M11-v4-7x7 and M11-v4-11x11 (trained on all TRAIN_SECTORS, never evaluated on S13).
  5) Independent validation calibration (scalar T_sc, vector T_vec, split conformal LAC alpha=0.10)
     fitted strictly on real Vela+Norma cutouts (N=126, Sectors 8 and 39).
"""
import math
import numpy as np
from scipy.optimize import minimize
import torch
import torch.nn.functional as F
import v4_core

def compute_v4_loss(lg33, y3, y_node, lam_3cls=0.40):
    p33 = torch.softmax(lg33.float(), dim=-1)
    p3  = torch.stack([p33[:, v4_core.NULL_IDX], p33[:, 0], p33[:, 1:v4_core.NULL_IDX].sum(-1)], dim=-1).clamp(min=1e-7)
    return F.cross_entropy(lg33, y_node) + lam_3cls * F.nll_loss(torch.log(p3), y3)

def apply_logit_calibration(lg33, temp=1.0, b_c1=0.0, b_c2=0.0):
    """Applies scalar temperature and optional class biases in logit space (exact neighbor Top-1 invariance)."""
    lg = np.asarray(lg33, dtype=np.float64) / max(float(temp), 0.05)
    lg[:, 0] += float(b_c1)
    lg[:, 1:v4_core.NULL_IDX] += float(b_c2)
    lg -= np.max(lg, axis=1, keepdims=True)
    e = np.exp(lg)
    p33 = e / np.sum(e, axis=1, keepdims=True)
    return p33, v4_core.probs33_to_probs3(p33)

def fit_validation_calibration(lg33_val, y3_val):
    """Fits scalar T_sc, regularized vector (T_vec, b1, b2), and Split Conformal LAC quantiles on validation only."""
    def nll(T, b1, b2, reg=0.005):
        _, p3 = apply_logit_calibration(lg33_val, T, b1, b2)
        return float(-np.mean(np.log(np.clip(p3[np.arange(len(y3_val)), y3_val], 1e-7, 1.0)))) + reg * (b1**2 + b2**2)

    r_sc = minimize(lambda x: nll(x[0], 0.0, 0.0, 0.0), x0=[1.2], bounds=[(0.3, 5.0)], method="L-BFGS-B")
    T_sc = float(r_sc.x[0])
    r_vc = minimize(lambda x: nll(x[0], x[1], x[2], 0.005), x0=[T_sc, 0.0, 0.0],
                    bounds=[(0.3, 8.0), (-5.0, 5.0), (-8.0, 5.0)], method="L-BFGS-B")
    _, p3_sc = apply_logit_calibration(lg33_val, T_sc, 0.0, 0.0)
    scores = 1.0 - p3_sc[np.arange(len(y3_val)), y3_val]
    n = len(y3_val)
    q90_sc = float(np.quantile(scores, min(1.0, math.ceil((n + 1) * 0.90) / n), method="higher"))
    return {"T_scalar": T_sc, "T_vec": float(r_vc.x[0]), "b_c1": float(r_vc.x[1]), "b_c2": float(r_vc.x[2]), "q90_temp_only": q90_sc}

if __name__ == "__main__":
    m7  = v4_core.SpatioTemporalGaiaAttrV4(patch_size=7)
    m11 = v4_core.SpatioTemporalGaiaAttrV4(patch_size=11)
    print(f"SpatioTemporalGaiaAttr v4 ready | params 7x7={v4_core.count_parameters(m7):,} | 11x11={v4_core.count_parameters(m11):,}")
