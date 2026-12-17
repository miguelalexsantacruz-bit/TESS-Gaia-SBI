#!/usr/bin/env python3
"""
e21_evaluate_heldout_and_baselines.py — Physical baseline implementations
(Phys-PSF BLS + TESS-Localize multi-harmonic PRF fitter) and evaluation utilities
used on the 542-star held-out real-sky benchmark.
"""
import math
import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import least_squares
from astropy.timeseries import BoxLeastSquares
import v4_core

BLS_PERS = 1.0 / np.linspace(1.0 / 12.0, 1.0 / 0.40, 3000)
BLS_DURS = np.array([0.025, 0.05, 0.08, 0.13, 0.20, 0.28])

def run_bls_3x3(c30, t30, patch_size=11):
    """Two-pass 24.5h detrending on central 3x3 aperture + 3,000-frequency BLS."""
    _, _, _, _, border = v4_core._GRIDS[patch_size]
    mid = patch_size // 2
    bg = np.nanmedian(c30[:, border], axis=1)
    c_bg = c30 - bg[:, None, None]
    med_img = np.nanmedian(c_bg, axis=0)
    f_ref = max(float(np.nansum(np.maximum(med_img[mid-1:mid+2, mid-1:mid+2], 0.0))), 10.0)
    lc = np.nan_to_num(np.nansum(c_bg[:, mid-1:mid+2, mid-1:mid+2] - med_img[None, mid-1:mid+2, mid-1:mid+2], axis=(1, 2)) / f_ref, nan=0.0)
    tr1 = median_filter(lc, size=49, mode="nearest")
    r1  = lc - tr1
    mad1 = 1.4826 * float(np.median(np.abs(r1))) + 1e-6
    lc_det = lc - median_filter(np.where(r1 < -2.5 * mad1, tr1, lc), size=49, mode="nearest")
    t_rel = t30 - t30[0]
    res = BoxLeastSquares(t_rel, lc_det).power(BLS_PERS, BLS_DURS, objective="snr")
    ib  = int(np.argmax(res.power))
    sde = float((float(res.power[ib]) - float(np.median(res.power))) / max(float(np.std(res.power)), 1e-9))
    return c_bg, t_rel, float(res.period[ib]), float(res.duration[ib]), float(res.transit_time[ib]), sde

def phys_psf_fit_stars(c_bg, t_rel, per, dur, t0_b, nb, patch_size=11):
    """Bounded WLS PSF fit over local out-of-transit minus in-transit difference image."""
    ph = ((t_rel - t0_b + 0.5 * per) % per) - 0.5 * per
    m_in  = np.abs(ph) <= (0.5 * dur)
    m_oot = (np.abs(ph) > 0.75 * dur) & (np.abs(ph) <= 3.0 * dur)
    if np.sum(m_oot) < 15:
        m_oot = np.abs(ph) > (0.75 * dur)
    if np.sum(m_in) < 2 or np.sum(m_oot) < 5:
        return 0, (1 if len(nb) > 1 else 0), 0.0, 0.0
    diff = np.nanmedian(c_bg[m_oot], axis=0) - np.nanmedian(c_bg[m_in], axis=0)
    sig_p = 1.4826 * np.nanmedian(np.abs(c_bg[m_oot] - np.nanmedian(c_bg[m_oot], axis=0, keepdims=True)), axis=0)
    w = 1.0 / np.maximum(sig_p**2 * (1.0 / np.sum(m_in) + 1.0 / np.sum(m_oot)), 1.0)
    chi2_null = float(np.sum(w * (diff**2)))
    n_k = min(len(nb), 32)
    chi2s = np.full(n_k, chi2_null, dtype=np.float64)
    for k in range(n_k):
        psf_k = v4_core.eval_psf_patch(nb[k, 0], nb[k, 1], patch_size=patch_size)
        f0_max = 1.15 * (10.0 ** (-0.4 * (float(nb[k, 6]) - v4_core.PSF_S41["zp"])))
        amp = float(np.clip(np.sum(w * diff * psf_k) / max(float(np.sum(w * (psf_k**2))), 1e-9), 0.0, max(f0_max, 50.0)))
        chi2s[k] = float(np.sum(w * ((diff - amp * psf_k)**2)))
    gains = chi2_null - chi2s
    best_all = int(np.argmax(gains))
    best_nb  = int(1 + np.argmax(gains[1:])) if n_k > 1 else 0
    return best_all, best_nb, float(gains[best_all]), float(gains[best_nb] - gains[0]) if n_k > 1 else -999.0

def tess_localize_harmonic_prf(c_bg, t_rel, freq_d, nb, patch_size=11):
    """Higgins & Bell (2023) multi-harmonic (f,2f,3f) per-pixel fit + 2D PRF covariance + Gaia Mahalanobis likelihood."""
    P = patch_size
    n_k = min(len(nb), 32)
    t_c = t_rel - np.mean(t_rel)
    t_s = t_c / max(float(np.std(t_c)), 1.0)
    cols = [np.ones_like(t_c), t_s, t_s**2]
    for h in (1, 2, 3):
        ang = 2.0 * math.pi * (h * freq_d) * t_c
        cols.extend([np.cos(ang), np.sin(ang)])
    X = np.column_stack(cols)
    Y = np.nan_to_num(c_bg.reshape(len(t_c), P * P), nan=0.0)
    B = np.linalg.pinv(X) @ Y
    s2 = np.sum((Y - X @ B)**2, axis=0) / max(len(t_c) - X.shape[1], 1)
    xtx_d = np.diag(np.linalg.pinv(X.T @ X))
    amp2 = sum(B[3+2*h]**2 + B[4+2*h]**2 for h in range(3))
    v_amp = sum(s2 * (xtx_d[3+2*h] + xtx_d[4+2*h]) for h in range(3))
    amp_map = np.sqrt(np.maximum(amp2, 0.0)).reshape(P, P)
    sig_map = np.sqrt(np.maximum(v_amp, 1e-6)).reshape(P, P)
    y_pk, x_pk = np.unravel_index(np.argmax(amp_map[1:P-1, 1:P-1]), (P - 2, P - 2))
    sol = least_squares(
        lambda p: ((amp_map - p[2] * v4_core.eval_psf_patch(p[0], p[1], P)) / sig_map).ravel(),
        x0=[float(x_pk + 1), float(y_pk + 1), max(float(np.max(amp_map[1:P-1, 1:P-1])) * 3.0, 1.0)],
        bounds=([0.0, 0.0, 0.0], [P - 1.0, P - 1.0, 1e9]), max_nfev=80,
    )
    xf, yf, af = float(sol.x[0]), float(sol.x[1]), float(sol.x[2])
    red_chi2 = float(np.sum(sol.fun**2)) / max(P * P - 3, 1)
    cov_xy = np.linalg.pinv(sol.jac.T @ sol.jac)[:2, :2] * max(red_chi2, 1.0) + np.eye(2) * (0.04**2)
    inv_cov = np.linalg.pinv(cov_xy)
    ll = np.zeros(n_k, dtype=np.float64)
    for k in range(n_k):
        dr = np.array([nb[k, 0] - xf, nb[k, 1] - yf])
        f_star = 10.0 ** (-0.4 * (float(nb[k, 6]) - v4_core.PSF_S41["zp"]))
        pen = 0.0 if af <= 1.5 * f_star else 10.0 * ((af / max(f_star, 1.0)) - 1.5)
        ll[k] = -0.5 * float(dr @ inv_cov @ dr) - pen
    ll -= np.max(ll); p = np.exp(ll); p /= np.sum(p)
    return int(np.argmax(p)), (int(1 + np.argmax(p[1:])) if n_k > 1 else 0), float(p[0]), float(np.sum(p[1:]))
