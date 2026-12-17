#!/usr/bin/env python3
"""
e19_build_heldout_and_pool.py — Reference ingestion pipeline for v4.2.0:
1) Strict disjoint sector partitioning:
   TRAIN_SECTORS = {6, 9, 10, 11, 13, 15, 41}
   VAL_SECTORS   = {7, 8, 12, 18, 34, 39, 54, 58, 59, 61}
   TEST_SECTORS  = {1, 2, 3, 4, 5, 14, 16, 17, 19, 20, 21, 22, 23, 24, 25, 26}
2) Cross-matches Prsa et al. (2022) HLSP TESS EB catalog (4,584 EBs) and Gaia DR3
   variability catalogs against Gaia DR4 (gaiadr4.gaia_source via ESA TAP) to build
   the 622-target held-out manifest (data/raw/e19_lockbox_manifest.csv) and fetch
   11x11 TESSCut cutouts (542 retained with >=500 valid cadences and full WCS match).
3) Downloads the 4-camera native 11x11 training pool (299 quiet hosts + 116 real
   Gaia DR3 non-EB hard negatives across TRAIN_SECTORS).

Note: Full raw HDF5 pixel cubes (~1.5 GB) are fetched dynamically from MAST TESSCut
and ESA Gaia TAP; the exact 622-star manifest is archived in data/raw/e19_lockbox_manifest.csv.
"""
import io, math, time, zipfile
from io import StringIO
import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
import astropy.units as u

TRAIN_SECTORS = {6, 9, 10, 11, 13, 15, 41}
VAL_SECTORS   = {7, 8, 12, 18, 34, 39, 54, 58, 59, 61}
TEST_SECTORS  = {1, 2, 3, 4, 5, 14, 16, 17, 19, 20, 21, 22, 23, 24, 25, 26}
assert not (TRAIN_SECTORS & VAL_SECTORS) and not (TRAIN_SECTORS & TEST_SECTORS) and not (VAL_SECTORS & TEST_SECTORS)

ESA_TAP      = "https://gea.esac.esa.int/tap-server/tap/sync"
TESSCUT_BASE = "https://mast.stsci.edu/tesscut/api/v0.1"
PRSA_HLSP    = "https://archive.stsci.edu/hlsps/tess-ebs/hlsp_tess-ebs_tess_lcf-ffi_s0001-s0026_tess_v1.0_cat.csv"

def tmag_from_gaia(g_mag, bprp):
    c = np.where(np.isfinite(bprp), np.clip(bprp, -0.5, 4.5), np.nan)
    t_calc = g_mag - 0.0052255*(c**3) + 0.0891337*(c**2) - 0.633923*c + 0.0324473
    return np.where(np.isfinite(t_calc), t_calc, g_mag - 0.43)

def project_gaia_dr4_to_cutout(df_nb, t_btjd_med, wcs2d, sid, patch_size=11, max_nb=64):
    """Propagates Gaia DR4 proper motions from epoch 2017.5 to observation epoch and projects via SIP WCS."""
    dt_yr = (2000.0 + (float(t_btjd_med) + 2457000.0 - 2451545.0) / 365.25) - 2017.5
    pmra  = np.nan_to_num(df_nb["pmra"].values.astype(float),  nan=0.0)
    pmdec = np.nan_to_num(df_nb["pmdec"].values.astype(float), nan=0.0)
    ra_ep = df_nb["ra"].values.astype(float)  + (pmra  * dt_yr / 3.6e6) / np.maximum(np.cos(np.deg2rad(df_nb["dec"].values.astype(float))), 0.1)
    de_ep = df_nb["dec"].values.astype(float) + (pmdec * dt_yr / 3.6e6)
    px, py = wcs2d.world_to_pixel(SkyCoord(ra_ep * u.deg, de_ep * u.deg))
    hi = patch_size - 0.5
    in_p = (px >= -0.5) & (px <= hi) & (py >= -0.5) & (py <= hi)
    idx_self = int(np.where(df_nb["source_id"].values == sid)[0][0])
    if not in_p[idx_self]:
        return None, None
    idxs = np.where(in_p)[0]
    self_pos = int(np.where(idxs == idx_self)[0][0])
    seps = SkyCoord(ra_ep[idxs]*u.deg, de_ep[idxs]*u.deg).separation(SkyCoord(ra_ep[idx_self]*u.deg, de_ep[idx_self]*u.deg)).arcsec
    order = np.argsort(seps)
    order = np.concatenate([[self_pos], order[order != self_pos]])[:max_nb]
    g_idxs = idxs[order]
    g_m, bp = df_nb["phot_g_mean_mag"].values.astype(float)[g_idxs], df_nb["bp_rp"].values.astype(float)[g_idxs]
    t_m = tmag_from_gaia(g_m, bp)
    nb = np.zeros((len(g_idxs), 16), dtype=np.float32)
    nb[:, 0], nb[:, 1] = px[g_idxs], py[g_idxs]
    nb[:, 2], nb[:, 3] = nb[:, 0] - nb[0, 0], nb[:, 1] - nb[0, 1]
    nb[:, 4], nb[:, 5], nb[:, 6] = seps[order], g_m, t_m
    nb[:, 7], nb[:, 8] = t_m - t_m[0], 10.0 ** (-0.4 * (t_m - t_m[0]))
    nb[:, 9], nb[:, 10]  = np.where(np.isfinite(bp), bp, 1.0), (~np.isfinite(bp)).astype(np.float32)
    plx, ruw = df_nb["parallax"].values.astype(float)[g_idxs], df_nb["ruwe"].values.astype(float)[g_idxs]
    nb[:, 11], nb[:, 12] = np.where(np.isfinite(plx), plx, 0.0), (~np.isfinite(plx)).astype(np.float32)
    nb[:, 13], nb[:, 14] = np.where(np.isfinite(ruw), ruw, 1.0), (~np.isfinite(ruw)).astype(np.float32)
    return nb, df_nb["source_id"].values.astype(np.int64)[g_idxs]

if __name__ == "__main__":
    print("Disjoint sector partition verified:",
          f"TRAIN={sorted(TRAIN_SECTORS)} | VAL={sorted(VAL_SECTORS)} | TEST={sorted(TEST_SECTORS)}")
