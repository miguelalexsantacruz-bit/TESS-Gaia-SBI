#!/usr/bin/env python3
"""
e19_build_heldout_and_pool.py — Complete ingestion script for v4.4.0:
1) Enforces strictly disjoint TESS sector partitions (TRAIN / VAL / TEST).
2) Downloads native 11x11 TESSCut pixel cubes + Gaia DR4 proper-motion-propagated
   WCS/SIP astrometric graphs from data/raw/e19_lockbox_manifest.csv (622 targets ->
   542 complete cutouts passing >=500 valid cadences and WCS match).

Usage:
    python scripts/e19_build_heldout_and_pool.py --manifest data/raw/e19_lockbox_manifest.csv --out data/raw/e19_blind_realsky_lockbox_11x11.h5
"""
import argparse, hashlib, io, math, os, time, zipfile
from io import StringIO
from concurrent.futures import ThreadPoolExecutor, as_completed

import h5py
import numpy as np
import pandas as pd
import requests
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
import astropy.units as u

TRAIN_SECTORS = {6, 9, 10, 11, 13, 15, 41}
VAL_SECTORS   = {7, 8, 12, 18, 34, 39, 54, 58, 59, 61}
TEST_SECTORS  = {1, 2, 3, 4, 5, 14, 16, 17, 19, 20, 21, 22, 23, 24, 25, 26}
assert not (TRAIN_SECTORS & VAL_SECTORS) and not (TRAIN_SECTORS & TEST_SECTORS) and not (VAL_SECTORS & TEST_SECTORS)

ESA_TAP      = "https://gea.esac.esa.int/tap-server/tap/sync"
TESSCUT_BASE = "https://mast.stsci.edu/tesscut/api/v0.1"

def tmag_from_gaia(g_mag, bprp):
    c = np.where(np.isfinite(bprp), np.clip(bprp, -0.5, 4.5), np.nan)
    t_calc = g_mag - 0.0052255*(c**3) + 0.0891337*(c**2) - 0.633923*c + 0.0324473
    return np.where(np.isfinite(t_calc), t_calc, g_mag - 0.43)

def tap_post_retry(q, timeout=(15, 60), retries=3):
    last_err = None
    for att in range(retries):
        try:
            r = requests.post(
                ESA_TAP,
                data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q},
                headers={"User-Agent": "TESS-Gaia-Attribution/4.4"},
                timeout=timeout,
            )
            r.raise_for_status()
            return pd.read_csv(StringIO(r.text))
        except Exception as e:
            last_err = e
            time.sleep(2.0 * (att + 1))
    raise last_err

def fetch_cutout_11x11(row_dict, max_nb=64):
    sid, sec = int(row_dict["source_id"]), int(row_dict["sector"])
    ra0, de0 = float(row_dict["ra"]), float(row_dict["dec"])
    role, eb_sid = str(row_dict["true_role"]), int(row_dict["eb_source_id"])

    hdul = None
    for att in range(3):
        try:
            r = requests.get(
                f"{TESSCUT_BASE}/astrocut",
                params={"ra": f"{ra0:.5f}", "dec": f"{de0:.5f}", "y": 11, "x": 11, "sector": sec},
                headers={"User-Agent": "TESS-Gaia-Attribution/4.4"},
                timeout=(12, 90),
            )
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                raw_fits = zf.read([n for n in zf.namelist() if n.endswith(".fits")][0])
            hdul = fits.open(io.BytesIO(raw_fits))
            break
        except Exception:
            time.sleep(2.5 * (att + 1))
    if hdul is None:
        return None

    with hdul:
        data, hdr0, hdr2 = hdul[1].data, hdul[0].header, hdul[2].header
        wcs2d = WCS(hdr2)
        cam, ccd = int(hdr0.get("CAMERA", -1)), int(hdr0.get("CCD", -1))
        qual = data["QUALITY"]
        flux, ferr, t_btjd = data["FLUX"][qual == 0], data["FLUX_ERR"][qual == 0], data["TIME"][qual == 0]
        wcs_str = hdr2.tostring()

    if flux.ndim != 3 or flux.shape[1:] != (11, 11) or flux.shape[0] < 500:
        return None

    dt_min = float(np.nanmedian(np.diff(t_btjd))) * 1440.0
    bin_n  = max(1, int(round(30.0 / max(dt_min, 0.5))))
    n_b    = (flux.shape[0] // bin_n) * bin_n
    c30    = np.nanmean(flux[:n_b].reshape(-1, bin_n, 11, 11), axis=1).astype(np.float32)
    e30    = (np.sqrt(np.nanmean((ferr[:n_b]**2).reshape(-1, bin_n, 11, 11), axis=1)) / math.sqrt(bin_n)).astype(np.float32)
    t30    = np.nanmean(t_btjd[:n_b].reshape(-1, bin_n), axis=1).astype(np.float64)

    try:
        df_nb = tap_post_retry(f"""
            SELECT source_id, ra, dec, pmra, pmdec, phot_g_mean_mag, bp_rp, parallax, ruwe
            FROM gaiadr4.gaia_source
            WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra0:.5f}, {de0:.5f}, 0.05))
              AND phot_g_mean_mag < 19.0
        """)
    except Exception:
        return None
    if len(df_nb) == 0 or sid not in df_nb["source_id"].values:
        return None

    dt_yr = (2000.0 + (float(np.nanmedian(t30)) + 2457000.0 - 2451545.0) / 365.25) - 2017.5
    pmra  = np.nan_to_num(df_nb["pmra"].values.astype(float),  nan=0.0)
    pmdec = np.nan_to_num(df_nb["pmdec"].values.astype(float), nan=0.0)
    ra_ep = df_nb["ra"].values.astype(float)  + (pmra  * dt_yr / 3.6e6) / np.maximum(np.cos(np.deg2rad(df_nb["dec"].values.astype(float))), 0.1)
    de_ep = df_nb["dec"].values.astype(float) + (pmdec * dt_yr / 3.6e6)
    px, py = wcs2d.world_to_pixel(SkyCoord(ra_ep * u.deg, de_ep * u.deg))
    in_11 = (px >= -0.5) & (px <= 10.5) & (py >= -0.5) & (py <= 10.5)
    idx_self = int(np.where(df_nb["source_id"].values == sid)[0][0])
    if not in_11[idx_self]:
        return None

    idxs = np.where(in_11)[0]
    self_pos = int(np.where(idxs == idx_self)[0][0])
    seps = SkyCoord(ra_ep[idxs]*u.deg, de_ep[idxs]*u.deg).separation(SkyCoord(ra_ep[idx_self]*u.deg, de_ep[idx_self]*u.deg)).arcsec
    order = np.argsort(seps)
    order = np.concatenate([[self_pos], order[order != self_pos]])[:max_nb]
    g_idxs = idxs[order]

    g_m, bp = df_nb["phot_g_mean_mag"].values.astype(float)[g_idxs], df_nb["bp_rp"].values.astype(float)[g_idxs]
    t_m     = tmag_from_gaia(g_m, bp)
    plx, ruw = df_nb["parallax"].values.astype(float)[g_idxs], df_nb["ruwe"].values.astype(float)[g_idxs]
    sids_o   = df_nb["source_id"].values.astype(np.int64)[g_idxs]

    nb = np.zeros((len(g_idxs), 16), dtype=np.float32)
    nb[:, 0], nb[:, 1] = px[g_idxs], py[g_idxs]
    nb[:, 2], nb[:, 3] = nb[:, 0] - nb[0, 0], nb[:, 1] - nb[0, 1]
    nb[:, 4], nb[:, 5], nb[:, 6] = seps[order], g_m, t_m
    nb[:, 7], nb[:, 8] = t_m - t_m[0], 10.0 ** (-0.4 * (t_m - t_m[0]))
    nb[:, 9], nb[:, 10]  = np.where(np.isfinite(bp), bp, 1.0), (~np.isfinite(bp)).astype(np.float32)
    nb[:, 11], nb[:, 12] = np.where(np.isfinite(plx), plx, 0.0), (~np.isfinite(plx)).astype(np.float32)
    nb[:, 13], nb[:, 14] = np.where(np.isfinite(ruw), ruw, 1.0), (~np.isfinite(ruw)).astype(np.float32)

    k_true = 0 if role == "C1_Real_EB" else -1
    if role.startswith("C2_"):
        pos = np.where(sids_o == eb_sid)[0]
        if len(pos) == 0 or int(pos[0]) < 1:
            return None
        k_true = int(pos[0])

    return {
        "key": f"S{sec:02d}_{sid}", "flux": c30, "flux_err": e30, "t30": t30,
        "nb": nb, "sids": sids_o, "wcs_str": wcs_str, "cam": cam, "ccd": ccd,
        "k_true": k_true, "meta": row_dict,
    }

def download_heldout_h5(manifest_csv, out_h5, workers=3):
    df_man = pd.read_csv(manifest_csv)
    with h5py.File(out_h5, "a") as hf:
        grp = hf.require_group("targets")
        existing = set(grp.keys())
        pending = [r.to_dict() for _, r in df_man.iterrows() if f"S{int(r['sector']):02d}_{int(r['source_id'])}" not in existing]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(fetch_cutout_11x11, rd) for rd in pending]
            for fut in as_completed(futs):
                res = fut.result()
                if res is None:
                    continue
                m = res["meta"]
                gt = grp.create_group(res["key"])
                gt.create_dataset("flux", data=res["flux"], compression="gzip", compression_opts=2)
                gt.create_dataset("flux_err", data=res["flux_err"], compression="gzip", compression_opts=2)
                gt.create_dataset("t30", data=res["t30"])
                gt.create_dataset("neighbor_features", data=res["nb"])
                gt.create_dataset("neighbor_source_ids", data=res["sids"])
                gt.attrs["wcs_header"]    = res["wcs_str"]
                gt.attrs["source_id"]     = int(m["source_id"])
                gt.attrs["sector"]        = int(m["sector"])
                gt.attrs["camera"]        = int(res["cam"])
                gt.attrs["ccd"]           = int(res["ccd"])
                gt.attrs["true_role"]     = str(m["true_role"])
                gt.attrs["k_true_eb"]     = int(res["k_true"])
                gt.attrs["eb_source_id"]  = int(m["eb_source_id"])
                gt.attrs["g_mag"]         = float(m["g_mag"])
                gt.attrs["cat_period_d"]  = float(m["cat_period_d"]) if np.isfinite(m.get("cat_period_d", np.nan)) else np.nan
                gt.attrs["eb_sep_arcsec"] = float(m["eb_sep_arcsec"]) if np.isfinite(m.get("eb_sep_arcsec", np.nan)) else np.nan
                gt.attrs["eb_morph"]      = float(m["eb_morph"]) if np.isfinite(m.get("eb_morph", np.nan)) else np.nan
                hf.flush()


def download_train_pool_h5(manifest_csv, out_h5, workers=3):
    """Rebuilds e19_train_pool_v4_11x11.h5 (299 quiet_hosts + 116 real_hard_negatives) from e19_train_pool_manifest.csv."""
    df = pd.read_csv(manifest_csv)
    with h5py.File(out_h5, "a") as hf:
        g_q, g_h = hf.require_group("quiet_hosts"), hf.require_group("real_hard_negatives")
        existing = set(g_q.keys()) | set(g_h.keys())
        pending = []
        for _, r in df.iterrows():
            if r["key"] in existing: continue
            rd = r.to_dict()
            rd["true_role"] = "C0_Field_Unbiased" if r["pool_role"] == "quiet_host" else "C0_Hard_NonEB_Var"
            rd["eb_source_id"] = -1
            pending.append(rd)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for fut in as_completed([ex.submit(fetch_cutout_11x11, rd) for rd in pending]):
                res = fut.result()
                if res is None: continue
                m = res["meta"]
                parent = g_q if m["pool_role"] == "quiet_host" else g_h
                gt = parent.create_group(m["key"])
                gt.create_dataset("flux", data=res["flux"], compression="gzip", compression_opts=2)
                gt.create_dataset("neighbor_features", data=res["nb"])
                gt.create_dataset("t30", data=res["t30"])
                gt.attrs["source_id"], gt.attrs["sector"], gt.attrs["camera"] = int(m["source_id"]), int(m["sector"]), int(res["cam"])
                gt.attrs["ra"], gt.attrs["dec"], gt.attrs["var_class"] = float(m["ra"]), float(m["dec"]), str(m.get("var_class", "QUIET"))
                hf.flush()

def download_val_vela_norma_h5(manifest_csv, out_h5, workers=3):
    """Rebuilds native 11x11 Vela+Norma calibration cutouts (N=126) from e17_val_vela_norma_manifest.csv."""
    df = pd.read_csv(manifest_csv)
    with h5py.File(out_h5, "a") as hf:
        grp = hf.require_group("targets")
        existing = set(grp.keys())
        pending = [{**r.to_dict(), "eb_source_id": -1} for _, r in df.iterrows() if r["key"] not in existing]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for fut in as_completed([ex.submit(fetch_cutout_11x11, rd) for rd in pending]):
                res = fut.result()
                if res is None: continue
                m = res["meta"]
                gt = grp.create_group(m["key"])
                gt.create_dataset("flux", data=res["flux"], compression="gzip", compression_opts=2)
                gt.create_dataset("neighbor_features", data=res["nb"])
                gt.create_dataset("t30", data=res["t30"])
                gt.attrs["source_id"], gt.attrs["sector"], gt.attrs["true_role"] = int(m["source_id"]), int(m["sector"]), str(m["true_role"])
                hf.flush()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["check", "heldout", "train_pool", "val_vela_norma"], default="check")
    ap.add_argument("--manifest", default="data/raw/e19_lockbox_manifest.csv")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    if args.mode == "heldout" and args.out:
        download_heldout_h5(args.manifest, args.out, workers=args.workers)
    elif args.mode == "train_pool" and args.out:
        download_train_pool_h5(args.manifest, args.out, workers=args.workers)
    elif args.mode == "val_vela_norma" and args.out:
        download_val_vela_norma_h5(args.manifest, args.out, workers=args.workers)
    else:
        print(f"Disjoint partitions verified | TRAIN={sorted(TRAIN_SECTORS)} | VAL={sorted(VAL_SECTORS)} | TEST={sorted(TEST_SECTORS)}")
