#!/usr/bin/env python3
"""
e20_train_v4_and_calibrate.py — Complete training, ablation, and independent
validation calibration pipeline for SpatioTemporalGaiaAttr v4 (v4_core.py).

Implements:
- OnTheFlyV4Dataset (camera-balanced hosts, real Gaia DR3 non-EB hard negatives,
  full-cutout wing injections, two-variable blends, randomized PSF, 90-deg rotations).
- Deadlock-free ThreadPoolExecutor batch pipeline (iter_batches_threaded).
- train_v4_model() with AdamW (lr=1.5e-3, wd=1e-4), CosineAnnealingLR, AMP (bf16/fp16),
  gradient clipping 2.0, and loss CE(z_33, k_true) + 0.40 * NLL(P_3, y_3).
- Independent scalar/vector calibration and data-disjoint Split Conformal LAC evaluation.

Usage (production 5-seed training example):
    python scripts/e20_train_v4_and_calibrate.py --pool data/raw/e19_train_pool_v4_11x11.h5 --patch 7 --out_dir models/e20_v4_models
"""
import argparse, math, os, sys, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import f1_score
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import v4_core

BRANCH_ABLATIONS = {
    "Abl_NoGNN":  {"patch_size": 7, "use_tcn": True,  "use_cnn": True,  "use_gaia": True,  "use_grid_sample": True,  "use_gnn": False},
    "Abl_NoCNN":  {"patch_size": 7, "use_tcn": True,  "use_cnn": False, "use_gaia": True,  "use_grid_sample": True,  "use_gnn": True},
    "Abl_NoGaia": {"patch_size": 7, "use_tcn": True,  "use_cnn": True,  "use_gaia": False, "use_grid_sample": True,  "use_gnn": True},
    "Abl_NoTCN":  {"patch_size": 7, "use_tcn": False, "use_cnn": True,  "use_gaia": True,  "use_grid_sample": True,  "use_gnn": True},
    "Abl_NoGrid": {"patch_size": 7, "use_tcn": True,  "use_cnn": True,  "use_gaia": True,  "use_grid_sample": False, "use_gnn": True},
}

class OnTheFlyV4Dataset:
    def __init__(self, quiet_hosts, hard_negs=None, patch_size=7, n_samples=3600, base_seed=42,
                 randomize_psf=True, wing_prob=0.30, two_var_prob=0.20, real_hard_prob=0.25, camera_balanced=True):
        self.quiet_hosts, self.hard_negs = quiet_hosts, (hard_negs or [])
        self.patch_size, self.n_samples = patch_size, n_samples
        self.base_seed, self.epoch_seed = base_seed, base_seed
        self.randomize_psf, self.wing_prob = randomize_psf, wing_prob
        self.two_var_prob = two_var_prob
        self.real_hard_prob = real_hard_prob if len(self.hard_negs) > 0 else 0.0
        self.camera_balanced = camera_balanced
        self.by_cam = {}
        for h in quiet_hosts:
            self.by_cam.setdefault(int(h.get("camera", 1)), []).append(h)
        self.cams = sorted(self.by_cam.keys())

    def set_epoch(self, ep):
        self.epoch_seed = self.base_seed * 100000 + ep * 1000

    def __len__(self):
        return self.n_samples

    def _pick_host(self, rng):
        if self.camera_balanced:
            lst = self.by_cam[self.cams[int(rng.integers(0, len(self.cams)))]]
            return lst[int(rng.integers(0, len(lst)))]
        return self.quiet_hosts[int(rng.integers(0, len(self.quiet_hosts)))]

    def __getitem__(self, idx):
        rng  = np.random.default_rng(self.epoch_seed + idx * 43)
        cls3 = idx % 3
        zp_j = v4_core.PSF_S41["zp"] + (float(rng.normal(0.0, 0.08)) if self.randomize_psf else 0.0)
        if cls3 == 0:
            y_node = v4_core.NULL_IDX
            u_neg = rng.random()
            if u_neg < self.real_hard_prob:
                hn = self.hard_negs[int(rng.integers(0, len(self.hard_negs)))]
                cube, nb = hn["cube"].copy(), hn["nb"]
                if rng.random() < 0.25:
                    cube = v4_core.inject_scattered_light_v4(cube, rng)
            else:
                h = self._pick_host(rng)
                cube, nb = h["cube"].copy(), h["nb"]
                if u_neg < self.real_hard_prob + 0.45:
                    k_v = 0 if rng.random() < 0.50 else int(rng.choice(h["sub21"]))
                    f0_v = 10.0 ** (-0.4 * (float(nb[k_v, 6]) - zp_j))
                    df_v = v4_core.simulate_hard_non_eb_v4(h["t30"], rng)
                    psf_v = v4_core.eval_psf_patch(nb[k_v, 0], nb[k_v, 1], self.patch_size, self.randomize_psf, rng)
                    cube = cube + (f0_v * df_v[:, None, None] * psf_v[None, :, :]).astype(np.float32)
                elif u_neg < self.real_hard_prob + 0.65:
                    cube = v4_core.inject_scattered_light_v4(cube, rng)
        else:
            h = self._pick_host(rng)
            cube, nb = h["cube"].copy(), h["nb"]
            if cls3 == 1:
                k_star = 0
            else:
                wing_cand = h.get("wing_nb", np.array([], dtype=int))
                k_star = int(rng.choice(wing_cand)) if (len(wing_cand) > 0 and rng.random() < self.wing_prob) else int(rng.choice(h["sub21"]))
            y_node = k_star
            f0_k = 10.0 ** (-0.4 * (float(nb[k_star, 6]) - zp_j))
            df_k = v4_core.simulate_eb_delta_flux_v4(h["t30"], rng)
            psf_k = v4_core.eval_psf_patch(nb[k_star, 0], nb[k_star, 1], self.patch_size, self.randomize_psf, rng)
            cube = cube + (f0_k * df_k[:, None, None] * psf_k[None, :, :]).astype(np.float32)
            if rng.random() < self.two_var_prob and len(h["sub21"]) > 0:
                k_other = int(rng.choice(h["sub21"])) if k_star == 0 else 0
                f0_o = 10.0 ** (-0.4 * (float(nb[k_other, 6]) - zp_j))
                df_o = v4_core.simulate_hard_non_eb_v4(h["t30"], rng)
                psf_o = v4_core.eval_psf_patch(nb[k_other, 0], nb[k_other, 1], self.patch_size, self.randomize_psf, rng)
                cube = cube + (f0_o * df_o[:, None, None] * psf_o[None, :, :]).astype(np.float32)
        rot_k = int(rng.integers(0, 4))
        x_ts, x_map, x_node, x_xy, n_mask = v4_core.preprocess_v4(
            cube, nb, patch_size=self.patch_size, random_crop=True, rot_k=rot_k, rng=rng
        )
        return x_ts, x_map, x_node, x_xy, n_mask, np.int64(cls3), np.int64(y_node)

def iter_batches_threaded(ds, batch_size, n_threads, seed_shuf):
    idxs = np.random.default_rng(seed_shuf).permutation(len(ds))
    batches = [idxs[i:i + batch_size] for i in range(0, len(idxs), batch_size)]
    def _build(b_idxs):
        items = [ds[int(j)] for j in b_idxs]
        return tuple(torch.from_numpy(np.stack([it[k] for it in items])) for k in range(7))
    q = deque()
    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        it_b = iter(batches)
        for _ in range(n_threads + 2):
            b = next(it_b, None)
            if b is None: break
            q.append(ex.submit(_build, b))
        while q:
            out = q.popleft().result()
            b = next(it_b, None)
            if b is not None: q.append(ex.submit(_build, b))
            yield out

def compute_v4_loss(lg33, y3, y_node, lam_3cls=0.40):
    p33 = torch.softmax(lg33.float(), dim=-1)
    p3  = torch.stack([p33[:, v4_core.NULL_IDX], p33[:, 0], p33[:, 1:v4_core.NULL_IDX].sum(-1)], dim=-1).clamp(min=1e-7)
    return F.cross_entropy(lg33, y_node) + lam_3cls * F.nll_loss(torch.log(p3), y3)

def train_v4_model(train_ds, model_kwargs, seed, device, epochs=25, batch_size=64, lr=1.5e-3, ckpt_path=None):
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda": torch.cuda.manual_seed_all(seed)
    use_bf16 = (device.type == "cuda") and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    model = v4_core.SpatioTemporalGaiaAttrV4(**model_kwargs).to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n_th  = min(8, max(2, os.cpu_count() or 2))
    t0 = time.time()

    for ep in range(1, epochs + 1):
        train_ds.set_epoch(ep)
        model.train()
        for x_ts, x_map, x_node, x_xy, n_mask, y3, y_node in iter_batches_threaded(train_ds, batch_size, n_th, seed * 100 + ep):
            x_ts, x_map = x_ts.to(device), x_map.to(device)
            x_node, x_xy, n_mask = x_node.to(device), x_xy.to(device), n_mask.to(device)
            y3, y_node = y3.to(device), y_node.to(device)
            opt.zero_grad(set_to_none=True)
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    loss = compute_v4_loss(model(x_ts, x_map, x_node, x_xy, n_mask), y3, y_node)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt); scaler.update()
            else:
                loss = compute_v4_loss(model(x_ts, x_map, x_node, x_xy, n_mask), y3, y_node)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        sched.step()
    model.eval()
    if ckpt_path:
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save({
            "model_state": {k: v.cpu().clone() for k, v in model.state_dict().items()},
            "model_kwargs": model_kwargs, "seed": seed, "train_sec": round(time.time() - t0, 1),
            "n_params": v4_core.count_parameters(model),
        }, ckpt_path)
    return model

def apply_logit_calibration(lg33, temp=1.0, b_c1=0.0, b_c2=0.0):
    lg = np.asarray(lg33, dtype=np.float64) / max(float(temp), 0.05)
    lg[:, 0] += float(b_c1); lg[:, 1:v4_core.NULL_IDX] += float(b_c2)
    lg -= np.max(lg, axis=1, keepdims=True)
    e = np.exp(lg); p33 = e / np.sum(e, axis=1, keepdims=True)
    return p33, v4_core.probs33_to_probs3(p33)

def fit_scalar_temperature(lg33_val, y3_val):
    def nll(x):
        _, p3 = apply_logit_calibration(lg33_val, x[0])
        return float(-np.mean(np.log(np.clip(p3[np.arange(len(y3_val)), y3_val], 1e-7, 1.0))))
    return float(minimize(nll, x0=[1.0], bounds=[(0.3, 5.0)], method="L-BFGS-B").x[0])

def evaluate_data_disjoint_conformal(lg_cal, y_cal, lg_test, y_test, T_fixed, alpha=0.10):
    _, p3_cal  = apply_logit_calibration(lg_cal,  T_fixed)
    _, p3_test = apply_logit_calibration(lg_test, T_fixed)
    scores_cal = 1.0 - p3_cal[np.arange(len(y_cal)), y_cal]
    n = len(y_cal)
    q_hat = float(np.quantile(scores_cal, min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n), method="higher"))
    in_set = (1.0 - p3_test) <= q_hat
    return {
        "T_fixed": float(T_fixed), "n_cal": int(n), "q_hat": q_hat,
        "overall_cov": float(np.mean(in_set[np.arange(len(y_test)), y_test])),
        "class_cov": {f"C{c}": float(np.mean(in_set[y_test == c, c])) for c in (0, 1, 2)},
        "avg_set_size": float(np.mean(np.sum(in_set, axis=1))),
    }

def load_pool_h5(pool_h5, patch_size=11, exclude_sector=None):
    quiet, hard = [], []
    with h5py.File(pool_h5, "r") as hf:
        for k in sorted(hf["quiet_hosts"].keys()):
            g = hf["quiet_hosts"][k]
            sec = int(g.attrs["sector"])
            if exclude_sector is not None and sec == exclude_sector: continue
            c, nb = g["flux"][:].astype(np.float32), g["neighbor_features"][:].astype(np.float32)
            if patch_size == 7: c, nb = v4_core.crop_11_to_7(c, nb)
            sub21 = np.where((nb[:32, 4] > 0.0) & (nb[:32, 4] <= 21.0))[0]
            wing  = np.where((nb[:32, 4] > 21.0) & (nb[:32, 4] <= (55.0 if patch_size == 7 else 65.0)))[0]
            if len(sub21) == 0 and len(wing) == 0: continue
            quiet.append({"cube": c, "nb": nb, "t30": g["t30"][:].astype(np.float64), "sector": sec,
                          "camera": int(g.attrs["camera"]), "sub21": sub21 if len(sub21) else wing, "wing_nb": wing})
        for k in sorted(hf["real_hard_negatives"].keys()):
            g = hf["real_hard_negatives"][k]
            sec = int(g.attrs["sector"])
            if exclude_sector is not None and sec == exclude_sector: continue
            c, nb = g["flux"][:].astype(np.float32), g["neighbor_features"][:].astype(np.float32)
            if patch_size == 7: c, nb = v4_core.crop_11_to_7(c, nb)
            hard.append({"cube": c, "nb": nb, "t30": g["t30"][:].astype(np.float64), "sector": sec, "camera": int(g.attrs["camera"])})
    return quiet, hard

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=None, help="Path to e19_train_pool_v4_11x11.h5")
    ap.add_argument("--patch", type=int, default=7, choices=[7, 11])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 777, 101, 202])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--exclude_sector", type=int, default=None, help="Set to 13 for diagnostic LOSO Sector 13 training.")
    ap.add_argument("--out_dir", default="models/e20_v4_models")
    args = ap.parse_args()
    if args.pool:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        qh, hn = load_pool_h5(args.pool, patch_size=args.patch, exclude_sector=args.exclude_sector)
        bs = 64 if args.patch == 7 else 48
        for sd in args.seeds:
            ds = OnTheFlyV4Dataset(qh, hn, patch_size=args.patch, n_samples=3600, base_seed=sd + args.patch * 100,
                                   wing_prob=(0.30 if args.patch == 7 else 0.40), real_hard_prob=(0.25 if args.patch == 7 else 0.28))
            ck = os.path.join(args.out_dir, f"M11v4_PROD_{args.patch}x{args.patch}_seed{sd}.pt")
            train_v4_model(ds, {"patch_size": args.patch}, seed=sd, device=dev, epochs=args.epochs, batch_size=bs, ckpt_path=ck)
            print(f"[DONE] Saved {ck}")
    else:
        m7, m11 = v4_core.SpatioTemporalGaiaAttrV4(patch_size=7), v4_core.SpatioTemporalGaiaAttrV4(patch_size=11)
        print(f"e20_train_v4_and_calibrate ready | params 7x7={v4_core.count_parameters(m7):,} | 11x11={v4_core.count_parameters(m11):,}")
