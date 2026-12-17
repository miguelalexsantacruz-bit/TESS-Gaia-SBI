"""
v4_core.py — Núcleo modular para SpatioTemporalGaiaAttr v4 (7x7 y 11x11).
- Sin flujo auxiliar RealNVP en la pérdida principal (movido a Apéndice).
- Soporta ablaciones de ramas: use_tcn, use_cnn, use_gaia, use_grid_sample, use_gnn.
- Motor físico documentado con oscurecimiento al limbo cuadrático (u1, u2) y PSF S41/aleatorizada.
"""
import math
import numpy as np
from scipy.ndimage import uniform_filter1d
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_NODES = 32
NULL_IDX  = MAX_NODES
T_FIXED   = 1024

PSF_S41 = {
    "sx": 0.562, "sy": 0.448,
    "ax": 1.480, "ay": 1.150,
    "beta": 2.65, "w_core": 0.72,
    "theta_rad": math.radians(31.5),
    "zp": 20.44,
}

# Sub-rejillas 5x5 por píxel precalculadas para 7x7 y 11x11
def _make_subgrid(patch_size):
    offs = np.linspace(-0.4, 0.4, 5, dtype=np.float32)
    gx, gy = np.meshgrid(np.arange(patch_size, dtype=np.float32),
                         np.arange(patch_size, dtype=np.float32))
    ox, oy = np.meshgrid(offs, offs)
    pts_x = gx[:, :, None] + ox.ravel()[None, None, :]
    pts_y = gy[:, :, None] + oy.ravel()[None, None, :]
    border = np.zeros((patch_size, patch_size), dtype=bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    return gx, gy, pts_x, pts_y, border

_GRIDS = {7: _make_subgrid(7), 11: _make_subgrid(11)}

def eval_psf_patch(x0, y0, patch_size=7, randomized=False, rng=None, theta_shift_rad=0.0):
    _, _, pts_x, pts_y, _ = _GRIDS[patch_size]
    if randomized and rng is not None:
        th = float(rng.uniform(0.0, math.pi))
        sx = PSF_S41["sx"] * float(rng.uniform(0.82, 1.18))
        sy = PSF_S41["sy"] * float(rng.uniform(0.82, 1.18))
        ax = PSF_S41["ax"] * float(rng.uniform(0.82, 1.18))
        ay = PSF_S41["ay"] * float(rng.uniform(0.82, 1.18))
        dx_w = float(rng.normal(0.0, 0.06))
        dy_w = float(rng.normal(0.0, 0.06))
        w_c  = float(np.clip(PSF_S41["w_core"] + rng.normal(0.0, 0.06), 0.50, 0.88))
    else:
        th = PSF_S41["theta_rad"] + theta_shift_rad
        sx, sy, ax, ay, w_c = PSF_S41["sx"], PSF_S41["sy"], PSF_S41["ax"], PSF_S41["ay"], PSF_S41["w_core"]
        dx_w = dy_w = 0.0

    dx = pts_x - (float(x0) + dx_w)
    dy = pts_y - (float(y0) + dy_w)
    ct, st = math.cos(th), math.sin(th)
    xr =  dx * ct + dy * st
    yr = -dx * st + dy * ct
    g_core = np.exp(-0.5 * ((xr / sx)**2 + (yr / sy)**2))
    g_core /= max(float(np.sum(g_core)), 1e-9)
    m_wing = (1.0 + (xr / ax)**2 + (yr / ay)**2) ** (-PSF_S41["beta"])
    m_wing /= max(float(np.sum(m_wing)), 1e-9)
    psf = np.sum(w_c * g_core + (1.0 - w_c) * m_wing, axis=2).astype(np.float32)
    return psf / max(float(np.sum(psf)), 1e-9)

def _ld_eclipse_profile(dt_phase, half_dur, depth, u1, u2, b_imp):
    """Perfil físico de eclipse con oscurecimiento al limbo cuadrático I(mu)=1-u1(1-mu)-u2(1-mu)^2."""
    x = np.abs(dt_phase) / max(half_dur, 1e-4)
    in_e = x < 1.0
    out = np.zeros_like(dt_phase, dtype=np.float64)
    if not np.any(in_e):
        return out
    r_proj = np.sqrt(np.clip(b_imp**2 + (1.0 - b_imp**2) * (x[in_e]**2), 0.0, 1.0))
    mu = np.sqrt(np.clip(1.0 - r_proj**2, 0.0, 1.0))
    i_mu = 1.0 - u1 * (1.0 - mu) - u2 * ((1.0 - mu)**2)
    i_0  = 1.0 - u1 * (1.0 - math.sqrt(max(1.0 - b_imp**2, 1e-6))) - u2 * ((1.0 - math.sqrt(max(1.0 - b_imp**2, 1e-6)))**2)
    # Suavizado de contacto ingreso/egreso (pendiente dependiente del parámetro de impacto)
    taper = np.sqrt(np.clip(1.0 - x[in_e]**2, 0.0, 1.0)) ** (0.45 + 0.40 * b_imp)
    out[in_e] = -depth * (i_mu / max(i_0, 0.2)) * taper
    return out

def simulate_eb_delta_flux_v4(t_btjd, rng):
    """Genera curva relativa de binaria eclipsante con oscurecimiento al limbo cuadrático y excentricidad."""
    t = np.asarray(t_btjd, dtype=np.float64)
    t_rel = t - t[0]
    P = float(10.0 ** rng.uniform(math.log10(0.45), math.log10(11.5)))
    dur_frac = float(np.clip(rng.uniform(0.03, 0.16) * (P ** -0.25), 0.015, 0.22))
    dur = P * dur_frac
    t0  = float(rng.uniform(0.0, P))
    d1  = float(10.0 ** rng.uniform(-2.15, -0.45))  # 0.7% a 35%
    sec_ratio = float(rng.uniform(0.0, 0.90)) if rng.random() < 0.78 else 0.0
    d2  = d1 * sec_ratio
    phi_sec = 0.5 + (float(rng.normal(0.0, 0.08)) if rng.random() < 0.45 else 0.0)
    phi_sec = float(np.clip(phi_sec, 0.22, 0.78))
    u1  = float(rng.uniform(0.10, 0.60))
    u2  = float(rng.uniform(0.00, 0.35))
    b_imp = float(rng.uniform(0.0, 0.82))

    ph1 = ((t_rel - t0 + 0.5 * P) % P) - 0.5 * P
    df  = _ld_eclipse_profile(ph1, 0.5 * dur, d1, u1, u2, b_imp)
    if d2 > 1e-4:
        ph2 = ((t_rel - t0 - phi_sec * P + 0.5 * P) % P) - 0.5 * P
        df += _ld_eclipse_profile(ph2, 0.5 * dur * float(rng.uniform(0.8, 1.2)), d2, u1, u2, b_imp)
    # Modulación elipsoidal débil fuera de eclipse en binarias cercanas (P < 2.5 d)
    if P < 2.5 and rng.random() < 0.40:
        a_ell = min(0.25 * d1, float(10.0 ** rng.uniform(-2.7, -1.5)))
        df -= a_ell * np.cos(4.0 * math.pi * (t_rel - t0) / P)
    return df.astype(np.float32)

def simulate_hard_non_eb_v4(t_btjd, rng):
    """Genera variabilidad astrofísica difícil NO-EB: rotadores, pulsadores multiperiódicos y elipsoidales."""
    t = np.asarray(t_btjd, dtype=np.float64)
    t_rel = t - t[0]
    mode = int(rng.integers(0, 3))
    df = np.zeros_like(t_rel)
    if mode == 0:  # Rotador manchado cuasi-periódico
        P = float(10.0 ** rng.uniform(math.log10(0.6), math.log10(14.0)))
        amp = float(10.0 ** rng.uniform(-2.4, -1.0))
        ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
        env = 1.0 + 0.25 * np.sin(2.0 * math.pi * t_rel / float(rng.uniform(18.0, 45.0)))
        df = env * amp * (np.sin(2*math.pi*t_rel/P + ph0) + float(rng.uniform(0.1, 0.6))*np.sin(4*math.pi*t_rel/P + ph0 + 0.7))
    elif mode == 1:  # Pulsador multiperiódico (delta Sct / gamma Dor / RR Lyr)
        n_m = int(rng.integers(2, 5))
        for _ in range(n_m):
            P = float(10.0 ** rng.uniform(math.log10(0.08), math.log10(2.5)))
            amp = float(10.0 ** rng.uniform(-2.5, -1.2)) / math.sqrt(n_m)
            ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
            df += amp * np.sin(2.0 * math.pi * t_rel / P + ph0)
    else:  # Variación elipsoidal pura (sin eclipses, doble frecuencia)
        P = float(10.0 ** rng.uniform(math.log10(0.4), math.log10(4.0)))
        amp = float(10.0 ** rng.uniform(-2.3, -1.3))
        ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
        df = -amp * (np.cos(4*math.pi*t_rel/P + ph0) + 0.15 * np.cos(2*math.pi*t_rel/P + ph0))
    return df.astype(np.float32)

def inject_scattered_light_v4(cube, rng):
    """Inyecta rampas 2D de luz dispersa o escalones de descarga de momento angular."""
    T, P, _ = cube.shape
    gx, gy, _, _, _ = _GRIDS[P]
    ctr = 0.5 * (P - 1)
    t_u = np.linspace(0.0, 1.0, T, dtype=np.float32)
    med_f = max(float(np.nanmedian(cube[:, P//2, P//2])), 50.0)
    out = cube.copy()
    if rng.random() < 0.65:
        t_pk, wid = float(rng.uniform(0.10, 0.90)), float(rng.uniform(0.04, 0.16))
        ramp = np.exp(-0.5 * ((t_u - t_pk) / wid)**2)
        if rng.random() < 0.5:
            ramp = ramp * (t_u <= t_pk) + np.exp(-((t_u - t_pk) / (0.3 * wid))) * (t_u > t_pk)
        gx_s, gy_s = float(rng.uniform(-0.4, 0.4)), float(rng.uniform(-0.4, 0.4))
        grad = 1.0 + gx_s * (gx - ctr) / ctr + gy_s * (gy - ctr) / ctr
        amp  = med_f * (10.0 ** float(rng.uniform(-2.2, -0.9)))
        out  = out + (amp * ramp[:, None, None] * grad[None, :, :]).astype(np.float32)
    else:
        t_st = int(rng.integers(int(0.15 * T), int(0.85 * T)))
        amp  = med_f * float(rng.uniform(-0.03, 0.03))
        gx_s, gy_s = float(rng.uniform(-0.25, 0.25)), float(rng.uniform(-0.25, 0.25))
        grad = 1.0 + gx_s * (gx - ctr) / ctr + gy_s * (gy - ctr) / ctr
        out[t_st:] = out[t_st:] + (amp * grad[None, :, :]).astype(np.float32)
    return out

def crop_11_to_7(cube11, nb11):
    """Recorta exactamente un cubo 11x11 a su región central 7x7 desplazando coordenadas Gaia (-2, -2)."""
    c7 = cube11[:, 2:9, 2:9].copy()
    nb = nb11.copy()
    nb[:, 0] -= 2.0
    nb[:, 1] -= 2.0
    in_7 = (nb[:, 0] >= -0.5) & (nb[:, 0] <= 6.5) & (nb[:, 1] >= -0.5) & (nb[:, 1] <= 6.5)
    in_7[0] = True
    return c7, nb[in_7]

def rotate_cube_and_nb(cube, nb, rot_k):
    """Rotación exacta 90*k grados antihoraria de cubo (T,P,P) y coordenadas (x,y) en nb."""
    rot_k = int(rot_k) % 4
    if rot_k == 0:
        return cube, nb
    P = cube.shape[1]
    c_r = np.ascontiguousarray(np.rot90(cube, k=rot_k, axes=(1, 2)))
    n_r = nb.copy()
    x, y = nb[:, 0].copy(), nb[:, 1].copy()
    if rot_k == 1:
        nx, ny = y, (P - 1.0) - x
    elif rot_k == 2:
        nx, ny = (P - 1.0) - x, (P - 1.0) - y
    else:
        nx, ny = (P - 1.0) - y, x
    n_r[:, 0], n_r[:, 1] = nx, ny
    n_r[:, 2], n_r[:, 3] = nx - nx[0], ny - ny[0]
    return c_r, n_r

def preprocess_v4(cube, nb, patch_size=7, random_crop=False, rot_k=0, rng=None):
    """Preprocesamiento unificado y rápido (<1 ms) para 7x7 o 11x11."""
    c = np.nan_to_num(cube.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    nb_use = nb
    if rot_k != 0:
        c, nb_use = rotate_cube_and_nb(c, nb_use, rot_k)

    T, P, _ = c.shape
    assert P == patch_size, f"Se esperaba patch_size={patch_size}, recibido {P}"
    if T >= T_FIXED:
        s0 = int(rng.integers(0, T - T_FIXED + 1)) if (random_crop and rng is not None and T > T_FIXED) else (T - T_FIXED) // 2
        c = c[s0:s0 + T_FIXED]
    else:
        c = np.pad(c, ((0, T_FIXED - T), (0, 0), (0, 0)), mode="reflect")

    _, _, _, _, border = _GRIDS[P]
    bg = np.median(c[:, border], axis=1)
    c_bg = c - bg[:, None, None]

    # Detrending rápido de 2 pasos (inmune a auto-sustracción de eclipses, ~0.4 ms)
    tr1 = uniform_filter1d(c_bg, size=49, axis=0, mode="nearest")
    res1 = c_bg - tr1
    mad1 = 1.4826 * np.median(np.abs(res1), axis=0, keepdims=True) + 1e-3
    clipped = np.where(res1 < -2.5 * mad1, tr1, c_bg)
    tr2 = uniform_filter1d(clipped, size=49, axis=0, mode="nearest")
    res = c_bg - tr2

    # 7 mapas espaciales PxP (calculamos mad_img primero y reutilizamos el recorte interno para mad_in)
    med_img = np.median(c_bg, axis=0)
    mad_img = 1.4826 * np.median(np.abs(res), axis=0) + 1e-3
    c_in = res[:, 1:P-1, 1:P-1]
    mad_in = mad_img[None, 1:P-1, 1:P-1]
    x_ts = np.clip(c_in / mad_in, -12.0, 12.0).transpose(1, 2, 0).reshape((P - 2) * (P - 2), T_FIXED).astype(np.float32)
    mid = P // 2
    lc_ap = np.sum(res[:, mid-1:mid+2, mid-1:mid+2], axis=(1, 2))
    thr_02 = np.percentile(lc_ap, 2.0)
    m_dip  = lc_ap <= thr_02
    diff_img = med_img - np.median(c_bg[m_dip], axis=0) if np.any(m_dip) else np.zeros((P, P), dtype=np.float32)
    f_scale  = max(float(np.sum(np.maximum(med_img[mid-1:mid+2, mid-1:mid+2], 0.0))), 10.0)

    q01_r, q02_r, q98_r = np.percentile(res, [1.0, 2.0, 98.0], axis=0)
    asym  = ((-q02_r) - q98_r) / mad_img

    lc_c = lc_ap - np.mean(lc_ap)
    lc_n = np.linalg.norm(lc_c) + 1e-6
    r_c  = res - np.mean(res, axis=0, keepdims=True)
    r_n  = np.linalg.norm(r_c, axis=0) + 1e-6
    corr = np.sum(r_c * lc_c[:, None, None], axis=0) / (r_n * lc_n)

    x_map = np.stack([
        np.log1p(np.maximum(med_img, 0.0)) / 8.0,
        np.clip(diff_img / (0.05 * f_scale + 1.0), -10.0, 10.0),
        np.clip(diff_img / mad_img, -10.0, 20.0) / 10.0,
        np.clip(asym, -10.0, 10.0) / 5.0,
        np.clip(mad_img / (np.maximum(med_img, 0.0) + 50.0), 0.0, 2.0),
        np.clip(corr, -1.0, 1.0),
        np.clip(-q01_r / mad_img, -5.0, 20.0) / 10.0,
    ], axis=0).astype(np.float32)

    # Nodos Gaia (hasta MAX_NODES = 32)
    n_k = min(len(nb_use), MAX_NODES)
    x_node = np.zeros((MAX_NODES, 17), dtype=np.float32)
    x_xy   = np.full((MAX_NODES, 2), float(mid), dtype=np.float32)
    n_mask = np.zeros(MAX_NODES, dtype=bool)
    if n_k > 0:
        sub = nb_use[:n_k]
        ctr = 0.5 * (P - 1.0)
        x_xy[:n_k, 0]   = np.clip(sub[:, 0], 0.0, P - 1.0)
        x_xy[:n_k, 1]   = np.clip(sub[:, 1], 0.0, P - 1.0)
        x_node[:n_k, 0] = (sub[:, 0] - ctr) / ctr
        x_node[:n_k, 1] = (sub[:, 1] - ctr) / ctr
        x_node[:n_k, 2] = np.clip(sub[:, 2] / 3.0, -4.0, 4.0)
        x_node[:n_k, 3] = np.clip(sub[:, 3] / 3.0, -4.0, 4.0)
        x_node[:n_k, 4] = np.clip(sub[:, 4] / 21.0, 0.0, 6.0)
        x_node[:n_k, 5] = np.clip((sub[:, 5] - 13.0) / 3.0, -4.0, 4.0)
        x_node[:n_k, 6] = np.clip((sub[:, 6] - 12.5) / 3.0, -4.0, 4.0)
        x_node[:n_k, 7] = np.clip(sub[:, 7] / 3.0, -4.0, 4.0)
        x_node[:n_k, 8] = np.clip(np.log1p(np.maximum(sub[:, 8], 0.0)), 0.0, 6.0)
        x_node[:n_k, 9] = np.clip(sub[:, 9] / 2.0, -2.0, 4.0)
        x_node[:n_k, 10] = sub[:, 10]
        x_node[:n_k, 11] = np.clip(sub[:, 11] / 5.0, -2.0, 6.0)
        x_node[:n_k, 12] = sub[:, 12]
        x_node[:n_k, 13] = np.clip(np.log1p(np.maximum(sub[:, 13], 0.0)), 0.0, 4.0)
        x_node[:n_k, 14] = sub[:, 14]
        x_node[:n_k, 15] = 0.0
        x_node[0, 16]    = 1.0
        n_mask[:n_k]     = True

    x_node = np.nan_to_num(x_node, nan=0.0, posinf=0.0, neginf=0.0)
    x_map  = np.nan_to_num(x_map,  nan=0.0, posinf=0.0, neginf=0.0)
    x_ts   = np.nan_to_num(x_ts,   nan=0.0, posinf=0.0, neginf=0.0)
    return x_ts, x_map, x_node, x_xy, n_mask

def probs33_to_probs3(p33):
    p33 = np.asarray(p33, dtype=np.float64)
    return np.stack([p33[:, NULL_IDX], p33[:, 0], p33[:, 1:NULL_IDX].sum(axis=1)], axis=1)

class DilatedTCNBlock(nn.Module):
    def __init__(self, c_in, c_out, dilation):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, kernel_size=5, padding=2 * dilation, dilation=dilation)
        self.bn1   = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel_size=3, padding=dilation, dilation=dilation)
        self.bn2   = nn.BatchNorm1d(c_out)
        self.skip  = nn.Conv1d(c_in, c_out, kernel_size=1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.gelu(h + self.skip(x))

class EdgeGATLayer(nn.Module):
    def __init__(self, d_model, d_edge=4, n_heads=4, dropout=0.10):
        super().__init__()
        self.n_heads = n_heads
        self.d_head  = d_model // n_heads
        self.q_proj  = nn.Linear(d_model, d_model)
        self.k_proj  = nn.Linear(d_model, d_model)
        self.v_proj  = nn.Linear(d_model, d_model)
        self.e_proj  = nn.Linear(d_edge, n_heads)
        self.ev_proj = nn.Linear(d_edge, d_model)
        self.out_p   = nn.Linear(d_model, d_model)
        self.norm1   = nn.LayerNorm(d_model)
        self.ffn     = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
        self.norm2   = nn.LayerNorm(d_model)
        self.drop    = nn.Dropout(dropout)

    def forward(self, h, edge_feat, n_mask):
        B, K, D = h.shape
        H, dh = self.n_heads, self.d_head
        Q = self.q_proj(h).reshape(B, K, H, dh).transpose(1, 2)  # (B, H, K, dh)
        K_t = self.k_proj(h).reshape(B, K, H, dh).transpose(1, 2)
        V = self.v_proj(h).reshape(B, K, H, dh).transpose(1, 2)
        scores = torch.matmul(Q, K_t.transpose(-2, -1)) / math.sqrt(dh)  # (B, H, K, K)
        scores = scores + self.e_proj(edge_feat).permute(0, 3, 1, 2)
        mask_j = (~n_mask)[:, None, None, :]
        scores = scores.masked_fill(mask_j, -1e4)
        attn = torch.softmax(scores, dim=-1)
        attn = self.drop(attn)
        ctx = torch.matmul(attn, V).transpose(1, 2).contiguous().reshape(B, K, D)
        # Inyección directa de mensaje de borde ponderado por atención media
        attn_m = attn.mean(dim=1)  # (B, K, K)
        e_msg = (attn_m.unsqueeze(-1) * self.ev_proj(edge_feat)).sum(dim=2)
        h = self.norm1(h + self.drop(self.out_p(ctx + 0.25 * e_msg)))
        h = self.norm2(h + self.drop(self.ffn(h)))
        return h * n_mask.unsqueeze(-1).float()

class SpatioTemporalGaiaAttrV4(nn.Module):
    def __init__(
        self,
        patch_size=7,
        d_vis=64,
        d_model=128,
        use_tcn=True,
        use_cnn=True,
        use_gaia=True,
        use_grid_sample=True,
        use_gnn=True,
        dropout=0.10,
    ):
        super().__init__()
        self.patch_size      = int(patch_size)
        self.inner_size      = self.patch_size - 2
        self.d_vis           = d_vis
        self.use_tcn         = use_tcn
        self.use_cnn         = use_cnn
        self.use_gaia        = use_gaia
        self.use_grid_sample = use_grid_sample
        self.use_gnn         = use_gnn

        if use_tcn:
            self.tcn = nn.Sequential(
                DilatedTCNBlock(1, 24, dilation=1),
                nn.MaxPool1d(2),
                DilatedTCNBlock(24, 48, dilation=2),
                nn.MaxPool1d(2),
                DilatedTCNBlock(48, d_vis, dilation=4),
            )
            self.tcn_proj = nn.Sequential(nn.Linear(d_vis * 3, d_vis), nn.GELU())

        if use_cnn:
            self.cnn2d = nn.Sequential(
                nn.Conv2d(7, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
                nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
                nn.Conv2d(64, d_vis, kernel_size=3, padding=1), nn.BatchNorm2d(d_vis), nn.GELU(),
            )

        self.node_in = nn.Sequential(
            nn.Linear(17 + d_vis * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        if use_gnn:
            self.gnn1 = EdgeGATLayer(d_model, d_edge=4, n_heads=4, dropout=dropout)
            self.gnn2 = EdgeGATLayer(d_model, d_edge=4, n_heads=4, dropout=dropout)
        else:
            self.mlp_only = nn.Sequential(
                nn.Linear(d_model, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(d_model, d_model), nn.LayerNorm(d_model), nn.GELU(),
            )

        self.star_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.null_head = nn.Sequential(
            nn.Linear(d_model * 2 + d_vis * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x_ts, x_map, x_node, x_xy, n_mask):
        B, K, _ = x_node.shape
        P, Pin = self.patch_size, self.inner_size

        # 1. Rama temporal por píxel (TCN)
        if self.use_tcn:
            Npix = Pin * Pin
            t_in = x_ts.reshape(B * Npix, 1, x_ts.shape[-1])
            ft = self.tcn(t_in)  # (B*Npix, d_vis, T')
            ft_pool = torch.cat([ft.mean(-1), ft.amax(-1), (-ft).amax(-1)], dim=-1)
            f_temp = self.tcn_proj(ft_pool).reshape(B, Pin, Pin, self.d_vis).permute(0, 3, 1, 2).contiguous()
        else:
            f_temp = x_map.new_zeros((B, self.d_vis, Pin, Pin))

        # 2. Rama espacial 2D (CNN sobre 7 mapas)
        if self.use_cnn:
            f_spat = self.cnn2d(x_map)
        else:
            f_spat = x_map.new_zeros((B, self.d_vis, P, P))

        # 3. Proyección sub-píxel diferenciable (grid_sample) vs pooling global
        g_temp = f_temp.mean(dim=(2, 3))
        g_spat = f_spat.mean(dim=(2, 3))
        if self.use_grid_sample:
            grid_s = torch.stack([
                2.0 * x_xy[:, :, 0] / (P - 1.0) - 1.0,
                2.0 * x_xy[:, :, 1] / (P - 1.0) - 1.0,
            ], dim=-1).unsqueeze(2)  # (B, K, 1, 2)
            grid_t = torch.stack([
                2.0 * (x_xy[:, :, 0] - 1.0) / (Pin - 1.0) - 1.0,
                2.0 * (x_xy[:, :, 1] - 1.0) / (Pin - 1.0) - 1.0,
            ], dim=-1).unsqueeze(2)
            v_spat = F.grid_sample(f_spat, grid_s, mode="bilinear", padding_mode="border", align_corners=True).squeeze(-1).transpose(1, 2)
            v_temp = F.grid_sample(f_temp, grid_t, mode="bilinear", padding_mode="border", align_corners=True).squeeze(-1).transpose(1, 2)
        else:
            v_spat = g_spat.unsqueeze(1).expand(-1, K, -1)
            v_temp = g_temp.unsqueeze(1).expand(-1, K, -1)

        # 4. Ablación limpia de atributos fotométricos/astrométricos de Gaia (mantiene solo posición e indicador target)
        xn = x_node
        if not self.use_gaia:
            xn = x_node.clone()
            xn[:, :, 5:16] = 0.0

        h = self.node_in(torch.cat([xn, v_temp, v_spat], dim=-1)) * n_mask.unsqueeze(-1).float()

        # 5. GNN condicionada en bordes (desplazamiento relativo + contraste de magnitud)
        if self.use_gnn:
            dx = (x_xy[:, :, 0].unsqueeze(2) - x_xy[:, :, 0].unsqueeze(1)) / 3.0
            dy = (x_xy[:, :, 1].unsqueeze(2) - x_xy[:, :, 1].unsqueeze(1)) / 3.0
            dist = torch.sqrt(dx * dx + dy * dy + 1e-6)
            dt_m = (xn[:, :, 6].unsqueeze(2) - xn[:, :, 6].unsqueeze(1)) if self.use_gaia else torch.zeros_like(dx)
            edge_feat = torch.stack([dx, dy, dist, dt_m], dim=-1)
            h = self.gnn1(h, edge_feat, n_mask)
            h = self.gnn2(h, edge_feat, n_mask)
        else:
            h = (h + self.mlp_only(h)) * n_mask.unsqueeze(-1).float()

        z_stars = self.star_head(h).squeeze(-1).masked_fill(~n_mask, -1e4)
        denom = n_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        h_mean = h.sum(dim=1) / denom
        h_max  = h.masked_fill(~n_mask.unsqueeze(-1), -1e4).amax(dim=1)
        z_null = self.null_head(torch.cat([h_mean, h_max, g_temp, g_spat], dim=-1))
        return torch.cat([z_stars, z_null], dim=-1)

def count_parameters(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
