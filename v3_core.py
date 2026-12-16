import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

T_FIXED   = 1024
MAX_NODES = 32
NULL_IDX  = MAX_NODES  # Índice 32 = No EB (control quieto o variabilidad no eclipsante)
NODE_DIM_V3 = 17       # Sin non_single_star (eliminado desde el diseño)

_BORDER_MASK = np.zeros((7, 7), dtype=bool)
_BORDER_MASK[0, :] = _BORDER_MASK[-1, :] = _BORDER_MASK[:, 0] = _BORDER_MASK[:, -1] = True
_YY5, _XX5 = np.mgrid[1:6, 1:6]
_YY7, _XX7 = np.mgrid[0:7, 0:7]

PSF_S41 = dict(
    ax=1.2750, ay=2.2000, beta=5.7959, theta_rad=math.radians(71.3),
    w_core=0.586, sx=0.8891, sy=0.6429, dx_wcs=0.0293, dy_wcs=0.0514, zp=20.308
)
_SUB_OFF = np.linspace(-0.4, 0.4, 5, dtype=np.float32)
_OX, _OY = np.meshgrid(_SUB_OFF, _SUB_OFF)
_PTS_X = (_XX7[:, :, None] + _OX.ravel()[None, None, :]).astype(np.float32)
_PTS_Y = (_YY7[:, :, None] + _OY.ravel()[None, None, :]).astype(np.float32)

def eval_psf_s41(x0, y0):
    dx = _PTS_X - (float(x0) + PSF_S41["dx_wcs"])
    dy = _PTS_Y - (float(y0) + PSF_S41["dy_wcs"])
    ct, st = math.cos(PSF_S41["theta_rad"]), math.sin(PSF_S41["theta_rad"])
    xr =  dx * ct + dy * st
    yr = -dx * st + dy * ct
    g_core = np.exp(-0.5 * ((xr / PSF_S41["sx"])**2 + (yr / PSF_S41["sy"])**2))
    g_core = g_core / max(float(np.sum(g_core)), 1e-9)
    m_wing = (1.0 + (xr / PSF_S41["ax"])**2 + (yr / PSF_S41["ay"])**2) ** (-PSF_S41["beta"])
    m_wing = m_wing / max(float(np.sum(m_wing)), 1e-9)
    psf_sub = PSF_S41["w_core"] * g_core + (1.0 - PSF_S41["w_core"]) * m_wing
    psf = np.sum(psf_sub, axis=2).astype(np.float32)
    return psf / max(float(np.sum(psf)), 1e-9)

def simulate_eb_delta_flux(t_days, rng):
    """Curva relativa de binaria eclipsante excéntrica + theta=(log10P, log10(L2/L1), log10(depth), cos_i)."""
    P = 10.0 ** rng.uniform(math.log10(0.45), math.log10(11.5))
    r_ratio = rng.uniform(0.18, 0.95)
    l_ratio = 10.0 ** rng.uniform(-3.0, math.log10(1.5))
    a_over_r1 = max(2.2, 4.2 * (P ** (2.0 / 3.0)) * rng.uniform(0.65, 1.35))
    e = 0.0 if P < 2.0 else min(0.35, float(rng.beta(1.2, 5.0)))
    omega = rng.uniform(0.0, 2.0 * math.pi)
    t0 = rng.uniform(0.0, P)
    b = rng.uniform(0.0, 0.92 * (1.0 + r_ratio))
    cos_i = min(0.999, b / a_over_r1)
    sin_i = math.sqrt(max(1.0 - cos_i**2, 1e-6))

    M = 2.0 * math.pi * ((t_days - t0) / P)
    E = M + e * np.sin(M)
    for _ in range(4):
        E = E - (E - e * np.sin(E) - M) / np.maximum(1.0 - e * np.cos(E), 1e-4)
    nu = 2.0 * np.arctan2(math.sqrt(1.0 + e) * np.sin(0.5 * E), math.sqrt(1.0 - e) * np.cos(0.5 * E))
    r_orb = a_over_r1 * (1.0 - e**2) / np.maximum(1.0 + e * np.cos(nu), 1e-3)
    arg = nu + omega
    d_sky = r_orb * np.sqrt(np.maximum(np.cos(arg)**2 + (np.sin(arg) * cos_i)**2, 0.0))
    z_line = r_orb * np.sin(arg) * sin_i

    r1, r2 = 1.0, r_ratio
    area = np.zeros_like(d_sky)
    m_tot = d_sky <= abs(r1 - r2)
    area[m_tot] = math.pi * min(r1, r2)**2
    m_part = (~m_tot) & (d_sky < (r1 + r2))
    if np.any(m_part):
        dp = d_sky[m_part]
        c1 = np.clip((dp**2 + r1**2 - r2**2) / (2.0 * dp * r1), -1.0, 1.0)
        c2 = np.clip((dp**2 + r2**2 - r1**2) / (2.0 * dp * r2), -1.0, 1.0)
        area[m_part] = (r1**2)*np.arccos(c1) + (r2**2)*np.arccos(c2) - 0.5*np.sqrt(
            np.maximum((-dp+r1+r2)*(dp+r1-r2)*(dp-r1+r2)*(dp+r1+r2), 0.0)
        )

    q1, q2 = rng.uniform(0.0, 1.0), rng.uniform(0.0, 1.0)
    u1 = 2.0 * math.sqrt(q1) * q2
    frac_area = np.clip((area / (math.pi * r1**2)) * (1.0 + 0.15 * u1), 0.0, 1.0)

    df_prim = np.where(z_line >= 0.0, -frac_area / (1.0 + l_ratio), 0.0)
    df_sec  = np.where(z_line <  0.0, -np.clip(area / (math.pi * r2**2), 0.0, 1.0) * (l_ratio / (1.0 + l_ratio)), 0.0)
    ellip_amp = min(0.03, 0.25 * (1.0 / a_over_r1)**3)
    df_ellip = -ellip_amp * np.cos(2.0 * arg)
    delta_f = (df_prim + df_sec + df_ellip).astype(np.float32)
    depth = max(float(-np.min(df_prim + df_sec)), 5e-4)
    theta = np.array([math.log10(P), math.log10(l_ratio), math.log10(depth), cos_i], dtype=np.float32)
    return delta_f, theta

def simulate_non_eb_variability(t_days, rng):
    """
    Simula variabilidad estelar NO eclipsante (clase nula) para suprimir falsos positivos en C1/C2:
      - 60% Rotador cuasi-periódico con manchas estelares (armónicos + evolución lenta de envolvente)
      - 40% Pulsador multimodo (delta Scuti / gamma Doradus: 2-4 frecuencias inconmensurables)
    """
    t0 = t_days - t_days[0]
    if rng.random() < 0.60:
        # Rotador con manchas: P_rot in [0.8, 18.0] d, amplitud pico-a-pico en [0.004, 0.08]
        P_rot = 10.0 ** rng.uniform(math.log10(0.8), math.log10(18.0))
        amp   = 10.0 ** rng.uniform(math.log10(0.002), math.log10(0.045))
        phi1, phi2, phi3 = rng.uniform(0, 2*math.pi, size=3)
        a2, a3 = rng.uniform(0.15, 0.55), rng.uniform(0.0, 0.20)
        # Evolución lenta de manchas (modulación de amplitud sobre ~15-40 días)
        tau_ev = rng.uniform(12.0, 45.0)
        t_c    = rng.uniform(0.0, float(t0[-1]))
        env    = 0.65 + 0.55 * np.exp(-0.5 * ((t0 - t_c) / tau_ev)**2)
        sig = env * (
            np.sin(2*math.pi*t0/P_rot + phi1)
            + a2 * np.sin(4*math.pi*t0/P_rot + phi2)
            + a3 * np.sin(6*math.pi*t0/P_rot + phi3)
        )
        sig = sig - np.mean(sig)
        sig = sig / max(float(np.std(sig)), 1e-6) * (amp / 1.414)
        var_type = "rotator"
    else:
        # Pulsador multimodo: 2 a 4 modos con P in [0.08, 2.5] d
        n_modes = int(rng.integers(2, 5))
        amp_tot = 10.0 ** rng.uniform(math.log10(0.002), math.log10(0.05))
        sig = np.zeros_like(t0, dtype=np.float64)
        for _ in range(n_modes):
            Pm  = 10.0 ** rng.uniform(math.log10(0.08), math.log10(2.5))
            wm  = rng.uniform(0.25, 1.0)
            phi = rng.uniform(0, 2*math.pi)
            sig += wm * np.sin(2*math.pi*t0/Pm + phi)
        sig = sig - np.mean(sig)
        sig = sig / max(float(np.std(sig)), 1e-6) * (amp_tot / 1.414)
        var_type = "pulsator"
    return np.clip(sig, -0.25, 0.25).astype(np.float32), var_type

def preprocess_v3(flux_cube, nb_feats, random_crop=False, rot180=False,
                  t_fixed=T_FIXED, max_nodes=MAX_NODES, rng=None):
    """
    Preprocesador limpio V3: devuelve x_ts (28, 1024), x_map (7, 7, 7),
    x_node (32, 17 — SIN non_single_star), x_xy (32, 2), n_mask (32,).
    """
    cube = np.asarray(flux_cube, dtype=np.float32)
    nb   = np.asarray(nb_feats, dtype=np.float32).copy()

    if rot180:
        cube = cube[:, ::-1, ::-1].copy()
        nb[:, 0] = 6.0 - nb[:, 0]
        nb[:, 1] = 6.0 - nb[:, 1]
        nb[:, 2] = -nb[:, 2]
        nb[:, 3] = -nb[:, 3]

    if not np.all(np.isfinite(cube)):
        med_px = np.nan_to_num(np.nanmedian(cube, axis=0, keepdims=True), nan=0.0)
        cube = np.where(np.isfinite(cube), cube, med_px)

    T = cube.shape[0]
    if T >= t_fixed:
        if random_crop and (T > t_fixed):
            start = int((rng.integers(0, T - t_fixed + 1)) if rng is not None else np.random.randint(0, T - t_fixed + 1))
        else:
            start = (T - t_fixed) // 2
        cube = cube[start : start + t_fixed]
    else:
        pad = np.repeat(np.median(cube, axis=0, keepdims=True), t_fixed - T, axis=0)
        cube = np.concatenate([cube, pad], axis=0)

    bg_t = np.median(cube[:, _BORDER_MASK], axis=1)
    cube_bg = cube - bg_t[:, None, None]
    med_img = np.median(cube_bg, axis=0)
    F_ref = max(float(np.sum(med_img[2:5, 2:5])), 10.0)
    resid_raw = cube_bg - med_img[None, :, :]
    resid_7x7 = np.clip(resid_raw / F_ref, -2.0, 2.0)

    hf_px = 1.4826 * np.median(np.abs(np.diff(cube_bg, axis=0)), axis=0) / math.sqrt(2.0)
    hf_px = np.maximum(hf_px, max(float(np.median(hf_px)) * 0.10, 1e-3))
    lc_3x3 = np.sum(resid_7x7[:, 2:5, 2:5], axis=(1, 2))

    pos_5x5 = np.maximum(cube_bg[:, 1:6, 1:6], 0.0)
    w_sum = np.maximum(np.sum(pos_5x5, axis=(1, 2)), 1e-3)
    cx = np.sum(pos_5x5 * _XX5[None, :, :], axis=(1, 2)) / w_sum
    cy = np.sum(pos_5x5 * _YY5[None, :, :], axis=(1, 2)) / w_sum
    dcx = np.clip((cx - np.median(cx)) * 10.0, -5.0, 5.0)
    dcy = np.clip((cy - np.median(cy)) * 10.0, -5.0, 5.0)

    pix_snr_5x5 = np.clip(resid_raw[:, 1:6, 1:6] / hf_px[None, 1:6, 1:6], -15.0, 15.0) / 3.0
    x_ts = np.vstack([
        pix_snr_5x5.reshape(t_fixed, 25).T,
        (lc_3x3 * 10.0)[None, :],
        dcx[None, :],
        dcy[None, :],
    ]).astype(np.float32)

    p02, p05, p30, p70 = np.percentile(lc_3x3, [2, 5, 30, 70])
    m_oot, m_dip5, m_dip2 = (lc_3x3 >= p30) & (lc_3x3 <= p70), lc_3x3 <= p05, lc_3x3 <= p02
    oot_img = np.mean(cube_bg[m_oot], axis=0) if np.any(m_oot) else med_img
    diff5 = (oot_img - (np.mean(cube_bg[m_dip5], axis=0) if np.any(m_dip5) else oot_img)) / F_ref
    diff2 = (oot_img - (np.mean(cube_bg[m_dip2], axis=0) if np.any(m_dip2) else oot_img)) / F_ref
    neg_w = np.maximum(-lc_3x3, 0.0)
    corr_map = np.mean(resid_7x7 * (-neg_w[:, None, None]), axis=0) / math.sqrt(max(float(np.mean(neg_w**2)), 1e-8))
    mad_map  = 1.4826 * np.median(np.abs(resid_7x7), axis=0)
    p02_px, p98_px = np.percentile(cube_bg, [2, 98], axis=0)
    local_dip_snr = np.clip((med_img - p02_px) / hf_px, 0.0, 25.0) / 5.0
    asym_dip_snr  = np.clip(((med_img - p02_px) - (p98_px - med_img)) / hf_px, -15.0, 25.0) / 5.0

    x_map = np.stack([
        np.arcsinh((med_img / F_ref) * 10.0), np.clip(diff5 * 50.0, -10.0, 10.0),
        np.clip(diff2 * 50.0, -10.0, 10.0),   np.clip(corr_map * 50.0, -10.0, 10.0),
        np.clip(mad_map * 100.0, 0.0, 10.0),  local_dip_snr, asym_dip_snr,
    ], axis=0).astype(np.float32)

    n_act = min(len(nb), max_nodes)
    x_node = np.zeros((max_nodes, NODE_DIM_V3), dtype=np.float32)
    x_xy   = np.zeros((max_nodes, 2), dtype=np.float32)
    n_mask = np.zeros(max_nodes, dtype=np.bool_)
    nb_sub = nb[:n_act]
    x_xy[:n_act, 0], x_xy[:n_act, 1], n_mask[:n_act] = nb_sub[:, 0], nb_sub[:, 1], True
    is_target = np.zeros(n_act, dtype=np.float32); is_target[0] = 1.0
    is_sub21  = ((nb_sub[:, 4] > 0.0) & (nb_sub[:, 4] <= 21.0)).astype(np.float32)

    # 17 features limpias (excluye non_single_star por diseño)
    x_node[:n_act, 0]  = (nb_sub[:, 0] - 3.0) / 3.5
    x_node[:n_act, 1]  = (nb_sub[:, 1] - 3.0) / 3.5
    x_node[:n_act, 2]  = nb_sub[:, 2] / 3.5
    x_node[:n_act, 3]  = nb_sub[:, 3] / 3.5
    x_node[:n_act, 4]  = np.clip(nb_sub[:, 4] / 21.0, 0.0, 6.0)
    x_node[:n_act, 5]  = (nb_sub[:, 5] - 14.0) / 3.0
    x_node[:n_act, 6]  = (nb_sub[:, 6] - 13.5) / 3.0
    x_node[:n_act, 7]  = np.clip(nb_sub[:, 7] / 5.0, -2.0, 3.0)
    x_node[:n_act, 8]  = np.log1p(np.clip(nb_sub[:, 8], 0.0, 20.0))
    x_node[:n_act, 9]  = np.clip(nb_sub[:, 9] - 1.0, -2.0, 4.0)
    x_node[:n_act, 10] = nb_sub[:, 10]
    x_node[:n_act, 11] = np.clip(nb_sub[:, 11] / 5.0, -2.0, 5.0)
    x_node[:n_act, 12] = nb_sub[:, 12]
    x_node[:n_act, 13] = np.clip(np.log(np.maximum(nb_sub[:, 13], 0.5)), -1.0, 3.0)
    x_node[:n_act, 14] = nb_sub[:, 14]
    x_node[:n_act, 15] = is_target
    x_node[:n_act, 16] = is_sub21
    return x_ts, x_map, x_node, x_xy, n_mask

class ResTCNBlock(nn.Module):
    def __init__(self, ch, dilation, dropout=0.10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, 5, padding=2*dilation, dilation=dilation), nn.BatchNorm1d(ch), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(ch, ch, 5, padding=2*dilation, dilation=dilation), nn.BatchNorm1d(ch),
        )
        self.act = nn.GELU()
    def forward(self, x): return self.act(x + self.net(x))

class EdgeConditionedGNNLayer(nn.Module):
    def __init__(self, d_model, d_edge=4, dropout=0.10):
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.edge_mlp = nn.Sequential(nn.Linear(d_edge, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model*2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model*2, d_model))
        self.norm2 = nn.LayerNorm(d_model)
    def forward(self, h, edge_attr, mask):
        scores = torch.matmul(self.q_proj(h), self.k_proj(h).transpose(-2, -1)) / math.sqrt(h.shape[-1])
        scores = (scores + self.edge_mlp(edge_attr).squeeze(-1)).masked_fill((~mask).unsqueeze(1), -1e9)
        attn = torch.softmax(scores, dim=-1) * mask.unsqueeze(-1).float()
        h = self.norm1(h + self.out_proj(torch.matmul(attn, self.v_proj(h))))
        return self.norm2(h + self.ffn(h)) * mask.unsqueeze(-1).float()

class NodeOnlyMLPLayer(nn.Module):
    """Bloque de control sin paso de mensajes entre nodos (para ablación factorial M00/M10)."""
    def __init__(self, d_model, dropout=0.10):
        super().__init__()
        self.net1 = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model))
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model*2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model*2, d_model))
        self.norm2 = nn.LayerNorm(d_model)
    def forward(self, h, edge_attr, mask):
        h = self.norm1(h + self.net1(h))
        return self.norm2(h + self.ffn(h)) * mask.unsqueeze(-1).float()

class ConditionalRealNVP(nn.Module):
    def __init__(self, theta_dim=4, context_dim=128, hidden_dim=128, n_layers=6):
        super().__init__()
        self.theta_dim = theta_dim
        self.register_buffer("masks", torch.tensor([[1,1,0,0],[0,0,1,1],[1,0,1,0],[0,1,0,1],[1,0,0,1],[0,1,1,0]][:n_layers], dtype=torch.float32))
        self.nets = nn.ModuleList([
            nn.Sequential(nn.Linear(theta_dim + context_dim, hidden_dim), nn.GELU(),
                          nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, theta_dim*2))
            for _ in range(n_layers)
        ])
    def log_prob(self, theta, context):
        z = theta
        log_det = torch.zeros(theta.shape[0], device=theta.device)
        for m, net in zip(self.masks, self.nets):
            z_m = z * m
            raw_s, t = net(torch.cat([z_m, context], dim=-1)).chunk(2, dim=-1)
            s = 1.8 * torch.tanh(raw_s) * (1.0 - m); t = t * (1.0 - m)
            z = z_m + (1.0 - m) * (z * torch.exp(s) + t)
            log_det = log_det + s.sum(dim=-1)
        return -0.5 * (z**2 + math.log(2.0 * math.pi)).sum(dim=-1) + log_det
    @torch.no_grad()
    def sample(self, context, n_samples=200):
        B, C = context.shape
        ctx = context.unsqueeze(1).expand(B, n_samples, C).reshape(B * n_samples, C)
        z = torch.randn(B * n_samples, self.theta_dim, device=context.device)
        for m, net in reversed(list(zip(self.masks, self.nets))):
            z_m = z * m
            raw_s, t = net(torch.cat([z_m, ctx], dim=-1)).chunk(2, dim=-1)
            s = 1.8 * torch.tanh(raw_s) * (1.0 - m); t = t * (1.0 - m)
            z = z_m + (1.0 - m) * ((z - t) * torch.exp(-s))
        return z.view(B, n_samples, self.theta_dim)

class SpatioTemporalGaiaAttrV3(nn.Module):
    """
    Arquitectura V3 de atribución por estrella (33 salidas = 32 nodos Gaia DR4 + nodo nulo)
    con soporte nativo para la ablación factorial 2x2 (use_grid_sample x use_gnn).
    """
    def __init__(self, use_grid_sample=True, use_gnn=True, ts_channels=28, map_channels=7,
                 node_dim=NODE_DIM_V3, d_model=96, ctx_dim=128):
        super().__init__()
        self.use_grid_sample = use_grid_sample
        self.use_gnn = use_gnn

        self.ts_stem = nn.Sequential(
            nn.Conv1d(ts_channels, 64, 7, stride=2, padding=3), nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64, d_model, 5, stride=2, padding=2), nn.BatchNorm1d(d_model), nn.GELU(),
        )
        self.tcn = nn.Sequential(*[ResTCNBlock(d_model, dilation=d) for d in (1, 2, 4, 8, 16)])
        self.ts_proj = nn.Linear(d_model * 3, d_model)

        self.map_cnn = nn.Sequential(
            nn.Conv2d(map_channels, 48, 3, padding=1), nn.BatchNorm2d(48), nn.GELU(),
            nn.Conv2d(48, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
        )
        self.map_global = nn.Linear(128, d_model)
        self.node_in = nn.Sequential(nn.Linear(node_dim + 64, d_model), nn.LayerNorm(d_model), nn.GELU())

        if use_gnn:
            self.layer1 = EdgeConditionedGNNLayer(d_model, 4, 0.10)
            self.layer2 = EdgeConditionedGNNLayer(d_model, 4, 0.10)
        else:
            self.layer1 = NodeOnlyMLPLayer(d_model, 0.10)
            self.layer2 = NodeOnlyMLPLayer(d_model, 0.10)

        self.cross_attn = nn.MultiheadAttention(d_model, 4, dropout=0.10, batch_first=True)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(d_model * 4, ctx_dim), nn.LayerNorm(ctx_dim), nn.GELU(),
            nn.Dropout(0.15), nn.Linear(ctx_dim, ctx_dim), nn.GELU(),
        )

        # Cabeza de atribución por nodo (32 estrellas + 1 clase nula = 33 logits)
        self.node_scorer = nn.Sequential(
            nn.Linear(d_model * 3 + ctx_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(d_model, 1),
        )
        self.null_scorer = nn.Sequential(
            nn.Linear(ctx_dim, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.flow = ConditionalRealNVP(4, ctx_dim, 128, 6)

    def forward(self, x_ts, x_map, x_node, x_xy, n_mask):
        h_ts = self.tcn(self.ts_stem(x_ts))
        z_ts = self.ts_proj(torch.cat([h_ts.mean(-1), h_ts.amax(-1), h_ts.amin(-1)], dim=-1))

        fmap = self.map_cnn(x_map)
        z_map = self.map_global(torch.cat([fmap.mean((2, 3)), fmap.amax((2, 3))], dim=-1))

        if self.use_grid_sample:
            grid = (x_xy / 3.0) - 1.0
            sampled = F.grid_sample(fmap, grid.unsqueeze(2), mode="bilinear",
                                    padding_mode="border", align_corners=True).squeeze(-1).transpose(1, 2)
        else:
            sampled = torch.zeros((x_node.shape[0], x_node.shape[1], 64), device=x_node.device, dtype=x_node.dtype)

        h_n = self.node_in(torch.cat([x_node, sampled], dim=-1)) * n_mask.unsqueeze(-1).float()
        dx = x_xy[:, :, None, 0] - x_xy[:, None, :, 0]
        dy = x_xy[:, :, None, 1] - x_xy[:, None, :, 1]
        dist = torch.sqrt(dx**2 + dy**2 + 1e-6)
        dtmag = x_node[:, :, None, 6] - x_node[:, None, :, 6]
        edge_attr = torch.stack([dx/3.5, dy/3.5, dist/3.5, dtmag], dim=-1)

        h_n = self.layer2(self.layer1(h_n, edge_attr, n_mask), edge_attr, n_mask)
        z_query = z_ts + z_map
        z_cross, _ = self.cross_attn(z_query.unsqueeze(1), h_n, h_n, key_padding_mask=(~n_mask), need_weights=False)
        ctx = self.fusion_mlp(torch.cat([z_ts, z_map, h_n[:, 0, :], z_cross.squeeze(1)], dim=-1))

        # Puntuar cada estrella candidata k=0..31 en interacción con la señal global
        B, N, D = h_n.shape
        zq_exp  = z_query.unsqueeze(1).expand(B, N, D)
        ctx_exp = ctx.unsqueeze(1).expand(B, N, ctx.shape[-1])
        node_in_score = torch.cat([h_n, zq_exp, h_n * zq_exp, ctx_exp], dim=-1)
        node_logits = self.node_scorer(node_in_score).squeeze(-1)  # (B, 32)
        node_logits = node_logits.masked_fill(~n_mask, -1e9)

        null_logit = self.null_scorer(ctx)  # (B, 1)
        logits_33  = torch.cat([node_logits, null_logit], dim=-1)  # (B, 33)
        return logits_33, ctx

def probs33_to_probs3(probs_33):
    """Agrega distribución sobre 33 salidas (0=target, 1..31=vecinos, 32=nulo) a 3 clases [C0, C1, C2]."""
    p_c0 = probs_33[:, NULL_IDX]
    p_c1 = probs_33[:, 0]
    p_c2 = np.sum(probs_33[:, 1:NULL_IDX], axis=1)
    return np.stack([p_c0, p_c1, p_c2], axis=1)
