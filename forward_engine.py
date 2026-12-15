import numpy as np
import h5py

_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)

_CUT = 7
_OS = 5
_sub = (np.arange(_OS) + 0.5) / _OS - 0.5
_xs = (np.arange(_CUT)[:, None] + _sub[None, :]).ravel()
_ys = (np.arange(_CUT)[:, None] + _sub[None, :]).ravel()
_XX, _YY = np.meshgrid(_xs, _ys)

def eval_psf_7x7(x0, y0, psf_params):
    """Evalúa la PSF 2-componentes calibrada (Gauss + Moffat) en el centro continuo (x0, y0)."""
    dx = _XX - (x0 + float(psf_params["dx_wcs"]))
    dy = _YY - (y0 + float(psf_params["dy_wcs"]))
    theta = float(psf_params["theta"])
    ax, ay, beta = float(psf_params["ax"]), float(psf_params["ay"]), float(psf_params["beta"])
    w_core = float(psf_params["w_core"]) if "w_core" in psf_params else 0.0
    sx = float(psf_params["sx"]) if "sx" in psf_params else 0.55
    sy = float(psf_params["sy"]) if "sy" in psf_params else 0.55

    ct, st = np.cos(theta), np.sin(theta)
    u_rot =  dx * ct + dy * st
    v_rot = -dx * st + dy * ct

    moffat = np.power(1.0 + (u_rot / ax)**2 + (v_rot / ay)**2, -beta)
    moffat /= (np.pi * ax * ay / (beta - 1.0))

    if w_core > 0.0:
        gauss = np.exp(-0.5 * ((u_rot / sx)**2 + (v_rot / sy)**2))
        gauss /= (2.0 * np.pi * sx * sy)
        prof = w_core * gauss + (1.0 - w_core) * moffat
    else:
        prof = moffat

    return prof.reshape(_CUT, _OS, _CUT, _OS).mean(axis=(1, 3)).astype(np.float32)

def _solve_kepler(M, e, n_iter=6):
    E = M + e * np.sin(M)
    for _ in range(n_iter):
        f  = E - e * np.sin(E) - M
        fp = 1.0 - e * np.cos(E)
        E -= f / np.maximum(fp, 1e-12)
    return E

def _occulted_fraction(d_norm, k, u1, u2):
    alpha = np.zeros_like(d_norm, dtype=np.float64)
    active = d_norm < (1.0 + k)
    if not np.any(active):
        return alpha

    d = d_norm[active][:, None]
    r_min = np.maximum(0.0, d - k)
    r_max = np.minimum(1.0, d + k)
    half = 0.5 * (r_max - r_min)
    mid  = 0.5 * (r_max + r_min)
    r = half * _GL_X[None, :] + mid
    w = half * _GL_W[None, :]

    psi = np.zeros_like(r)
    full_cov = (r + d) <= k
    partial  = (~full_cov) & (r + k > d) & (d + k > r)
    psi[full_cov] = np.pi
    if np.any(partial):
        rp, dp = r[partial], np.broadcast_to(d, r.shape)[partial]
        cos_p = np.clip((rp**2 + dp**2 - k**2) / np.maximum(2.0 * rp * dp, 1e-12), -1.0, 1.0)
        psi[partial] = np.arccos(cos_p)

    mu = np.sqrt(np.clip(1.0 - r**2, 0.0, 1.0))
    I_r = 1.0 - u1 * (1.0 - mu) - u2 * (1.0 - mu)**2
    blocked = np.sum(2.0 * psi * I_r * r * w, axis=1)
    phi_tot = np.pi * (1.0 - u1 / 3.0 - u2 / 6.0)
    alpha[active] = np.clip(blocked / phi_tot, 0.0, 1.0)
    return alpha

def simulate_binary_delta_flux(time_btjd, theta, exp_days=30.0 / 1440.0):
    P, t0  = theta["period"], theta["t0"]
    r1, k  = theta["r1"], theta["k_radius"]
    J, inc = theta["J_sb"], theta["inc_rad"]
    e, omega = theta["ecc"], theta["omega_rad"]
    u1, u2 = theta["u1"], theta["u2"]
    a_ell, a_ref = theta["a_ell"], theta["a_ref"]

    r2 = r1 * k
    L_ratio = J * (k ** 2)
    L1 = 1.0 / (1.0 + L_ratio)
    L2 = L_ratio / (1.0 + L_ratio)

    offsets = np.array([-exp_days / 3.0, 0.0, exp_days / 3.0])
    t_grid = (time_btjd[:, None] + offsets[None, :]).ravel()

    nu_conj = 0.5 * np.pi - omega
    E_conj  = 2.0 * np.arctan2(np.sqrt(1.0 - e) * np.sin(0.5 * nu_conj),
                               np.sqrt(1.0 + e) * np.cos(0.5 * nu_conj))
    M_conj  = E_conj - e * np.sin(E_conj)
    M = (M_conj + 2.0 * np.pi * (t_grid - t0) / P) % (2.0 * np.pi)

    E = _solve_kepler(M, e) if e > 1e-5 else M
    cos_E, sin_E = np.cos(E), np.sin(E)
    nu = 2.0 * np.arctan2(np.sqrt(1.0 + e) * np.sin(0.5 * E),
                          np.sqrt(1.0 - e) * np.cos(0.5 * E))
    r_orb = 1.0 - e * cos_E

    sin_u = np.sin(nu + omega)
    sin_i = np.sin(inc)
    d_sky = r_orb * np.sqrt(np.clip(1.0 - (sin_i * sin_u)**2, 0.0, 1.0))
    z_los = r_orb * sin_i * sin_u

    df = np.zeros_like(t_grid, dtype=np.float64)

    m_pri = (z_los > 0.0) & (d_sky < (r1 + r2))
    if np.any(m_pri):
        df[m_pri] -= L1 * _occulted_fraction(d_sky[m_pri] / r1, k, u1, u2)

    m_sec = (z_los < 0.0) & (d_sky < (r1 + r2))
    if np.any(m_sec):
        df[m_sec] -= L2 * _occulted_fraction(d_sky[m_sec] / r2, 1.0 / k, u1, u2)

    phi = 2.0 * np.pi * ((t_grid - t0) / P)
    df += -a_ell * np.cos(2.0 * phi) - a_ref * np.cos(phi)

    return df.reshape(-1, 3).mean(axis=1).astype(np.float32)

def sample_binary_theta(rng, time_btjd, min_period=0.45, max_period=11.5):
    P = float(np.exp(rng.uniform(np.log(min_period), np.log(max_period))))
    t_min = float(np.nanmin(time_btjd))
    t0 = float(rng.uniform(t_min, t_min + P))

    r1 = float(rng.uniform(0.06, 0.30))
    k  = float(rng.uniform(0.20, 1.00))
    if r1 * (1.0 + k) > 0.72:
        r1 = 0.72 / (1.0 + k)

    J = float(np.exp(rng.uniform(np.log(0.04), np.log(1.0))))
    L_ratio = J * (k ** 2)

    b = float(rng.uniform(0.0, 0.92 * (1.0 + k)))
    cos_i = np.clip(b * r1, 0.0, 0.999)
    inc_rad = float(np.arccos(cos_i))

    ecc = 0.0 if P < 2.0 else float(rng.beta(1.2, 5.0) * 0.35)
    omega_rad = float(rng.uniform(0.0, 2.0 * np.pi))

    q1, q2 = float(rng.uniform(0.05, 0.75)), float(rng.uniform(0.1, 0.9))
    u1 = 2.0 * np.sqrt(q1) * q2
    u2 = np.sqrt(q1) * (1.0 - 2.0 * q2)

    a_ell = float(np.clip(0.35 * (r1 ** 3) * (np.sin(inc_rad) ** 2) * rng.uniform(0.4, 1.4), 0.0, 0.04))
    a_ref = float(np.clip(0.15 * ((r1 * k) ** 2) * np.sin(inc_rad) * rng.uniform(0.2, 1.2), 0.0, 0.015))

    return {
        "period": P, "t0": t0, "r1": r1, "k_radius": k, "J_sb": J,
        "L_ratio": float(L_ratio), "impact_b": b, "inc_rad": inc_rad,
        "ecc": ecc, "omega_rad": omega_rad, "u1": float(u1), "u2": float(u2),
        "a_ell": a_ell, "a_ref": a_ref
    }

def inject_binary_into_cube(flux_cube, time_btjd, neighbor_features, psf_params,
                            class_id, rng):
    sim_cube = flux_cube.copy().astype(np.float32)
    zp = float(psf_params["zp_tess"])

    meta = {
        "class_id": int(class_id),
        "host_idx": -1,
        "host_sep_arcsec": 0.0,
        "host_flux_ratio": 1.0,
        "period": 0.0, "t0": 0.0, "r1": 0.0, "k_radius": 0.0,
        "L_ratio": 0.0, "inc_deg": 0.0, "ecc": 0.0, "max_depth_host": 0.0,
    }
    if class_id == 0:
        return sim_cube, meta

    if class_id == 1:
        host_idx = 0
    else:
        seps = neighbor_features[:, 4]
        frat = neighbor_features[:, 8]
        cand = np.where((seps > 0.0) & (seps <= 21.0) & (frat >= 0.01))[0]
        if len(cand) == 0:
            cand = np.where((seps > 0.0) & (seps <= 21.0))[0]
        if len(cand) == 0:
            return sim_cube, meta
        probs = np.sqrt(np.maximum(frat[cand], 1e-4))
        probs /= probs.sum()
        host_idx = int(rng.choice(cand, p=probs))

    x_host = float(neighbor_features[host_idx, 0])
    y_host = float(neighbor_features[host_idx, 1])
    tmag_host = float(neighbor_features[host_idx, 6])

    F0_host = float(10.0 ** (-0.4 * (tmag_host - zp)))
    psf_host = eval_psf_7x7(x_host, y_host, psf_params)

    theta = sample_binary_theta(rng, time_btjd)
    df_t = simulate_binary_delta_flux(time_btjd, theta)

    delta_cube = (F0_host * df_t[:, None, None]) * psf_host[None, :, :]
    sim_cube += delta_cube.astype(np.float32)

    meta.update({
        "host_idx": host_idx,
        "host_sep_arcsec": float(neighbor_features[host_idx, 4]),
        "host_flux_ratio": float(neighbor_features[host_idx, 8]),
        "period": theta["period"], "t0": theta["t0"], "r1": theta["r1"],
        "k_radius": theta["k_radius"], "L_ratio": theta["L_ratio"],
        "inc_deg": float(np.rad2deg(theta["inc_rad"])), "ecc": theta["ecc"],
        "max_depth_host": float(-np.min(df_t)),
    })
    return sim_cube, meta
