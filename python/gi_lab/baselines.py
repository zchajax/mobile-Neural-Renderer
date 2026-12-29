"""M5 Non-Neural Strong Baselines B0..B4 (Manual Section 9.3).

All baselines read the exact same frozen observations and train/val/test splits as neural models.
All hyperparameters are tuned strictly on 'val' (never on test_id or test_ood).
Every light-based method preserves exact per-light intensity/color linearity:
    G_hat(x) = sum_l I_l * T_l(x)
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def aggregate_per_light_to_query(
    t_light: np.ndarray,
    l_intensity: np.ndarray,
    l_q_row_idx: np.ndarray,
    n_queries: int,
) -> np.ndarray:
    """Combines per-light unit-white predictions T_l [R_l, 3] with I_l [R_l, 3] -> query total G [Q, 3]."""
    out = np.zeros((n_queries, 3), dtype=np.float64)
    contrib = np.maximum(t_light.astype(np.float64), 0.0) * l_intensity.astype(np.float64)
    np.add.at(out, l_q_row_idx, contrib)
    return out


# ---------------------------------------------------------------------------
# B0: Negative Controls (Zero / Constant Ambient / Screen-Local-Direct-Only)
# ---------------------------------------------------------------------------
def fit_eval_b0(train_d: Dict[str, np.ndarray], eval_d: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    q_n = eval_d["q_Gtot_A"].shape[0]
    tr_g = 0.5 * (train_d["q_Gtot_A"].astype(np.float64) + train_d["q_Gtot_B"].astype(np.float64))
    mean_g = tr_g.mean(axis=0, keepdims=True)  # [1, 3]

    # Screen-only local predictor: linear regression from local direct D_total, surface albedo, and normal
    def _screen_x(d: Dict[str, np.ndarray]) -> np.ndarray:
        return np.concatenate([
            d["q_D_total"].astype(np.float64),
            d["q_albedo"].astype(np.float64),
            d["q_nrm"].astype(np.float64),
            np.ones((d["q_D_total"].shape[0], 1), dtype=np.float64),
        ], axis=1)

    x_tr = _screen_x(train_d)
    x_ev = _screen_x(eval_d)
    reg = 1e-2 * np.eye(x_tr.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    w_scr = np.linalg.solve(x_tr.T @ x_tr + reg, x_tr.T @ tr_g)
    pred_scr = np.maximum(x_ev @ w_scr, 0.0)

    return {
        "B0_Zero": np.zeros((q_n, 3), dtype=np.float64),
        "B0_Const": np.repeat(mean_g, q_n, axis=0),
        "B0_ScreenOnly": pred_scr,
    }


# ---------------------------------------------------------------------------
# B1 & B2: Raw RSM/VPL (1-bounce) and Val-Calibrated Clustered VPL
# ---------------------------------------------------------------------------
def predict_b1_raw(d: Dict[str, np.ndarray], cfg_name: str) -> np.ndarray:
    """Raw 1-bounce RSM/VPL Gbase = sum_l I_l * H0_l (zero learned parameters)."""
    h0 = d[f"feat_{cfg_name}"][:, 0:3].astype(np.float64)
    return aggregate_per_light_to_query(h0, d["l_intensity"], d["l_q_row_idx"], d["q_Gtot_A"].shape[0])


def fit_b2_scalar_gain(val_d: Dict[str, np.ndarray], cfg_name: str) -> float:
    """Calibrates a single non-negative scalar bounce-gain gamma on 'val' minimizing linear RGB MSE."""
    g_raw = predict_b1_raw(val_d, cfg_name)
    g_ref = 0.5 * (val_d["q_Gtot_A"].astype(np.float64) + val_d["q_Gtot_B"].astype(np.float64))
    num = float(np.sum(g_raw * g_ref))
    den = float(np.sum(g_raw * g_raw))
    return max(0.0, num / max(den, 1e-12))


def predict_b2_calibrated(d: Dict[str, np.ndarray], cfg_name: str, gamma: float) -> np.ndarray:
    return gamma * predict_b1_raw(d, cfg_name)


# ---------------------------------------------------------------------------
# B3: Sparse anchor propagation. Evaluation points are sinks, never sources.
# ---------------------------------------------------------------------------
def propagate_b3_per_light(
    b3: Dict[str, np.ndarray],
    cfg_name: str,
    vis_key: str,
    hops: int,
) -> np.ndarray:
    """Return uncalibrated P_l (G2+), in (state, light, query) order.

    Apply source reflectance exactly once per step. Capping the row sum bounds
    the iteration; it does not imply reciprocal form factors or conservation.
    The same edges are reused by every light and hop in a state.
    """
    if hops < 1 or vis_key not in ("vis_proxy", "vis_exact"):
        raise ValueError("Invalid propagation count or visibility backend")
    graph = b3["neighbor"]
    n_states, rows, _ = graph.shape
    source = b3[f"h0_{cfg_name}"]
    n, a, _ = source.shape
    if (rows <= a or np.any(graph < 0) or np.any(graph >= a) or b3["n_lights"].sum() != n
            or b3["anchor_albedo"].shape != (n_states, a, 3) or np.any(b3["mass"] < 0)):
        raise ValueError("Invalid graph or a query used as an anchor")
    state = np.repeat(np.arange(n_states), b3["n_lights"])
    out = np.zeros((n, rows - a, 3), dtype=np.float64)
    for i in range(0, n, 32):
        batch = slice(i, i + 32)
        s = state[batch]
        j = graph[s]
        f = b3["mass"][s].astype(np.float64) * b3[vis_key][s]
        f /= np.maximum(f.sum(-1, keepdims=True) / .96, 1.)
        albedo = b3["anchor_albedo"][s]
        cur = source[batch].astype(np.float64)
        for _ in range(hops):
            reflected = (cur * albedo)[np.arange(len(s))[:, None, None], j]
            nxt = np.einsum("bre,brec->brc", f, reflected)
            out[batch] += nxt[:, a:]
            cur = nxt[:, :a]
    return out.reshape(-1, 3)


def fit_b3_gains(
    val_d: Dict[str, np.ndarray],
    cfg_name: str,
    prop: np.ndarray,
    target_mode: str = "total",
) -> Dict[str, float]:
    """Fit two nonnegative output gains on val, never a fictitious patch area."""
    key = {"total": "q_Gtot", "g2plus": "q_G2p"}[target_mode]
    ref = .5 * (val_d[key + "_A"].astype(np.float64) + val_d[key + "_B"])
    p = aggregate_per_light_to_query(prop, val_d["l_intensity"], val_d["l_q_row_idx"], len(ref))
    h = predict_b1_raw(val_d, cfg_name)
    x, y = np.stack((h.ravel(), p.ravel()), 1), ref.ravel()
    axis = np.maximum(x.T @ y / np.maximum((x*x).sum(0), 1e-30), 0.)
    choices = [(0., axis[1])]
    if target_mode == "total":
        choices.append((axis[0], 0.))
        both = np.linalg.lstsq(x, y, rcond=None)[0]
        if np.all(both >= 0):
            choices.append(both)
    s0, sp = min(choices, key=lambda v: np.mean((x @ v - y)**2))
    return {"h0_scale": float(s0), "prop_scale": float(sp)}


# ---------------------------------------------------------------------------
# B4: Ridge on identical 32-D observations, or the same 35-D observations plus P1 as N3
# ---------------------------------------------------------------------------
def compute_feature_norm(feats_train: np.ndarray, sd_floor: float = 1e-4) -> Tuple[np.ndarray, np.ndarray]:
    x = feats_train.astype(np.float64)
    mu = x.mean(axis=0)
    sd = np.maximum(x.std(axis=0), sd_floor)
    return mu, sd


def _expand_quad_features(z: np.ndarray) -> np.ndarray:
    """Expands standardized z [N, D] into [1, z, upper-triangular z_i * z_j] (D=32 -> 561 dims)."""
    n, d = z.shape
    iu, ju = np.triu_indices(d)
    quad = z[:, iu] * z[:, ju]  # [N, D*(D+1)/2]
    return np.concatenate([np.ones((n, 1), dtype=np.float64), z, quad], axis=1)


def _expand_linear_features(z: np.ndarray) -> np.ndarray:
    return np.concatenate([np.ones((z.shape[0], 1), dtype=np.float64), z], axis=1)


def fit_b4_ridge(
    train_d: Dict[str, np.ndarray],
    val_d: Dict[str, np.ndarray],
    cfg_name: str,
    quadratic: bool = False,
) -> Dict:
    """Fits intensity-weighted Ridge regression on the same standardized features & residual
    target Delta_l = T_l - H0_l as N1_MLP, selecting L2 alpha strictly on 'val'."""
    f_tr = train_d[f"feat_{cfg_name}"].astype(np.float64)
    f_va = val_d[f"feat_{cfg_name}"].astype(np.float64)
    mu, sd = compute_feature_norm(f_tr)

    z_tr = np.clip((f_tr - mu) / sd, -12.0, 12.0)
    z_va = np.clip((f_va - mu) / sd, -12.0, 12.0)

    expand = _expand_quad_features if quadratic else _expand_linear_features
    x_va = expand(z_va)

    t_tr_ref = 0.5 * (train_d["l_T_A"].astype(np.float64) + train_d["l_T_B"].astype(np.float64))
    h0_tr = f_tr[:, 0:3]
    y_tr = t_tr_ref - h0_tr  # Signed residual target!

    # Weight each sample row by light luminance scale so brighter lights match linear RGB MSE objective
    w_row = np.sqrt(np.mean(train_d["l_intensity"].astype(np.float64) ** 2, axis=-1, keepdims=True))
    xtx = np.zeros((x_va.shape[1], x_va.shape[1]))
    xty = np.zeros((x_va.shape[1], 3))
    for start in range(0, len(z_tr), 4096):
        rows = slice(start, start + 4096)
        xw = expand(z_tr[rows]) * w_row[rows]
        xtx += xw.T @ xw
        xty += xw.T @ (y_tr[rows] * w_row[rows])

    val_ref_g = 0.5 * (val_d["q_Gtot_A"].astype(np.float64) + val_d["q_Gtot_B"].astype(np.float64))
    h0_va = f_va[:, 0:3]

    alphas = (1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e7) if quadratic else (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5)
    best_mse = float("inf")
    best_w = None
    best_alpha = alphas[0]

    eye = np.eye(xtx.shape[1], dtype=np.float64)
    eye[0, 0] = 0.0  # Never penalize bias
    for alpha in alphas:
        w = np.linalg.solve(xtx + float(alpha) * eye, xty)
        t_va = np.maximum(h0_va + x_va @ w, 0.0)
        g_va = aggregate_per_light_to_query(t_va, val_d["l_intensity"], val_d["l_q_row_idx"], val_d["q_Gtot_A"].shape[0])
        mse = float(np.mean((g_va - val_ref_g) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_w = w
            best_alpha = float(alpha)

    return {
        "mu": mu,
        "sd": sd,
        "weights": best_w,
        "alpha": best_alpha,
        "quadratic": quadratic,
        "val_mse": best_mse,
        "n_params": int(best_w.size),
    }


def predict_b4_ridge(model: Dict, d: Dict[str, np.ndarray], cfg_name: str) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (G_total [Q, 3], T_unit_per_light [R_l, 3])."""
    f = d[f"feat_{cfg_name}"].astype(np.float64)
    z = np.clip((f - model["mu"]) / model["sd"], -12.0, 12.0)
    x = _expand_quad_features(z) if model["quadratic"] else _expand_linear_features(z)
    t_hat = np.maximum(f[:, 0:3] + x @ model["weights"], 0.0)
    g_hat = aggregate_per_light_to_query(t_hat, d["l_intensity"], d["l_q_row_idx"], d["q_Gtot_A"].shape[0])
    return g_hat, t_hat
