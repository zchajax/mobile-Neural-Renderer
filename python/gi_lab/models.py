"""M5 Sparse Neural Light Transport Candidates N1, N2, N3 (Manual Section 9.5).

Implements:
  - N1_MLP: Exact Manual §9.5 32 -> 64 -> 64 -> 3 signed-residual MLP (6,467 params / 6,336 MACs),
            ReLU hidden layers + linear final layer, exact per-light unit-white linearity:
                T_l(x) = max(0, H0_l + Delta_theta(z_l))
                G_hat(x) = sum_l I_l * T_l(x)
            Trained across 3 independent seeds (11, 53, 112), evaluated strictly as SINGLE models (no ensembling!).
            Supports both Huber-only (N1_Base) and Huber + 0.25 * paired same-point state-difference loss (N1_Diff).
  - N2_VisNet: Per-VPL neural visibility ablation on G1 (10 -> 32 -> 32 -> 1 Sigmoid) with explicit QxN cost accounting.
  - N3_Diag_G2plus: Diagnostic pure multi-bounce G2+ MLP on E3 (near-exact 1-bounce input) vs B3_2hop.
  - N3_PropMLP: Candidate 1-hop proxy anchor message passing + 35 -> 64 -> 64 -> 3 signed residual MLP.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .baselines import aggregate_per_light_to_query, compute_feature_norm


class SignedResidualMLP(nn.Module):
    """Exact Manual §9.5 architecture: in_dim -> 64 -> 64 -> 3 with ReLU hidden & LINEAR output."""

    def __init__(self, in_dim: int = 32, hidden: int = 64, out_dim: int = 3):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, out_dim)
        # Small final init so model starts cleanly near H0 (Gbase)
        nn.init.zeros_(self.fc3.bias)
        nn.init.normal_(self.fc3.weight, mean=0.0, std=0.01)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(z))
        h = F.relu(self.fc2(h))
        return self.fc3(h)


def _build_paired_state_indices(d: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Finds exact same-(world, local_query, light) consecutive state pairs (S0<->S1, S1<->S2, S2<->S3)
    so paired differential loss supervises exact physical lighting transitions."""
    # Map (world_idx, state_idx, local_qidx, light_idx) -> row index in l_*
    q_local = d["q_local_qidx"][d["l_q_row_idx"]]
    w_idx = d["l_world_idx"]
    s_idx = d["l_state_idx"]
    l_idx = d["l_light_idx"]

    lookup: Dict[Tuple[int, int, int, int], int] = {}
    for r in range(w_idx.shape[0]):
        lookup[(int(w_idx[r]), int(s_idx[r]), int(q_local[r]), int(l_idx[r]))] = r

    pair_a: List[int] = []
    pair_b: List[int] = []
    for (wi, si, qi, li), r0 in lookup.items():
        if si < 3:
            r1 = lookup.get((wi, si + 1, qi, li))
            if r1 is not None:
                pair_a.append(r0)
                pair_b.append(r1)
    return np.asarray(pair_a, dtype=np.int64), np.asarray(pair_b, dtype=np.int64)


def train_n1_single_seed(
    train_d: Dict[str, np.ndarray],
    val_d: Dict[str, np.ndarray],
    cfg_name: str,
    seed: int,
    device: torch.device,
    extra_tr_feat: Optional[np.ndarray] = None,
    extra_va_feat: Optional[np.ndarray] = None,
    diff_weight: float = 0.0,
    target_mode: str = "total",
    max_steps: int = 8000,
    eval_every: int = 400,
    patience: int = 6,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> Dict:
    """Trains ONE single seed of SignedResidualMLP with AdamW, Huber loss (+ optional 0.25x paired diff loss),
    and strict 'val' early stopping. Returns frozen model state + training metadata."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    f_tr_raw = train_d[f"feat_{cfg_name}"].astype(np.float32)
    f_va_raw = val_d[f"feat_{cfg_name}"].astype(np.float32)
    if extra_tr_feat is not None:
        f_tr_raw = np.concatenate([f_tr_raw, extra_tr_feat.astype(np.float32)], axis=1)
        f_va_raw = np.concatenate([f_va_raw, extra_va_feat.astype(np.float32)], axis=1)

    in_dim = f_tr_raw.shape[1]
    # Train/evaluate with the same precision as the serialized checkpoint.
    mu, sd = (v.astype(np.float32) for v in compute_feature_norm(f_tr_raw, sd_floor=1e-4))
    z_tr = np.clip((f_tr_raw - mu) / sd, -12.0, 12.0).astype(np.float32)
    z_va = np.clip((f_va_raw - mu) / sd, -12.0, 12.0).astype(np.float32)

    h0_tr = f_tr_raw[:, 0:3].astype(np.float32)
    h0_va = f_va_raw[:, 0:3].astype(np.float32)
    int_tr = train_d["l_intensity"].astype(np.float32)
    int_va = val_d["l_intensity"].astype(np.float32)

    if target_mode == "g2plus":
        # Pure non-negative multi-bounce G2+ diagnostic (Manual §9.5 N3 diag)
        t_tr_ref = 0.5 * (train_d["l_G2p_A"].astype(np.float32) + train_d["l_G2p_B"].astype(np.float32))
        val_ref_g = 0.5 * (val_d["q_G2p_A"].astype(np.float64) + val_d["q_G2p_B"].astype(np.float64))
    else:
        t_tr_ref = 0.5 * (train_d["l_T_A"].astype(np.float32) + train_d["l_T_B"].astype(np.float32))
        val_ref_g = 0.5 * (val_d["q_Gtot_A"].astype(np.float64) + val_d["q_Gtot_B"].astype(np.float64))

    # Fixed normalization scale from train (floor >= 0.05 so dark regions never explode noise)
    g_tr_scaled = t_tr_ref * int_tr
    norm_scale = float(max(np.sqrt(np.mean(g_tr_scaled ** 2)), 0.05))

    z_tr_t = torch.from_numpy(z_tr).to(device)
    h0_tr_t = torch.from_numpy(h0_tr).to(device)
    int_tr_t = torch.from_numpy(int_tr).to(device)
    ref_tr_t = torch.from_numpy(t_tr_ref).to(device)

    z_va_t = torch.from_numpy(z_va).to(device)
    h0_va_t = torch.from_numpy(h0_va).to(device)

    pa_t = pb_t = None
    if diff_weight > 0.0:
        pa, pb = _build_paired_state_indices(train_d)
        if pa.size > 0:
            pa_t = torch.from_numpy(pa).to(device)
            pb_t = torch.from_numpy(pb).to(device)

    model = SignedResidualMLP(in_dim=in_dim, hidden=64, out_dim=3).to(device)
    if target_mode == "g2plus":
        # Avoid dead-ReLU at step 0 when predicting pure non-negative G2+ without H0 skip
        nn.init.constant_(model.fc3.bias, 0.02)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_steps, eta_min=1e-4)

    n_rows = z_tr_t.shape[0]
    best_val_mse = float("inf")
    best_state = None
    best_step = 0
    no_improve = 0

    def _predict_unit_tensor(z_in: torch.Tensor, h0_in: torch.Tensor) -> torch.Tensor:
        delta = model(z_in)
        if target_mode == "g2plus":
            return F.relu(delta)
        return F.relu(h0_in + delta)

    for step in range(1, max_steps + 1):
        model.train()
        idx = torch.randint(0, n_rows, (batch_size,), device=device)
        t_pred = _predict_unit_tensor(z_tr_t[idx], h0_tr_t[idx])
        # Supervise intensity-weighted per-light radiance normalized by fixed train RMS scale
        err_n = (t_pred - ref_tr_t[idx]) * int_tr_t[idx] / norm_scale
        loss = F.huber_loss(err_n, torch.zeros_like(err_n), delta=0.25)

        if diff_weight > 0.0 and pa_t is not None:
            p_idx = torch.randint(0, pa_t.shape[0], (batch_size // 2,), device=device)
            ia, ib = pa_t[p_idx], pb_t[p_idx]
            ta = _predict_unit_tensor(z_tr_t[ia], h0_tr_t[ia]) * int_tr_t[ia]
            tb = _predict_unit_tensor(z_tr_t[ib], h0_tr_t[ib]) * int_tr_t[ib]
            ra = ref_tr_t[ia] * int_tr_t[ia]
            rb = ref_tr_t[ib] * int_tr_t[ib]
            d_err = ((tb - ta) - (rb - ra)) / norm_scale
            loss = loss + float(diff_weight) * F.huber_loss(d_err, torch.zeros_like(d_err), delta=0.25)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % eval_every == 0 or step == max_steps:
            model.eval()
            with torch.no_grad():
                t_va_pred = _predict_unit_tensor(z_va_t, h0_va_t).cpu().numpy().astype(np.float64)
            g_va_pred = aggregate_per_light_to_query(
                t_va_pred, val_d["l_intensity"], val_d["l_q_row_idx"], val_d["q_Gtot_A"].shape[0]
            )
            val_mse = float(np.mean((g_va_pred - val_ref_g) ** 2))
            if val_mse < best_val_mse - 1e-10:
                best_val_mse = val_mse
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

    if best_state is None:
        raise RuntimeError("No finite validation checkpoint")
    n_params = sum(p.numel() for p in model.parameters())
    macs = in_dim * 64 + 64 * 64 + 64 * 3
    return {
        "in_dim": in_dim,
        "mu": mu.astype(np.float32),
        "sd": sd.astype(np.float32),
        "state_dict": best_state,
        "target_mode": target_mode,
        "seed": seed,
        "best_step": best_step,
        "steps_run": step,
        "max_steps": max_steps, "eval_every": eval_every, "patience": patience,
        "batch_size": batch_size, "lr": lr, "weight_decay": weight_decay,
        "diff_weight": diff_weight, "norm_scale": norm_scale,
        "val_mse": best_val_mse,
        "n_params": n_params,
        "macs_per_query_light": macs,
    }


@torch.no_grad()
def predict_n1_model(
    ckpt: Dict,
    d: Dict[str, np.ndarray],
    cfg_name: str,
    device: torch.device,
    extra_feat: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Runs deterministic inference on ONE single trained N1/N3 checkpoint.
    Returns (G_total [Q, 3], T_unit_per_light [R_l, 3])."""
    f_raw = d[f"feat_{cfg_name}"].astype(np.float32)
    if extra_feat is not None:
        f_raw = np.concatenate([f_raw, extra_feat.astype(np.float32)], axis=1)
    z = np.clip((f_raw - ckpt["mu"]) / ckpt["sd"], -12.0, 12.0).astype(np.float32)
    h0 = f_raw[:, 0:3].astype(np.float32)

    model = SignedResidualMLP(in_dim=ckpt["in_dim"], hidden=64, out_dim=3).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    z_t = torch.from_numpy(z).to(device)
    h0_t = torch.from_numpy(h0).to(device)
    delta = model(z_t)
    if ckpt["target_mode"] == "g2plus":
        t_hat = F.relu(delta).cpu().numpy().astype(np.float64)
    else:
        t_hat = F.relu(h0_t + delta).cpu().numpy().astype(np.float64)
    g_hat = aggregate_per_light_to_query(t_hat, d["l_intensity"], d["l_q_row_idx"], d["q_Gtot_A"].shape[0])
    return g_hat, t_hat


# ---------------------------------------------------------------------------
# N2: Per-VPL Neural Visibility Ablation (10 -> 32 -> 32 -> 1 Sigmoid)
# ---------------------------------------------------------------------------
class PairwiseVisMLP(nn.Module):
    def __init__(self, in_dim: int = 10, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def run_n2_visibility_ablation(
    train_d: Dict[str, np.ndarray],
    val_d: Dict[str, np.ndarray],
    test_id_d: Dict[str, np.ndarray],
    test_ood_d: Dict[str, np.ndarray],
    device: torch.device,
    seed: int = 11,
    artifact_dir=None,
) -> Dict:
    """Trains N2 per-VPL visibility MLP on train_d['n2_*'] and evaluates energy-weighted visibility MAE
    vs cluster-representative mobile proxy baseline (feature 0 = cluster_rep_vis)."""
    if "n2_x" not in train_d or "n2_x" not in test_id_d:
        return {"skipped": True}
    torch.manual_seed(seed)
    x_tr = train_d["n2_x"].astype(np.float32)
    y_tr = train_d["n2_y"].astype(np.float32)
    w_tr = np.clip(train_d["n2_w"].astype(np.float32), 1e-6, 1.0)
    w_tr = w_tr / float(w_tr.mean())

    mu, sd = compute_feature_norm(x_tr, sd_floor=1e-4)
    z_tr = torch.from_numpy(np.clip((x_tr - mu) / sd, -10.0, 10.0).astype(np.float32)).to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)
    w_tr_t = torch.from_numpy(w_tr).to(device)

    model = PairwiseVisMLP(in_dim=x_tr.shape[1], hidden=32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    n_r = z_tr.shape[0]
    steps = 2500
    for _ in range(steps):
        idx = torch.randint(0, n_r, (1024,), device=device)
        logits = model(z_tr[idx])
        loss = (F.binary_cross_entropy_with_logits(logits, y_tr_t[idx], reduction="none") * w_tr_t[idx]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    model.eval()
    if artifact_dir:
        np.savez(artifact_dir / "N2.npz", mu=mu, sd=sd,
                 **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})
    out: Dict = {
        "seed": seed, "steps_run": steps, "batch_size": 1024, "lr": 2e-3, "weight_decay": 1e-4,
        "n_params": sum(p.numel() for p in model.parameters()),
        "macs_per_vpl_pair": 10 * 32 + 32 * 32 + 32 * 1,
        "macs_per_query_light_N144": 144 * (10 * 32 + 32 * 32 + 32 * 1),
    }
    for sname, sd_dict in [("val", val_d), ("test_id", test_id_d), ("test_ood", test_ood_d)]:
        if "n2_x" not in sd_dict:
            continue
        x_e = sd_dict["n2_x"].astype(np.float32)
        y_e = sd_dict["n2_y"].astype(np.float64)
        w_e = np.clip(sd_dict["n2_w"].astype(np.float64), 1e-8, 10.0)
        z_e = torch.from_numpy(np.clip((x_e - mu) / sd, -10.0, 10.0).astype(np.float32)).to(device)
        with torch.no_grad():
            p_n2 = torch.sigmoid(model(z_e)).cpu().numpy().astype(np.float64)
        if artifact_dir:
            np.savez(artifact_dir / f"N2_{sname}.npz", visibility=p_n2)
        p_cl = x_e[:, 0].astype(np.float64)   # cluster-rep proxy visibility (B2 baseline)
        p_knn = x_e[:, 1].astype(np.float64)  # smooth distance-weighted proxy rep visibility (non-neural B2+)

        def _ew_stats(pred: np.ndarray) -> Dict[str, float]:
            e_mae = float(np.sum(w_e * np.abs(pred - y_e)) / np.sum(w_e))
            e_mse = float(np.sum(w_e * ((pred - y_e) ** 2)) / np.sum(w_e))
            leak_mask = y_e < 0.5
            ew_leak = float(np.sum(w_e[leak_mask] * pred[leak_mask]) / max(float(np.sum(w_e[leak_mask])), 1e-12))
            return {"ew_mae": round(e_mae, 4), "ew_mse": round(e_mse, 4), "ew_leak_on_blocked": round(ew_leak, 4)}

        out[sname] = {
            "B2_cluster_rep_proxy": _ew_stats(p_cl),
            "B2_knn_smooth_proxy": _ew_stats(p_knn),
            "N2_VisNet": _ew_stats(p_n2),
        }
    return out
