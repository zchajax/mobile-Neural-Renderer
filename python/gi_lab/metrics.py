"""M5.5 world-balanced GI metrics. All estimates are unrounded; no model selection."""

from __future__ import annotations

import hashlib
import math
from typing import Sequence

import numpy as np

from .dataset import BUCKET_NAMES
from .evaluate import LUMA_WEIGHTS


def _array(x, shape, name, kinds="iuf"):
    a = np.asarray(x)
    if a.shape != shape or a.dtype.kind not in kinds or not np.isfinite(a).all():
        raise ValueError(f"Expected finite {name} of shape {shape}")
    return a.astype(np.float64, copy=False) if kinds == "iuf" else a


def _families(names):
    if isinstance(names, str) or not len(names) or any(not isinstance(s, str) or not s.strip() for s in names):
        raise ValueError("Expected one family name per world")
    return list(names)


def _worst10(mse):
    k = (mse.shape[-1] + 9) // 10
    return np.sort(mse)[..., -k:].mean(axis=-1)


def _pooled_leak(p, ref, zero):
    """Legacy sampled-black diagnostic only. Missing coverage or scale is not a zero leak."""
    y = p[zero] @ LUMA_WEIGHTS
    active = ref[~zero] @ LUMA_WEIGHTS
    scale = active.mean() if active.size else 0.0
    p95, p99 = map(float, np.percentile(y, [95, 99])) if y.size else (None, None)
    mean = float(y.mean()) if y.size else None
    usable = y.size and scale > 1e-9
    return {
        "diagnostic_only": True, "n_zero_queries": int(y.size), "mean_Y": mean,
        "p95_Y": p95, "p99_Y": p99, "max_Y": float(y.max()) if y.size else None,
        "p95_pct_of_signal": float(p95 / scale * 100) if usable else None,
        "mean_pct_of_signal": float(mean / scale * 100) if usable else None,
    }


@np.errstate(over="raise", invalid="raise", divide="raise")
def evaluate_predictions(pred: np.ndarray, d: dict, world_families: Sequence[str],
                         fixed_peak: float, target_mode: str = "total") -> dict:
    """Average within each world first. Require exactly one row per (world, S0..S3, local ID)."""
    targets = {"total": "Gtot", "g1": "G1", "g2plus": "G2p"}
    peak = float(_array(fixed_peak, (), "fixed_peak"))
    if target_mode not in targets or peak <= 0:
        raise ValueError("Expected a known target and positive fixed peak")
    families = _families(world_families)
    nw, n = len(families), np.size(d["q_world_idx"])
    p = _array(pred, (n, 3), "prediction")
    a, b = (_array(d[f"q_{targets[target_mode]}_{batch}"], (n, 3), batch) for batch in "AB")
    area = _array(d["q_area_w"], (n,), "q_area_w")
    zero = _array(d["q_is_zero_energy"], (n,), "q_is_zero_energy", "biuf")
    if (area <= 0).any() or not np.isin(zero, (0, 1)).all():
        raise ValueError("Expected positive area weights and binary zero-energy flags")

    def ids(key):
        x = _array(d[key], (n,), key, "iu")
        if (x < 0).any():
            raise ValueError(f"Negative {key}")
        return x

    world, state, local, bucket = map(ids, ("q_world_idx", "q_state_idx", "q_local_qidx", "q_bucket"))
    seed = ids("q_world_seed") if "q_world_seed" in d else world
    labels, counts = np.unique(world, return_counts=True)
    if not np.array_equal(labels, np.arange(nw)) or (bucket >= len(BUCKET_NAMES)).any():
        raise ValueError("Missing or unknown worlds/buckets")
    order = np.lexsort((local, state, world))
    groups = np.split(order, counts.cumsum()[:-1])
    world_ids = [int(seed[g[0]]) for g in groups]
    if len(set(world_ids)) != nw:
        raise ValueError("Duplicate world seed")

    ref = (a + b) * 0.5
    error = p - ref
    sq = np.mean(error ** 2, axis=1)
    corrected = np.mean((p - a) * (p - b), axis=1)
    mse, weighted, corr, rel = np.empty((4, nw))
    delta = [None] * nw
    buckets = {name: [] for name in BUCKET_NAMES}
    for i, rows in enumerate(groups):
        q, rem = divmod(rows.size, 4)
        if (rem or not np.all(seed[rows] == world_ids[i])
                or not np.array_equal(state[rows], np.repeat(np.arange(4), q))
                or not np.array_equal(local[rows], np.tile(np.arange(q), 4))):
            raise ValueError(f"Duplicate, missing or inconsistent IDs in world {i}")
        mse[i] = sq[rows].mean()
        weighted[i] = np.average(sq[rows], weights=area[rows])
        corr[i] = corrected[rows].mean()
        norm = np.sqrt(np.sum(ref[rows] ** 2))
        if norm <= 1e-9:
            raise ValueError(f"Zero reference in world {i}")
        rel[i] = np.sqrt(np.sum(error[rows] ** 2)) / norm
        dr = np.diff(ref[rows].reshape(4, q, 3), axis=0)
        dnorm = np.sqrt(np.sum(dr ** 2))
        if dnorm > 1e-4:
            de = np.diff(error[rows].reshape(4, q, 3), axis=0)
            delta[i] = float(np.sqrt(np.sum(de ** 2)) / dnorm)
        for j, name in enumerate(BUCKET_NAMES):
            subset = rows[bucket[rows] == j]
            if subset.size:
                buckets[name].append(sq[subset].mean())

    def psnr(value):
        return 20 * math.log10(peak) - 10 * math.log10(value) if value > 0 else None

    # Reject cross-split or mismatched A/B comparisons even for legacy data without seeds.
    digest = hashlib.sha256()
    for x in (counts, a[order], b[order], area[order]):
        digest.update(x)
    mean, area_mean, corr_mean = map(float, (mse.mean(), weighted.mean(), corr.mean()))
    worst = float(_worst10(mse))
    return {
        "world_ids": world_ids, "world_families": families, "reference_digest": digest.hexdigest(),
        "target_mode": target_mode, "fixed_peak": peak,
        "world_mse_mean": mean, "world_mse_area_mean": area_mean, "world_mse_corr_mean": corr_mean,
        "psnr_db": psnr(mean), "psnr_area_db": psnr(area_mean), "psnr_corr_db": psnr(corr_mean),
        "rel_l2_mean": float(rel.mean()), "delta_error": float(np.mean(delta)) if None not in delta else None,
        "worst10_world_mse": worst, "worst10_psnr_db": psnr(worst),
        "leak": _pooled_leak(p[order], ref[order], zero[order].astype(bool)),
        "buckets_mse": {k: float(np.mean(v)) if v else None for k, v in buckets.items()},
        "families_mse": {f: float(mse[np.asarray(families) == f].mean()) for f in sorted(set(families))},
        "per_world_mse": mse.tolist(), "per_world_mse_area": weighted.tolist(),
        "per_world_mse_corr": corr.tolist(), "per_world_delta_err": delta,
    }


def _draws(n, n_boot=3000, seed=20261229):
    """Row 0 is the point estimate. Every further row resamples whole paired worlds."""
    if (n < 1 or any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in (n_boot, seed))
            or n_boot < 2 or seed < 0):
        raise ValueError("Expected worlds, n_boot >= 2 and a nonnegative seed")
    rng = np.random.default_rng(seed)
    return np.vstack((np.arange(n), rng.integers(n, size=(n_boot if n > 1 else 0, n))))


def _interval(values, *, db=False, regression=False):
    """Undefined ratios, one world and exact ties never support a promotion."""
    suffix = "_db" if db else ""
    result = {f"point{suffix}": float(values[0]) if values is not None else None,
              f"ci_lo{suffix}": None, f"ci_hi{suffix}": None, "prob_cand_better": None, "valid": False}
    if values is None or values.size == 1 or not values.any():
        return result
    boot = values[1:]
    result[f"ci_lo{suffix}"], result[f"ci_hi{suffix}"] = map(float, np.percentile(boot, [2.5, 97.5]))
    result["prob_cand_better"] = float(np.mean(boot < 0 if regression else boot > 0))
    result["valid"] = True
    return result


def _gain(b, c, draws):
    if (b <= 0).any() or (c <= 0).any():
        return _interval(None, db=True)
    return _interval(10 * np.log10(b[draws].mean(axis=1) / c[draws].mean(axis=1)), db=True)


@np.errstate(over="raise", invalid="raise", divide="raise")
def paired_bootstrap_gain_db(base_world_mse: Sequence[float], cand_world_mse: Sequence[float],
                             n_boot: int = 3000, seed: int = 20261229) -> dict:
    """Percentile 95% CI for 10 log10(mean(base) / mean(candidate)), never mean of dB."""
    n = np.size(base_world_mse)
    b = _array(base_world_mse, (n,), "base_world_mse")
    c = _array(cand_world_mse, (n,), "cand_world_mse")
    return _gain(b, c, _draws(n, n_boot, seed))


@np.errstate(over="raise", invalid="raise", divide="raise")
def paired_comparison(base: dict, candidate: dict, world_families: Sequence[str]) -> dict:
    """Compare two preselected models on the same data. Positive corrected improvement
    is better; relative regressions are fractions (0.05 = 5% worse). Family CIs
    resample pairs within each family. A single world never supports inference.
    """
    families = _families(world_families)
    n = len(families)
    for key in ("target_mode", "fixed_peak", "reference_digest", "world_ids", "world_families"):
        if base[key] != candidate[key]:
            raise ValueError(f"Unpaired evaluations: {key}")
    ids = _array(base["world_ids"], (n,), "world_ids", "iu")
    if base["world_families"] != families or (ids < 0).any() or np.unique(ids).size != n:
        raise ValueError("Expected identical ordered worlds and family assignments")
    draws = _draws(n)

    def pair(key):
        vectors = tuple(_array(m[key], (n,), key) for m in (base, candidate))
        if key != "per_world_mse_corr" and any((v < 0).any() for v in vectors):
            raise ValueError(f"Negative {key}")
        return vectors

    def regression(b, c, reduce):
        bm, cm = reduce(b[draws]), reduce(c[draws])
        return _interval((cm - bm) / bm if (bm > 0).all() else None, regression=True)

    b, c = pair("per_world_mse")
    bc, cc = pair("per_world_mse_corr")
    delta = _interval(None)
    if all(None not in m["per_world_delta_err"] for m in (base, candidate)):
        delta = regression(*pair("per_world_delta_err"), lambda a: a.mean(axis=1))
    by_family = {}
    for name in sorted(set(families)):
        mask = np.asarray(families) == name
        by_family[name] = paired_bootstrap_gain_db(b[mask], c[mask])
    return {
        "gain": _gain(b, c, draws),
        "area_gain": _gain(*pair("per_world_mse_area"), draws),
        "mse_corr_improvement": _interval((bc - cc)[draws].mean(axis=1)),
        "delta_error_rel": delta,
        "worst10_rel": regression(b, c, _worst10),
        "families": by_family,
    }
