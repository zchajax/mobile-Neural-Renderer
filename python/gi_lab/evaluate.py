"""Paired metrics, noise diagnostics, and fixed-exposure visualization helpers (Manual Section 7.2 & 9.6)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict

import numpy as np
from PIL import Image


LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


def luminance(rgb: np.ndarray) -> np.ndarray:
    return np.einsum("...c,c->...", rgb.astype(np.float64), LUMA_WEIGHTS)


def rel_l2(pred: np.ndarray, ref: np.ndarray) -> float:
    p = np.asarray(pred, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    denom = float(np.linalg.norm(r))
    if denom < 1e-12:
        return 0.0 if float(np.linalg.norm(p - r)) < 1e-12 else float("inf")
    return float(np.linalg.norm(p - r)) / denom


def ab_noise_stats(batch_a: np.ndarray, batch_b: np.ndarray) -> Dict[str, float]:
    a = np.asarray(batch_a, dtype=np.float64)
    b = np.asarray(batch_b, dtype=np.float64)
    r = 0.5 * (a + b)
    diff_norm = float(np.linalg.norm(a - b))
    ref_norm = float(np.linalg.norm(r))
    sigma_abs = 0.5 * float(np.sqrt(np.mean((a - b) ** 2)))
    sigma_rel = (diff_norm / (2.0 * ref_norm)) if ref_norm > 1e-12 else 0.0
    return {
        "ref_l2_norm": ref_norm,
        "sigma_abs_rms": sigma_abs,
        "sigma_rel": sigma_rel,
        "sigma_rel_pct": sigma_rel * 100.0,
        "max_half_diff": 0.5 * float(np.max(np.abs(a - b))),
    }


def paired_error_metrics(pred: np.ndarray, ref_a: np.ndarray, ref_b: np.ndarray,
                         fixed_peak: float = 1.0) -> Dict[str, float]:
    p = np.asarray(pred, dtype=np.float64)
    a = np.asarray(ref_a, dtype=np.float64)
    b = np.asarray(ref_b, dtype=np.float64)
    r = 0.5 * (a + b)
    e = p - r
    mse = float(np.mean(e * e))
    mse_corr = float(np.mean((p - a) * (p - b)))
    psnr = 99.0 if mse < 1e-15 else 10.0 * math.log10((fixed_peak ** 2) / mse)
    return {
        "rel_l2": rel_l2(p, r),
        "rgb_mse": mse,
        "mse_corr": mse_corr,
        "psnr_db": psnr,
        "mae": float(np.mean(np.abs(e))),
        "p95_abs": float(np.percentile(np.abs(e), 95)),
        "max_abs": float(np.max(np.abs(e))),
    }


def linear_to_srgb_fixed_exposure(rgb: np.ndarray, exposure: float = 1.0, tonemap: str = "aces") -> np.ndarray:
    """Converts linear HDR RGB [H, W, 3] to uint8 sRGB using strictly fixed exposure (never auto-stretched)."""
    x = np.maximum(np.asarray(rgb, dtype=np.float64) * float(exposure), 0.0)
    if tonemap == "aces":
        a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
        x = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)
    else:
        x = np.clip(x, 0.0, 1.0)
    srgb = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - 0.055)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def save_fixed_exposure_png(path: Path, rgb: np.ndarray, exposure: float = 1.0, tonemap: str = "aces") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(linear_to_srgb_fixed_exposure(rgb, exposure=exposure, tonemap=tonemap), mode="RGB")
    im.save(path)
