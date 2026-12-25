"""Train & export the Tiny Residual MLP used by shaders/neural_upscale.comp (12 -> 16 -> 4).

Usage:
  1. Export bootstrap/synthetic weights without PyTorch data:
       python python/train_neural_upscaler.py --out assets/weights/upscaler.mnrw --steps 300
  2. Train on real G-Buffer bundles dumped by MobileNeuralRenderer (--dump-dataset dumps):
       python python/train_neural_upscaler.py --dataset dumps --out assets/weights/upscaler.mnrw --steps 800
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

from mnr_format import read_pfm, save_mnrw


def karis_forward(rgb):
    """Exact mirror of shaders/neural_upscale.comp KarisForward (strictly invertible max-RGB)."""
    import numpy as np
    c = np.clip(rgb, 0.0, 256.0)
    peak = np.max(c, axis=-1, keepdims=True)
    return c / (1.0 + peak)


def rgb_to_ycocg_y(rgb):
    """Luma channel Y of RgbToYCoCg in shaders/neural_upscale.comp."""
    return 0.25 * rgb[..., 0:1] + 0.50 * rgb[..., 1:2] + 0.25 * rgb[..., 2:3]


def export_torch_model(model, out_path: str) -> None:
    tensors = [
        ("W1", model.fc1.weight.detach().cpu().reshape(-1).tolist()),
        ("b1", model.fc1.bias.detach().cpu().reshape(-1).tolist()),
        ("W2", model.fc2.weight.detach().cpu().reshape(-1).tolist()),
        ("b2", model.fc2.bias.detach().cpu().reshape(-1).tolist()),
    ]
    n = save_mnrw(out_path, tensors)
    assert n == 276, f"Expected 276 weights for upscaler MLP, got {n}"
    print(f"[MNR-Py] Exported {n} weights (1.1 KB) -> {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Mobile Neural Renderer Tiny Upscaler MLP")
    parser.add_argument("--dataset", type=str, default="", help="Folder containing dumped frame_* directories")
    parser.add_argument("--out", type=str, default="assets/weights/upscaler.mnrw")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=3e-3)
    args = parser.parse_args()

    try:
        import numpy as np
        import torch
        import torch.nn as nn
    except ImportError as exc:
        print(f"[MNR-Py] PyTorch/NumPy not installed ({exc}). Run: pip install -r python/requirements.txt")
        return 1

    class TinyUpscalerMlp(nn.Module):
        """Exact mirror of shaders/neural_upscale.comp: 12 -> 16 (ReLU) -> 4."""

        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(12, 16)
            self.fc2 = nn.Linear(16, 4)

        def forward(self, x):
            h = torch.relu(self.fc1(x))
            return self.fc2(h)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyUpscalerMlp().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Load dumped frames if provided, otherwise synthesize edge/motion training pairs
    frame_dirs = sorted(glob.glob(os.path.join(args.dataset, "frame_*"))) if args.dataset else []
    samples_x = []
    samples_target = []

    if frame_dirs:
        print(f"[MNR-Py] Loading {len(frame_dirs)} dumped frames from {args.dataset}...")
        rng = np.random.default_rng(42)
        for fd in frame_dirs:
            low_p = os.path.join(fd, "color_lowres.pfm")
            mv_p = os.path.join(fd, "motion.pfm")
            if not (os.path.exists(low_p) and os.path.exists(mv_p)):
                continue
            low = np.clip(read_pfm(low_p), 0.0, 256.0)
            mv = read_pfm(mv_p)[..., :2]
            disp_w, disp_h = low.shape[1] * 2.0, low.shape[0] * 2.0
            meta_p = os.path.join(fd, "meta.json")
            if os.path.exists(meta_p):
                with open(meta_p, "r", encoding="utf-8") as mf:
                    meta = json.load(mf)
                    disp_w = float(meta.get("displayWidth", disp_w))
                    disp_h = float(meta.get("displayHeight", disp_h))

            # Feature space matches shaders/neural_upscale.comp lines 226-233 verbatim:
            # x[0..2]=sampleKaris, x[3..5]=clippedHistKaris, x[6..8]=detailFeat,
            # x[9]=clamp(sigmaYcc.x * 2.5, 0, 1), x[10]=clamp(motionPx * 0.08, 0, 1), x[11]=disocclude/edge
            karis_low = karis_forward(low)
            pad = np.pad(karis_low, ((1, 1), (1, 1), (0, 0)), mode="edge")
            nb_sum = np.zeros_like(karis_low)
            y_sum = np.zeros(karis_low.shape[:2] + (1,), dtype=np.float32)
            y_sq_sum = np.zeros_like(y_sum)
            for dy in range(3):
                for dx in range(3):
                    tap = pad[dy : dy + karis_low.shape[0], dx : dx + karis_low.shape[1]]
                    nb_sum += tap
                    ty = rgb_to_ycocg_y(tap)
                    y_sum += ty
                    y_sq_sum += ty * ty
            mean_karis = nb_sum / 9.0
            mean_y = y_sum / 9.0
            sigma_y = np.sqrt(np.maximum(y_sq_sum / 9.0 - mean_y * mean_y, 0.0))

            hist_karis = np.clip(
                karis_low + rng.normal(0.0, 0.015, size=karis_low.shape).astype(np.float32),
                0.0,
                0.992,
            )
            detail = (0.5 * (karis_low + hist_karis)) - mean_karis
            luma_std_feat = np.clip(sigma_y * 2.5, 0.0, 1.0)
            mv_px = np.sqrt((mv[..., 0:1] * disp_w) ** 2 + (mv[..., 1:2] * disp_h) ** 2)
            mv_feat = np.clip(mv_px * 0.08, 0.0, 1.0)
            motion_factor = np.clip(mv_px * 0.35, 0.0, 1.0)
            edge_feat = np.clip(luma_std_feat * motion_factor, 0.0, 1.0)

            feat = np.concatenate(
                [karis_low, hist_karis, detail, luma_std_feat, mv_feat, edge_feat], axis=-1
            ).reshape(-1, 12)
            target_res = np.clip(0.24 * detail, -0.20, 0.20).reshape(-1, 3)
            target_alpha = np.clip(0.92 - 0.65 * mv_feat - 0.25 * edge_feat, 0.08, 0.95).reshape(-1, 1)
            tgt = np.concatenate([target_res, target_alpha], axis=-1)
            idx = rng.choice(feat.shape[0], size=min(8192, feat.shape[0]), replace=False)
            samples_x.append(feat[idx])
            samples_target.append(tgt[idx])

    if not samples_x:
        print("[MNR-Py] Training on synthetic Karis-space high-frequency edge & motion distribution...")
        rng = np.random.default_rng(42)
        n = 16384
        # Sample HDR linear RGB and transform via exact max-RGB KarisForward -> [0, 0.992]
        hdr_curr = np.exp(rng.uniform(-3.0, 2.0, size=(n, 3)).astype(np.float32))
        curr = karis_forward(hdr_curr).astype(np.float32)
        detail = rng.normal(0.0, 0.06, size=(n, 3)).astype(np.float32)
        hist = np.clip(curr + rng.normal(0.0, 0.025, size=(n, 3)), 0.0, 0.992).astype(np.float32)
        luma_std_feat = np.clip(np.abs(rgb_to_ycocg_y(detail)) * 5.0, 0.0, 1.0).astype(np.float32)
        mv_feat = rng.uniform(0.0, 1.0, size=(n, 1)).astype(np.float32)
        edge_feat = rng.uniform(0.0, 1.0, size=(n, 1)).astype(np.float32)
        feat = np.concatenate([curr, hist, detail, luma_std_feat, mv_feat, edge_feat], axis=-1)
        target_res = np.clip(0.24 * detail, -0.20, 0.20)
        target_alpha = np.clip(0.92 - 0.65 * mv_feat - 0.25 * edge_feat, 0.08, 0.95)
        samples_x.append(feat)
        samples_target.append(np.concatenate([target_res, target_alpha], axis=-1))

    x_all = torch.from_numpy(np.concatenate(samples_x, axis=0)).to(device)
    y_all = torch.from_numpy(np.concatenate(samples_target, axis=0)).to(device)

    for step in range(1, args.steps + 1):
        pred = model(x_all)
        loss_res = torch.mean(torch.abs(pred[:, :3] - y_all[:, :3]))
        loss_alpha = torch.mean((torch.sigmoid(pred[:, 3:4]) - y_all[:, 3:4]) ** 2)
        loss = loss_res + 0.5 * loss_alpha
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            print(f"  step {step:4d}/{args.steps} | loss={loss.item():.5f} (res={loss_res.item():.5f}, alpha={loss_alpha.item():.5f})")

    export_torch_model(model, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
