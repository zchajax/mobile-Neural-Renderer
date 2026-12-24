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
import os
import sys

from mnr_format import read_pfm, save_mnrw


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
        for fd in frame_dirs:
            low_p = os.path.join(fd, "color_lowres.pfm")
            mv_p = os.path.join(fd, "motion.pfm")
            if not (os.path.exists(low_p) and os.path.exists(mv_p)):
                continue
            low = np.clip(read_pfm(low_p), 0.0, 100.0)
            mv = read_pfm(mv_p)[..., :2]
            log_low = np.log1p(low)
            # 3x3 box mean in numpy
            pad = np.pad(log_low, ((1, 1), (1, 1), (0, 0)), mode="edge")
            mean_log = sum(
                pad[dy : dy + log_low.shape[0], dx : dx + log_low.shape[1]]
                for dy in range(3)
                for dx in range(3)
            ) / 9.0
            detail = log_low - mean_log
            luma_std = np.clip(np.abs(detail).mean(axis=-1, keepdims=True) * 4.0, 0.0, 1.0)
            mv_mag = np.clip(np.linalg.norm(mv, axis=-1, keepdims=True) * 32.0, 0.0, 1.0)
            edge = luma_std
            # Self-supervised sharpness + motion-aware alpha target
            hist_log = log_low + np.random.normal(0.0, 0.02, size=log_low.shape).astype(np.float32)
            feat = np.concatenate([log_low, hist_log, detail, luma_std, mv_mag, edge], axis=-1).reshape(-1, 12)
            target_res = np.clip(0.32 * detail, -0.35, 0.35).reshape(-1, 3)
            target_alpha = np.clip(0.92 - 0.65 * mv_mag - 0.25 * edge, 0.08, 0.95).reshape(-1, 1)
            tgt = np.concatenate([target_res, target_alpha], axis=-1)
            idx = np.random.choice(feat.shape[0], size=min(8192, feat.shape[0]), replace=False)
            samples_x.append(feat[idx])
            samples_target.append(tgt[idx])

    if not samples_x:
        print("[MNR-Py] Training on synthetic high-frequency edge & motion distribution...")
        rng = np.random.default_rng(42)
        n = 16384
        curr = rng.uniform(0.0, 1.5, size=(n, 3)).astype(np.float32)
        detail = rng.normal(0.0, 0.12, size=(n, 3)).astype(np.float32)
        hist = np.clip(curr + rng.normal(0.0, 0.04, size=(n, 3)), 0.0, 2.0).astype(np.float32)
        luma_std = np.clip(np.abs(detail).mean(axis=-1, keepdims=True) * 3.0, 0.0, 1.0)
        mv_mag = rng.uniform(0.0, 1.0, size=(n, 1)).astype(np.float32)
        edge = rng.uniform(0.0, 1.0, size=(n, 1)).astype(np.float32)
        feat = np.concatenate([curr, hist, detail, luma_std, mv_mag, edge], axis=-1)
        target_res = np.clip(0.35 * detail + 0.08 * (curr - hist), -0.35, 0.35)
        target_alpha = np.clip(0.90 - 0.60 * mv_mag - 0.25 * edge, 0.1, 0.94)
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
