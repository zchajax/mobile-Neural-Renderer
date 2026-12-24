"""Train & export the 3-layer inline MLP used by shaders/neural_tonemap_mlp.comp (12 -> 16 -> 16 -> 3).

Template for NTC (Neural Texture Compression), Neural BRDF/Material, Neural Radiance Cache (NRC),
or learned HDR neural shading experiments.
"""

from __future__ import annotations

import argparse
import sys

from mnr_format import save_mnrw


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Mobile Neural Renderer 3-layer Inline MLP")
    parser.add_argument("--out", type=str, default="assets/weights/inline_mlp.mnrw")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--lr", type=float, default=3e-3)
    args = parser.parse_args()

    try:
        import numpy as np
        import torch
        import torch.nn as nn
    except ImportError as exc:
        print(f"[MNR-Py] PyTorch/NumPy not installed ({exc}). Run: pip install -r python/requirements.txt")
        return 1

    class InlineMaterialMlp(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(12, 16)
            self.fc2 = nn.Linear(16, 16)
            self.fc3 = nn.Linear(16, 3)

        def forward(self, x):
            h = torch.relu(self.fc1(x))
            h = torch.relu(self.fc2(h))
            return self.fc3(h)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = InlineMaterialMlp().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Synthetic neural indirect-bounce target conditioned on world normal, albedo, roughness & metallic
    rng = np.random.default_rng(7)
    n = 16384
    log_col = rng.uniform(0.0, 1.5, size=(n, 3)).astype(np.float32)
    albedo = rng.uniform(0.05, 1.0, size=(n, 3)).astype(np.float32)
    normal = rng.normal(0.0, 1.0, size=(n, 3)).astype(np.float32)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-6
    rough = rng.uniform(0.05, 1.0, size=(n, 1)).astype(np.float32)
    metal = rng.uniform(0.0, 1.0, size=(n, 1)).astype(np.float32)
    depth = rng.uniform(0.05, 1.0, size=(n, 1)).astype(np.float32)

    x_np = np.concatenate([log_col, albedo, normal, rough, metal, depth], axis=-1)

    # Target: smooth indirect color bleeding (red from -X, green from +X, cool sky from +Y) * albedo
    red_bounce = np.maximum(-normal[:, 0:1], 0.0) * np.array([[0.22, 0.04, 0.03]], dtype=np.float32)
    green_bounce = np.maximum(normal[:, 0:1], 0.0) * np.array([[0.03, 0.18, 0.07]], dtype=np.float32)
    sky_bounce = np.maximum(normal[:, 1:2], 0.0) * np.array([[0.05, 0.09, 0.15]], dtype=np.float32)
    target_np = (red_bounce + green_bounce + sky_bounce) * albedo * (0.4 + 0.6 * rough)

    x_t = torch.from_numpy(x_np).to(device)
    y_t = torch.from_numpy(target_np).to(device)

    for step in range(1, args.steps + 1):
        pred = model(x_t)
        loss = torch.mean(torch.abs(pred - y_t))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            print(f"  step {step:4d}/{args.steps} | L1 loss={loss.item():.5f}")

    tensors = [
        ("W1", model.fc1.weight.detach().cpu().reshape(-1).tolist()),
        ("b1", model.fc1.bias.detach().cpu().reshape(-1).tolist()),
        ("W2", model.fc2.weight.detach().cpu().reshape(-1).tolist()),
        ("b2", model.fc2.bias.detach().cpu().reshape(-1).tolist()),
        ("W3", model.fc3.weight.detach().cpu().reshape(-1).tolist()),
        ("b3", model.fc3.bias.detach().cpu().reshape(-1).tolist()),
    ]
    count = save_mnrw(args.out, tensors)
    assert count == 531, f"Expected 531 weights for inline MLP, got {count}"
    print(f"[MNR-Py] Exported {count} weights (2.1 KB) -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
