"""Export trained M7-A ZeroConservingAnchorGNN (2-hop) checkpoint to .mnrw for GPU Compute.

Produces assets/weights/default_lab_gnn_2h.mnrw matching shaders_hlsl/common/lab_gnn_layout.hlsli
and C++ LabGiSolverPass weight validation (28 named FP32 tensors, 29,356 floats total).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List, Tuple

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_ROOT / "python"))

from python.gi_lab.n3_gnn import instantiate_gnn_from_ckpt, load_gnn_checkpoint
from python.mnr_format import load_mnrw, save_mnrw


# Canonical 28-tensor ABI shared with shaders_hlsl/common/lab_gnn_layout.hlsli and LabGiSolverPass.cpp
CANONICAL_GNN_2H_SPEC: Tuple[Tuple[str, Tuple[int, ...], int], ...] = (
    ("edge_mlp.0.weight",   (29,),      0),
    ("edge_mlp.0.bias",     (29,),      29),
    ("edge_mlp.1.weight",   (32, 29),   58),
    ("edge_mlp.1.bias",     (32,),      986),
    ("edge_mlp.3.weight",   (16, 32),   1018),
    ("edge_mlp.3.bias",     (16,),      1530),
    ("lift_w.weight",       (16, 6),    1546),
    ("hop_mix.0.weight",    (16, 16),   1642),
    ("hop_gate.0.0.weight", (26,),      1898),
    ("hop_gate.0.0.bias",   (26,),      1924),
    ("hop_gate.0.1.weight", (64, 26),   1950),
    ("hop_gate.0.1.bias",   (64,),      3614),
    ("hop_gate.0.3.weight", (16, 64),   3678),
    ("hop_gate.0.3.bias",   (16,),      4702),
    ("msg_to_rgb.0.weight", (3, 16),    4718),
    ("msg_to_rgb.1.weight", (3, 16),    4766),
    ("read_net.0.weight",   (103,),     4814),
    ("read_net.0.bias",     (103,),     4917),
    ("read_net.1.weight",   (96, 103),  5020),
    ("read_net.1.bias",     (96,),      14908),
    ("read_net.2.weight",   (96,),      15004),
    ("read_net.2.bias",     (96,),      15100),
    ("read_net.4.weight",   (96, 96),   15196),
    ("read_net.4.bias",     (96,),      24412),
    ("read_net.5.weight",   (96,),      24508),
    ("read_net.5.bias",     (96,),      24604),
    ("read_net.7.weight",   (48, 96),   24700),
    ("read_net.7.bias",     (48,),      29308),
)
TOTAL_GNN_2H_FLOATS = 29356


def export_gnn_2h_mnrw(ckpt_path: Path, out_path: Path, *, allow_legacy_v1: bool = False) -> int:
    ckpt = load_gnn_checkpoint(ckpt_path)
    model = instantiate_gnn_from_ckpt(ckpt, torch.device("cpu"))
    cfg = model.config_dict()
    expected_base = {
        "hops": 2,
        "lat_ch": 16,
        "edge_h": 32,
        "node_h": 64,
        "read_h": 96,
        "use_maxpool": True,
        "use_direct": True,
    }
    arch_ver = cfg.get("arch_version", "v1")
    cfg_base = {k: v for k, v in cfg.items() if k != "arch_version"}
    allowed_arch = ("v1", "v2_neumann") if allow_legacy_v1 else ("v2_neumann",)
    if cfg_base != expected_base or arch_ver not in allowed_arch:
        raise ValueError(
            f"Unsupported GNN config/arch for GPU 2h v2_neumann export: {cfg} "
            f"(expected base={expected_base}, arch_version in {allowed_arch})"
        )

    sd = model.state_dict()
    tensors: List[Tuple[str, List[float]]] = []
    offset = 0
    for name, shape, expected_off in CANONICAL_GNN_2H_SPEC:
        if offset != expected_off:
            raise AssertionError(f"Internal spec offset mismatch for {name}: {offset} != {expected_off}")
        if name not in sd:
            raise KeyError(f"Checkpoint missing tensor '{name}'")
        arr = sd[name].detach().cpu().numpy().astype(np.float32)
        if tuple(arr.shape) != shape:
            raise ValueError(f"Tensor '{name}' shape {tuple(arr.shape)} != expected {shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"Tensor '{name}' contains NaN/Inf")
        flat = arr.reshape(-1).tolist()
        tensors.append((name, flat))
        offset += len(flat)

    if offset != TOTAL_GNN_2H_FLOATS:
        raise ValueError(f"Total float count {offset} != {TOTAL_GNN_2H_FLOATS}")
    if set(sd.keys()) != {name for name, _, _ in CANONICAL_GNN_2H_SPEC}:
        raise ValueError(f"Unexpected extra tensors in state_dict: {set(sd.keys())}")

    written = save_mnrw(str(out_path), tensors)
    if written != TOTAL_GNN_2H_FLOATS:
        raise RuntimeError(f"save_mnrw wrote {written} floats != {TOTAL_GNN_2H_FLOATS}")

    # Exact bit-for-bit FP32 roundtrip verification
    reloaded = load_mnrw(str(out_path))
    if len(reloaded) != len(CANONICAL_GNN_2H_SPEC):
        raise RuntimeError("Reloaded .mnrw tensor count mismatch")
    for name, vals in tensors:
        got = np.asarray(reloaded[name], dtype=np.float32)
        ref = np.asarray(vals, dtype=np.float32)
        if not np.array_equal(got, ref):
            raise RuntimeError(f"FP32 roundtrip mismatch on tensor '{name}'")
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True, help="Trained E4_N3_GNN_2h .npz checkpoint")
    ap.add_argument(
        "--out",
        type=Path,
        default=_ROOT / "assets" / "weights" / "default_lab_gnn_2h.mnrw",
        help="Output .mnrw path",
    )
    ap.add_argument(
        "--allow-legacy-v1",
        action="store_true",
        help="Explicitly allow exporting legacy v1 checkpoints (unsafe for M10 v2_neumann GPU shaders)",
    )
    args = ap.parse_args()
    n = export_gnn_2h_mnrw(args.ckpt.resolve(strict=True), args.out, allow_legacy_v1=args.allow_legacy_v1)
    print(f"[OK] Exported {n} FP32 params (28 tensors, {args.out.stat().st_size} B) -> {args.out}")


if __name__ == "__main__":
    main()
