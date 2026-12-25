#!/usr/bin/env python3
"""
Mobile NPU Model Exporter for Mobile Neural Renderer (MNR).

Converts trained .mnrw Neural GI models into platform-native mobile NPU artifacts:
  1. Apple CoreML (.mlpackage, FP16 NCHW, iOS 16+ ANE with flexible mobile grid shapes)
  2. Static-shape ONNX (FP32/FP16) for Qualcomm QNN HTP & MediaTek NeuroPilot toolchains
  3. Turnkey CLI conversion recipe + HTP backend-extensions JSON for Qualcomm QAIRT
     (qnn-onnx-converter + qnn-model-lib-generator + qnn-context-binary-generator)

Usage:
  python python/export_mobile_npu.py --mnrw assets/weights/default_sponza_gi.mnrw --target all
  python python/export_mobile_npu.py --mnrw assets/weights/default_cornell_gi.mnrw --target coreml
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

# Reuse single-source-of-truth MNRW v1 loader (supports FP32 dtype=0 and per-4-channel UINT8 dtype=2)
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from mnr_format import load_mnrw  # noqa: E402


def load_mnrw_numpy(path: Path) -> Dict[str, np.ndarray]:
    raw = load_mnrw(str(path))
    return {k: np.asarray(v, dtype=np.float32) for k, v in raw.items()}


def build_torch_gi_decoder(tensors: Dict[str, np.ndarray]):
    """Construct the exact 4-layer residual 1x1 Conv2D decoder (GI out_c=3 ReLU or Mobile NTC out_c=8 Linear)."""
    import torch
    import torch.nn as nn

    out_c = int(tensors["b4"].size)
    final_relu = (out_c == 3)

    class ResConv1x1Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1 = nn.Conv2d(32, 64, kernel_size=1, bias=True)
            self.c2 = nn.Conv2d(64, 64, kernel_size=1, bias=True)
            self.c3 = nn.Conv2d(64, 64, kernel_size=1, bias=True)
            self.c4 = nn.Conv2d(64, out_c, kernel_size=1, bias=True)

        def forward(self, x):
            h1 = torch.relu(self.c1(x))
            h2 = torch.relu(self.c2(h1) + h1)
            h3 = torch.relu(self.c3(h2) + h2)
            y = self.c4(h3)
            return torch.relu(y) if final_relu else y

    model = ResConv1x1Decoder().eval()
    with torch.no_grad():
        model.c1.weight.copy_(torch.from_numpy(tensors["W1"].reshape(64, 32, 1, 1)))
        model.c1.bias.copy_(torch.from_numpy(tensors["b1"].reshape(64)))
        model.c2.weight.copy_(torch.from_numpy(tensors["W2"].reshape(64, 64, 1, 1)))
        model.c2.bias.copy_(torch.from_numpy(tensors["b2"].reshape(64)))
        model.c3.weight.copy_(torch.from_numpy(tensors["W3"].reshape(64, 64, 1, 1)))
        model.c3.bias.copy_(torch.from_numpy(tensors["b3"].reshape(64)))
        model.c4.weight.copy_(torch.from_numpy(tensors["W4"].reshape(out_c, 64, 1, 1)))
        model.c4.bias.copy_(torch.from_numpy(tensors["b4"].reshape(out_c)))
    return model


def export_static_onnx(model, out_path: Path, grid_hw: Tuple[int, int]) -> None:
    import torch

    h, w = grid_hw
    dummy = torch.zeros((1, 32, h, w), dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["input"],
        output_names=["output"],
        opset_version=13,
        do_constant_folding=True,
    )
    print(f"[ONNX] Exported static [1, 32, {h}, {w}] -> {out_path}")


def export_coreml_package(model, out_path: Path, grid_hw: Tuple[int, int]) -> bool:
    import torch

    try:
        import coremltools as ct
    except ImportError:
        print("[CoreML] coremltools is not installed in this Python env.")
        print("         Install on macOS/Linux/Win with: pip install coremltools")
        print("         Then re-run: python python/export_mobile_npu.py --mnrw <file> --target coreml")
        return False

    h, w = grid_hw
    dummy = torch.zeros((1, 32, h, w), dtype=torch.float32)
    traced = torch.jit.trace(model, dummy)

    # Support all 3 MNR mobile GI grid scales (Low 160x72, Medium 224x104, High 320x152 + 16:9 variants)
    flex_shape = ct.Shape(
        shape=(1, 32, ct.RangeDim(lower_bound=32, upper_bound=512, default=h),
               ct.RangeDim(lower_bound=64, upper_bound=512, default=w))
    )

    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS16,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
        inputs=[ct.TensorType(name="input", shape=flex_shape, dtype=np.float16)],
        outputs=[ct.TensorType(name="output", dtype=np.float16)],
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(out_path))
    print(f"[CoreML] Exported iOS 16+ ANE FP16 NCHW model -> {out_path}")
    print(f"         Compile on macOS with: xcrun coremlcompiler compile {out_path} {out_path.parent}")
    return True


def write_qnn_recipe(onnx_path: Path, out_bin: Path, grid_hw: Tuple[int, int], soc_id: int) -> None:
    h, w = grid_hw
    graph_name = out_bin.stem
    htp_ext_cfg = out_bin.with_suffix(".htp_ext.json")
    htp_cfg = out_bin.with_suffix(".htp_cfg.json")
    recipe_path = out_bin.with_suffix(".qnn_build.sh")

    ext_json = {
        "graphs": [{
            "graph_names": [graph_name],
            "vtcm_mb": 4,
            "fp16_relaxed_precision": 1,
        }],
        "devices": [{
            "soc_id": int(soc_id),
            "dsp_arch": "v79" if soc_id >= 69 else "v75",
        }],
    }
    htp_ext_cfg.write_text(json.dumps(ext_json, indent=2) + "\n", encoding="utf-8", newline="\n")

    cfg_json = {
        "backend_extensions": {
            "shared_library_path": "libQnnHtpNetRunExtensions.so",
            "config_file_path": htp_ext_cfg.name,
        }
    }
    htp_cfg.write_text(json.dumps(cfg_json, indent=2) + "\n", encoding="utf-8", newline="\n")

    script = f"""#!/usr/bin/env bash
# Qualcomm QAIRT / QNN HTP Context Binary compilation recipe for Mobile Neural Renderer
# Target SoC ID: {soc_id} (57 = Snapdragon 8 Gen 3, 69 = Snapdragon 8 Elite)
set -euo pipefail
: "${{QNN_SDK_ROOT:?Please export QNN_SDK_ROOT=/path/to/qairt/2.x}}"

SCRIPT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
WORK_DIR="$SCRIPT_DIR/_qnn_tmp"
mkdir -p "$WORK_DIR"

# 1. Convert static NCHW ONNX [1,32,{h},{w}] to QNN HTP graph (QNN converts NCHW source -> native NHWC I/O)
"$QNN_SDK_ROOT/bin/x86_64-linux-clang/qnn-onnx-converter" \\
    --input_network "$SCRIPT_DIR/{onnx_path.name}" \\
    --input_dim input 1,32,{h},{w} \\
    --input_layout input NCHW \\
    --out_node output \\
    --float_bitwidth 16 \\
    --output_path "$WORK_DIR/{graph_name}.cpp"

# 2. Compile model shared library for x86_64 context binary generator
"$QNN_SDK_ROOT/bin/x86_64-linux-clang/qnn-model-lib-generator" \\
    -c "$WORK_DIR/{graph_name}.cpp" \\
    -b "$WORK_DIR/{graph_name}.bin" \\
    -o "$WORK_DIR/lib" \\
    -t x86_64-linux-clang

# 3. Serialize target HTP context binary (.bin) for SoC {soc_id} (metadata queried via QnnSystemContext)
(cd "$SCRIPT_DIR" && "$QNN_SDK_ROOT/bin/x86_64-linux-clang/qnn-context-binary-generator" \\
    --backend "$QNN_SDK_ROOT/lib/x86_64-linux-clang/libQnnHtp.so" \\
    --model "$WORK_DIR/lib/x86_64-linux-clang/lib{graph_name}.so" \\
    --config_file "{htp_cfg.name}" \\
    --binary_file "{graph_name}" \\
    --output_dir "$SCRIPT_DIR")

echo "Built Qualcomm QNN HTP context binary -> $SCRIPT_DIR/{out_bin.name}"
"""
    recipe_path.write_text(script, encoding="utf-8", newline="\n")
    print(f"[QNN]    Wrote Snapdragon QNN HTP recipe + SoC {soc_id} config -> {recipe_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Export MNR .mnrw Neural GI models to iOS CoreML & Qualcomm QNN")
    parser.add_argument("--mnrw", required=True, help="Path to trained .mnrw file (e.g. assets/weights/default_sponza_gi.mnrw)")
    parser.add_argument("--target", choices=["all", "coreml", "qnn", "onnx"], default="all")
    parser.add_argument("--width", type=int, default=224, help="Default static GI grid width (160 / 224 / 320)")
    parser.add_argument("--height", type=int, default=104, help="Default static GI grid height (72 / 104 / 152)")
    parser.add_argument("--qnn-soc-id", type=int, default=69, help="Qualcomm SoC ID (57=8G3, 69=8 Elite)")
    args = parser.parse_args()

    mnrw_path = Path(args.mnrw)
    if not mnrw_path.exists():
        print(f"ERROR: .mnrw file not found: {mnrw_path}", file=sys.stderr)
        return 1

    tensors = load_mnrw_numpy(mnrw_path)
    for k in ("W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4"):
        if k not in tensors:
            print(f"ERROR: Missing GI MLP tensor '{k}' in {mnrw_path}", file=sys.stderr)
            return 1

    model = build_torch_gi_decoder(tensors)
    stem = mnrw_path.stem
    out_dir = mnrw_path.parent
    grid_hw = (args.height, args.width)

    static_onnx = out_dir / f"{stem}_{args.width}x{args.height}_static.onnx"
    if args.target in ("all", "onnx", "qnn"):
        export_static_onnx(model, static_onnx, grid_hw)
    if args.target in ("all", "qnn"):
        write_qnn_recipe(static_onnx, out_dir / f"{stem}_qnn.bin", grid_hw, args.qnn_soc_id)
    if args.target in ("all", "coreml"):
        export_coreml_package(model, out_dir / f"{stem}.mlpackage", grid_hw)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
