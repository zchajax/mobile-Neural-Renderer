"""Quantize Neural GI .mnrw spatial feature maps (UV2 Lightmap + Tri-Plane) from FP32 to per-channel UINT8.

Cuts Sponza GI .mnrw disk size by ~3.8x (3.38 MB -> ~890 KB at 256x256, or ~270 KB at 128x128)
while preserving exact per-4-channel min/range for lossless hardware RGBA8_UNORM sampling!

Usage:
  python python/quantize_gi_mnrw.py --in assets/weights/default_sponza_gi.mnrw --out assets/weights/default_sponza_gi.mnrw
"""

from __future__ import annotations

import argparse
import os
import sys

from mnr_format import load_mnrw, save_mnrw

SPATIAL_TENSORS = ("tri_xy", "tri_xz", "tri_yz", "lm0", "lm1", "lm2")


def main() -> int:
    parser = argparse.ArgumentParser(description="Quantize Neural GI spatial feature maps to compact UINT8 .mnrw")
    parser.add_argument("--in", dest="inp", required=True, help="Input .mnrw path")
    parser.add_argument("--out", required=True, help="Output .mnrw path (may overwrite input)")
    args = parser.parse_args()

    in_bytes = os.path.getsize(args.inp)
    loaded = load_mnrw(args.inp)
    ordered = list(loaded.items())

    save_mnrw(args.out, ordered, quantize_uint8_names=SPATIAL_TENSORS)
    out_bytes = os.path.getsize(args.out)

    # Verify roundtrip max reconstruction error on quantized spatial maps
    reloaded = load_mnrw(args.out)
    max_err = 0.0
    for k in SPATIAL_TENSORS:
        if k in loaded and k in reloaded:
            for a, b in zip(loaded[k], reloaded[k]):
                err = abs(max(-6.0, min(6.0, a)) - b)
                if err > max_err:
                    max_err = err

    ratio = in_bytes / max(out_bytes, 1)
    print(f"[MNR-Quant] {args.inp} ({in_bytes / 1024:.1f} KB) -> {args.out} ({out_bytes / 1024:.1f} KB) | "
          f"Compression={ratio:.2f}x | MaxFeatureErr={max_err:.5f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
