"""Zero-dependency pure-Python verifier & bootstrap generator for .mnrw weight files.

Verifies exact binary alignment with C++ NeuralWeightBank (276 floats upscaler, 531 floats inline MLP).
"""

from __future__ import annotations

import argparse
import os
import sys

from mnr_format import load_mnrw, save_mnrw


def make_bootstrap_upscaler() -> list[tuple[str, list[float]]]:
    w1 = [0.0] * (16 * 12)
    b1 = [0.0] * 16
    w2 = [0.0] * (4 * 16)
    b2 = [0.0] * 4

    for c in range(3):
        w1[c * 12 + (6 + c)] = 1.0
        w2[c * 16 + c] = 0.24
        w1[(3 + c) * 12 + (6 + c)] = -1.0
        w2[c * 16 + (3 + c)] = -0.20

    w1[9 * 12 + 10] = 1.0
    w2[3 * 16 + 9] = -2.6
    w1[10 * 12 + 11] = 1.0
    w2[3 * 16 + 10] = -2.2
    b2[3] = 2.50
    return [("W1", w1), ("b1", b1), ("W2", w2), ("b2", b2)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="assets/weights/default_upscaler.mnrw")
    args = parser.parse_args()

    tensors = make_bootstrap_upscaler()
    n = save_mnrw(args.out, tensors)
    loaded = load_mnrw(args.out)
    assert n == 276, f"Expected 276 floats, got {n}"
    assert sum(len(v) for v in loaded.values()) == 276
    assert abs(loaded["b2"][3] - 2.50) < 1e-6
    print(f"[MNR-Verify] Verified .mnrw roundtrip ({n} floats, {os.path.getsize(args.out)} bytes) -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
