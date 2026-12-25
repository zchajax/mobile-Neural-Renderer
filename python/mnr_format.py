"""Binary I/O for Mobile Neural Renderer (.mnrw weights and .pfm HDR/G-Buffer dumps)."""

from __future__ import annotations

import math
import os
import struct
import tempfile
from typing import Dict, List, Tuple

MNRW_MAGIC = b"MNRW"
MNRW_VERSION = 1
MNRW_DTYPE_FP32 = 0
MNRW_DTYPE_UINT8_PERCH4 = 2  # Compact per-4-channel quantized UINT8 (4x smaller .mnrw on disk!)


def save_mnrw(path: str, tensors: List[Tuple[str, List[float]]],
              quantize_uint8_names: Tuple[str, ...] = ()) -> int:
    """Save ordered (name, flat_float_list) tensors to .mnrw format matching C++ NeuralWeightBank.

    Any tensor whose name is in `quantize_uint8_names` is stored as dtype=2 (per-4-channel UINT8:
    8 header floats [min0..3, range0..3] + count uint8 bytes, 4-byte padded -> ~4x disk compression!).
    Writes atomically via a temporary file + os.replace so in-place overwrites cannot corrupt weights.
    """
    abs_path = os.path.abspath(path)
    out_dir = os.path.dirname(abs_path)
    os.makedirs(out_dir, exist_ok=True)
    header = struct.pack("<4sIII", MNRW_MAGIC, MNRW_VERSION, len(tensors), 0)

    table_chunks = []
    payload_chunks: List[bytes] = []
    offset_words = 0  # Offset in 4-byte (float32) words
    total_floats = 0

    for name, vals in tensors:
        raw_name = name.encode("ascii")[:31].ljust(32, b"\x00")
        count = len(vals)
        total_floats += count

        fvals = [float(v) for v in vals]
        for v in fvals:
            if not math.isfinite(v):
                raise ValueError(f"Non-finite value ({v}) in tensor '{name}'")

        if name in quantize_uint8_names and count > 0 and (count % 4 == 0):
            c_min = [1e9] * 4
            c_max = [-1e9] * 4
            for idx, v in enumerate(fvals):
                fv = max(-6.0, min(6.0, v))
                ch = idx & 3
                if fv < c_min[ch]:
                    c_min[ch] = fv
                if fv > c_max[ch]:
                    c_max[ch] = fv
            c_range = [max(c_max[c] - c_min[c], 1e-4) for c in range(4)]
            inv_r = [255.0 / c_range[c] for c in range(4)]
            q = bytearray(count)
            for idx, v in enumerate(fvals):
                fv = max(-6.0, min(6.0, v))
                ch = idx & 3
                qv = int(round((fv - c_min[ch]) * inv_r[ch]))
                q[idx] = 0 if qv < 0 else (255 if qv > 255 else qv)
            pad_len = (-len(q)) & 3
            blob = struct.pack("<8f", *(c_min + c_range)) + bytes(q) + (b"\x00" * pad_len)
            table_chunks.append(struct.pack("<32sIII", raw_name, MNRW_DTYPE_UINT8_PERCH4, count, offset_words))
            payload_chunks.append(blob)
            offset_words += len(blob) // 4
        else:
            blob = struct.pack(f"<{count}f", *fvals)
            table_chunks.append(struct.pack("<32sIII", raw_name, MNRW_DTYPE_FP32, count, offset_words))
            payload_chunks.append(blob)
            offset_words += count

    fd, tmp_path = tempfile.mkstemp(prefix=".mnrw_tmp_", dir=out_dir)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(header)
            for chunk in table_chunks:
                f.write(chunk)
            for blob in payload_chunks:
                f.write(blob)
        os.replace(tmp_path, abs_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    return total_floats


def load_mnrw(path: str) -> Dict[str, List[float]]:
    """Read back a .mnrw weight file (supports FP32 dtype=0 and per-4-channel UINT8 dtype=2)."""
    with open(path, "rb") as f:
        data = f.read()

    if len(data) < 16:
        raise ValueError(f"Truncated .mnrw header in {path}")
    magic, version, num_tensors, _flags = struct.unpack_from("<4sIII", data, 0)
    if magic != MNRW_MAGIC or version != MNRW_VERSION:
        raise ValueError(f"Invalid .mnrw header: magic={magic!r}, version={version}")

    payload_base = 16 + num_tensors * 44
    if len(data) < payload_base:
        raise ValueError(f"Truncated .mnrw tensor table in {path}")

    cursor = 16
    descs = []
    for _ in range(num_tensors):
        raw_name, dtype, count, float_offset = struct.unpack_from("<32sIII", data, cursor)
        cursor += 44
        name = raw_name.split(b"\x00", 1)[0].decode("ascii")
        descs.append((name, dtype, count, float_offset))

    out: Dict[str, List[float]] = {}
    for name, dtype, count, float_offset in descs:
        byte_off = payload_base + float_offset * 4
        if dtype == MNRW_DTYPE_FP32:
            if byte_off + count * 4 > len(data):
                raise ValueError(f"Truncated FP32 tensor '{name}' in {path}")
            out[name] = list(struct.unpack_from(f"<{count}f", data, byte_off))
        elif dtype == MNRW_DTYPE_UINT8_PERCH4:
            if byte_off + 32 + count > len(data):
                raise ValueError(f"Truncated UINT8 tensor '{name}' in {path}")
            hdr8 = struct.unpack_from("<8f", data, byte_off)
            c_min, c_range = hdr8[:4], hdr8[4:]
            if any((not math.isfinite(x)) for x in hdr8) or any(r < 0.0 for r in c_range):
                raise ValueError(f"Corrupt UINT8 quantization header in tensor '{name}' of {path}")
            q = data[byte_off + 32 : byte_off + 32 + count]
            out[name] = [c_min[i & 3] + (q[i] / 255.0) * c_range[i & 3] for i in range(count)]
        else:
            raise ValueError(f"Unknown .mnrw dtype={dtype} for tensor '{name}' in {path}")
    return out


def read_pfm(path: str):
    """Read a Portable Float Map (.pfm) dumped by DatasetDumper into a NumPy float32 array (H, W, C)."""
    import numpy as np

    with open(path, "rb") as f:
        header = f.readline().decode("ascii").strip()
        channels = 3 if header == "PF" else 1
        dims = f.readline().decode("ascii").strip().split()
        width, height = int(dims[0]), int(dims[1])
        scale = float(f.readline().decode("ascii").strip())
        endian = "<" if scale < 0 else ">"
        raw = np.fromfile(f, dtype=f"{endian}f4")

    if channels == 3:
        img = raw.reshape((height, width, 3))
    else:
        img = raw.reshape((height, width, 1))
    # PFM is stored bottom-to-top; flip vertically back to top-to-bottom
    return np.flipud(img).copy()
