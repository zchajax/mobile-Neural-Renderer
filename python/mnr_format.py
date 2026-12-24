"""Binary I/O for Mobile Neural Renderer (.mnrw weights and .pfm HDR/G-Buffer dumps)."""

from __future__ import annotations

import os
import struct
from typing import Dict, List, Tuple

MNRW_MAGIC = b"MNRW"
MNRW_VERSION = 1
MNRW_DTYPE_FP32 = 0


def save_mnrw(path: str, tensors: List[Tuple[str, List[float]]]) -> int:
    """Save ordered (name, flat_float_list) tensors to .mnrw format matching C++ NeuralWeightBank."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    header = struct.pack("<4sIII", MNRW_MAGIC, MNRW_VERSION, len(tensors), 0)

    table_chunks = []
    payload_floats: List[float] = []
    offset = 0
    for name, vals in tensors:
        raw_name = name.encode("ascii")[:31].ljust(32, b"\x00")
        count = len(vals)
        table_chunks.append(struct.pack("<32sIII", raw_name, MNRW_DTYPE_FP32, count, offset))
        payload_floats.extend(float(v) for v in vals)
        offset += count

    payload = struct.pack(f"<{len(payload_floats)}f", *payload_floats)
    with open(path, "wb") as f:
        f.write(header)
        for chunk in table_chunks:
            f.write(chunk)
        f.write(payload)
    return len(payload_floats)


def load_mnrw(path: str) -> Dict[str, List[float]]:
    """Read back a .mnrw weight file into {name: [floats]}."""
    with open(path, "rb") as f:
        data = f.read()

    magic, version, num_tensors, _flags = struct.unpack_from("<4sIII", data, 0)
    if magic != MNRW_MAGIC or version != MNRW_VERSION:
        raise ValueError(f"Invalid .mnrw header: magic={magic!r}, version={version}")

    cursor = 16
    descs = []
    for _ in range(num_tensors):
        raw_name, dtype, count, float_offset = struct.unpack_from("<32sIII", data, cursor)
        cursor += 44
        name = raw_name.split(b"\x00", 1)[0].decode("ascii")
        descs.append((name, dtype, count, float_offset))

    payload_base = cursor
    out: Dict[str, List[float]] = {}
    for name, _dtype, count, float_offset in descs:
        byte_off = payload_base + float_offset * 4
        out[name] = list(struct.unpack_from(f"<{count}f", data, byte_off))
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
