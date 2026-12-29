"""State loading, schema validation, atomic I/O, PFM/u32 codecs, and exact Vulkan Reversed-Z camera math."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write_json_atomic(path: Path, obj: Dict) -> None:
    payload = json.dumps(obj, indent=2, ensure_ascii=False).encode("utf-8")
    write_bytes_atomic(path, payload)


def load_pfm(path: Path) -> np.ndarray:
    """Loads PFM (PF=3ch, Pf=1ch) and flips vertically to top-to-bottom row order."""
    with open(path, "rb") as f:
        header = f.readline().decode("ascii").strip()
        if header not in ("PF", "Pf"):
            raise ValueError(f"Invalid PFM header '{header}' in {path}")
        dims = f.readline().decode("ascii").strip().split()
        if len(dims) != 2:
            raise ValueError(f"Invalid PFM dims in {path}")
        w, h = int(dims[0]), int(dims[1])
        scale = float(f.readline().decode("ascii").strip())
        if w <= 0 or h <= 0 or scale == 0.0:
            raise ValueError(f"Invalid PFM dimensions/scale in {path}")
        dtype = "<f4" if scale < 0 else ">f4"
        ch = 3 if header == "PF" else 1
        expected_bytes = w * h * ch * 4
        raw = f.read()
        if len(raw) != expected_bytes:
            raise ValueError(f"PFM size mismatch in {path}: got {len(raw)}, expected {expected_bytes}")
        data = np.frombuffer(raw, dtype=dtype)
    arr = data.reshape((h, w, ch)) if ch == 3 else data.reshape((h, w))
    arr = np.flipud(arr).copy()
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite values (NaN/Inf) found in {path}")
    return arr


def save_pfm_atomic(path: Path, arr: np.ndarray) -> None:
    """Writes top-to-bottom float32 array as little-endian PFM (bottom-to-top on disk) atomically."""
    a = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(a).all():
        raise ValueError(f"Refusing to write non-finite PFM to {path}")
    if a.ndim == 2:
        h, w = a.shape
        hdr = f"Pf\n{w} {h}\n-1.0\n".encode("ascii")
    elif a.ndim == 3 and a.shape[2] == 3:
        h, w, _ = a.shape
        hdr = f"PF\n{w} {h}\n-1.0\n".encode("ascii")
    else:
        raise ValueError(f"Unsupported PFM shape {a.shape}")
    flipped = np.ascontiguousarray(np.flipud(a), dtype="<f4")
    write_bytes_atomic(path, hdr + flipped.tobytes())


def load_id_u32(path: Path, width: int, height: int) -> np.ndarray:
    """Loads top-to-bottom little-endian uint32 object ID buffer (exact 4*W*H bytes)."""
    raw = path.read_bytes()
    expected = int(width) * int(height) * 4
    if len(raw) != expected:
        raise ValueError(f"id.u32 size mismatch in {path}: got {len(raw)}, expected {expected}")
    return np.frombuffer(raw, dtype="<u4").reshape((height, width)).copy()


def build_box_model_matrix_np(center: List[float], size: List[float], yaw_deg: float) -> np.ndarray:
    rad = math.radians(float(yaw_deg))
    c, s = math.cos(rad), math.sin(rad)
    sx, sy, sz = float(size[0]), float(size[1]), float(size[2])
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    return np.array([
        [ c * sx, 0.0,  s * sz, cx],
        [ 0.0,    sy,   0.0,    cy],
        [-s * sx, 0.0,  c * sz, cz],
        [ 0.0,    0.0,  0.0,    1.0],
    ], dtype=np.float64)


def validate_state(state: Dict, source: str = "state.json") -> None:
    if state.get("schemaVersion") != 1:
        raise ValueError(f"{source}: unsupported schemaVersion={state.get('schemaVersion')}")
    if state.get("scene") != "DynamicGI_Lab":
        raise ValueError(f"{source}: unexpected scene={state.get('scene')}")
    rw, rh = state.get("renderExtent", [0, 0])
    if rw <= 0 or rh <= 0:
        raise ValueError(f"{source}: invalid renderExtent={[rw, rh]}")

    objs = state.get("objects", [])
    if not objs:
        raise ValueError(f"{source}: objects list is empty")
    seen_ids = set()
    for o in objs:
        oid = int(o["id"])
        if oid <= 0 or oid in seen_ids:
            raise ValueError(f"{source}: duplicate or invalid object id={oid}")
        seen_ids.add(oid)
        center = np.asarray(o["center"], dtype=np.float64)
        size = np.asarray(o["size"], dtype=np.float64)
        albedo = np.asarray(o["albedo"], dtype=np.float64)
        yaw = float(o["yawDeg"])
        if not (np.isfinite(center).all() and np.isfinite(size).all() and np.isfinite(albedo).all() and math.isfinite(yaw)):
            raise ValueError(f"{source}: non-finite field in object {oid}")
        if (size <= 0.0).any():
            raise ValueError(f"{source}: non-positive size in object {oid}: {size}")
        if (albedo < 0.0).any() or (albedo > 1.0).any():
            raise ValueError(f"{source}: out-of-range albedo in object {oid}: {albedo}")
        model = np.asarray(o["model"], dtype=np.float64)
        expected_m = build_box_model_matrix_np(o["center"], o["size"], yaw)
        if model.shape != (4, 4) or np.max(np.abs(model - expected_m)) > 1e-4:
            raise ValueError(f"{source}: model matrix inconsistent with center/size/yaw for object {oid}")

    for l in state.get("lights", []):
        ltype = l.get("type")
        if ltype not in ("point", "spot"):
            raise ValueError(f"{source}: invalid light type '{ltype}'")
        for k in ("position", "axis", "intensityRgb"):
            arr = np.asarray(l[k], dtype=np.float64)
            if arr.shape != (3,) or not np.isfinite(arr).all():
                raise ValueError(f"{source}: invalid light field {k}")
        if (np.asarray(l["intensityRgb"], dtype=np.float64) < 0.0).any():
            raise ValueError(f"{source}: negative light intensity in {l.get('id')}")
        if float(l["softeningSq"]) <= 0.0:
            raise ValueError(f"{source}: non-positive softeningSq in {l.get('id')}")

    cam = state["camera"]
    for mk in ("view", "proj", "viewProj", "invViewProj", "prevViewProj"):
        m = np.asarray(cam[mk], dtype=np.float64)
        if m.shape != (4, 4) or not np.isfinite(m).all():
            raise ValueError(f"{source}: invalid camera matrix {mk}")


def load_state(path: Path) -> Dict:
    st = json.loads(path.read_text(encoding="utf-8"))
    validate_state(st, str(path))
    return st


def load_manifest(run_dir: Path) -> Dict:
    mp = run_dir / "manifest.json"
    if not mp.exists():
        raise FileNotFoundError(f"Missing manifest.json in {run_dir}")
    m = json.loads(mp.read_text(encoding="utf-8"))
    if not m.get("complete", False):
        raise ValueError(f"Incomplete manifest in {run_dir}")
    return m


def unproject_depth_to_world(depth: np.ndarray, inv_vp: np.ndarray) -> np.ndarray:
    """Exact Manual Section 6.2 unprojection: pixel centers (i+0.5)/W, (j+0.5)/H, clip=[2u-1, 2v-1, depth, 1]."""
    h, w = depth.shape
    jj, ii = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    u = (ii + 0.5) / float(w)
    v = (jj + 0.5) / float(h)
    ndc_x = 2.0 * u - 1.0
    ndc_y = 2.0 * v - 1.0
    clip = np.stack([ndc_x, ndc_y, depth.astype(np.float64), np.ones_like(ndc_x)], axis=-1)  # [H, W, 4]
    world_h = np.einsum("ij,...j->...i", inv_vp.astype(np.float64), clip)
    w_comp = np.where(np.abs(world_h[..., 3:4]) > 1e-12, world_h[..., 3:4], 1.0)
    return world_h[..., :3] / w_comp


def generate_primary_rays(width: int, height: int, inv_vp: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generates independent primary rays from pixel centers by unprojecting z=1 (near) and z=0 (far) via invVP.
    Returns (origins [N,3], dirs_unit [N,3], t_near [N], t_far [N]) where origins are near-plane points (t=0 at near)."""
    jj, ii = np.meshgrid(np.arange(height, dtype=np.float64), np.arange(width, dtype=np.float64), indexing="ij")
    u = ((ii + 0.5) / float(width)).reshape(-1)
    v = ((jj + 0.5) / float(height)).reshape(-1)
    nx = 2.0 * u - 1.0
    ny = 2.0 * v - 1.0
    ones = np.ones_like(nx)
    zeros = np.zeros_like(nx)

    clip_near = np.stack([nx, ny, ones, ones], axis=-1)
    clip_far  = np.stack([nx, ny, zeros, ones], axis=-1)

    ivp = inv_vp.astype(np.float64)
    wn = clip_near @ ivp.T
    wf = clip_far  @ ivp.T
    p_near = wn[:, :3] / wn[:, 3:4]
    p_far  = wf[:, :3] / wf[:, 3:4]

    seg = p_far - p_near
    seg_len = np.linalg.norm(seg, axis=-1)
    dirs = seg / np.maximum(seg_len[:, None], 1e-14)
    return p_near, dirs, np.zeros_like(seg_len), seg_len
