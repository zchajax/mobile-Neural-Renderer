"""State loading, schema validation, atomic I/O, PFM/u32 codecs, and exact Vulkan Reversed-Z camera math."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import struct
from typing import Dict, List, Tuple

import numpy as np


_RUN_FIELDS = ("schemaVersion", "scene", "layoutVersion", "case", "worldSeed", "solver", "hasPrediction",
               "calibrateMode", "renderExtent", "displayExtent", "units", "albedoSource")
_FRAME_FIELDS = ("logicalFrame", "previousLogicalFrame", "historyReset", "worldKey", "viewKey")
_IMAGES = ("depth.pfm", "normal.pfm", "albedo.pfm", "motion.pfm", "id.u32",
           "direct.pfm", "indirect_raw.pfm", "lit_linear.pfm")
_FP32_MAX = float(np.finfo(np.float32).max)


def _require(ok, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _load_json(path: Path) -> Dict:
    def unique(pairs):
        result = dict(pairs)
        _require(len(result) == len(pairs), f"{path}: duplicate JSON key")
        return result

    def finite(text):
        value = float(text)
        _require(math.isfinite(value), f"{path}: non-finite JSON number {text}")
        return value

    # Reject both non-standard NaN/Infinity and valid numeric tokens that overflow (1e999).
    doc = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique,
                     parse_constant=finite, parse_float=finite)
    _require(isinstance(doc, dict), f"{path}: expected a JSON object")
    return doc


def write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write_json_atomic(path: Path, obj: Dict) -> None:
    payload = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8")
    write_bytes_atomic(path, payload)


def load_pfm(path: Path) -> np.ndarray:
    """Loads PFM (PF=3ch, Pf=1ch) and flips vertically to top-to-bottom row order."""
    index = _capture_index(path)
    with open(path, "rb") as f:
        header = f.readline().decode("ascii").strip()
        if header not in ("PF", "Pf"):
            raise ValueError(f"Invalid PFM header '{header}' in {path}")
        dims = f.readline().decode("ascii").strip().split()
        if len(dims) != 2:
            raise ValueError(f"Invalid PFM dims in {path}")
        w, h = int(dims[0]), int(dims[1])
        scale = float(f.readline().decode("ascii").strip())
        if w <= 0 or h <= 0 or not math.isfinite(scale) or scale == 0.0:
            raise ValueError(f"Invalid PFM dimensions/scale in {path}")
        if index:
            _require([w, h] == index[0]["renderExtent"] and scale == -1.0 and
                     header == ("Pf" if path.name == "depth.pfm" else "PF"),
                     f"{path}: wrong capture PFM extent, channels or scale")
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
    index = _capture_index(path)
    if index:
        _require([width, height] == index[0]["renderExtent"], f"{path}: wrong capture extent")
    _require(width > 0 and height > 0, f"{path}: empty ID buffer")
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


def _fnv64(data: bytes) -> str:
    h = 14695981039346656037
    for byte in data:
        h = ((h ^ byte) * 1099511628211) & 0xffffffffffffffff
    return f"0x{h:016x}"


def _quantize(x: float) -> int:
    # C++ std::llround is halfway away from zero, not Python's ties-to-even.
    frac, whole = math.modf(float(x) * 1e7)
    q = int(whole) + (frac >= .5) - (frac <= -.5)
    _require(-(1 << 63) <= q < (1 << 63), "worldKey quantization overflow")
    return q


def compute_world_key(state: Dict) -> str:
    """Reproduce ComputeLabWorldKey, preserving the exported OBB/light order."""
    data = bytearray(state["layoutVersion"], "utf-8")
    data.extend(struct.pack("<II", state["worldSeed"], len(state["objects"])))
    for o in state["objects"]:
        values = (*o["center"], *o["size"], o["yawDeg"], *o["albedo"])
        data.extend(struct.pack("<I10q", o["id"], *map(_quantize, values)))
    data.extend(struct.pack("<I", len(state["lights"])))
    for light in state["lights"]:
        if state["schemaVersion"] == 2:
            raw = light["id"].encode("utf-8")
            data.extend(struct.pack("<I", len(raw)) + raw)
        values = (*light["position"], *light["axis"], *light["intensityRgb"],
                  light["softeningSq"], light["innerCos"], light["outerCos"])
        data.extend(struct.pack("<I12q", int(light["type"] == "spot"), *map(_quantize, values)))
    return _fnv64(data)


def compute_view_key(state: Dict) -> str:
    """Schema 2 hashes actual row-major FP32 matrices and render extent; v1 hashed camera specs."""
    cam = state["camera"]
    if state["schemaVersion"] == 1:
        values = (*cam["eye"], *cam["target"], *cam["up"], cam["fovYDeg"], cam["near"], cam["far"])
        data = struct.pack("<12q", *map(_quantize, values))
    else:
        matrices = np.array([cam["view"], cam["projJittered"]], dtype="<f4")
        matrices[matrices == 0] = 0  # Canonicalize -0 just as the C++ writer does.
        data = matrices.tobytes(order="C")
    return _fnv64(data + struct.pack("<II", *state["renderExtent"]))


def _uint(x, field: str, minimum: int = 0) -> int:
    _require(type(x) is int and minimum <= x <= 0xffffffff, f"invalid {field}: {x!r}")
    return x


def _name(x, field: str) -> str:
    _require(isinstance(x, str) and x.strip(), f"missing/invalid {field}")
    return x


def _number(x, field: str) -> float:
    _require(type(x) in (int, float) and abs(x) <= _FP32_MAX, f"invalid {field}: {x!r}")
    return float(x)


def _vector(doc: Dict, field: str, n: int = 3) -> np.ndarray:
    v = doc.get(field)
    _require(isinstance(v, list) and len(v) == n, f"expected {field}[{n}]")
    return np.array([_number(x, field) for x in v], dtype=np.float64)


def _matrix(doc: Dict, field: str) -> np.ndarray:
    rows = doc.get(field)
    _require(isinstance(rows, list) and len(rows) == 4 and
             all(isinstance(r, list) and len(r) == 4 for r in rows), f"expected 4x4 {field}")
    return np.array([[_number(x, field) for x in r] for r in rows], dtype=np.float64)


def _match(doc: Dict, expected: Dict, fields, source) -> None:
    for k in fields:
        _require(k in doc and type(doc[k]) is type(expected[k]) and doc[k] == expected[k],
                 f"{source}: inconsistent {k}")


def _run_identity(doc: Dict) -> int:
    version = _uint(doc.get("schemaVersion"), "schemaVersion")
    _require(version in (1, 2) and doc.get("scene") == "DynamicGI_Lab", "unsupported capture schema/scene")
    _name(doc.get("case"), "case")
    _name(doc.get("layoutVersion"), "layoutVersion")
    _uint(doc.get("worldSeed"), "worldSeed")
    _require(doc.get("solver") in ("none", "b3", "n3_gnn") and
             doc.get("hasPrediction") is (doc.get("solver") != "none"),
             "unsupported solver/prediction")
    _require(type(doc.get("calibrateMode")) is bool, "invalid calibrateMode")
    _require(doc.get("units") == "linear_rgb_irradiance_over_pi_before_receiver_albedo" and
             doc.get("albedoSource") in ("exact_object_id_material", "gbuffer_r8g8b8a8_unorm"),
             "invalid units/albedoSource")
    if version == 2 or "rhiBackend" in doc:
        _require(doc.get("rhiBackend") in ("Vulkan", "Metal"), "invalid rhiBackend")
    for key in ("renderExtent", "displayExtent"):
        extent = doc.get(key)
        _require(isinstance(extent, list) and len(extent) == 2, f"invalid {key}")
        for v in extent:
            _uint(v, key, 1)
    w, h = doc["renderExtent"]
    _require(w * h * 12 <= 512 * 1024 * 1024, "renderExtent exceeds capture limit")
    return version


def _frame_identity(doc: Dict, version: int, *, entry: bool = False) -> int:
    fi = _uint(doc.get("logicalFrame"), "logicalFrame")
    prev = _uint(doc.get("previousLogicalFrame"), "previousLogicalFrame")
    reset = doc.get("historyReset")
    _require(type(reset) is bool and (prev == fi if reset else prev in (fi - 1, fi)),
             f"f{fi}: inconsistent historyReset/previousLogicalFrame")
    for key in ("worldKey", "viewKey"):
        _require(isinstance(doc.get(key), str) and re.fullmatch(r"0x[0-9a-f]{16}", doc[key]), f"invalid {key}")
    if version == 2 or entry:
        _require(type(doc.get("hasImages")) is bool, "invalid hasImages")
    if version == 2:
        _name(doc.get("cameraId"), "cameraId")
    return fi


def _validate_camera(state: Dict) -> None:
    cam = state["camera"]
    _name(cam.get("id"), "camera.id")
    if "cameraId" in state:
        _require(cam["id"] == state["cameraId"], "inconsistent camera.id")
    _require(cam.get("reversedZ") is True and cam.get("matrixOrder") == "row-major-array-times-column-vector",
             "unsupported camera convention")
    eye, target, up = (_vector(cam, k) for k in ("eye", "target", "up"))
    _require(abs(np.linalg.norm(up) - 1) < 1e-5, "camera.up is not a unit vector")
    direction = target - eye
    right = np.cross(direction, up)
    _require(np.linalg.norm(direction) > 1e-8 and np.linalg.norm(right) > 1e-8, "degenerate camera pose")
    direction /= np.linalg.norm(direction)
    right /= np.linalg.norm(right)
    expected = np.eye(4)
    expected[:3, :3] = (right, np.cross(right, direction), -direction)
    expected[:3, 3] = -expected[:3, :3] @ eye
    view = _matrix(cam, "view")
    _require(np.allclose(view[:, :3], expected[:, :3], atol=3e-6, rtol=2e-6) and
             np.allclose(view[:, 3], expected[:, 3], atol=3e-6 * max(1, np.linalg.norm(eye)), rtol=2e-6),
             "view inconsistent with camera eye/target/up")

    # RendererApp uses display aspect; jitter is in *render* pixels even at fractional scales.
    fov, near, far = (_number(cam.get(k), k) for k in ("fovYDeg", "near", "far"))
    _require(0 < fov < 180 and 0 < near < far, "invalid perspective frustum")
    f = 1 / math.tan(math.radians(fov) * .5)
    dw, dh = state["displayExtent"]
    proj = np.array([[f * dh / dw, 0, 0, 0], [0, -f, 0, 0],
                     [0, 0, near / (far - near), far * near / (far - near)], [0, 0, -1, 0]])
    jitter = _vector(cam, "jitterPx", 2)
    active = bool(jitter.any())
    _require(np.all(np.abs(jitter) <= .5) and state["actualSwitches"].get("jitter") is active,
             "invalid jitterPx or jitter switch")
    _require(cam.get("primaryRayMatrix") == ("viewProjJittered" if active else "viewProjUnjittered"),
             "incorrect primaryRayMatrix")
    for suffix in ("", "Jittered"):
        if suffix:
            proj[:2, 2] = 2 * jitter / state["renderExtent"]
        p = _matrix(cam, "proj" + suffix)
        vp = _matrix(cam, "viewProj" + suffix)
        _require(np.allclose(p, proj, rtol=2e-6, atol=2e-9), f"proj{suffix} inconsistent with reversed-Z projection")
        _require(np.allclose(vp, p @ view, rtol=2e-6, atol=2e-6), f"viewProj{suffix} != projection @ view")
        inverse = "invViewProj" + suffix
        if state["schemaVersion"] == 1 and not active and inverse not in cam:
            inverse = "invViewProj"  # Early unjittered v1 runs only exported one inverse.
        inv = _matrix(cam, inverse)
        _require(np.allclose(inv, np.linalg.inv(vp), rtol=8e-6, atol=2e-6), f"invalid {inverse}")
    if not active:
        for key in ("proj", "viewProj", "invViewProj"):
            _require(cam.get(key + "Jittered", cam[key]) == cam[key], f"{key} changed with jitter disabled")
    prev = _matrix(cam, "prevViewProj")
    if state["historyReset"]:
        _require(np.array_equal(prev, cam["viewProj"]), "reset prevViewProj != viewProj")
    else:
        _require(np.linalg.det(prev) != 0, "singular prevViewProj")
    _require(state["viewKey"] == compute_view_key(state), "viewKey does not match camera/extent")


def _validate_scene(state: Dict) -> None:
    objects, lights, probes = state["objects"], state["lights"], state["probes"]
    _require(isinstance(objects, list) and 1 <= len(objects) <= 64, "expected 1..64 objects")
    _require(isinstance(lights, list) and len(lights) <= 16, "expected 0..16 lights")
    _require(isinstance(probes, list) and probes, "empty/missing probes")
    ids, lamp_ids, names = set(), set(), set()
    for o in objects:
        oid = _uint(o["id"], "object.id", 1)
        _require(oid not in ids and o.get("type") == "obb", f"duplicate or invalid OBB id={oid}")
        ids.add(oid)
        center, size, albedo = (_vector(o, k) for k in ("center", "size", "albedo"))
        _require((size > 0).all() and ((0 <= albedo) & (albedo <= 1)).all(), f"invalid size/albedo id={oid}")
        expected = build_box_model_matrix_np(center, size, _number(o["yawDeg"], "yawDeg"))
        model, prev = _matrix(o, "model"), _matrix(o, "prevModel")
        _require(np.allclose(model, expected, atol=2e-7, rtol=2e-6) and np.linalg.det(model) != 0,
                 f"invalid model for object {oid}")
        _require(np.linalg.det(prev) != 0 and (not state["historyReset"] or np.array_equal(prev, model)),
                 f"invalid prevModel for object {oid}")
    for light in lights:
        lid = _name(light.get("id"), "light.id")
        _require(lid not in lamp_ids and light.get("type") in ("point", "spot"), f"duplicate/invalid light {lid}")
        lamp_ids.add(lid)
        _vector(light, "position")
        _require(abs(np.linalg.norm(_vector(light, "axis")) - 1) < 1e-5, f"invalid light axis {lid}")
        _require((_vector(light, "intensityRgb") >= 0).all() and _number(light["softeningSq"], "softeningSq") > 0,
                 f"invalid light intensity/softening {lid}")
        for cone in ("inner", "outer"):
            angle = _number(light[cone + "AngleDeg"], cone + "AngleDeg")
            cosine = _number(light[cone + "Cos"], cone + "Cos")
            _require(0 <= angle <= 180 and abs(math.cos(math.radians(angle)) - cosine) < 1e-7,
                     f"invalid {cone} cone {lid}")
        if light["type"] == "spot":
            _require(light["innerCos"] > light["outerCos"], f"invalid spotlight cone {lid}")
    for p in probes:
        name = _name(p.get("name"), "probe.name")
        _require(name not in names and _uint(p.get("surfaceObjectId"), "surfaceObjectId", 1) in ids,
                 f"duplicate or unbound probe {name}")
        names.add(name)
        _vector(p, "position")
        _require(type(p.get("attachedToObject")) is bool and abs(np.linalg.norm(_vector(p, "normal")) - 1) < 1e-6,
                 f"invalid probe {name}")
    _require(state["physicalStateVersion"] == state["worldKey"] == compute_world_key(state),
             "worldKey/physicalStateVersion does not match scene")


def validate_state(state: Dict, source: str = "state.json") -> None:
    try:
        version = _run_identity(state)
        fi = _frame_identity(state, version)
        _require(state.get("rhiBackend") in ("Vulkan", "Metal"), "invalid rhiBackend")
        _require(math.isclose(_number(state["timeSec"], "timeSec"), fi / 60, rel_tol=5e-9 if version == 1 else 0,
                              abs_tol=1e-12), "timeSec inconsistent with logicalFrame")
        _require(0 <= _number(state["doorOpen"], "doorOpen") <= 1, "invalid doorOpen")
        _require(state.get("albedoPfmQuantization") == "R8G8B8A8_UNORM" and
                 state.get("directPfmFormat") == "R32G32B32A32_SFLOAT", "invalid capture formats")
        sw = state["actualSwitches"]
        for key in ("shadows", "gtao", "ibl", "translucency", "bloom", "taa", "jitter"):
            _require(type(sw.get(key)) is bool and not (state["calibrateMode"] and sw[key]), f"invalid switch {key}")
        for key in ("giMode", "neuralMode"):
            _require(_uint(sw.get(key), key) <= (0 if state["calibrateMode"] else 2), f"invalid {key}")
        _require(_uint(sw.get("tonemapMode"), "tonemapMode") <= 3, "invalid tonemapMode")
        _number(sw.get("exposure"), "exposure")
        _validate_camera(state)
        _validate_scene(state)
    except (AttributeError, KeyError, TypeError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        raise ValueError(f"{source}: {exc}") from exc


def validate_transition(previous: Dict, state: Dict) -> None:
    """Check the same by-ID fallback as AttachLabPrevState, even for probes-only frames."""
    fi = state["logicalFrame"]
    _match(state, previous, (*_RUN_FIELDS, "rhiBackend"), f"f{fi}")
    _require(fi == previous["logicalFrame"] + 1, f"f{fi}: non-sequential capture")
    if state["historyReset"]:
        return  # validate_state has checked the self history.
    _require(state["previousLogicalFrame"] == previous["logicalFrame"] and
             state["camera"]["prevViewProj"] == previous["camera"]["viewProj"], f"f{fi}: stale prevViewProj/history")
    models = {o["id"]: o["model"] for o in previous["objects"]}
    for o in state["objects"]:
        _require(o["prevModel"] == models.get(o["id"], o["model"]), f"f{fi}: stale prevModel id={o['id']}")


def load_manifest(run_dir: Path) -> Dict:
    path = run_dir / "manifest.json"
    _require(not path.is_symlink(), f"{path}: redirected manifest")
    m = _load_json(path)
    _require(m.get("complete") is True, f"Incomplete manifest in {run_dir}")
    version = _run_identity(m)
    count = _uint(m.get("frameCount"), "frameCount", 1)
    frames = m.get("frames")
    _require(isinstance(frames, list) and count == len(frames), f"{path}: frameCount mismatch")
    _require(isinstance(m.get("cli"), str), f"{path}: missing cli")
    for i, e in enumerate(frames):
        _require(isinstance(e, dict), f"{path}: invalid frame entry {i}")
        fi = _frame_identity(e, version, entry=True)
        _require(e.get("dir") == f"frames/{fi:06d}", f"{path}: noncanonical frame path for f{fi}")
        if i:
            prev = frames[i-1]["logicalFrame"]
            _require(fi == prev + 1 and (e["historyReset"] or e["previousLogicalFrame"] == prev),
                     f"{path}: duplicate, missing or out-of-order frame f{fi}")
        else:
            # A single UI snapshot can have a live predecessor outside the capture.
            _require(e["historyReset"] or (count == 1 and m["cli"] == "interactive_ui_capture"),
                     f"{path}: missing first frame history reset")
    return m


def _capture_index(path: Path, manifest: Dict | None = None) -> Tuple[Dict, Dict] | None:
    """Also guard reference/run_suite's direct frames/<number> reads against a previous run."""
    path = path.absolute()
    if path.parent.parent.name.lower() != "frames":
        return None
    root = path.parent.parent.parent
    m = manifest if manifest is not None else load_manifest(root)
    rel = path.parent.relative_to(root).as_posix()
    entry = next((e for e in m["frames"] if e["dir"] == rel), None)
    _require(entry is not None, f"{path}: frame not in current manifest")
    _require(path.resolve() == root.resolve() / rel / path.name, f"{path}: redirected capture file")
    _require(path.name not in _IMAGES or entry["hasImages"], f"{path}: image not in current manifest")
    return m, entry


def load_state(path: Path, *, manifest: Dict | None = None) -> Dict:
    index = _capture_index(path, manifest)
    st = _load_json(path)
    validate_state(st, str(path))
    if index:
        m, e = index
        _match(st, m, _RUN_FIELDS, path)
        _match(st, e, _FRAME_FIELDS, path)
        if "rhiBackend" in m:
            _match(st, m, ("rhiBackend",), path)
        if "cameraId" in e:
            _require(e["cameraId"] == st["camera"]["id"], f"{path}: inconsistent cameraId")
        if "hasImages" in st:
            _match(st, e, ("hasImages",), path)
        for name in _IMAGES:
            image = path.parent / name
            _require(not image.is_symlink() and (image.is_file() if e["hasImages"] else not image.exists()),
                     f"{image}: missing or stale capture image")
    return st


def load_probes(path: Path, state: Dict, entry: Dict) -> Dict:
    """Validate the entire probe set against state, not a subset chosen by probes.json."""
    _require(not path.is_symlink(), f"{path}: redirected probes")
    doc = _load_json(path)
    _match(doc, state, ("schemaVersion", "logicalFrame", "worldKey", "solver", "hasPrediction", "rhiBackend"), path)
    if state["schemaVersion"] == 2:
        _run_identity(doc)
        _frame_identity(doc, 2)
        _match(doc, state, (*_RUN_FIELDS, *_FRAME_FIELDS, "cameraId", "hasImages", "timeSec"), path)
    else:
        # Some v1 writers omit these fields. Never silently ignore one that is present.
        expected = dict(state, hasImages=entry["hasImages"], cameraId=state["camera"]["id"])
        fields = (*_RUN_FIELDS, *_FRAME_FIELDS, "cameraId", "hasImages", "timeSec")
        _match(doc, expected, (k for k in fields if k in doc), path)
    _require(doc.get("backend") == "LabDirectPass_FP32", f"{path}: invalid lighting backend")
    probes = doc.get("probes")
    _require(isinstance(probes, list) and len(probes) == len(state["probes"]) > 0, f"{path}: wrong probe count")
    for pr, spec in zip(probes, state["probes"]):
        _require(isinstance(pr, dict), f"{path}: invalid probe")
        _match(pr, spec, ("name", "position", "normal", "surfaceObjectId"), path)
        _vector(pr, "position")
        _vector(pr, "normal")
        _require((_vector(pr, "analyticDirectD") >= 0).all(), f"{path}: negative probe direct")
        vis = pr.get("lightVisible")
        _require(isinstance(vis, list) and len(vis) == len(state["lights"]) and all(type(v) is bool for v in vis),
                 f"{path}: invalid lightVisible")
        _vector(pr, "projectedUv", 2)
        _require(type(pr.get("inFrustum")) is bool, f"{path}: bad probe flags")
        status = pr.get("rasterVisibility")
        _require(status in (("visible", "not_visible") if entry["hasImages"] else ("not_captured",)),
                 f"{path}: invalid rasterVisibility")
        if state.get("hasPrediction") and status == "visible":
            _require((_vector(pr, "predictedG") >= 0).all(), f"{path}: invalid predictedG")
        else:
            _require(pr.get("predictedG", False) is None, f"{path}: unexpected predictedG")
        pixel = pr.get("rasterPixel", False)
        if status == "visible":
            _require(pr["inFrustum"] and isinstance(pixel, list) and len(pixel) == 2 and
                     all(type(x) is int and 0 <= x < n for x, n in zip(pixel, state["renderExtent"])),
                     f"{path}: invalid rasterPixel")
            _vector(pr, "rasterDirectD")
        else:
            _require(pixel is None and pr.get("rasterDirectD", False) is None, f"{path}: unexpected raster data")
    return doc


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
    w_comp = world_h[..., 3:4]
    _require(world_h.size and np.isfinite(world_h).all() and (w_comp > 1e-12).all(), "invalid depth unprojection")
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
    _require(wn.size and np.isfinite(wn).all() and np.isfinite(wf).all() and
             (wn[:, 3] > 1e-12).all() and (wf[:, 3] > 1e-12).all(), "invalid primary-ray unprojection")
    p_near = wn[:, :3] / wn[:, 3:4]
    p_far  = wf[:, :3] / wf[:, 3:4]

    seg = p_far - p_near
    seg_len = np.linalg.norm(seg, axis=-1)
    _require(np.isfinite(seg_len).all() and (seg_len > 1e-14).all(), "degenerate primary rays")
    dirs = seg / seg_len[:, None]
    return p_near, dirs, np.zeros_like(seg_len), seg_len
