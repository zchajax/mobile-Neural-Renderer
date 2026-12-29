"""Single-pose DynamicGI lab replay, without PT labels or solver state.

    python -m python.gi_lab.snapshot --seed 40030 --state 2 --light L0 --out open.mnrgi
    python -m python.gi_lab.snapshot --state-json maze/frames/000000/state.json --out maze.mnrgi

MNRGI 1 <payload bytes> <FNV-1a 64, 16 lowercase hex digits> LF
STATE, CAMERA, OBB*, LIGHT*, QUERY*, ANCHOR* (ASCII, single spaces, LF).
Positions/normals are world-space FP64. Query and anchor indices are row order.
The checksum detects accidental corruption; it is not authentication.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from . import dataset, worlds
from .state import build_box_model_matrix_np, load_state, write_bytes_atomic


_MAX_BYTES = 256 * 1024


class Snapshot(NamedTuple):
    state: dict
    anchors: dict[str, np.ndarray]

    def query_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Arguments wp, wn, obj_ids for dataset.observe_state, in C++ probe order."""
        probes = self.state["probes"]
        return (np.asarray([p["position"] for p in probes], dtype=np.float64),
                np.asarray([p["normal"] for p in probes], dtype=np.float64),
                np.asarray([_integer(p["surfaceObjectId"], 1, 65535) for p in probes], dtype=np.int64))


def _integer(value, lo, hi):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not lo <= value <= hi:
        raise ValueError(f"Expected integer in [{lo}, {hi}], got {value!r}")
    return int(value)


def _camera(world):
    """Fixed across poses and light subsets. Stay on the entry side of the double doors' baffle."""
    family = world["topologyFamily"]
    d, _, h, *extra = world["layoutDescriptor"]["dims"]
    if family == "ood_double_aperture":
        eye, target = (extra[0] - .45, 2.1, 0), (.45, .65, 0)
    elif family == "ood_l_corridor":
        eye, target = (.45, 2.25, 2.55), (1.95, 1.10, .90)
    elif family == "ood_pillar_colonnade":
        eye, target = (.55, h - .60, 0), (.41 * d, 1.20, -.45)
    elif family == "ood_doorless_courtyard":
        eye, target = (0, 2.8, d - .50), (0, 1.1, 1.8)
    else:  # ID room or clerestory
        eye, target = (d - .50, h - .50, 0), (d - 2, 1.85, 0)
    first = world["states"][0]

    def transform(p):
        return (worlds._rot_y_vec(np.asarray(p), first["worldYawDeg"]) + first["worldTrans"]).tolist()

    return {"id": "Replay", "eye": transform(eye), "target": transform(target),
            "up": [0., 1., 0.], "fovYDeg": 70., "near": .10, "far": 200.}


def _probe(index, owner, p, n):
    return {"name": f"Q{index}", "position": list(p), "normal": list(n),
            "surfaceObjectId": owner, "attachedToObject": False}


def _sample(world, st, light, anchors, queries):
    anchors = _integer(anchors, 1, 512)
    queries = _integer(queries, 1, 256)
    if light is not None:
        chosen = [l for l in st["lights"] if l["id"] == light]
        if light != "none" and len(chosen) != 1:
            raise ValueError(f"Expected an active stable lamp ID or 'none', got {light!r}")
        st = dict(st, lights=chosen)

    # A light ablation must not change the stratification or the reference pose.
    specs, _ = dataset.sample_world_queries(world, queries, torch.device("cpu"),
                                            seed=world["worldSeed"] * 31 + 7)
    by_id = dataset._obj_by_id(st)
    probes = []
    for i, q in enumerate(specs):
        oid = q["obj_id"]
        p, n = dataset._local_to_world(by_id[oid], np.asarray(q["local_pos"]), np.asarray(q["local_nrm"]))
        probes.append(_probe(i, oid, p, n))
    st = dict(st, probes=probes, historyReset=True, previousLogicalFrame=st["logicalFrame"],
              timeSec=st["logicalFrame"] / 60, solver="none")
    return Snapshot(st, dataset.sample_surface_anchors(st, anchors, seed=0xA511))


def build_snapshot(seed: int, state: int, *, light: str | None = None,
                   anchors: int = 128, queries: int = 64) -> Snapshot:
    """Regenerate exactly one explicit non-blind seed. No split traversal or reseeding."""
    seed = _integer(seed, 10000, 49999)
    state = _integer(state, 0, 3)
    split = ("train", "val", "test_id", "test_ood")[seed // 10000 - 1]
    build = worlds._build_ood_world if split == "test_ood" else worlds._build_id_room_world
    world = build(seed, split)
    pose = world["states"][state]
    st = dict(pose, layoutVersion=world["topologyFamily"], case=pose["stateTag"],
              logicalFrame=state, camera=_camera(world))
    return _sample(world, st, light, anchors, queries)


def build_maze_snapshot(state_json: Path, *, light: str | None = None,
                        anchors: int = 128, queries: int = 64) -> Snapshot:
    """Keep the canonical camera/geometry; draw independent scoring probes on this single pose."""
    st = load_state(Path(state_json))
    if (st["layoutVersion"] != "room_v1" or st["case"] != "maze" or st["worldSeed"] != 0
            or st["doorOpen"] != 1 or [o["id"] for o in st["objects"]] != list(range(10, 22))
            or [(l["id"], l["type"]) for l in st["lights"]] != [("L0", "point")]):
        raise ValueError("Expected a canonical --lab-case maze capture (room_v1, seed 0)")
    # Drop captured keys/matrices that would be stale after a cold replay or light ablation.
    st = {k: st[k] for k in ("layoutVersion", "case", "worldSeed", "logicalFrame", "doorOpen",
                              "objects", "lights", "camera")}
    st["objects"] = [dict(o, prevModel=o["model"]) for o in st["objects"]]
    st["camera"] = {k: st["camera"][k] for k in ("id", "eye", "target", "up", "fovYDeg", "near", "far")}
    return _sample({"worldSeed": 0, "states": [st]}, st, light, anchors, queries)


def _fnv64(payload: bytes) -> int:
    h = 14695981039346656037
    for b in payload:
        h = ((h ^ b) * 1099511628211) & 0xffffffffffffffff
    return h


def _name(s):
    if not isinstance(s, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,47}", s):
        raise ValueError(f"Invalid snapshot identifier {s!r}")
    return s


def _real(x, lo=-64., hi=64.):
    if not math.isfinite(x) or not lo <= x <= hi:
        raise ValueError(f"Expected finite value in [{lo}, {hi}], got {x!r}")
    return format(float(x), ".17g")


def _vec(v, lo=-64., hi=64.):
    if np.shape(v) != (3,):
        raise ValueError("Expected a three-component vector")
    return " ".join(_real(x, lo, hi) for x in v)


def _unit(v):
    if abs(np.linalg.norm(v) - 1.) > 1e-8:
        raise ValueError("Expected a unit vector")
    return _vec(v)


def _surface_local(boxes, p, n, ids):
    if (ids.ndim != 1 or p.shape != n.shape or p.shape != (ids.size, 3)
            or not np.isin(ids, boxes.ids).all() or not boxes.clear(p, ids, 1e-6).all()):
        raise ValueError("Unknown or buried surface")
    row = boxes.ids.searchsorted(ids)
    c, s = boxes.c[row], boxes.s[row]

    def local(v):
        x, y, z = v.T
        return np.column_stack((c * x - s * z, y, s * x + c * z))

    pos, normal = local(p - boxes.center[row]), local(n)
    axis = np.rint(normal)
    half = boxes.half[row]
    if (np.any(abs(axis - normal) > 1e-8) or np.any(abs(axis).sum(axis=1) != 1)
            or np.any(abs(pos) > half + 1e-8) or np.any(abs((pos - half * axis) * axis) > 1e-8)):
        raise ValueError("Point or outward normal inconsistent with owning OBB face")
    return pos, axis


def encode_snapshot(snapshot: Snapshot) -> bytes:
    st, a = snapshot
    objects, lights, probes = st["objects"], st["lights"], st["probes"]
    c = st["camera"]
    lines = []

    def emit(*fields):
        lines.append(" ".join(map(str, fields)) + "\n")

    maze = st["layoutVersion"] == "room_v1" and st["case"] == "maze"
    seed = _integer(st["worldSeed"], 0, 0) if maze else _integer(st["worldSeed"], 10000, 49999)
    emit("STATE", _name(st["layoutVersion"]), _name(st["case"]), seed,
         _integer(st["logicalFrame"], 0, 209 if maze else 3), _real(st["doorOpen"], 0, 1),
         _integer(len(objects), 1, 64), _integer(len(lights), 0, 16),
         _integer(len(probes), 1, 256), _integer(len(a["pos"]), 1, 512))
    emit("CAMERA", _name(c["id"]), _vec(c["eye"]), _vec(c["target"]), _unit(c["up"]),
         _real(c["fovYDeg"], 10, 120), _real(c["near"], .01, 1), _real(c["far"], 2, 1000))
    boxes = dataset._SurfaceOBBs(st)
    forward = np.subtract(c["target"], c["eye"])
    distance = np.linalg.norm(forward)
    if (distance < .01 or np.linalg.norm(np.cross(forward, c["up"])) < .01 * distance
            or worlds.point_inside_any_obb(np.asarray(c["eye"]), objects, c["near"])):
        raise ValueError("Degenerate or obstructed camera")
    for o in objects:
        if o["type"] != "obb":
            raise ValueError("Only OBB geometry can be replayed")
        emit("OBB", _integer(o["id"], 1, 65535), _name(o["name"]), _name(o["role"]),
             _vec(o["center"]), _vec(o["size"], 1e-4, 64), _real(o["yawDeg"], -720, 720),
             _vec(o["albedo"], 0, 1))
    seen = set()
    for l in lights:
        lid, kind = l["id"], l["type"]
        if lid in seen or not re.fullmatch(r"L(?:[0-9]|1[0-5])", lid) or kind not in ("point", "spot"):
            raise ValueError(f"Invalid or duplicate lamp: {lid!r}, {kind!r}")
        seen.add(lid)
        inner, outer = l["innerAngleDeg"], l["outerAngleDeg"]
        ic, oc = math.cos(math.radians(inner)), math.cos(math.radians(outer))
        if (not (abs(ic - l["innerCos"]) <= 1e-12 and abs(oc - l["outerCos"]) <= 1e-12)
                or (kind == "spot" and (outer > 90 or ic - oc < 1e-5))
                or worlds.point_inside_any_obb(np.asarray(l["position"]), objects, .001)):
            raise ValueError(f"Invalid cone or obstructed light: {lid}")
        emit("LIGHT", lid, kind, _vec(l["position"]), _unit(l["axis"]), _vec(l["intensityRgb"], 0, 128),
             _real(l["softeningSq"], .02, 4), _real(inner, 0, 180), _real(outer, 0, 180))

    points = set()
    if a["area"].shape != (len(a["pos"]),):
        raise ValueError("Invalid anchor area count")
    for tag, (p, n, ids) in (("QUERY", snapshot.query_arrays()),
                             ("ANCHOR", (a["pos"], a["normal"], a["obj_id"]))):
        _surface_local(boxes, p, n, ids)
        for i, oid in enumerate(ids):
            if tuple(p[i]) in points:
                raise ValueError("Repeated scoring or propagation point")
            points.add(tuple(p[i]))
            extra = [_real(a["area"][i], 1e-8, 16384)] if tag == "ANCHOR" else []
            emit(tag, _integer(oid, 1, 65535), _vec(p[i]), _unit(n[i]), *extra)
    data = "".join(lines).encode("ascii")
    return f"MNRGI 1 {len(data)} {_fnv64(data):016x}\n".encode("ascii") + data


def decode_snapshot(data: bytes) -> Snapshot:
    """Read the exact replay inputs, without regenerating a world or invoking either sampler."""
    if not 0 < len(data) <= _MAX_BYTES:
        raise ValueError("Invalid snapshot size")
    header, _, payload = data.partition(b"\n")
    if header != f"MNRGI 1 {len(payload)} {_fnv64(payload):016x}".encode("ascii"):
        raise ValueError("Invalid snapshot version, length or checksum")
    lines = iter(payload.decode("ascii").split("\n"))

    def row(tag, count):
        line = next(lines, "")
        fields = line.split(" ")
        if len(line) > 1024 or len(fields) != count + 1 or fields[0] != tag:
            raise ValueError(f"Invalid or missing {tag} record")
        return fields[1:]

    def vec(fields, offset):
        return list(map(float, fields[offset:offset+3]))

    layout, case, seed, frame, door, no, nl, nq, na = row("STATE", 9)
    no, nl = _integer(int(no), 1, 64), _integer(int(nl), 0, 16)
    nq, na = _integer(int(nq), 1, 256), _integer(int(na), 1, 512)
    frame = _integer(int(frame), 0, 209)
    c = row("CAMERA", 13)
    camera = dict(id=c[0], eye=vec(c, 1), target=vec(c, 4), up=vec(c, 7),
                  fovYDeg=float(c[10]), near=float(c[11]), far=float(c[12]))
    st = dict(layoutVersion=layout, case=case, worldSeed=int(seed), logicalFrame=frame, doorOpen=float(door),
              previousLogicalFrame=frame, historyReset=True, timeSec=frame / 60, solver="none",
              camera=camera, objects=[], lights=[], probes=[])
    for _ in range(no):
        f = row("OBB", 13)
        center, size, yaw = vec(f, 3), vec(f, 6), float(f[9])
        model = build_box_model_matrix_np(center, size, yaw).tolist()
        st["objects"].append(dict(id=_integer(int(f[0]), 1, 65535), name=f[1], role=f[2], type="obb",
                                  center=center, size=size, yawDeg=yaw, albedo=vec(f, 10),
                                  model=model, prevModel=model))
    for _ in range(nl):
        f = row("LIGHT", 14)
        inner, outer = float(f[12]), float(f[13])
        st["lights"].append(dict(id=f[0], type=f[1], position=vec(f, 2), axis=vec(f, 5),
                                 intensityRgb=vec(f, 8), softeningSq=float(f[11]),
                                 innerAngleDeg=inner, outerAngleDeg=outer,
                                 innerCos=math.cos(math.radians(inner)), outerCos=math.cos(math.radians(outer))))
    for i in range(nq):
        f = row("QUERY", 7)
        st["probes"].append(_probe(i, int(f[0]), vec(f, 1), vec(f, 4)))
    rows = [row("ANCHOR", 8) for _ in range(na)]
    ids = np.asarray([_integer(int(f[0]), 1, 65535) for f in rows], dtype=np.int64)
    values = np.asarray([f[1:] for f in rows], dtype=np.float64)
    a = dict(obj_id=ids, pos=values[:, :3], normal=values[:, 3:6], area=values[:, 6])
    snap = Snapshot(st, a)
    # Reuse the writer's domain checks and reject alternate spellings and trailing records.
    if encode_snapshot(snap) != data:
        raise ValueError("Non-canonical snapshot or trailing bytes")
    boxes = dataset._SurfaceOBBs(st)
    a["albedo"] = boxes.albedo[boxes.ids.searchsorted(ids)]
    a["local_pos"], a["local_normal"] = _surface_local(boxes, a["pos"], a["normal"], ids)
    return snap


def load_snapshot(path: Path) -> Snapshot:
    with Path(path).open("rb") as stream:
        return decode_snapshot(stream.read(_MAX_BYTES + 1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export one non-blind DynamicGI lab pose")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--seed", type=int, help="Explicit train/val/test_id/test_ood seed, 10000..49999")
    source.add_argument("--state-json", type=Path, help="Canonical --lab-case maze state.json")
    parser.add_argument("--state", type=int, choices=range(4), help="Required with --seed")
    parser.add_argument("--light", help="Keep one stable lamp ID, or 'none' for a black control")
    parser.add_argument("--anchors", type=int, default=128)
    parser.add_argument("--queries", type=int, default=64)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (args.seed is None) != (args.state is None):
        parser.error("Use --seed and --state together, or --state-json alone")
    torch.set_num_threads(1)
    opts = dict(light=args.light, anchors=args.anchors, queries=args.queries)
    try:
        snap = (build_snapshot(args.seed, args.state, **opts) if args.seed is not None
                else build_maze_snapshot(args.state_json, **opts))
        write_bytes_atomic(args.out, encode_snapshot(snap))
    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
