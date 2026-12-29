"""CPU parity for MNRGIT01, without PT labels or world/receiver resampling.

    python -m python.gi_lab.transport_check --snapshot pose.mnrgi --dump transport.bin [--out report.json]

`fp64` starts at the snapshot. `replay` holds GPU discrete choices fixed to
isolate arithmetic errors. P2 means P1 + the second hop, not the second hop alone.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
import torch

from . import baselines, dataset, observations as obs, snapshot
from .geometry import LabObbScene
from .state import write_json_atomic


_CPU = torch.device("cpu")
_HEADER = struct.Struct("<8s10I2Q")
_CELLS, _N, _K, _D = 32 * 16 * 32, 144, 16, 16
_GAINS = np.array([[0.9559538501572163, 2.8621932682660773],
                   [0.9487107594564885, 2.0708223531307772]])
# FP64 vs GPU can cross a stratum or geometric boundary. Replay is pointwise:
# handle near-zero cosines with an absolute floor but never clip HDR values.
_LIMITS = {
    "fp64": {"rel_l2_or_max_abs": [0.02, 2e-6]},
    "replay": {"rtol": 3e-5, "atol": 2e-7},
    "linear": {"rtol": 1e-5, "atol": 0.0},
}


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _metric(actual, ref, gate="fp64"):
    x, y = np.asarray(actual, np.float64), np.asarray(ref, np.float64)
    _require(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(), "Invalid comparison")
    err = np.abs(x - y)
    peak = float(err.max(initial=0.))
    nx, ny = float(np.linalg.norm(x)), float(np.linalg.norm(y))
    rel = float(np.linalg.norm(err) / ny) if ny else (None if nx else 0.)
    if gate == "fp64":
        rtol, atol = _LIMITS[gate]["rel_l2_or_max_abs"]
        ok = peak <= atol or (rel is not None and rel <= rtol)
    else:
        ok = np.allclose(x, y, **_LIMITS[gate])
    return dict(max_abs=peak, rel_l2=rel, gpu_l2=nx, ref_l2=ny, gate=gate,
                passed=bool(ok and (ny == 0 or nx > 0)))


def _mismatch(actual, ref, limit=0.):
    _require(actual.shape == ref.shape, "Mismatched discrete array sizes")
    count = int(np.count_nonzero(actual != ref))
    return dict(mismatches=count, total=ref.size, max_fraction=limit, passed=count <= ref.size * limit)


def _failures(report, prefix=""):
    for name, item in report.items():
        if isinstance(item, dict):
            if item.get("passed") is False:
                yield prefix + name
            else:
                yield from _failures(item, prefix + name + ".")


def _lamp_size(rows, texels):
    return 1 + _K + 4 * _N + 11 * rows + texels // 64 + 3 * texels


def _load(snapshot_path, dump_path):
    with Path(snapshot_path).open("rb") as f:
        data = f.read(snapshot._MAX_BYTES + 1)
    snap = snapshot.decode_snapshot(data)
    key = int(data.partition(b"\n")[0].split()[-1], 16)
    st = snap.state
    counts = len(st["objects"]), len(st["lights"]), len(snap.anchors["pos"]), len(st["probes"])
    no, nl, na, nq = counts
    rows = na + nq
    texels = [6144 if l["type"] == "point" else 1024 for l in st["lights"]]
    ni = 4 + 5 * no + 4 * nl + 3 * rows + 256 * nl
    nw = _CELLS + (_D + 2) * rows + sum(_lamp_size(rows, t) for t in texels)
    # Bound allocation and every slice by the canonical snapshot, never by dump offsets.
    size = _HEADER.size + 16 * (ni + nw)
    with Path(dump_path).open("rb") as f:
        raw = f.read(size + 1)
    _require(len(raw) == size, f"Expected exactly {size} dump bytes")
    magic, version, mode, *fields, checksum = _HEADER.unpack_from(raw)
    _require((magic, version) == (b"MNRGIT01", 1) and mode in (1, 2), "Invalid dump magic/version/mode")
    _require(mode == 1 or na >= _D, "B3 requires at least 16 anchors")
    _require(fields == [*counts, ni, nw, st["worldSeed"], st["logicalFrame"], key],
             "Dump dimensions, frame or snapshot key mismatch")
    _require(checksum == snapshot._fnv64(raw[:56] + raw[64:]), "Dump checksum mismatch")
    words = np.frombuffer(raw, "<u4", offset=_HEADER.size).reshape(-1, 4)
    _require(np.array_equal(words[0], counts), "labIn count mismatch")
    # Grid bitsets and PCG seeds can legitimately encode NaN bit patterns.
    _require(np.isfinite(words[ni + _CELLS:].view("<f4")).all(), "Non-finite labWork value")
    return snap, key, mode, words[:ni], words[ni:], texels


def _f(words):
    return words.view("<f4").astype(np.float64)


def _inputs(inp, scene, proxy, receivers, anchors):
    p, n, ids = receivers
    na = len(anchors["area"])
    lb = 4 + scene.n_obj * 5
    rb = lb + 4 * len(scene.lights)
    boxes = inp[4:lb].reshape(-1, 5, 4)
    rows = inp[rb:rb + 3 * len(p)].reshape(-1, 3, 4)
    _require(np.array_equal(inp[3].view("<f4"), _GAINS.astype("<f4").ravel()), "Incorrect frozen gains")
    _require(np.array_equal(boxes[:, 0, 3], scene.ids) and np.array_equal(rows[:, 0, 3], ids),
             "Stable owner or row order mismatch")
    for name, words, expected in (
        ("position", rows[:, 0, :3], p), ("normal", rows[:, 1, :3], n),
        ("area", rows[:na, 1, 3], anchors["area"]), ("source albedo", rows[:na, 2, :3], anchors["albedo"]),
    ):
        _require(np.array_equal(words.view("<f4"), np.asarray(expected, "<f4")), f"Receiver {name} mismatch")
    c, s = np.abs(proxy.c.numpy()), np.abs(proxy.s.numpy())
    x, y, z = ((proxy.voxel_size + proxy.extent / proxy.STEPS) / 2).numpy()
    broad = proxy.half.numpy() + np.column_stack((x*c + z*s, np.full_like(c, y), x*s + z*c))
    for name, words, expected in (
        ("grid", inp[1:3, :3], torch.stack((proxy.bmin, proxy.voxel_size))),
        ("center", boxes[:, 0, :3], scene.centers), ("half", boxes[:, 1, :3], scene.half_sizes),
        ("albedo", boxes[:, 2, :3], scene.albedos), ("cos", boxes[:, 1, 3], proxy.c),
        ("sin", boxes[:, 2, 3], proxy.s), ("quantized half", boxes[:, 3, :3], proxy.half),
        ("broad half", boxes[:, 4, :3], broad),
    ):
        _require(np.allclose(_f(words), np.asarray(expected), rtol=1e-6, atol=1e-8), f"labIn {name} mismatch")
    _require(np.isfinite(inp[:lb].view("<f4")).all() and np.isfinite(inp[rb:].view("<f4")).all(),
             "Non-finite labIn value")
    return rows, inp[lb:rb].reshape(-1, 4, 4), rb + 3 * len(rows)


def _reference_rsm(scene, light):
    """Recover full texel IDs and weights (not retained by acquire_light_vpls)."""
    if light["type"] == "spot":
        axis = torch.tensor(light["axis"], dtype=torch.float64, device=_CPU)
        rays, omega = obs._spot_directions_and_solid_angles(axis / axis.norm(), light["outerAngleDeg"], 32, _CPU)
        t = (((rays * axis).sum(-1) - light["outerCos"]) / (light["innerCos"] - light["outerCos"])).clamp(0, 1)
        spot = t.square() * (3 - 2*t)
    else:
        rays, omega = obs._cubemap_directions_and_solid_angles(32, _CPU)
        spot = torch.ones_like(omega)
    origin = torch.tensor(light["position"], dtype=torch.float64, device=_CPU)
    hit, dist, p, n, rho, ids = scene.first_hit(origin.expand_as(rays), rays)
    cosine = -(n * rays).sum(-1)
    valid = hit & (cosine > 1e-3) & (spot > 1e-4) & (dist > .05)
    d2 = dist.square()
    area = d2 * omega / cosine.clamp_min(.15)
    flux = rho * ((spot * d2 * omega) / (math.pi * (d2 + light["softeningSq"])))[:, None]
    weight = flux.mean(-1).clamp_min(1e-12) * valid
    return tuple(x.numpy() for x in (omega[:1024], ids * valid, p, n, area, flux, weight))


def _samples(block, rows, texels, scene, light, lut, drift, replay):
    meta = block[0]
    reps = block[1:1 + _K]
    vb = 1 + _K
    fb = vb + 4 * _N
    v = block[vb:fb].reshape(_N, 4, 4)
    features = block[fb:fb + 11 * rows].reshape(rows, 11, 4)
    blocks = block[fb + 11 * rows:-3 * texels]
    tex = block[-3 * texels:].reshape(texels, 3, 4)
    ids = tex[:, 0, 3]
    area, flux, w = _f(tex[:, 1, 3]), _f(tex[:, 2, :3]), _f(tex[:, 2, 3])
    hit = ids != 0
    count = int(hit.sum())
    _require(np.isin(ids[hit], scene.ids.numpy()).all() and not tex[~hit].any(), "Invalid RSM hit/miss")
    _require(np.allclose(np.linalg.norm(_f(tex[hit, 1, :3]), axis=1), 1., rtol=1e-6), "Invalid RSM normal")
    _require((area[hit] > 0).all() and (flux >= 0).all() and
             np.allclose(w[hit], flux[hit].mean(-1).clip(1e-12), rtol=2e-6, atol=0), "Invalid RSM energy")
    expected = [count, _N if count else 0, _K if count else 0]
    _require(np.array_equal(meta[[0, 2, 3]], expected), "Invalid RSM/VPL/cluster counts")
    sums = w.reshape(-1, 64).sum(1)
    _require(np.array_equal(blocks[:, 1], hit.reshape(-1, 64).sum(1)) and not blocks[:, 3].any()
             and np.allclose(_f(blocks[:, [0, 2]]), np.column_stack((sums, sums.cumsum())), rtol=2e-6, atol=0)
             and blocks[-1, 2] == meta[1], "Incorrect block totals or inclusive CDF")

    omega, obj, p, n, a, b, weights = _reference_rsm(scene, light)
    _require(np.allclose(_f(lut).ravel(), omega, rtol=1e-6, atol=0), "Invalid solid-angle LUT")
    _require(bool(count) == bool(weights.any()), "Empty/nonempty RSM mismatch")
    common = hit & (ids == obj)
    drift.update(valid_texels=count, ref_valid_texels=int(np.count_nonzero(obj)), rsm_ids=_mismatch(ids, obj, .001),
                 rsm_position=_metric(_f(tex[common, 0, :3]), p[common]),
                 rsm_normal=_metric(_f(tex[common, 1, :3]), n[common]),
                 rsm_area=_metric(area[common], a[common]), rsm_flux=_metric(flux[common], b[common]),
                 total_flux=_metric(flux.sum(0), b[obj != 0].sum(0)))
    if not count:
        _require(not reps.any() and not v.any() and not features[:, :6].any() and not features[:, 8:].any(),
                 "Nonzero VPL state or energy for empty RSM")
        return features, v[:0], reps[:0, 0]

    chosen, cid = v[:, 2, 3], v[:, 3, 0]
    _require((chosen < texels).all() and hit[chosen].all() and (cid < _K).all()
             and (reps[:, 0] < _N).all() and not reps[:, 1:].any() and not v[:, 3, 1:].any(),
             "Invalid VPL, cluster or representative index")
    _require(np.array_equal(v[:, 0], tex[chosen, 0]) and np.array_equal(v[:, 1, :3], tex[chosen, 1, :3]),
             "Selected texel and VPL geometry differ")
    strata = (np.arange(_N) + obs.stratum_jitter(obs.light_stream_seed(light), _N)) / _N
    valid = np.flatnonzero(weights)
    cdf = np.cumsum(weights[valid] / weights.sum())
    cdf[-1] = 1.
    drift["selected_texels"] = _mismatch(chosen, valid[np.searchsorted(cdf, strata)], .01)
    # Bound FP32 CDF rounding on the *dumped* weights; do not excuse a shifted stream.
    prefix = np.r_[0., w.cumsum()] / w.sum()
    _require(((prefix[chosen] - 2e-6 <= strata) & (strata <= prefix[chosen + 1] + 2e-6)).all(),
             "Selected texel outside its PCG stratum")
    inv_np = w.sum() / (_N * w[chosen])
    replay["B_unit"] = _metric(_f(v[:, 2, :3]), flux[chosen] * inv_np[:, None], "linear")
    replay["area"] = _metric(_f(v[:, 1, 3]), (area[chosen] * inv_np).clip(1e-3, 1.5), "linear")
    _require((_f(v[:, 1, 3]) > 0).all() and (_f(v[:, 2, :3]) >= 0).all(), "Invalid VPL energy")
    return features, v, reps[:, 0]


def _replay_features(rows, lamp, v, bits):
    """Integrate actual GPU VPLs using GPU cluster IDs and the recorded mask."""
    p, n = _f(rows[:, 0, :3]), _f(rows[:, 1, :3])
    f = np.zeros((len(rows), 32))
    to_light = _f(lamp[0, :3]) - p
    dist = np.linalg.norm(to_light, axis=1).clip(1e-6)
    f[:, 24:27], f[:, 27], f[:, 28] = n, np.log1p(dist), (n * to_light).sum(1) / dist
    if not len(v):
        return f
    delta = _f(v[:, 0, :3]) - p[:, None, :]
    r2 = (delta * delta).sum(-1)
    r = np.sqrt(r2.clip(1e-8))
    a = ((delta * n[:, None, :]).sum(-1) / r).clip(0)
    b = (-(delta * _f(v[:, 1, :3])).sum(-1) / r).clip(0)
    h = (r > .02) / (math.pi * r2 + _f(v[:, 1, 3]))
    vis = bits[:, v[:, 3, 0]]
    energy = _f(v[:, 2, :3])
    for i, weight in enumerate((a*b*vis, a*b, a*vis, b*vis, vis, 1, a*b*vis*(r/4).clip(max=1))):
        f[:, 3*i:3*i+3] = (h * weight) @ energy
    f[:, 21:24] = energy.sum(0)
    f[:, 29] = ((r > .02) & (a > 1e-4) & (b > 1e-4)).mean(1)
    f[:, 30], f[:, 31] = _K / _N, bits.mean(1)
    return f


def _features(scene, proxy, receivers, light, rows, lamp, samples, na, drift, replay):
    records, v, reps = samples
    mask = records[:, 8, 0]
    _require((mask < 1 << _K).all() and not records[:, 8, 1:].any(), "Invalid visibility mask")
    bits = ((mask[:, None] >> np.arange(_K)) & 1).astype(bool)
    actual = _f(records[:, :8]).reshape(len(rows), 32)
    _require((actual[:, :24] >= 0).all(), "Negative H feature")
    pool = obs.acquire_light_vpls(scene, light, _N)
    cpu, _, _ = obs.extract_per_light_features(scene, light, pool, *receivers, _K, "proxy", proxy)
    cid, idx = obs.cluster_vpls_deterministic(pool["pos"], pool["normal"], _K)
    drift["B_unit"] = _metric(_f(v[:, 2, :3]), pool["B_unit"].numpy())
    drift["area"] = _metric(_f(v[:, 1, 3]), pool["area"].numpy())
    drift["cluster_ids"] = _mismatch(v[:, 3, 0], cid.numpy(), .02)
    drift["representatives"] = _mismatch(reps, idx.numpy(), 1/_K)
    if len(v):
        p, n, ids = (x.repeat_interleave(_K, 0) for x in receivers)
        vis = proxy.segment_visible(p, pool["pos"][idx].repeat(len(rows), 1),
                                    n, pool["normal"][idx].repeat(len(rows), 1),
                                    ids, pool["obj_id"][idx].repeat(len(rows)))
        drift["visibility_bits"] = _mismatch(bits, vis.numpy().reshape(bits.shape), .01)
        # Match FP32 subtraction/rounding before the integer medoid calculation.
        c, r = obs.cluster_vpls_deterministic(*(torch.from_numpy(v[:, i, :3].view("<f4").copy())
                                               for i in (0, 1)), _K)
        replay["cluster_ids"] = _mismatch(v[:, 3, 0], c.numpy())
        replay["representatives"] = _mismatch(reps, r.numpy())
    for report, ref, gate in ((drift, cpu.numpy(), "fp64"),
                              (replay, _replay_features(rows, lamp, v, bits), "replay")):
        for i in range(8):
            rgb = slice(i*3, i*3 + 3)
            report[f"H{i}"] = _metric(actual[:, rgb], ref[:, rgb], gate)
        report["H0_queries"] = _metric(actual[na:, :3], ref[na:, :3], gate)
        report["descriptors"] = _metric(actual[:, 24:], ref[:, 24:], gate)
    return cpu.numpy()[:, :3], actual[:, :3], records[:, 9:]


def _graph(work, scene, proxy, receivers, anchors, drift):
    rows, na = len(receivers[0]), len(anchors["area"])
    edges = work[_CELLS:_CELLS + rows * _D].reshape(rows, _D, 4)
    j, mass, visible = edges[:, :, 0], _f(edges[:, :, 1]), edges[:, :, 2]
    _require((j < na).all() and (visible <= 1).all() and (mass >= 0).all() and not edges[:, :, 3].any()
             and not visible[mass == 0].any() and (mass == mass[:, :1]).all(), "Invalid B3 edge")
    graph = dataset.compute_anchor_coupling(scene, proxy, *receivers, anchors, _D)
    drift["graph"] = dict(neighbor=_mismatch(j, graph["neighbor"], .002),
                          mass=_metric(mass, graph["mass"]), visible=_mismatch(visible, graph["vis_proxy"], .002))
    return graph, dict(neighbor=j, mass=mass, vis_proxy=visible)


def _propagate(graph, albedo, h0):
    # M5 returns sinks only. Append all rows as sinks after the original anchor
    # receivers, so we check both anchor and query P without making queries sources.
    na = len(albedo)
    packed = {key: np.concatenate((graph[key][:na], graph[key]))[None]
              for key in ("neighbor", "mass", "vis_proxy")}
    packed.update(h0_E4=h0[None, :na], anchor_albedo=albedo[None], n_lights=np.array([1]))
    return np.stack([baselines.propagate_b3_per_light(packed, "E4", "vis_proxy", hops)
                     for hops in (1, 2)], axis=1)


def _compare(snap, key, mode, inp, work, texels):
    st, anchors = snap
    na = len(anchors["area"])
    scene, proxy = LabObbScene(st, _CPU), obs.CoarseVoxelProxy(st, _CPU)
    receivers = tuple(torch.from_numpy(np.concatenate((anchors[k], q)))
                      for k, q in zip(("pos", "normal", "obj_id"), snap.query_arrays()))
    rows, lamps, lut = _inputs(inp, scene, proxy, receivers, anchors)
    nr = len(rows)
    grid = work[:_CELLS, 0].astype(np.uint64) | (work[:_CELLS, 1].astype(np.uint64) << 32)
    _require(not (grid >> scene.n_obj).any() and not work[:_CELLS, 2:].any(), "Invalid proxy bitset")
    fp64 = dict(grid=_mismatch(grid, proxy.grid.numpy().ravel().view(np.uint64), .002), lights={})
    replay = dict(lights={})
    base = _CELLS + (_D + 2) * nr
    final = work[base - 2 * nr:base].reshape(nr, 2, 4)
    _require(not final[:, :, 3].any() and (_f(final[:, :, :3]) >= 0).all(), "Invalid calibrated G")
    _require(len(lamps) or not final.any(), "Nonzero G with no lights")
    if mode == 1:
        _require(not work[_CELLS:base].any(), "Nonzero inputs-only graph or G")
    else:
        cpu_graph, gpu_graph = _graph(work, scene, proxy, receivers, anchors, fp64)
    totals = np.zeros((3, nr, 2, 3))  # independent FP64, replay from H0, linear blend from dumped P
    for light, lamp, nt in zip(scene.lights, lamps, texels):
        lid = light["id"]
        tan = math.tan(math.radians(min(light["outerAngleDeg"] + 2., 82.))) if nt == 1024 else 0.
        _require(lamp[0, 3] == obs.light_stream_seed(light) and np.array_equal(lamp[3, 2:], [lut, base])
                 and np.allclose(_f(lamp[0, :3]), light["position"], rtol=1e-6, atol=1e-8)
                 and np.allclose(_f(lamp[1]), [*light["axis"], light["softeningSq"]], rtol=1e-6, atol=1e-8)
                 and np.allclose(_f(lamp[2]), [*light["intensityRgb"], light["innerCos"]], rtol=1e-6, atol=1e-8)
                 and np.allclose(_f(lamp[3, :2]), [light["outerCos"], tan], rtol=1e-6, atol=1e-8),
                 f"{lid}: incorrect light, stream or block offset")
        drift = fp64["lights"][lid] = {}
        local = replay["lights"][lid] = {}
        end = base + _lamp_size(nr, nt)
        try:
            samples = _samples(work[base:end], nr, nt, scene, light, inp[lut:lut+256], drift, local)
            h_cpu, h_gpu, propagation = _features(scene, proxy, receivers, light, rows, lamp, samples, na, drift, local)
        except ValueError as exc:
            raise ValueError(f"{lid}: {exc}") from exc
        base, lut = end, lut + 256
        if mode == 1:
            _require(not propagation.any(), f"{lid}: nonzero inputs-only propagation")
            continue
        prop = _f(propagation[:, :, :3])
        _require((prop >= 0).all() and not propagation[:, :, 3].any(), f"{lid}: invalid P")
        p_cpu = _propagate(cpu_graph, anchors["albedo"], h_cpu)
        p_gpu = _propagate(gpu_graph, _f(rows[:na, 2, :3]), h_gpu)
        for i, (h, p) in enumerate(((h_cpu, p_cpu), (h_gpu, p_gpu), (h_gpu, prop))):
            intensity = light["intensityRgb"] if i == 0 else _f(lamp[2, :3])
            totals[i] += intensity * (h[:, None] * _GAINS[:, :1] + p * _GAINS[:, 1:])
        for i, name in enumerate(("P1", "P2")):
            drift[name] = _metric(prop[:, i], p_cpu[:, i])
            drift[name + "_queries"] = _metric(prop[na:, i], p_cpu[na:, i])
            local[name] = _metric(prop[:, i], p_gpu[:, i], "linear")
    if mode == 2:
        for i, name in enumerate(("G_P1", "G_P2")):
            g = _f(final[:, i, :3])
            fp64[name] = _metric(g, totals[0, :, i])
            fp64[name + "_queries"] = _metric(g[na:], totals[0, na:, i])
            replay[name] = _metric(g, totals[1, :, i], "linear")
            replay[name + "_blend"] = _metric(g, totals[2, :, i], "linear")
    result = dict(mode="inputs" if mode == 1 else "b3", snapshot_key=f"{key:016x}", world_seed=st["worldSeed"],
                  logical_frame=st["logicalFrame"], anchors=na, queries=nr-na, lights=len(lamps),
                  thresholds=_LIMITS, gains=_GAINS.tolist(), fp64=fp64, replay=replay)
    failures = list(_failures(result))
    return dict(result, passed=not failures, failures=failures)


@torch.no_grad()
def check(snapshot_path, dump_path) -> dict:
    """Return a JSON-safe report; contract errors and numerical failures both fail closed."""
    try:
        with np.errstate(invalid="raise", over="raise", divide="raise"):
            return _compare(*_load(snapshot_path, dump_path))
    except (OSError, ArithmeticError, ValueError, RuntimeError) as exc:
        return dict(passed=False, failures=[f"contract: {exc}"])


def main() -> int:
    parser = argparse.ArgumentParser(description="Check GPU E4/B3 against the M5.5 CPU reference")
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--dump", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out:
        inputs = (args.snapshot.resolve(), args.dump.resolve())
        if args.out.resolve() in inputs or args.out.with_suffix(args.out.suffix + ".tmp").resolve() in inputs:
            parser.error("--out must not overwrite an input")
    torch.set_num_threads(1)
    report = check(args.snapshot, args.dump)
    if args.out:
        try:
            write_json_atomic(args.out, report)
        except OSError as exc:
            parser.error(str(exc))
        print("PASS" if report["passed"] else "FAIL: " + ", ".join(report["failures"]))
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
