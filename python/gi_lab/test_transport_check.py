"""In-memory CPU fixtures: python -B -m unittest python.gi_lab.test_transport_check"""

import io
import json
import math
import struct
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import dataset, observations as obs, snapshot, transport_check as tc
from .geometry import LabObbScene


def _fixture(mode, light=None, *, empty_frustum=False):
    """Pack M5 outputs, including a point and a spot. No renderer or filesystem."""
    cpu = torch.device("cpu")
    snap = snapshot.build_snapshot(40002, 1, light=light, anchors=32, queries=16)
    st, a = snap
    a["area"][0] *= .75  # impossible to match by silently re-sampling anchors
    if empty_frustum:
        st["lights"][0].update(position=[40., 1., 0.], axis=[1., 0., 0.])
    scene, proxy = LabObbScene(st, cpu), obs.CoarseVoxelProxy(st, cpu)
    p, n, ids = (torch.from_numpy(np.concatenate((a[k], q))) for k, q in
                 zip(("pos", "normal", "obj_id"), snap.query_arrays()))
    no, nl, na, nr = scene.n_obj, len(scene.lights), len(a["area"]), len(p)
    lb, rb = 4 + 5*no, 4 + 5*no + 4*nl
    lut = rb + 3*nr
    inp = np.zeros((lut + 256*nl, 4), "<u4")
    f = inp.view("<f4")
    inp[0] = (no, nl, na, nr-na)
    f[1, :3], f[2, :3], f[3] = proxy.bmin, proxy.voxel_size, tc._GAINS.ravel()
    for i in range(no):
        b = 4 + 5*i
        f[b, :3], inp[b, 3] = scene.centers[i], int(scene.ids[i])
        f[b+1], f[b+2] = [*scene.half_sizes[i], proxy.c[i]], [*scene.albedos[i], proxy.s[i]]
        c, s = abs(float(proxy.c[i])), abs(float(proxy.s[i]))
        rot = np.array([[c, 0, s], [0, 1, 0], [s, 0, c]])
        f[b+3, :3] = proxy.half[i]
        f[b+4, :3] = proxy.half[i].numpy() + rot @ ((proxy.voxel_size + proxy.extent / 32) / 2).numpy()
    f[rb:lut:3, :3], inp[rb:lut:3, 3], f[rb+1:lut:3, :3] = p, ids, n
    f[rb+1:rb+3*na:3, 3], f[rb+2:rb+3*na:3, :3] = a["area"], a["albedo"]
    work = np.zeros((16384 + 18*nr, 4), "<u4")
    work[:16384, :2] = proxy.grid.numpy().ravel().view("<u4").reshape(-1, 2)
    final = work[-2*nr:].view("<f4").reshape(nr, 2, 4)
    if mode == 2:
        graph = dataset.compute_anchor_coupling(scene, proxy, p, n, ids, a, 16)
        edges = work[16384:-2*nr].reshape(nr, 16, 4)
        edges[:, :, 0], edges.view("<f4")[:, :, 1], edges[:, :, 2] = (
            graph["neighbor"], graph["mass"], graph["vis_proxy"])
        # Independent dense operator: repeated samples add before row capping.
        matrix = np.zeros((nr, na))
        np.add.at(matrix, (np.arange(nr)[:, None], graph["neighbor"]), graph["mass"] * graph["vis_proxy"])
        matrix /= np.maximum(matrix.sum(1, keepdims=True) / .96, 1.)
    chunks = [work]
    for i, lamp in enumerate(scene.lights):
        b = lb + 4*i
        f[b, :3], inp[b, 3] = lamp["position"], obs.light_stream_seed(lamp)
        f[b+1] = [*lamp["axis"], lamp["softeningSq"]]
        f[b+2] = [*lamp["intensityRgb"], lamp["innerCos"]]
        f[b+3, 0] = lamp["outerCos"]
        if lamp["type"] == "spot":
            f[b+3, 1] = math.tan(math.radians(lamp["outerAngleDeg"] + 2))
        inp[b+3, 2:] = lut, sum(map(len, chunks))
        omega, obj, pos, nrm, area, flux, w = tc._reference_rsm(scene, lamp)
        f[lut:lut+256] = omega.reshape(-1, 4)
        lut += 256
        hit = obj > 0
        tex = np.zeros((len(obj), 3, 4), "<u4")
        t = tex.view("<f4")
        t[hit, 0, :3], tex[hit, 0, 3], t[hit, 1, :3], t[hit, 1, 3] = pos[hit], obj[hit], nrm[hit], area[hit]
        t[hit, 2, :3], t[:, 2, 3] = flux[hit], w
        blocks = np.zeros((len(w)//64, 4), "<u4")
        blocks[:, 1] = hit.reshape(-1, 64).sum(1)
        sums = w.reshape(-1, 64).sum(1)
        blocks.view("<f4")[:, 0], blocks.view("<f4")[:, 2] = sums, sums.cumsum()
        pool = obs.acquire_light_vpls(scene, lamp, 144)
        cluster, rep = obs.cluster_vpls_deterministic(pool["pos"], pool["normal"], 16)
        header = np.zeros((17, 4), "<u4")
        vpl = np.zeros((144, 4, 4), "<u4")
        if hit.any():
            header[0], header[1:, 0] = [hit.sum(), blocks[-1, 2], 144, 16], rep
            targets = (np.arange(144) + obs.stratum_jitter(int(inp[b, 3]), 144)) * w.sum()/144
            sel = np.searchsorted(w.cumsum(), targets)
            vpl[:, :2], vpl[:, 2, 3], vpl[:, 3, 0] = tex[sel, :2], sel, cluster
            vpl.view("<f4")[:, 1, 3], vpl.view("<f4")[:, 2, :3] = pool["area"], pool["B_unit"]
        records = np.zeros((nr, 11, 4), "<u4")
        h, h0, _ = obs.extract_per_light_features(scene, lamp, pool, p, n, ids, 16, "proxy", proxy)
        records.view("<f4")[:, :8] = h.numpy().reshape(nr, 8, 4)
        for k, j in enumerate(rep):
            vis = proxy.segment_visible(p, pool["pos"][j], n, pool["normal"][j], ids, pool["obj_id"][j].expand(nr))
            records[:, 8, 0] |= vis.numpy().astype("<u4") << k
        if mode == 2:
            first = matrix @ (a["albedo"] * h0.numpy()[:na])
            both = first + matrix @ (a["albedo"] * first[:na])
            for k, bounce in enumerate((first, both)):
                records.view("<f4")[:, 9+k, :3] = bounce
                g0, gp = tc._GAINS[k]
                final[:, k, :3] += (g0 * h0.numpy() + gp * bounce) * lamp["intensityRgb"]
        chunks.extend([header, vpl.reshape(-1, 4), records.reshape(-1, 4), blocks, tex.reshape(-1, 4)])
    return snapshot.encode_snapshot(snap), inp, np.concatenate(chunks)


def _pack(data, inp, work, mode=2, key=None):
    if key is None:
        key = int(data.split(b"\n", 1)[0].split()[-1], 16)
    before = struct.pack("<8s10IQ", b"MNRGIT01", 1, mode, *inp[0], len(inp), len(work), 40002, 1, key)
    body = inp.tobytes() + work.tobytes()
    return before + struct.pack("<Q", snapshot._fnv64(before + body)) + body


def _check(data, raw):
    with patch.object(Path, "open", side_effect=[io.BytesIO(data), io.BytesIO(raw)]):
        report = tc.check("pose.mnrgi", "dump.bin")
    json.dumps(report, allow_nan=False)
    return report


class TransportCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.lit = _fixture(2)
        cls.black = _fixture(2, light="none")

    def test_fp64_and_independent_replay(self):
        report = _check(self.lit[0], _pack(*self.lit))
        self.assertTrue(report["passed"], report["failures"])
        self.assertGreater(report["fp64"]["G_P2_queries"]["ref_l2"], 0)
        self.assertEqual(set(report["replay"]["lights"]), {"L0", "L1"})
        self.assertGreater(report["replay"]["lights"]["L1"]["H7"]["gpu_l2"], 0)

    def test_inputs_and_zero_lamps(self):
        data, inp, work = _fixture(1, "L1")
        self.assertTrue(_check(data, _pack(data, inp, work, 1))["passed"])
        work[16384, 0] = 1
        self.assertFalse(_check(data, _pack(data, inp, work, 1))["passed"])
        data, inp, work = self.black
        self.assertTrue(_check(data, _pack(*self.black))["passed"])
        leak = work.copy()
        leak[-1, 1] = 1  # even the smallest positive FP32 value is a leak
        self.assertFalse(_check(data, _pack(data, inp, leak))["passed"])

    def test_empty_frustum_retains_descriptors(self):
        case = _fixture(2, "L1", empty_frustum=True)
        report = _check(case[0], _pack(*case))
        self.assertTrue(report["passed"], report["failures"])
        light = report["replay"]["lights"]["L1"]
        self.assertEqual(light["H7"]["gpu_l2"], 0)
        self.assertGreater(light["descriptors"]["gpu_l2"], 0)

    def test_truncation_checksum_key_and_rechecksummed_faults(self):
        data, inp, work = self.black
        raw = _pack(*self.black)
        for bad in (raw[:-1], raw + b"x", raw[:-1] + b"x", _pack(*self.black, key=0), _pack(*self.black, mode=3)):
            self.assertFalse(_check(data, bad)["passed"])
        for offset, field, value in ((16384, 0, 32), (16384, 2, 2), (-1, 2, 0x7fc00000)):
            bad = work.copy()
            bad[offset, field] = value
            self.assertFalse(_check(data, _pack(data, inp, bad))["passed"])

    def test_rechecksummed_gains_offsets_and_vpl_indices(self):
        data, inp, work = self.lit
        lamp = 4 + 5*int(inp[0, 0])
        for row, channel in ((3, 0), (lamp+3, 2), (lamp+3, 3)):
            bad = inp.copy()
            bad[row, channel] ^= 1
            self.assertFalse(_check(data, _pack(data, bad, work))["passed"])
        first = int(inp[lamp+3, 3]) + 17
        for offset, field, value in ((2, 3, 6144), (3, 0, 16), (144*4+8, 0, 65536)):
            bad = work.copy()
            bad[first+offset, field] = value
            self.assertFalse(_check(data, _pack(data, inp, bad))["passed"])

    def test_nonzero_energy_and_stage_isolation(self):
        data, inp, work = self.lit
        g = 16384 + 16*48
        features = g + 2*48 + 17 + 144*4
        end = features + 11*48
        for indices, failure in ((slice(g, g+2*48), "replay.G_P2_blend"),
                                 (slice(features, end, 11), "replay.lights.L0.H0"),
                                 (slice(features+10, end, 11), "replay.lights.L0.P2")):
            bad = work.copy()
            bad[indices] = 0
            self.assertIn(failure, _check(data, _pack(data, inp, bad))["failures"])
        self.assertFalse(tc._metric([0.], [1e-12])["passed"])
        self.assertTrue(tc._metric([1000.001], [1000.], "linear")["passed"])
