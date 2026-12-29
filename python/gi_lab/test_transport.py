"""CPU transport regressions: python -B -m unittest python.gi_lab.test_transport"""

import unittest

import numpy as np
import torch

from .baselines import fit_b2_scalar_gain, fit_b3_gains, propagate_b3_per_light
from .dataset import compute_anchor_coupling, observe_state, pack_graphs
from .geometry import LabObbScene
from .observations import (
    CoarseVoxelProxy, cluster_vpls_deterministic, exact_segments, light_stream_seed, stratum_jitter,
)
from .worlds import _make_obb_cs, _make_point_light


CPU = torch.device("cpu")
GRID = (8, 8, 8)


def _box(oid, center, size, yaw=0):
    return _make_obb_cs(oid, "test", "wall", center, size, (.5, .5, .5), yaw)


def _walls(*extra):
    return {"objects": [_box(11, (-.05, 0, 0), (.1, 4, 4)),
                        _box(37, (1.05, 0, 0), (.1, 4, 4)), *extra]}


class TransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_only_outward_owner_is_exempt_at_either_end(self):
        # The 2 mm plate contains the offset endpoint of ray 2. Ray 3 crosses its own wall.
        st = _walls(_box(93, (.001, 0, .5), (.002, 1, .4)))
        scene, proxy = LabObbScene(st, CPU), CoarseVoxelProxy(st, CPU, GRID)
        p = torch.tensor([[0, 0, -.5], [0, 0, .5], [-.1, 0, -.5]], dtype=torch.float64)
        q = p.clone()
        q[:, 0] = 1
        x = scene.axes[0].expand_as(p)
        left = (p, x * torch.tensor([[1], [1], [-1]]), torch.full((3,), 11))
        right = (q, -x, torch.full((3,), 37))
        self.assertFalse(proxy.segment_visible(p, q)[0])  # rounded boxes intrude
        for (a, na, ia), (b, nb, ib) in ((left, right), (right, left)):
            self.assertEqual(exact_segments(scene, a, b, na, nb).tolist(), [True, False, False])
            self.assertEqual(proxy.segment_visible(a, b, na, nb, ia, ib).tolist(), [True, False, False])

    def test_rotated_edge_and_signed_mask_bit_63(self):
        # Keep both ends inside the grid: the outside fallback bypasses the mask.
        boxes = [_box(i + 1, (0, 2 + .02 * i, 0), (4, .01, 4)) for i in range(63)]
        boxes.append(_box(99, (0, 0, 0), (.02, 1, 2), 45))
        st = {"objects": boxes}
        scene, proxy = LabObbScene(st, CPU), CoarseVoxelProxy(st, CPU, GRID)
        mid = torch.tensor([[0], [.999], [1.12]], dtype=torch.float64) * torch.tensor([1, 0, 1])
        axis = torch.tensor([1, 0, -1])
        p, q = (mid - axis) / np.sqrt(2), (mid + axis) / np.sqrt(2)
        zero = torch.zeros_like(p)
        self.assertEqual(exact_segments(scene, p, q, zero, zero).tolist(), [False, False, True])
        self.assertEqual(proxy.segment_visible(p, q).tolist(), [False, False, True])
        self.assertRaises(ValueError, CoarseVoxelProxy, {"objects": boxes + [dict(boxes[0], id=100)]}, CPU)

    def test_pcg_wraparound(self):
        self.assertEqual(light_stream_seed({"id": "L7"}), 0xA5A8B7F9)
        self.assertRaises(ValueError, light_stream_seed, {"id": ""})
        np.testing.assert_array_equal(stratum_jitter(0xFFFFFFFE, 6) * 2**24,
                                      [0x807A86, 0xE62A49, 0x07BB2F, 0xA8BEEA, 0x7A7ECC, 0x7F0EF6])

    def test_cluster_ties_normals_and_fp32_roundtrip(self):
        x = torch.tensor([.1, .3, .5, 2.1, 2.3, .1], dtype=torch.float64)
        p = x[:, None] * torch.tensor([1, 0, 0])
        n = torch.tensor([[0, .6, .8]] * len(p), dtype=p.dtype)
        n[-1] *= -1
        for pos, normal in ((p, n), (p.float().double(), n.float().double())):
            cid, rep = cluster_vpls_deterministic(pos, normal, 3)
            self.assertEqual(cid.tolist(), [0, 0, 0, 2, 2, 1])
            self.assertEqual(rep.tolist(), [1, 5, 3])  # centroid, opposite normal, first tied member
        cid, rep = cluster_vpls_deterministic(p[:1].expand_as(p), n[:1].expand_as(n), 3)
        self.assertEqual((cid.tolist(), rep.tolist()), ([0] * 6, [0] * 3))

    def test_split_area_dense_and_sparse_before_visibility(self):
        st = _walls(_box(93, (.5, 0, .5), (.1, 1, .1)))
        scene, proxy = LabObbScene(st, CPU), CoarseVoxelProxy(st, CPU, GRID)
        # Two patches of 9π/8 m² at r²=2, cos²=1/2: .25 each. Only blue is blocked.
        for copies, degree in ((1, 0), (3, 0), (3, 2)):
            with self.subTest(copies=copies, degree=degree):
                p = torch.tensor([[1, 0, -1]] * copies + [[1, 0, 1], [0, 0, 0]], dtype=torch.float64)
                n = -scene.axes[0].repeat(len(p), 1)
                n[-1] *= -1
                ids = torch.tensor([37] * (copies + 1) + [11])
                anchors = dict(pos=p[:-1].numpy(), normal=n[:-1].numpy(), obj_id=ids[:-1].numpy(),
                               area=np.array([1 / copies] * copies + [1]) * (9 * np.pi / 8),
                               albedo=np.full((copies + 1, 3), .5))
                g = compute_anchor_coupling(scene, proxy, p, n, ids, anchors, degree)
                self.assertEqual(g["neighbor"].shape, (len(p), degree or copies + 1))
                self.assertAlmostEqual(g["mass"][-1].sum(), .5)
                np.testing.assert_array_equal(g["vis_exact"], g["vis_proxy"])
                g.update(n_lights=1, h0_E4=np.array([[[2., 0, 0]] * copies + [[0, 0, 2]]]))
                result = propagate_b3_per_light(pack_graphs([g]), "E4", "vis_proxy", 1)
                np.testing.assert_allclose(result, [[.25, 0, 0]])

    def test_query_sinks_and_light_streams(self):
        lamp = _make_point_light("L7", (.4, .2, 0), (1, 2, 3))
        lights = [lamp, dict(lamp, id="L2"), dict(lamp, id="L3", position=[-.05, 0, 0])]
        points = np.array([[0, 0, -.4], [0, .8, .5], [0, -.3, .25]])

        def score(order, lamps):
            st = dict(_walls(), lights=lamps)
            f, g, _ = observe_state(st, LabObbScene(st, CPU), points[order],
                                    np.tile([1., 0, 0], (len(order), 1)), np.full(len(order), 11),
                                    ["E4"], anchor_count=24, neighbors=4, rsm_res=8, voxel_dims=GRID)
            prop = propagate_b3_per_light(pack_graphs([g]), "E4", "vis_proxy", 2)
            return g["h0_E4"], f["E4"].reshape(3, -1, 32), prop.reshape(3, -1, 3)

        h, f, p = score([0, 1, 2], lights)
        self.assertFalse(np.array_equal(h[0], h[1]))  # colocated but distinct IDs
        self.assertGreater(p[:2].min(), 0)
        np.testing.assert_array_equal(f[2, :, :24], 0)  # embedded light: no VPLs
        np.testing.assert_array_equal(p[2], 0)
        for order in ([2, 0], [1, 2, 0, 1]):
            hh, ff, pp = score(order, [dict(light, intensityRgb=[0] * 3) for light in lights[::-1]])
            np.testing.assert_array_equal(hh, h[::-1])
            np.testing.assert_array_equal(ff, f[::-1, order])
            np.testing.assert_array_equal(pp, p[::-1, order])

    def test_two_hops_visibility_row_cap_and_invalid_source(self):
        # A -> Q0 (capped), A -> B -> Q1 (proxy blocks A -> B).
        g = pack_graphs([dict(
            n_lights=1, h0_E4=np.array([[[4., 8, 16], [0, 0, 0]]]),
            anchor_albedo=np.array([[.5, .25, .125], [.25, .5, 1.]]),
            neighbor=np.array([[1], [0], [0], [1]]), mass=np.array([[0], [.5], [2], [.5]]),
            vis_exact=np.ones((4, 1), bool), vis_proxy=np.array([[1], [0], [1], [1]], bool),
        )])
        for key, hops, q1 in (("vis_exact", 1, [0] * 3), ("vis_proxy", 2, [0] * 3),
                              ("vis_exact", 2, [.125, .25, .5])):
            np.testing.assert_allclose(propagate_b3_per_light(g, "E4", key, hops), [[1.92] * 3, q1])
        g["neighbor"][0, 1, 0] = 2  # query fed back into the graph
        self.assertRaises(ValueError, propagate_b3_per_light, g, "E4", "vis_exact", 2)

    def test_nnls_active_axes_and_black_energy(self):
        d = dict(feat_E4=np.zeros((1, 32)), l_q_row_idx=np.array([0]), l_intensity=np.ones((1, 3)),
                 q_Gtot_A=np.zeros((1, 3)))
        d["feat_E4"][0, :3] = [1, 1, 0]
        prop = np.array([[1., 0, 1]])
        # Correlated columns: clipping the unconstrained solution gives 4/3 instead of 1.
        for target, expected in (([0, 0, 0], [0, 0]), ([0, 2, 0], [1, 0]),
                                 ([0, 0, 2], [0, 1]), ([5, 2, 3], [2, 3])):
            d["q_Gtot_B"] = 2 * np.array([target])
            fit = fit_b3_gains(d, "E4", prop)
            np.testing.assert_allclose([fit["h0_scale"], fit["prop_scale"]], expected)
        d.update(q_G2p_A=np.zeros((1, 3)), q_G2p_B=np.array([[6., 4, 2]]))
        self.assertEqual(fit_b3_gains(d, "E4", prop, "g2plus"), {"h0_scale": 0, "prop_scale": 2})
        d["l_intensity"].fill(0)
        self.assertEqual(fit_b2_scalar_gain(d, "E4"), 0)
        self.assertEqual(fit_b3_gains(d, "E4", prop), {"h0_scale": 0, "prop_scale": 0})
