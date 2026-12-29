"""CPU regressions: python -B -m unittest python.gi_lab.test_invariance"""

import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import baselines, dataset, models
from .invariance import run_e6
from .worlds import point_signed_dist_obb


@torch.no_grad()
def _checkpoint(width):
    """Exact test networks: N1 = H0, N3 = H0 + P1."""
    net = models.SignedResidualMLP(width)
    for param in net.parameters():
        param.zero_()
    if width == 35:
        net.fc1.weight[:3, 32:] = torch.eye(3)
        net.fc2.weight[:3, :3] = torch.eye(3)
        net.fc3.weight[:, :3] = torch.eye(3)
    return dict(in_dim=width, mu=np.zeros(width, np.float32), sd=np.ones(width, np.float32),
                state_dict=net.state_dict(), target_mode="total")


class InvarianceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.ckpts = {"N1": _checkpoint(32), "N3": _checkpoint(35)}

    def test_collision_decile_includes_all_exact_cross_state_ties(self):
        # >25 rows triggers torch.cdist's cancellation-prone GEMM default.
        rng = np.random.default_rng(53)
        x = rng.normal(size=(128, 32))
        x[64:96] = x[:32]
        x[96:] = x[32:64] + 1e-9  # close but not identical
        ref = rng.random((128, 3))
        w = np.zeros(128, dtype=int)
        s = np.repeat([0, 1], 64)
        actual = dataset._feature_collisions(x, ref, w, s, "cpu")
        ratio = np.sqrt(np.mean((ref[:32] - ref[64:96]) ** 2) / np.mean(ref**2))
        self.assertEqual(actual["n_close_rows_including_ties"], 64)
        self.assertEqual(actual["collision_ratio_rms"], round(ratio, 4))
        self.assertRaises(ValueError, dataset._feature_collisions, x, ref, w, w, "cpu")

    def score(self, **kwargs):
        result = run_e6(self.ckpts, torch.device("cpu"), **kwargs)
        json.dumps(result, allow_nan=False)
        self.assertIs(type(result["pass"]), bool)
        return result

    def test_fresh_replays_and_raw_p1(self):
        with patch.object(dataset, "observe_state", wraps=dataset.observe_state) as acquire, \
             patch.object(baselines, "propagate_b3_per_light", wraps=baselines.propagate_b3_per_light) as prop, \
             patch.object(models, "predict_n1_model", wraps=models.predict_n1_model) as predict:
            result = self.score()
        self.assertTrue(result["pass"], result)
        self.assertEqual(acquire.call_count, 15)
        self.assertEqual(prop.call_count, acquire.call_count)
        self.assertEqual(predict.call_count, 2 * acquire.call_count)
        states = [call.args[0] for call in acquire.call_args_list]
        self.assertIn(["L1", "L0"], [[l["id"] for l in st["lights"]] for st in states])
        whites = {l["id"] for s in states if len(s["lights"]) == 1
                  for l in s["lights"] if l["intensityRgb"] == [1.] * 3}
        self.assertEqual(whites, {"L0", "L1"})
        for key in ("logicalFrame", "stateIndex", "worldSeed", "viewKey", "worldTrans"):
            self.assertTrue(any(s[key] != states[0][key] for s in states))
        for i, call in enumerate(acquire.call_args_list):
            st, _, pos, nrm, ids = call.args
            self.assertEqual(call.kwargs["configs"], ("E4",))
            self.assertFalse(call.kwargs["diagnostics"])
            np.testing.assert_allclose(pos - st["worldTrans"], acquire.call_args_list[0].args[2])
            objects = {o["id"]: o for o in st["objects"]}
            for p, n, oid in zip(pos, nrm, ids):
                self.assertAlmostEqual(point_signed_dist_obb(p, objects[oid]), 0.)
                self.assertGreater(min(point_signed_dist_obb(p + .01 * n, o) for o in objects.values()), 0.)
            for light in st["lights"]:
                self.assertGreater(min(point_signed_dist_obb(light["position"], o) for o in objects.values()), .2)
            graph = prop.call_args_list[i].args[0]
            expected = baselines.propagate_b3_per_light(graph, "E4", "vis_proxy", hops=1).astype(np.float32)
            packet = predict.call_args_list[2 * i].args[1]
            np.testing.assert_equal(packet["l_state_idx"], st["stateIndex"])
            np.testing.assert_equal(packet["l_world_idx"], st["worldIndex"])
            self.assertIsNone(predict.call_args_list[2 * i].kwargs["extra_feat"])
            p1 = predict.call_args_list[2 * i + 1].kwargs["extra_feat"]
            self.assertEqual(p1.dtype, np.float32)
            np.testing.assert_array_equal(p1, expected)
        self.assertGreater(result["N3"]["door_delta"], result["N1"]["door_delta"])
        a = result["cluster_ablation"]
        self.assertEqual((a["vpls"], a["clusters"]), (288, 32))
        self.assertLess(a["mean_B_relative_span"], 1e-12)
        for k in ("fp32_members_changed", "fp32_reps_changed", "ulp_reps_changed"):
            self.assertEqual(a[k], 0)
        self.assertGreater(min(a["flux_fp32_reps_changed"], a["flux_ulp_reps_changed"]), 0)

    def test_camera_leak_in_graph_fails_n3_only(self):
        original = dataset.observe_state

        def leak(st, *args, **kwargs):
            feats, graph, stats = original(st, *args, **kwargs)
            if st["camera"]["id"] == "Cin":
                graph["h0_E4"] += .01
            return feats, graph, stats

        with patch.object(dataset, "observe_state", leak):
            r = self.score(anchor_count=32, neighbors=8)
        self.assertFalse(r["pass"])
        self.assertTrue(r["N1"]["pass"])
        self.assertFalse(r["N3"]["pass"])
        self.assertGreater(r["N3"]["max_abs"]["camera"], r["atol"])

    def test_black_and_constant_cannot_pass(self):
        self.ckpts["N1"]["state_dict"]["fc3.bias"].fill_(-1.)
        w = self.ckpts["N3"]["state_dict"]
        w["fc1.weight"].zero_()
        w["fc1.weight"][:3, :3] = torch.eye(3)
        w["fc3.weight"].neg_()
        w["fc3.bias"].fill_(.03125)  # H0 + (constant - H0)
        r = self.score(anchor_count=32, neighbors=8)
        self.assertFalse(r["pass"])
        self.assertEqual(r["N1"]["lamp_peaks"], [0., 0.])
        self.assertGreater(min(r["N3"]["lamp_peaks"]), 0.)
        for k in ("N1", "N3"):
            self.assertFalse(r[k]["pass"])
            self.assertLessEqual(max(r[k]["max_abs"].values()), r["atol"])
            self.assertLessEqual(r[k]["door_delta"], r["atol"])

    def test_invalid_checkpoints(self):
        self.ckpts["N1"]["state_dict"]["fc3.bias"][0] = torch.nan
        self.assertFalse(self.score()["pass"])
        self.ckpts["N3"] = self.ckpts["N1"]
        self.assertRaises(ValueError, self.score)
