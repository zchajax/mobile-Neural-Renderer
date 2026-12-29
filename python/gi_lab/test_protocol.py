"""Regression checks for cache identity, frozen controls and equal-input features."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from .dataset import build_split_dataset, split_contract
from .experiment_cache import verified_meta
from .run_experiments import freeze_controls, inputs, offline_gates, CANDIDATES
from .worlds import generate_world_split


class ProtocolTests(unittest.TestCase):
    def test_cache_and_p1(self):
        device = torch.device("cpu")
        worlds = generate_world_split("val", 1)
        contract = split_contract("val", worlds, 8, 2, 4, device, 8, 4,
                                  configs=("E4",), collect_n2_samples=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(verified_meta(root, contract))
            build_split_dataset("val", 1, 8, 2, 4, root, device, configs=("E4",),
                                anchor_count=8, neighbors=4, worlds=worlds)
            meta = verified_meta(root, contract)
            d, b = inputs(root, meta)
            self.assertEqual(b["mass"].shape, (4, 16, 4))
            np.testing.assert_array_equal(d["feat_E4_P1"][:, :32], d["feat_E4"])
            self.assertGreater(d["feat_E4_P1"][:, 32:].max(), 0.)
            for field in ("source", "anchors", "spp_per_batch", "neighbors", "world_digest"):
                self.assertIsNone(verified_meta(root, {**contract, field: None}))
            with (root / "val_b3.npz").open("ab") as f:
                f.write(b"trailing bytes")
            self.assertIsNone(verified_meta(root, contract))
            (root / "val_meta.json").write_text("{}", encoding="utf-8")
            self.assertIsNone(verified_meta(root, contract))

    def test_separate_strong_and_leak_safe_controls(self):
        names = ("E4_B3_P1", "E4_B4_Quad", "E4_P1_B4_Quad", "E5_K48_B3_P2", "E4_N3_P1", "E3_B2")
        fits = {n: {"kind": k} for n, k in zip(names, ("B3", "B4", "B4", "B3", "MLP", "B2"))}
        val = {n: {"world_mse_mean": 7-i, "paired": {"pass": i == 0}} for i, n in enumerate(names)}
        c = freeze_controls(val, fits)
        self.assertEqual(c["physical"], names[0])
        self.assertEqual(c["e4"], names[2])
        self.assertEqual(c["b4_32"], names[1])
        self.assertEqual(c["b4_35"], names[2])
        self.assertEqual(c["budget_scan"], names[3])
        self.assertEqual(c["e4_leak_safe"], names[0])
        val[names[0]]["paired"]["pass"] = False
        self.assertIsNone(freeze_controls(val, fits)["e4_leak_safe"])

    def test_never_round_to_pass_or_promote_missing_data(self):
        compare = dict(gain=dict(valid=True, point_db=1.999999, ci_lo_db=.1),
                       delta_error_rel=dict(point=None), worst10_rel=dict(point=.050001))
        result = dict(controls=dict(e4="base"), comparisons={}, scores={})
        for split in ("test_id", "test_ood"):
            result["comparisons"][split] = {n: dict(base=compare) for n in CANDIDATES}
            result["scores"][split] = {n: {"paired": {"pass": False}} for n in CANDIDATES}
        gates = offline_gates(result)
        json.dumps(gates, allow_nan=False)
        for candidate in gates.values():
            self.assertFalse(any(candidate["test_id"].values()))
            self.assertTrue(candidate["test_ood"]["gain"])


if __name__ == "__main__":
    unittest.main()
