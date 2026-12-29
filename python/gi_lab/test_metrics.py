"""CPU checks: python -B -m unittest python.gi_lab.test_metrics"""

import json
import unittest

import numpy as np

from .metrics import evaluate_predictions, paired_bootstrap_gain_db, paired_comparison


def _data(counts=(1, 2)):
    w, s, q = np.array([(i, s, q) for i, n in enumerate(counts) for s in range(4) for q in range(n)]).T
    r = np.repeat(s[:, None] + 1., 3, axis=1)
    return r, {
        "q_world_idx": w, "q_world_seed": w + 100, "q_state_idx": s, "q_local_qidx": q,
        "q_bucket": (q == 2).astype(int), "q_area_w": q + 1., "q_is_zero_energy": s < 0,
        "q_Gtot_A": r - .5, "q_Gtot_B": r + .5,
    }


class MetricsTest(unittest.TestCase):
    def test_world_first_area_buckets_and_alignment(self):
        r, d = _data((1, 3, 1))
        families = ["a", "a", "b"]
        p = r + np.choose(d["q_world_idx"], [1, 2 * d["q_local_qidx"] + 2, 3])[:, None]
        m = evaluate_predictions(p, d, families, 4)
        np.testing.assert_allclose(m["per_world_mse"], [1, 56 / 3, 9])
        np.testing.assert_allclose(m["per_world_mse_area"], [1, 24, 9])
        self.assertAlmostEqual(m["world_mse_area_mean"], 34 / 3)
        self.assertAlmostEqual(m["world_mse_corr_mean"], (10 + 56 / 3) / 3 - .25)
        self.assertAlmostEqual(m["families_mse"]["a"], (1 + 56 / 3) / 2)
        self.assertAlmostEqual(m["buckets_mse"]["normal"], 20 / 3)
        self.assertEqual(m["buckets_mse"]["boundary"], 36)
        self.assertIsNone(m["buckets_mse"]["dark"])
        self.assertEqual(m["delta_error"], 0)
        self.assertIsNone(m["leak"]["mean_pct_of_signal"])
        i = np.random.default_rng(5).permutation(len(p))
        self.assertEqual(m, evaluate_predictions(p[i], {k: a[i] for k, a in d.items()}, families, 4))

    def test_signed_noise_correction_and_legacy_diagnostic(self):
        r, d = _data()
        z = d["q_is_zero_energy"] = d["q_state_idx"] == 0
        r[z] = d["q_Gtot_A"][z] = d["q_Gtot_B"][z] = 0
        for mode, field in (("total", "Gtot"), ("g1", "G1"), ("g2plus", "G2p")):
            split = d.copy()
            for batch in "AB":
                split[f"q_{field}_{batch}"] = split.pop(f"q_Gtot_{batch}")
            b, c = [evaluate_predictions(r + e, split, ["a", "a"], 4, mode) for e in (.25, .125)]
            self.assertLess(c["world_mse_corr_mean"], 0)
            self.assertIsNone(c["psnr_corr_db"])
            self.assertTrue(c["leak"]["diagnostic_only"])
            self.assertAlmostEqual(c["leak"]["p95_pct_of_signal"], 100 * .125 / 3)
            comp = paired_comparison(b, c, ["a", "a"])
            self.assertEqual(comp["mse_corr_improvement"]["ci_lo"], .25**2 - .125**2)
            self.assertFalse(comp["delta_error_rel"]["valid"])  # baseline delta error = 0
            json.dumps([b, c, comp], allow_nan=False)

    def test_shared_resamples_and_reranked_tail(self):
        families = ["a"] * 10 + ["b"]
        r, d = _data((1,) * 11)
        x = np.arange(1, 12) / 16
        y = (13 / 16 - x) / 2
        b, c = [evaluate_predictions(r * (1 + v[d["q_world_idx"], None]), d, families, 4) for v in (x, y)]
        res = paired_comparison(b, c, families)
        mb, mc = 7.5 * x**2, 7.5 * y**2
        self.assertEqual(res["gain"], paired_bootstrap_gain_db(mb, mc))
        self.assertEqual(res["area_gain"], res["gain"])
        self.assertEqual(res["families"]["a"], paired_bootstrap_gain_db(mb[:10], mc[:10]))
        self.assertFalse(res["families"]["b"]["valid"])
        self.assertIsNone(res["families"]["b"]["ci_lo_db"])
        idx = np.random.default_rng(20261229).integers(11, size=(3000, 11))
        idx = np.vstack([np.arange(11), idx])
        tb, tc = [np.sort(m[idx])[:, -2:].mean(axis=1) for m in (mb, mc)]
        self.assertAlmostEqual(b["worst10_world_mse"], tb[0])
        for key, v in (("mse_corr_improvement", (mb - mc)[idx].mean(axis=1)),
                       ("delta_error_rel", y[idx].mean(axis=1) / x[idx].mean(axis=1) - 1),
                       ("worst10_rel", tc / tb - 1)):
            self.assertAlmostEqual(res[key]["point"], v[0])
            np.testing.assert_allclose([res[key]["ci_lo"], res[key]["ci_hi"]], np.percentile(v[1:], [2.5, 97.5]))
        json.dumps(res, allow_nan=False)

    def test_precision_and_invalid_bootstraps(self):
        gain = paired_bootstrap_gain_db([10 ** .19999] * 2, [1, 1])
        self.assertAlmostEqual(gain["point_db"], 1.9999)
        self.assertLess(gain["ci_hi_db"], 2)
        for b, c in (([2], [1]), ([1, 1], [1, 1]), ([0, 0], [1, 1]), ([1, 1], [-1, 1])):
            result = paired_bootstrap_gain_db(b, c)
            self.assertFalse(result["valid"])
            self.assertIsNone(result["prob_cand_better"])
        for args in (([], []), ([1], [1, 2]), ([[1]], [[1]]), ([1], [np.nan]), ([1], [1], 0)):
            with self.assertRaises(ValueError):
                paired_bootstrap_gain_db(*args)

    def test_indistinguishable_states_and_mismatched_pairs(self):
        r, d = _data()
        d["q_Gtot_A"][:4] = d["q_Gtot_B"][:4] = 1
        b, c = [evaluate_predictions(r * scale, d, ["a", "b"], 4) for scale in (2, 1.5)]
        self.assertIsNone(b["delta_error"])  # must not silently drop one world
        self.assertFalse(paired_comparison(b, c, ["a", "b"])["delta_error_rel"]["valid"])
        for change in ({"world_ids": [100, 100]}, {"reference_digest": ""}, {"world_families": ["b", "a"]}):
            with self.assertRaises(ValueError):
                paired_comparison(b, dict(c, **change), ["a", "b"])
        for ids in ([100, 100], [100, None]):
            with self.assertRaises(ValueError):
                paired_comparison(dict(b, world_ids=ids), dict(c, world_ids=ids), ["a", "b"])

    def test_invalid_data(self):
        for key, value in (("q_local_qidx", 1), ("q_state_idx", 2), ("q_world_idx", 2), ("q_world_seed", 100),
                           ("q_bucket", 4), ("q_area_w", 0), ("q_Gtot_B", np.inf), ("q_Gtot_A", np.nan)):
            r, d = _data()
            d[key][4] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                evaluate_predictions(r, d, ["a", "b"], 4)
        r, d = _data()
        for p, peak in ((r[:, :1], 4), (r[:-1], 4), (r * np.nan, 4), (r, 0), (r, np.inf)):
            with self.assertRaises(ValueError):
                evaluate_predictions(p, d, ["a", "b"], peak)
        for rows in (slice(0), slice(1, None)):
            with self.assertRaises(ValueError):
                evaluate_predictions(r[rows], {k: a[rows] for k, a in d.items()}, ["a", "b"], 4)
        d["q_Gtot_A"][:4] = d["q_Gtot_B"][:4] = 0
        with self.assertRaises(ValueError):
            evaluate_predictions(r, d, ["a", "b"], 4)


if __name__ == "__main__":
    unittest.main()
