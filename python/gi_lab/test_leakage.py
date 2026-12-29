"""Deterministic M5.5 regression and negative controls; no renderer or PT required."""

import json
import unittest

import numpy as np

from .dataset import _closure_region
from .leakage import paired_leakage


def _split(n=4, seeds=(123,), light=0):
    """Open queries first, then closed, repeated for a bright indoor lamp."""
    m = n * len(seeds)
    world = np.tile(np.repeat(np.arange(len(seeds)), n), 2)
    state = np.repeat([2, 3], m)
    q = np.tile(np.arange(2 * m), 2)
    a = np.ones((4 * m, 3))
    a[m:2 * m] = 0
    a[2 * m:] = 1e6
    d = {
        "closures": np.array([(i, seed, 3, 2, light, 1) for i, seed in enumerate(seeds)]),
        "q_world_idx": world, "q_world_seed": np.asarray(seeds)[world],
        "q_state_idx": state, "q_local_qidx": np.tile(np.arange(n) + 17, 2 * len(seeds)),
        "q_pair_state": np.repeat([-1, 2], m), "q_pair_light": np.repeat([-1, light], m),
        "q_room_id": np.repeat([0, 1], m), "q_area_w": np.ones(2 * m),
        "q_is_zero_energy": np.zeros(2 * m, dtype=bool),
        "l_q_row_idx": q, "l_world_idx": world[q], "l_state_idx": state[q],
        "l_light_idx": np.repeat([light, 2], 2 * m), "l_intensity": np.ones_like(a),
        "l_T_A": a, "l_T_B": a.copy(), "l_D_unit": a[:, 0].copy(),
    }
    return d, a.copy()


class PairedLeakageTest(unittest.TestCase):
    def score(self, d, t):
        result = paired_leakage(d, t)
        json.dumps(result, allow_nan=False)
        self.assertIs(type(result["pass"]), bool)
        return result

    def test_double_aperture_other_lamp_on_exterior_excluded(self):
        # 40030-style S3 -> S2: both shutters close; the indoor lamp stays on.
        d, t = _split(seeds=(40030,))
        d["q_room_id"][7] = 0
        d["q_area_w"][4:7] = [1, 2, 9]
        d["l_intensity"][:8] = [28, 26, 24]
        d["l_T_A"][:4] = np.array([1, 2, 3, 1e7])[:, None]
        d["l_T_B"][:4] = np.array([3, 4, 5, 1e7])[:, None]
        t[4:8] = np.array([0, 0.015, 0.06, 1e7])[:, None]
        for arr in (*d.values(), t):
            arr.setflags(write=False)
        result = self.score(d, t)
        self.assertFalse(result["pass"])
        self.assertTrue(result["complete"])
        self.assertEqual((result["n_regions"], result["n_points"]), (1, 3))
        r = result["worst_region"]
        self.assertEqual((r["world_seed"], r["closed_state"], r["open_state"]), (40030, 3, 2))
        intensity_y = 28 * 0.2126 + 26 * 0.7152 + 24 * 0.0722
        self.assertAlmostEqual(r["open_mean_Y"], 3 * intensity_y)
        self.assertAlmostEqual(r["mean_Y"], 0.025 * intensity_y)
        self.assertAlmostEqual(r["p95_Y"], 0.0555 * intensity_y)
        self.assertAlmostEqual(result["worst_p95_pct"], 1.85)
        self.assertAlmostEqual(result["max_pct"], 2)
        self.assertEqual(r["n_above_1pct"], 1)
        self.assertAlmostEqual(r["frac_above_1pct"], 1 / 3)
        self.assertAlmostEqual(r["area_frac_above_1pct"], 0.75)
        self.assertEqual(result["worst_records"][0]["local_qidx"], 19)
        self.assertAlmostEqual(result["worst_records"][0]["open_Y"], 4 * intensity_y)

        # Both query and light rows are arbitrary; preserve only the foreign key.
        rng = np.random.default_rng(7)
        qi, li = rng.permutation(8), rng.permutation(16)
        shuffled = {k: (v if k == "closures" else v[qi if k.startswith("q_") else li]) for k, v in d.items()}
        shuffled["l_q_row_idx"] = np.argsort(qi)[shuffled["l_q_row_idx"]]
        self.assertEqual(self.score(shuffled, t[li]), result)

    def test_noncontiguous_light_id_and_rgb_intensity_per_state(self):
        d, t = _split(n=2, light=37)
        d["l_intensity"][:2] = [2, 3, 4]
        d["l_intensity"][2:4] = [6, 1, 10]
        d["l_T_A"][:2] = [1, 0, 0]
        d["l_T_B"][:2] = [0, 1, 0]
        t[2:4] = [0, 0, 0.001]
        result = self.score(d, t)
        self.assertTrue(result["pass"])
        self.assertEqual(result["worst_region"]["light_id"], 37)
        ref = (2 * 0.2126 + 3 * 0.7152) / 2
        self.assertAlmostEqual(result["worst_p95_pct"], 100 * 0.001 * 10 * 0.0722 / ref)

    def test_small_dim_room_cannot_be_diluted_by_other_rooms_or_worlds(self):
        d, t = _split(n=40, seeds=(81, 977))
        d["closures"] = np.vstack((d["closures"], [1, 977, 3, 2, 0, 9]))
        d["q_room_id"][120:122] = 9
        for key in ("l_T_A", "l_T_B"):
            d[key][40:80] = 1e4
            d[key][40:42] = 1e-3
        t[120:122] = 2e-5
        t[80] = 0.08  # Largest individual leak, but not the worst local P95.
        result = self.score(d, t)
        self.assertFalse(result["pass"])
        self.assertEqual(result["n_regions"], 3)
        self.assertEqual(result["aggregate"]["p95_pct"], 0)
        self.assertAlmostEqual(result["worst_p95_pct"], 2)
        self.assertEqual(result["worst_region"]["world_seed"], 977)
        self.assertEqual(result["worst_region"]["room_id"], 9)
        self.assertEqual(result["worst_records"][0]["world_seed"], 81)
        self.assertAlmostEqual(result["max_pct"], 8)
        self.assertEqual(result["aggregate"]["n_above_1pct"], 3)
        t[120:122] = 0
        self.assertTrue(self.score(d, t)["pass"])

    def test_one_percent_is_not_below_or_above(self):
        d, t = _split()
        t[4:8] = 0.01
        result = self.score(d, t)
        self.assertFalse(result["pass"])
        self.assertEqual(result["aggregate"]["n_above_1pct"], 0)

    def test_two_closures_same_room_and_partial_coverage(self):
        # S0 -> S1 and S3 -> S2 share a world, room, light and local IDs.
        d, t = _split(seeds=(19, 19))
        d["q_world_idx"][:] = d["l_world_idx"][:] = 0
        d["q_state_idx"][4:8] = 1
        d["q_state_idx"][12:] = 0
        d["l_state_idx"] = d["q_state_idx"][d["l_q_row_idx"]]
        d["q_pair_state"][12:] = 1
        d["closures"][1] = [0, 19, 0, 1, 0, 1]
        d["q_area_w"][12:] = 3
        t[12:16] = 0.005
        result = self.score(d, t)
        self.assertTrue(result["pass"])
        self.assertEqual(result["worst_region"]["closed_state"], 0)
        self.assertEqual(result["coverage"]["n_complete_pairs"], 2)
        d["l_T_B"][4:8] = 0  # one independent batch completely black
        result = self.score(d, t)
        self.assertFalse(result["pass"])
        self.assertEqual(result["worst_p95_pct"], 0)
        self.assertEqual(result["coverage"]["n_complete_pairs"], 1)
        self.assertEqual(result["coverage"]["point_fraction"], 0.5)
        self.assertEqual(result["coverage"]["area_fraction"], 0.25)

    def test_empty_and_undeclared_pairs_never_pass(self):
        for n in (0, 4):
            d, t = _split(n)
            d["closures"] = d["closures"][:0]
            d["q_pair_state"][:] = d["q_pair_light"][:] = -1
            result = self.score(d, t)
            self.assertFalse(result["pass"])
            self.assertIsNone(result["worst_p95_pct"])
            self.assertEqual(result["n_regions"], 0)
            self.assertEqual(result["coverage"]["n_excluded_black_rows"], n)
        d, t = _split(seeds=(123, 456))
        d["q_room_id"][12:] = 0
        result = self.score(d, t)
        self.assertFalse(result["complete"])
        self.assertFalse(result["pass"])
        self.assertEqual(result["coverage"]["empty_pairs"][0]["world_seed"], 456)

    def test_unsampled_room_blocks_promotion(self):
        d, t = _split(seeds=(40050,))
        d["closures"] = np.vstack((d["closures"], [0, 40050, 3, 2, 0, 2]))
        d["q_room_id"][-1] = 2
        t[7] = 2.7
        self.assertGreater(self.score(d, t)["worst_p95_pct"], 200)
        d["q_room_id"][-1] = 0
        result = self.score(d, t)
        self.assertFalse(result["pass"])
        self.assertFalse(result["complete"])
        self.assertEqual(result["n_regions"], 2)
        self.assertEqual(result["coverage"]["n_complete_pairs"], 0)
        self.assertIn("empty_region", result["regions"][1]["issues"])

    def test_shutter_reveal_not_outer_skin(self):
        st = dict(worldYawDeg=0., worldTrans=[0., 0., 0.], objects=[{"role": "door", "id": 20}])
        for family, y, z, x in (("ood_double_aperture", 1., 2., -.10),
                                ("ood_clerestory_window", 2.5, 0., -.15)):
            world = dict(topologyFamily=family, layoutDescriptor={"dims": [6., 4., 3.5, 2.]})
            pos = np.array([[-.04581, y, z], [x-.001, y, z], [-.04, y, 3.4], [x, y, z]])
            nrm = np.tile([1., 0., 0.], (4, 1))
            actual = _closure_region(world, st, pos, nrm, np.array([10, 10, 12, 20]))
            np.testing.assert_array_equal(actual, [1, 0, 0, 0])

    def test_missing_matches_and_contaminated_closures_block_the_whole_gate(self):
        for key, i, value in (("q_world_seed", 0, 456), ("q_local_qidx", 0, 71),
                              ("l_light_idx", 0, 7), ("l_light_idx", 4, 7),
                              ("l_T_A", 4, 1e-15), ("l_T_B", 4, 1e-15), ("l_D_unit", 4, 1e-15)):
            with self.subTest(key=key, row=i):
                d, t = _split()
                d[key][i] = value
                result = self.score(d, t)
                self.assertFalse(result["pass"])
                self.assertFalse(result["complete"])
                self.assertEqual(result["n_points"], 3)
                self.assertEqual(result["coverage"]["n_scored_points"], 0)
                self.assertIsNone(result["worst_p95_pct"])
                self.assertTrue(result["regions"][0]["issues"])

    def test_weak_or_ambiguous_reference_is_not_an_epsilon_ratio(self):
        for value, count in ((0, 4), (1e-15, 4), (0, 1), (None, 4)):
            with self.subTest(value=value, count=count):
                d, t = _split()
                d["l_T_A"][:count] = 0 if value is None else value
                if value is not None:
                    d["l_T_B"][:count] = value
                t[4:8] = 3
                result = self.score(d, t)
                self.assertFalse(result["pass"])
                self.assertFalse(result["complete"])
                self.assertIsNone(result["worst_p95_pct"])
                self.assertAlmostEqual(result["regions"][0]["max_Y"], 3)
        d, t = _split()
        d["l_intensity"][4:8] = 0
        self.assertFalse(self.score(d, t)["complete"])

    def test_invalid_tables_and_predictions(self):
        for key, i, value in (("l_q_row_idx", 0, -1), ("l_q_row_idx", 1, 8),
                              ("q_local_qidx", 1, 17), ("l_light_idx", 8, 0),
                              ("q_pair_state", 4, 3), ("q_pair_light", 4, -1),
                              ("l_world_idx", 4, 2), ("l_state_idx", 4, 0),
                              ("l_T_B", 4, np.nan), ("l_T_A", 0, -1),
                              ("l_intensity", 4, np.inf), ("q_area_w", 4, 0)):
            with self.subTest(key=key, row=i), self.assertRaises(ValueError):
                d, t = _split()
                d[key][i] = value
                paired_leakage(d, t)
        d, t = _split()
        for invalid in (t[:-1], t[:, :2], -t, np.full_like(t, np.nan), np.full_like(t, np.inf)):
            with self.assertRaises(ValueError):
                paired_leakage(d, invalid)


if __name__ == "__main__":
    unittest.main()
