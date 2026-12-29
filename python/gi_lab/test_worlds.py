"""CPU-only layout checks. No observations, reference data or model evaluation."""

import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

from .worlds import generate_world_split, point_inside_any_obb


class WorldSplitTests(unittest.TestCase):
    def test_replay_and_cross_split_exclusion(self):
        train = generate_world_split("train", 157)[-1]
        diagnostic = generate_world_split("test_id", 53)[-1]
        self.assertEqual((train["worldSeed"], diagnostic["worldSeed"]), (10156, 30052))
        prior = json.loads(json.dumps(train["layoutDescriptor"]))
        self.assertEqual(len(prior["dims"]), 6)
        self.assertNotEqual(train["layoutSignature"], diagnostic["layoutSignature"])
        filtered = generate_world_split("test_id", 53, exclude_layouts=[prior])
        self.assertEqual([w["worldSeed"] for w in filtered], [*range(30000, 30052), 30053])

    def test_tolerance_includes_door_height(self):
        prior = generate_world_split("val", 1)[0]["layoutDescriptor"]
        prior["dims"][4] += 0.10
        self.assertEqual(generate_world_split("val", 1, exclude_layouts=[prior])[0]["worldSeed"], 20001)
        prior["dims"][4] += 0.001
        self.assertEqual(generate_world_split("val", 1, exclude_layouts=[prior])[0]["worldSeed"], 20000)

    def test_ood_signature_ignores_yaw(self):
        original = generate_world_split("test_ood", 1)[0]
        rng = np.random.default_rng(original["worldSeed"])
        rotated = Mock(wraps=rng)

        def uniform(lo, hi):
            v = rng.uniform(lo, hi)
            return (v + 90.0) % 360.0 if hi == 360.0 else v

        rotated.uniform.side_effect = uniform
        with patch.object(np.random, "default_rng", return_value=rotated):
            other = generate_world_split("test_ood", 1)[0]
        self.assertNotEqual(original["states"][0]["worldYawDeg"], other["states"][0]["worldYawDeg"])
        for key in ("layoutSignature", "layoutDescriptor"):
            self.assertEqual(original[key], other[key])

    def test_reserved_layouts_and_leak_pairs(self):
        room = generate_world_split("holdout_id", 1)[0]
        dogleg, divided = generate_world_split("holdout_ood", 2)
        self.assertEqual([w["worldSeed"] for w in (room, dogleg, divided)], [50000, 60000, 60001])
        for w, n in ((dogleg, 2), (divided, 3)):
            for st in w["states"]:
                self.assertEqual([l["id"] for l in st["lights"]], ["L0", "L1"])
                self.assertEqual(sum(o["role"] == "partition" for o in st["objects"]), n)
                self.assertNotIn("leakPairs", st)

        expected = {
            "id_room_v1": [(3, 2, 0)],
            "ood_staggered_dogleg": [(3, 2, 0)],
            "ood_divided_t": [(3, 2, 0)],
            "ood_double_aperture": [(3, 2, 0)],
            "ood_clerestory_window": [(0, 1, 0), (3, 2, 0)],
        }
        for w in [room, dogleg, divided, *generate_world_split("test_ood", 5)]:
            self.assertEqual(w["leakPairs"], expected.get(w["topologyFamily"], []))
            for ci, oi, lid in w["leakPairs"]:
                closed, opened = w["states"][ci], w["states"][oi]
                self.assertEqual(closed["lights"], opened["lights"])
                light = next(l for l in closed["lights"] if l["id"] == f"L{lid}")
                origin = np.asarray(light["position"])
                # L0 through each closed shutter's centre and just inside must be clear when open.
                for door in (o for o in closed["objects"] if o["role"] == "door"):
                    ray = np.asarray(door["center"]) - origin
                    for t in np.linspace(0.0, 1.2, 61):
                        self.assertFalse(point_inside_any_obb(origin + t * ray, opened["objects"], margin=0.0))

    def test_invalid_counts_descriptors_and_seed_exhaustion(self):
        for count in (0, -1, 1.5, True, 10001):
            with self.assertRaises(ValueError):
                generate_world_split("train", count)
        with self.assertRaises(ValueError):
            generate_world_split("dryrun", 1001)
        with self.assertRaises(ValueError):
            generate_world_split("val", 1, exclude_layouts=[{"family": "id_room_v1", "dims": [float("nan")]}])
        prior = generate_world_split("dryrun", 1)[0]["layoutDescriptor"]
        with self.assertRaises(RuntimeError):
            generate_world_split("dryrun", 1000, exclude_layouts=[prior])
