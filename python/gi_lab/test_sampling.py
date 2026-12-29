"""CPU regressions: python -B -m unittest python.gi_lab.test_sampling"""

import unittest

import numpy as np
import torch

from .dataset import (
    BUCKET_NAMES, DYNAMIC_ROLES, _local_to_world, _make_canonical_room_v1,
    _obj_by_id, sample_surface_anchors, sample_world_queries,
)
from .evaluate import LUMA_WEIGHTS
from .geometry import LabObbScene
from .worlds import _make_obb_cs, _make_point_light, _transform_world_rigid, point_signed_dist_obb


CPU = torch.device("cpu")


def _box(oid, center, size, role="box", yaw=0.0):
    return _make_obb_cs(oid, "test", role, center, size, (0.3, 0.4, 0.5), yaw)


def _transformed(state):
    objs, lights = _transform_world_rigid(state["objects"], state.get("lights", []),
                                          63.7, np.array([-12.0, 2.0, 7.1]))
    return {"objects": objs[::-1], "lights": lights[::-1]}


def _paired_room():
    states = []
    for door, z, yaw in [(0, 0.3, 0), (1, 0.3, 0), (1, -0.4, 60), (0, -0.4, 60)]:
        panel = _box(22, (2.5, 1, z), (0.08, 2, 1.7), "panel", yaw)
        st = _make_canonical_room_v1(door, [panel])
        st["lights"].append(_make_point_light("L1", (4, 1.6, -2), (20, 22, 22)))
        states.append(st)
    return {"states": states}


class SamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_anchor_contract_area_and_scaling(self):
        box = _box(1, (1, 2, 3), (2, 3, 4), "wall", 31)
        del box["role"]  # Replay: no topology, lights, role, world seed, or previous pose.
        a = sample_surface_anchors({"objects": [box]}, 52, 0)
        self.assertEqual(set(a), {"pos", "normal", "albedo", "obj_id", "area", "local_pos", "local_normal"})
        for key, arr in a.items():
            self.assertEqual(arr.shape, (52,) if key in ("area", "obj_id") else (52, 3))
            self.assertEqual(arr.dtype, np.int64 if key == "obj_id" else np.float64)
            self.assertTrue(np.isfinite(arr).all())
        self.assertTrue((a["area"] > 0).all())
        self.assertAlmostEqual(a["area"].sum(), 52.0)
        for axis, face_area in enumerate((12, 8, 6)):
            for sign in (-1, 1):
                mask = a["local_normal"][:, axis] == sign
                self.assertEqual(mask.sum(), face_area)
                np.testing.assert_equal(a["local_pos"][mask, axis], sign * box["size"][axis] / 2)
        np.testing.assert_allclose(np.linalg.norm(a["normal"], axis=1), 1)
        np.testing.assert_equal(a["albedo"], np.tile(box["albedo"], (52, 1)))
        scaled = dict(box, center=2 * np.asarray(box["center"]), size=2 * np.asarray(box["size"]))
        b = sample_surface_anchors({"objects": [scaled]}, 52, 0)
        for key in ("pos", "local_pos", "area"):
            np.testing.assert_allclose(b[key], a[key] * (4 if key == "area" else 2))

    def test_anchors_use_only_current_geometry(self):
        st = _paired_room()["states"][1]
        a = sample_surface_anchors(st, 128, 7)
        self.assertTrue(np.any((a["pos"][:, 0] < -0.1) & (a["normal"][:, 1] > 0.9)))  # terrace
        # The open door's broad faces touch the pocket walls; its end cap can be exposed.
        self.assertFalse(np.any(a["local_normal"][a["obj_id"] == 20, 0]))
        for lights in (st["lights"][::-1], [], None):
            other = dict(st, objects=st["objects"][::-1], lights=lights, worldSeed=123, states=[None])
            b = sample_surface_anchors(other, 128, 7)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])
        moved = _transformed(st)
        b = sample_surface_anchors(moved, 128, 7)
        for key in ("local_pos", "local_normal", "area", "obj_id", "albedo"):
            np.testing.assert_array_equal(a[key], b[key])
        by_id = _obj_by_id(moved)
        for i, oid in enumerate(b["obj_id"]):
            p, n = _local_to_world(by_id[oid], a["local_pos"][i], a["local_normal"][i])
            np.testing.assert_allclose(b["pos"][i], p, atol=1e-12)
            np.testing.assert_allclose(b["normal"][i], n, atol=1e-12)

    def test_contact_burial_and_moving_owners(self):
        cubes = [_box(i + 1, (i, 0, 0), (1, 1, 1)) for i in range(2)]
        buried = _box(3, (0, 0, 0), (0.4, 0.4, 0.4))
        st = _transformed({"objects": cubes + [buried]})
        a = sample_surface_anchors(st, 100, 5)
        self.assertAlmostEqual(a["area"].sum(), 10.0)
        self.assertEqual(set(a["obj_id"]), {1, 2})
        for p, oid in zip(a["pos"], a["obj_id"]):
            for obj in st["objects"]:
                if obj["id"] != oid:
                    self.assertGreater(point_signed_dist_obb(p, obj), 0)

        base = _box(4, (0, 0, 0), (4, 1, 4), "floor")
        surfaces = []
        for x, yaw in ((-1, 0), (1, 45)):
            cube = _box(5, (x, 1, 0), (1, 1, 1), yaw=yaw)
            a = sample_surface_anchors({"objects": [base, cube]}, 128, 5)
            self.assertAlmostEqual(a["area"].sum(), 52.0, delta=0.3)
            on_cube = a["obj_id"] == 5
            self.assertTrue(on_cube.any())
            self.assertFalse((a["local_normal"][on_cube, 1] < 0).any())
            surfaces.append({(i, *p, *n) for i, p, n in zip(a["obj_id"], a["local_pos"], a["local_normal"])})
        self.assertGreater(len(surfaces[0] & surfaces[1]), 110)

    def test_queries_are_exclusive_paired_and_rigid_invariant(self):
        world = _paired_room()
        specs, stats = sample_world_queries(world, 64, CPU, 0)
        transformed = {"states": [_transformed(st) for st in world["states"]]}
        self.assertEqual((specs, stats), sample_world_queries(transformed, 64, CPU, 0))
        self.assertEqual([stats[f"bucket_{b}"] for b in BUCKET_NAMES], [31, 13, 10, 10])
        self.assertEqual(len({(q["obj_id"], *q["local_pos"]) for q in specs}), 64)
        self.assertAlmostEqual(sum(q["area_weight"] for q in specs), 64)

        ids = torch.tensor([q["obj_id"] for q in specs])
        direct, near = [], None
        for si, st in enumerate(world["states"]):
            objects = _obj_by_id(st)
            rows = [_local_to_world(objects[q["obj_id"]], np.array(q["local_pos"]), np.array(q["local_nrm"]))
                    for q in specs]
            p, n = map(np.stack, zip(*rows))
            for point, q in zip(p, specs):
                for oid, obj in objects.items():
                    if oid != q["obj_id"]:
                        self.assertGreater(point_signed_dist_obb(point, obj), 0.02)
                for light in st["lights"]:
                    self.assertGreaterEqual(np.linalg.norm(point - light["position"]), 0.18)
            if si < 2:
                d = LabObbScene(st, CPU).eval_direct(torch.from_numpy(p), torch.from_numpy(n), exclude_obj_id=ids)
                direct.append(d.numpy() @ LUMA_WEIGHTS)
            if si == 1:
                centers = [o["center"] for o in objects.values() if o["role"] in DYNAMIC_ROLES]
                near = np.linalg.norm(p[:, None, :] - centers, axis=2).min(axis=1) < 1.5
        for i, q in enumerate(specs):
            if q["role"] in DYNAMIC_ROLES:
                expected = "dynamic"
            elif direct[1][i] < 1e-6:
                expected = "dark"
            elif near[i] or abs(direct[1][i] - direct[0][i]) > 1e-4:
                expected = "boundary"
            else:
                expected = "normal"
            self.assertEqual(q["bucket"], expected)

    def test_query_clearance_in_later_states(self):
        world = _paired_room()
        specs, before = sample_world_queries(world, 16, CPU, 1)
        q = next(r for r in specs if r["bucket"] == "dynamic")
        later = world["states"][2]
        obj = _obj_by_id(later)[q["obj_id"]]
        p, _ = _local_to_world(obj, np.array(q["local_pos"]), np.array(q["local_nrm"]))
        later["lights"].append(_make_point_light("L2", p, (0, 0, 0)))
        new_specs, after = sample_world_queries(world, 16, CPU, 1)
        self.assertGreater(after["rejected_overlap"], before["rejected_overlap"])
        self.assertNotIn((q["obj_id"], q["local_pos"]), [(r["obj_id"], r["local_pos"]) for r in new_specs])
        # A blocker unique to the last state must still remove every buried point.
        world["states"][-1]["objects"].append(_box(99, (0, 0, 0), (100, 100, 100)))
        self.assertRaises(RuntimeError, sample_world_queries, world, 16, CPU, 1)

    def test_zero_light_and_sub_percent_area(self):
        # An unlit 4 m room and moving half-meter cube. After edge exclusions, the
        # cube has five eligible .4² faces; its actual share is well below 2%.
        roles = ("wall", "wall", "floor", "ceiling", "wall", "wall")
        axes = np.repeat(np.eye(3), 2, axis=0)
        walls = [_box(i + 1, 2.1 * (-1)**(i + 1) * axis, 4 - 3.8 * axis, roles[i])
                 for i, axis in enumerate(axes)]
        world = {"states": [{"objects": walls + [_box(7, (x, 0, 0), (0.5, 0.5, 0.5))]}
                            for x in (-0.5, 0.5)]}
        specs, stats = sample_world_queries(world, 64, CPU, 0)
        self.assertEqual([stats[f"bucket_{b}"] for b in BUCKET_NAMES], [0, 0, 54, 10])
        fraction = sum(q["area_weight"] for q in specs if q["obj_id"] == 7) / 64
        self.assertAlmostEqual(fraction, 5 * 0.4**2 / (6 * 3.88**2 + 5 * 0.4**2), delta=0.001)
        dark, _ = sample_world_queries({"states": [{"objects": walls}]}, 8, CPU, 0)
        self.assertTrue(all(q["bucket"] == "dark" and q["area_weight"] == 1 for q in dark))

    def test_small_budgets_and_invalid_inputs(self):
        world = _paired_room()
        state = world["states"][0]
        for count in (1, 2, 3, 4, 7):
            q, stats = sample_world_queries(world, count, CPU, 0)
            self.assertEqual(len(q), count)
            self.assertEqual(sum(stats[f"bucket_{b}"] for b in BUCKET_NAMES), count)
            self.assertAlmostEqual(sum(r["area_weight"] for r in q), count)
            self.assertTrue(all(r["area_weight"] > 0 for r in q))
            if count > 1:
                self.assertTrue(0 < stats["bucket_dynamic"] < count)
            self.assertEqual(sample_surface_anchors(state, count, 0)["pos"].shape, (count, 3))
        for count in (0, -1, 1.5, True):
            self.assertRaises(ValueError, sample_surface_anchors, state, count, 0)
            self.assertRaises(ValueError, sample_world_queries, world, count, CPU, 0)
        obj = state["objects"][0]
        for objects in ([], [obj, obj], [dict(obj, size=[1, 0, 1])], [dict(obj, yawDeg=np.nan)],
                        [dict(obj, center=[0, 1])], [dict(obj, albedo=[0, 0, np.inf])]):
            self.assertRaises(ValueError, sample_surface_anchors, {"objects": objects}, 4, 0)
        self.assertRaises(RuntimeError, sample_surface_anchors, {"objects": [obj, dict(obj, id=99)]}, 4, 0)
        self.assertRaises(ValueError, sample_world_queries, {"states": []}, 4, CPU, 0)
        self.assertRaises(RuntimeError, sample_world_queries, {"states": [{"objects": [obj]}]}, 4, CPU, 0)
