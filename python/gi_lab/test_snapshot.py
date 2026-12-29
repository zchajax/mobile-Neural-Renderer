"""In-memory CPU checks: python -B -m unittest python.gi_lab.test_snapshot"""

import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import dataset, snapshot, worlds
from .geometry import LabObbScene


CPU = torch.device("cpu")


def _direct(snap):
    p, n, ids = map(torch.from_numpy, snap.query_arrays())
    return LabObbScene(snap.state, CPU).eval_direct(p, n, exclude_obj_id=ids).numpy()


class SnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_paired_queries_and_anchors(self):
        world = worlds._build_ood_world(40030, "test_ood")
        specs, _ = dataset.sample_world_queries(world, 64, CPU, seed=40030 * 31 + 7)
        for i in (2, 3):
            snap = snapshot.build_snapshot(40030, i, light="L0")
            st = world["states"][i]
            boxes = dataset._obj_by_id(st)
            expected = [dataset._local_to_world(boxes[q["obj_id"]], np.array(q["local_pos"]),
                                                np.array(q["local_nrm"])) for q in specs]
            p, n, ids = snap.query_arrays()
            np.testing.assert_array_equal(p, [x[0] for x in expected])
            np.testing.assert_array_equal(n, [x[1] for x in expected])
            np.testing.assert_array_equal(ids, [q["obj_id"] for q in specs])
            for key, arr in dataset.sample_surface_anchors(st, 128, seed=0xA511).items():
                np.testing.assert_array_equal(snap.anchors[key], arr)
            # The outside of a closed shutter can still be lit. Check the room only.
            room = dataset._closure_region(world, st, p, n, ids)
            self.assertEqual(_direct(snap)[room > 0].max() > 0, i == 2)

    def test_stable_light_ablation_and_black_control(self):
        full = snapshot.build_snapshot(40002, 1)
        summed = np.zeros((64, 3))
        for lid in ("L0", "L1", "none"):
            snap = snapshot.build_snapshot(40002, 1, light=lid)
            replay = snapshot.decode_snapshot(snapshot.encode_snapshot(snap))
            self.assertEqual(replay.state["lights"], [l for l in full.state["lights"] if l["id"] == lid])
            self.assertEqual(replay.state["probes"], full.state["probes"])
            np.testing.assert_array_equal(replay.anchors["pos"], full.anchors["pos"])
            d = _direct(replay)
            self.assertEqual(d.max() > 0, lid != "none")
            summed += d
        np.testing.assert_allclose(summed, _direct(full), rtol=1e-14)

    def test_budget_endpoints_and_reproducibility(self):
        self.assertEqual(snapshot._fnv64(b"hello"), 0xa430d84680aabd0b)
        for a, q in ((1, 1), (512, 256)):
            def export():
                return snapshot.encode_snapshot(snapshot.build_snapshot(40001, 0, anchors=a, queries=q))
            data = export()
            self.assertEqual(export(), data)
            snap = snapshot.decode_snapshot(data)
            self.assertEqual((len(snap.anchors["pos"]), len(snap.state["probes"])), (a, q))
            self.assertEqual(snapshot.encode_snapshot(snap), data)

    def test_reject_bad_inputs_before_world_access(self):
        with patch.object(worlds, "_build_ood_world") as ood, patch.object(worlds, "_build_id_room_world") as room:
            for seed in (True, 9999, 50000, 60000):
                self.assertRaises(ValueError, snapshot.build_snapshot, seed, 0)
            self.assertRaises(ValueError, snapshot.build_snapshot, 40002, -1)
            ood.assert_not_called()
            room.assert_not_called()
        for opts in (dict(queries=257), dict(anchors=0), dict(anchors=513), dict(light="L1")):
            self.assertRaises(ValueError, snapshot.build_snapshot, 40001, 1, **opts)

    def test_corruption_and_rechecksummed_invalid_records(self):
        data = snapshot.encode_snapshot(snapshot.build_snapshot(40002, 0, anchors=8, queries=8))
        for bad in (data[:-1], data + b"x", data.replace(b"MNRGI 1", b"MNRGI 2"),
                    data.replace(b"LIGHT", b"LOST!"), b"x" * (256 * 1024 + 1)):
            self.assertRaises(ValueError, snapshot.decode_snapshot, bad)
        for tag, field, value in (("STATE", 6, "65"), ("STATE", 7, "17"), ("STATE", 8, "0"),
                                  ("STATE", 9, "513"), ("OBB", 1, "11"), ("OBB", 7, "-1"),
                                  ("LIGHT", 1, "L1"), ("LIGHT", 1, "L16"), ("LIGHT", 9, "nan"),
                                  ("LIGHT", 12, "0.001"), ("LIGHT", 2, "spot"), ("CAMERA", 12, "0"),
                                  ("QUERY", 1, "65535"), ("QUERY", 2, "63"), ("ANCHOR", 8, "0")):
            with self.subTest(tag=tag, field=field, value=value):
                rows = [line.split() for line in data.decode("ascii").splitlines()[1:]]
                next(row for row in rows if row[0] == tag)[field] = value
                body = "".join(" ".join(r) + "\n" for r in rows).encode("ascii")
                header = f"MNRGI 1 {len(body)} {snapshot._fnv64(body):016x}\n".encode("ascii")
                self.assertRaises(ValueError, snapshot.decode_snapshot, header + body)

    def test_canonical_maze_adapter(self):
        wall = worlds._make_obb(21, "maze_partition", "partition", (3, 0, -4), (3.15, 3.2, 2.6), (.6,) * 3)
        st = dataset._make_canonical_room_v1(1, [wall])
        st["objects"], _ = worlds._transform_world_rigid(st["objects"], [], 0, np.zeros(3))
        st["lights"][0].update(innerAngleDeg=15., outerAngleDeg=25., innerCos=math.cos(math.radians(15)),
                               outerCos=math.cos(math.radians(25)))
        st.update(layoutVersion="room_v1", case="maze", logicalFrame=0, worldSeed=0, doorOpen=1.,
                  camera=dict(id="Cd", eye=[5.8, 1.5, 1.6], target=[5., 0., -2.4], up=[0, 1, 0],
                              fovYDeg=50., near=.1, far=200.))
        # Capture schema/manifest checks belong to state.load_state. Exercise its validated output here.
        with patch.object(snapshot, "load_state", return_value=st):
            snap = snapshot.build_maze_snapshot("state.json")
            replay = snapshot.decode_snapshot(snapshot.encode_snapshot(snap))
            self.assertEqual(replay.state["camera"], st["camera"])
            self.assertEqual(replay.state["lights"], st["lights"])
            self.assertEqual(replay.state["objects"], st["objects"])
