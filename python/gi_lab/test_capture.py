"""CPU-only capture regressions: python -B -m unittest python.gi_lab.test_capture"""

from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import capture_check
from .geometry import LabObbScene
from .reference import compute_frame_reference
from .state import (build_box_model_matrix_np, compute_view_key, compute_world_key, load_manifest,
                    load_pfm, load_state, save_pfm_atomic, validate_state, write_bytes_atomic, write_json_atomic)

CPU = torch.device("cpu")
OID = 0xf1234567


def _fixture(root, version=2, *, first=60, count=2, images=True):
    """A wall and camera translating together. Every primary ray hits z=-2 at depth .25."""
    w, h = 9, 7
    common = dict(schemaVersion=version, scene="DynamicGI_Lab", layoutVersion="arbitrary_layout",
                  case="replay_pose", worldSeed=12345, solver="none", hasPrediction=False,
                  calibrateMode=version == 1, renderExtent=[w, h], displayExtent=[18, 12],
                  units="linear_rgb_irradiance_over_pi_before_receiver_albedo", albedoSource="exact_object_id_material")
    manifest = dict(common, complete=True, frameCount=count, frames=[], cli="test")
    if version == 2:
        manifest["rhiBackend"] = "Vulkan"
    previous = None
    for i in range(count):
        fi = first + i
        has_images = images and i == count - 1
        x = i * .25
        view = np.eye(4, dtype=np.float32)
        view[0, 3] = -x
        proj = np.array([[2/3, 0, 0, 0], [0, -1, 0, 0], [0, 0, .5, 1.5], [0, 0, -1, 0]], np.float32)
        jitter = [.25, -.25] if version == 2 else [0, 0]
        pj = proj.copy()
        pj[:2, 2] = 2 * np.array(jitter) / [w, h]
        vp, vpj = proj @ view, pj @ view
        camera = dict(id="custom", eye=[x, 0, 0], target=[x, 0, -1], up=[0, 1, 0], fovYDeg=90,
                      near=1, far=3, reversedZ=True, jitterPx=jitter,
                      primaryRayMatrix="viewProjJittered" if version == 2 else "viewProjUnjittered",
                      matrixOrder="row-major-array-times-column-vector", view=view.tolist(),
                      proj=proj.tolist(), projJittered=pj.tolist(), viewProj=vp.tolist(),
                      viewProjJittered=vpj.tolist(), invViewProj=np.linalg.inv(vp).tolist(),
                      prevViewProj=previous["camera"]["viewProj"] if previous else vp.tolist())
        if version == 2:
            camera["invViewProjJittered"] = np.linalg.inv(vpj).tolist()
        o = dict(id=OID, name="panel", type="obb", role="wall", center=[x, 0, -2.5],
                 size=[8, 8, 1], albedo=[.4, .6, .8], yawDeg=0)
        o["model"] = build_box_model_matrix_np(o["center"], o["size"], 0).tolist()
        o["prevModel"] = previous["objects"][0]["model"] if previous else o["model"]
        probe = dict(name="Q0", position=[x, 0, -2], normal=[0, 0, 1], surfaceObjectId=OID)
        st = dict(common, rhiBackend="Vulkan", camera=camera, timeSec=fi/60, doorOpen=.5,
                  albedoPfmQuantization="R8G8B8A8_UNORM", directPfmFormat="R32G32B32A32_SFLOAT",
                  actualSwitches=dict(shadows=False, gtao=False, ibl=False, translucency=False, bloom=False,
                                      taa=False, jitter=version == 2, giMode=0, neuralMode=0, exposure=1, tonemapMode=0),
                  objects=[o], lights=[], probes=[dict(probe, attachedToObject=False)])
        frame = dict(logicalFrame=fi, previousLogicalFrame=fi-1 if i else fi, historyReset=not i,
                     worldKey=compute_world_key(st), viewKey=compute_view_key(st))
        if version == 2:
            frame.update(cameraId=camera["id"], hasImages=has_images)
        st.update(frame, physicalStateVersion=frame["worldKey"])
        manifest["frames"].append(dict(frame, hasImages=has_images, dir=f"frames/{fi:06d}"))
        previous = st
        pr = dict(probe, analyticDirectD=[0]*3, lightVisible=[], inFrustum=True, predictedG=None,
                  projectedUv=[.5 - jitter[0]/w, .5 - jitter[1]/h],
                  rasterVisibility="visible" if has_images else "not_captured",
                  rasterPixel=[4, 3] if has_images else None, rasterDirectD=[0]*3 if has_images else None)
        pd = dict(schemaVersion=version, logicalFrame=fi, worldKey=frame["worldKey"], solver="none",
                  hasPrediction=False, rhiBackend="Vulkan", backend="LabDirectPass_FP32", probes=[pr])
        if version == 2:
            pd.update(common)
            pd.update(frame, timeSec=fi/60)
        folder = root / manifest["frames"][-1]["dir"]
        write_json_atomic(folder / "state.json", st)
        write_json_atomic(folder / "probes.json", pd)
        if has_images:
            write_bytes_atomic(folder / "id.u32", np.full((h, w), OID, dtype="<u4").tobytes())
            save_pfm_atomic(folder / "depth.pfm", np.full((h, w), .25))
            save_pfm_atomic(folder / "normal.pfm", np.tile(probe["normal"], (h, w, 1)))
            save_pfm_atomic(folder / "albedo.pfm", np.tile(o["albedo"], (h, w, 1)))
            for key in ("motion", "direct", "indirect_raw", "lit_linear"):
                save_pfm_atomic(folder / f"{key}.pfm", np.zeros((h, w, 3)))
    write_json_atomic(root / "manifest.json", manifest)
    return manifest


class CaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_cpp_hash_vectors(self):
        # RunDynamicGiLabCpuSelfTest's asymmetric FP32 matrices and door f60 OBBs.
        cam = dict(view=[[1, 0, 0, -2.5], [0, 1, 0, 0], [-0., 0, 1, 0], [0, 0, 0, 1]],
                   projJittered=[[1.25, 0, .125, 0], [0, -2, -.25, 0], [0, 0, .125, .25], [0, 0, -1, 0]])
        st = dict(schemaVersion=2, layoutVersion="room_v1", worldSeed=0, camera=cam, renderExtent=[321, 181])
        self.assertEqual(compute_view_key(st), "0x32f6c09e06e4b6ba")
        geometry = [(1.275, -.1, 0, 10.55, .2, 8.3), (3.2375, 3.275, 0, 6.625, .15, 8.3),
                    (6.475, 1.6, 0, .15, 3.2, 8.3), (3.1625, 1.6, -4.075, 6.475, 3.2, .15),
                    (3.1625, 1.6, 4.075, 6.475, 3.2, .15), (0, 1.2, -2.4, .15, 2.4, 3.2),
                    (0, 2.8, 0, .15, .8, 8), (-.0575, 1.2, 1.6, .035, 2.4, 1.6),
                    (.0575, 1.2, 1.6, .035, 2.4, 1.6), (0, 1.2, 3.2, .15, 2.4, 1.6),
                    (0, 1.2, .8, .08, 2.4, 1.6)]
        colors = {10: [.5]*3, 13: [.72, .08, .06], 14: [.08, .65, .1], 20: [.32]*3}
        st["objects"] = [dict(id=i, center=g[:3], size=g[3:], yawDeg=0, albedo=colors.get(i, [.6]*3))
                         for i, g in enumerate(geometry, 10)]
        lamp = dict(id="L0", type="point", position=[-1.6, 1.6, 0], axis=[0, -1, 0], intensityRgb=[24]*3,
                    softeningSq=.04, innerCos=math.cos(math.radians(15)), outerCos=math.cos(math.radians(25)))
        st["lights"] = [lamp]
        self.assertEqual(compute_world_key(dict(st, schemaVersion=1)), "0x439d9a8a49140e8b")
        self.assertEqual(compute_world_key(st), "0x7546a43c8cff347d")
        lamp["id"] = "L1"
        self.assertEqual(compute_world_key(st), "0xe1bfbd47273c6f7e")

    def test_legacy_and_current_black_with_history(self):
        for version in (1, 2):
            _fixture(self.root, version)
            report = capture_check.check_run(self.root, CPU)
            self.assertTrue(report["passed"], report)
            self.assertEqual(report["imageFramesChecked"], 1)
            self.assertTrue(report["frames"][-1]["motion"]["checked"])
            ref = compute_frame_reference(self.root, 61, CPU, bounces=1, spp_probes=1, spp_images=1)
            self.assertEqual(ref["imageSummary"]["validPixels"], 63)
            self.assertEqual(ref["probes"][0]["D"], [0]*3)

    def test_manual_frame_and_limits(self):
        manifest = _fixture(self.root, first=1234567, count=1)
        self.assertTrue(capture_check.check_captured_frame(self.root, manifest["frames"][0], CPU)["passed"])
        st = load_state(self.root / "frames/1234567/state.json")
        st["objects"].extend(dict(st["objects"][0], id=i+1) for i in range(63))
        st["lights"] = [dict(id=f"L{i}", type="point", position=[0, 0, 0], axis=[0, -1, 0], intensityRgb=[0]*3,
                             softeningSq=.04, innerCos=-1, outerCos=-1, innerAngleDeg=180, outerAngleDeg=180)
                        for i in range(16)]
        st["worldKey"] = st["physicalStateVersion"] = compute_world_key(st)
        validate_state(st)
        for key in ("objects", "lights"):
            bad = deepcopy(st)
            bad[key].append(dict(st[key][0], id=99 if key == "objects" else "L16"))
            bad["worldKey"] = bad["physicalStateVersion"] = compute_world_key(bad)
            self.assertRaises(ValueError, validate_state, bad)
        st["lights"][0]["id"] = "L1"
        self.assertRaisesRegex(ValueError, "duplicate", validate_state, st)

    def test_visible_zero_power_lamp(self):
        m = _fixture(self.root, count=1)
        folder = self.root / m["frames"][0]["dir"]
        st = load_state(folder / "state.json")
        pd = json.loads((folder / "probes.json").read_text())
        st["lights"] = [dict(id="L9", type="spot", position=[0, 0, 0], axis=[0, 0, -1], intensityRgb=[0]*3,
                             softeningSq=.04, innerCos=1, outerCos=.5, innerAngleDeg=0, outerAngleDeg=60)]
        key = compute_world_key(st)
        m["frames"][0]["worldKey"] = st["worldKey"] = st["physicalStateVersion"] = pd["worldKey"] = key
        pd["probes"][0]["lightVisible"] = [True]
        write_json_atomic(self.root / "manifest.json", m)
        write_json_atomic(folder / "state.json", st)
        write_json_atomic(folder / "probes.json", pd)
        self.assertTrue(capture_check.check_run(self.root, CPU)["passed"])
        pd["probes"][0]["lightVisible"] = [False]
        write_json_atomic(folder / "probes.json", pd)
        self.assertRaisesRegex(ValueError, "visibility", capture_check.check_run, self.root, CPU)
        st["lights"][0]["id"] = "L8"
        self.assertRaisesRegex(ValueError, "worldKey", validate_state, st)

    def test_live_ui_snapshot_and_strict_json(self):
        m = _fixture(self.root, count=1)
        m["frames"][0]["historyReset"] = False
        path = self.root / "manifest.json"
        write_json_atomic(path, m)
        self.assertRaisesRegex(ValueError, "first frame", load_manifest, self.root)
        m["cli"] = "interactive_ui_capture"
        write_json_atomic(path, m)
        for name in ("state.json", "probes.json"):
            docpath = self.root / m["frames"][0]["dir"] / name
            write_json_atomic(docpath, dict(json.loads(docpath.read_text()), historyReset=False))
        self.assertTrue(capture_check.check_run(self.root, CPU)["passed"])
        for extra in ('"complete": false', '"unused": 1e999'):
            path.write_text("{" + extra + "," + json.dumps(m)[1:], encoding="utf-8")
            self.assertRaises(ValueError, load_manifest, self.root)

    def test_incomplete_empty_repeated_redirected_and_unlisted(self):
        m = _fixture(self.root)
        a, b = m["frames"]
        path = self.root / "manifest.json"
        for invalid in (dict(complete=False), dict(complete="true"), dict(frameCount=1),
                        dict(frames=[], frameCount=0), dict(frames=[a, a]), dict(frames=[b, a]),
                        dict(frames=[a, dict(b, dir="frames/../frames/000061")]),
                        dict(frames=[a, dict(b, logicalFrame=62, previousLogicalFrame=61, dir="frames/000062")])):
            with self.subTest(invalid=invalid):
                write_json_atomic(path, dict(m, **invalid))
                self.assertRaises(ValueError, load_manifest, self.root)
        write_json_atomic(path, dict(m, frames=[a], frameCount=1))
        stale = self.root / b["dir"]
        self.assertRaises(ValueError, load_state, stale / "state.json")
        self.assertRaises(ValueError, load_pfm, stale / "depth.pfm")
        self.assertRaises(ValueError, capture_check.check_captured_frame, self.root, b, CPU)
        save_pfm_atomic(self.root / a["dir"] / "depth.pfm", np.ones((7, 9)))
        self.assertRaisesRegex(ValueError, "stale", capture_check.check_run, self.root, CPU, True)

    def test_cross_document_corruption(self):
        _fixture(self.root)
        self.assertTrue(capture_check.check_run(self.root, CPU)["passed"])
        folder = self.root / "frames/000061"
        cases = {
            self.root / "manifest.json": [("case", "another"), ("rhiBackend", "Metal"), ("frames.1.worldKey", "0x"+"0"*16)],
            folder / "state.json": [
                ("timeSec", 0), ("worldSeed", 42), ("camera.id", "C0"), ("camera.eye.0", 2),
                ("camera.fovYDeg", 50), ("camera.near", 1.2), ("camera.far", 30), ("camera.jitterPx.0", 0),
                ("camera.invViewProjJittered.0.1", .1), ("camera.viewProj.0.1", .1), ("camera.prevViewProj.0.3", 2),
                ("objects.0.prevModel.0.3", 2), ("objects.0.albedo.0", .3), ("objects.0.id", 0),
                ("actualSwitches.exposure", float("inf")), ("objects.0.model.1.1", float("nan"))],
            folder / "probes.json": [
                ("viewKey", "0x"+"f"*16), ("logicalFrame", 60), ("previousLogicalFrame", 61), ("probes", []),
                ("probes.0.surfaceObjectId", 1), ("probes.0.name", "Q1"), ("probes.0.normal.1", 1),
                ("probes.0.projectedUv.0", .7), ("probes.0.rasterPixel.1", 1), ("probes.0.rasterDirectD.2", 1),
                ("probes.0.analyticDirectD.0", float("nan")), ("probes.0.lightVisible", [True])],
        }
        for path, changes in cases.items():
            original = json.loads(path.read_text())
            for key, value in changes:
                with self.subTest(file=path.name, key=key):
                    doc = deepcopy(original)
                    target = doc
                    parts = [int(k) if k.isdigit() else k for k in key.split(".")]
                    for k in parts[:-1]:
                        target = target[k]
                    target[parts[-1]] = value
                    path.write_text(json.dumps(doc), encoding="utf-8")
                    self.assertRaises(ValueError, capture_check.check_run, self.root, CPU)
                    write_json_atomic(path, original)
        self.assertFalse(json.loads((self.root / "eval/capture_check.json").read_text())["passed"])

    def test_no_empty_or_nonfinite_success(self):
        _fixture(self.root, count=1, images=False)
        self.assertFalse(capture_check.check_run(self.root, CPU)["passed"])
        self.assertTrue(capture_check.check_run(self.root, CPU, True)["passed"])
        with patch.object(LabObbScene, "eval_direct", return_value=torch.full((1, 3), float("nan"))):
            self.assertRaisesRegex(ValueError, "non-finite", capture_check.check_run, self.root, CPU, True)
        _fixture(self.root, count=1)
        with patch.object(capture_check, "compute_shadow_edge_mask", return_value=np.ones((7, 9), bool)):
            self.assertRaisesRegex(ValueError, "no non-shadow", capture_check.check_run, self.root, CPU)
        folder = self.root / "frames/000060"
        save_pfm_atomic(folder / "depth.pfm", np.zeros((7, 9)))
        self.assertRaisesRegex(ValueError, "empty", capture_check.check_run, self.root, CPU)
        save_pfm_atomic(folder / "depth.pfm", np.zeros((7, 9, 3)))
        self.assertRaisesRegex(ValueError, "channels", capture_check.check_run, self.root, CPU)
        write_bytes_atomic(folder / "depth.pfm", b"Pf\n9 7\nnan\n" + bytes(7*9*4))
        self.assertRaisesRegex(ValueError, "scale", capture_check.check_run, self.root, CPU)

    def test_m8_solver_prediction_and_gnn_weights_abi(self):
        # Verify M8 solvers ("b3", "n3_gnn") require hasPrediction=True and valid predictedG on visible probes,
        # while rejecting mismatched hasPrediction or non-finite/negative predictedG.
        for solver in ("b3", "n3_gnn"):
            sub = self.root / f"run_{solver}"
            m = _fixture(sub, count=1)
            folder = sub / m["frames"][0]["dir"]
            st = load_state(folder / "state.json")
            pd = json.loads((folder / "probes.json").read_text())
            m["solver"] = st["solver"] = pd["solver"] = solver
            m["hasPrediction"] = st["hasPrediction"] = pd["hasPrediction"] = True
            pd["probes"][0]["predictedG"] = [0.05, 0.10, 0.15]
            write_json_atomic(sub / "manifest.json", m)
            write_json_atomic(folder / "state.json", st)
            write_json_atomic(folder / "probes.json", pd)
            validate_state(st)
            self.assertEqual(load_manifest(sub)["solver"], solver)

            # Fail-closed: solver != none with hasPrediction=False must fail
            bad_st = dict(st, hasPrediction=False)
            self.assertRaisesRegex(ValueError, "unsupported solver/prediction", validate_state, bad_st)

            # Fail-closed: negative or NaN predictedG in probes.json must fail capture_check
            for bad_val in ([-0.01, 0.0, 0.0], [float("nan"), 0.0, 0.0], None):
                bad_pd = deepcopy(pd)
                bad_pd["probes"][0]["predictedG"] = bad_val
                (folder / "probes.json").write_text(json.dumps(bad_pd), encoding="utf-8")
                self.assertRaises(ValueError, capture_check.check_run, sub, CPU)
            write_json_atomic(folder / "probes.json", pd)

        # Verify shipped default_lab_gnn_2h.mnrw matches the canonical 28-tensor FP32 ABI
        from .export_lab_gnn_weights import CANONICAL_GNN_2H_SPEC, TOTAL_GNN_2H_FLOATS
        from python.mnr_format import load_mnrw
        weights_path = Path(__file__).resolve().parents[2] / "assets" / "weights" / "default_lab_gnn_2h.mnrw"
        self.assertTrue(weights_path.is_file(), f"Missing shipped M8 GNN weights: {weights_path}")
        loaded = load_mnrw(str(weights_path))
        self.assertEqual(len(loaded), len(CANONICAL_GNN_2H_SPEC))
        total_floats = 0
        for name, shape, _ in CANONICAL_GNN_2H_SPEC:
            self.assertIn(name, loaded)
            arr = np.asarray(loaded[name], dtype=np.float32)
            self.assertEqual(arr.size, int(np.prod(shape)))
            self.assertTrue(np.isfinite(arr).all(), f"Non-finite weights in {name}")
            total_floats += arr.size
        self.assertEqual(total_floats, TOTAL_GNN_2H_FLOATS)


if __name__ == "__main__":
    unittest.main()
