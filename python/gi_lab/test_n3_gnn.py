"""Unit tests for M7-A Zero-Conserving Anchor GNN (n3_gnn.py).

Verifies:
  - Mathematical zero-energy conservation & subnormal safety
  - Zero dead/unused parameters via backward gradient flow (hops=2 & hops=3)
  - Rigid 3D translation & SE(2) yaw-rotation invariance
  - Adversarial input & alignment guards: 0-light states, permuted l_q_row_idx,
    permuted 4-state order, non-contiguous world_idx, negative mass/d_q/H1 NaN guards
  - Real run_e6_gnn with worldIndex/stateIndex, empty lamps, tol=1e-6, and metadata-leak negative control
  - Checkpoint serialization round-trip and R5 ModelBundle ONNX export parity
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from . import baselines, n3_gnn


def _make_synthetic_split(
    n_states: int = 2,
    a_cnt: int = 16,
    q_cnt: int = 8,
    k_deg: int = 4,
    lights_per_state=2,
    seed: int = 7,
    world_ids=None,
    state_ids=None,
):
    rng = np.random.default_rng(seed)
    r_cnt = a_cnt + q_cnt
    if isinstance(lights_per_state, int):
        n_lights = np.full(n_states, lights_per_state, dtype=np.int64)
    else:
        n_lights = np.asarray(lights_per_state, dtype=np.int64)
    n_sl = int(n_lights.sum())

    a_pos = rng.uniform(-3.0, 3.0, size=(n_states, a_cnt, 3)).astype(np.float32)
    a_nrm = rng.standard_normal(size=(n_states, a_cnt, 3)).astype(np.float32)
    a_nrm /= np.maximum(np.linalg.norm(a_nrm, axis=-1, keepdims=True), 1e-6)
    a_alb = rng.uniform(0.1, 0.85, size=(n_states, a_cnt, 3)).astype(np.float32)

    q_pos = rng.uniform(-3.0, 3.0, size=(n_states * q_cnt, 3)).astype(np.float32)
    q_nrm = rng.standard_normal(size=(n_states * q_cnt, 3)).astype(np.float32)
    q_nrm /= np.maximum(np.linalg.norm(q_nrm, axis=-1, keepdims=True), 1e-6)
    q_alb = rng.uniform(0.1, 0.85, size=(n_states * q_cnt, 3)).astype(np.float32)

    nbr = rng.integers(0, a_cnt, size=(n_states, r_cnt, k_deg), dtype=np.int32)
    mass = rng.uniform(0.01, 0.2, size=(n_states, r_cnt, k_deg)).astype(np.float32)
    vis = (rng.uniform(0.0, 1.0, size=(n_states, r_cnt, k_deg)) > 0.2).astype(bool)
    h0_a = rng.uniform(0.0, 0.05, size=(n_sl, a_cnt, 3)).astype(np.float32)

    f4 = rng.uniform(0.0, 0.05, size=(n_sl * q_cnt, 32)).astype(np.float32)
    q_row_idx = []
    l_light_idx = []
    q_nrm_sq = q_nrm.reshape(n_states, q_cnt, 3)
    f4_nrm = []
    for s in range(n_states):
        for li in range(int(n_lights[s])):
            q_row_idx.append(s * q_cnt + np.arange(q_cnt, dtype=np.int64))
            l_light_idx.append(np.full(q_cnt, li, dtype=np.int64))
            f4_nrm.append(q_nrm_sq[s])
    if n_sl > 0:
        l_q_row_idx = np.concatenate(q_row_idx)
        l_light_idx = np.concatenate(l_light_idx)
        f4[:, 24:27] = np.concatenate(f4_nrm, axis=0)
    else:
        l_q_row_idx = np.zeros((0,), dtype=np.int64)
        l_light_idx = np.zeros((0,), dtype=np.int64)

    d_unit = rng.uniform(0.0, 0.2, size=(n_sl * q_cnt,)).astype(np.float32)
    l_int = rng.uniform(0.5, 5.0, size=(n_sl * q_cnt, 3)).astype(np.float32)

    w_arr = np.zeros(n_states, dtype=np.int64) if world_ids is None else np.asarray(world_ids, dtype=np.int64)
    s_arr = np.arange(n_states, dtype=np.int64) if state_ids is None else np.asarray(state_ids, dtype=np.int64)
    t_ref = rng.uniform(0.0, 0.05, size=(n_sl * q_cnt, 3)).astype(np.float32)
    g_ref = baselines.aggregate_per_light_to_query(t_ref, l_int, l_q_row_idx, n_states * q_cnt).astype(np.float32)

    d = {
        "feat_E4": f4,
        "l_D_unit": d_unit,
        "l_intensity": l_int,
        "l_q_row_idx": l_q_row_idx,
        "l_light_idx": l_light_idx,
        "l_T_A": t_ref,
        "l_T_B": t_ref,
        "q_Gtot_A": g_ref,
        "q_Gtot_B": g_ref,
        "q_pos": q_pos,
        "q_nrm": q_nrm,
        "q_albedo": q_alb,
        "q_world_idx": np.repeat(w_arr, q_cnt),
        "q_state_idx": np.repeat(s_arr, q_cnt),
        "q_local_qidx": np.tile(np.arange(q_cnt, dtype=np.int64), n_states),
    }
    g = {
        "anchor_pos": a_pos,
        "anchor_normal": a_nrm,
        "anchor_albedo": a_alb,
        "anchor_area": np.ones((n_states, a_cnt), dtype=np.float32),
        "anchor_obj_id": np.ones((n_states, a_cnt), dtype=np.int32),
        "neighbor": nbr,
        "mass": mass,
        "vis_proxy": vis,
        "n_lights": n_lights,
        "h0_E4": h0_a,
    }
    return d, g


class TestZeroConservingAnchorGNN(unittest.TestCase):
    def test_exact_zero_energy_conservation_and_subnormal_safety(self):
        """With adversarial weights and huge unoccluded H1/H5/H7, closed rooms must output exact 0."""
        torch.manual_seed(42)
        d, g = _make_synthetic_split()
        d["feat_E4"][:, 0:3] = 0.0
        d["feat_E4"][:, 6:15] = 0.0
        d["feat_E4"][:, 18:21] = 0.0
        d["feat_E4"][:, 31] = 0.0
        d["feat_E4"][:, 3:6] = 50.0
        d["feat_E4"][:, 15:18] = 80.0
        d["feat_E4"][:, 21:24] = 99.0
        d["l_D_unit"][:] = 0.0
        g["h0_E4"][:] = 0.0

        cpu = torch.device("cpu")
        for arch_ver in ("v1", "v2_neumann"):
            for hops in (2, 3):
                model = n3_gnn.ZeroConservingAnchorGNN(
                    hops=hops, lat_ch=12, edge_h=16, node_h=24, read_h=32, arch_version=arch_ver,
                ).to(cpu)
                with torch.no_grad():
                    for name, p in model.named_parameters():
                        if "bias" in name:
                            p.fill_(2.5)
                        else:
                            p.normal_(0.0, 0.5)
                pack = n3_gnn.pack_gnn_graphs(d, g, cpu, include_targets=False)
                out = n3_gnn.eval_gnn_pack(model, pack)
                self.assertEqual(float(np.abs(out).max()), 0.0, f"Zero conservation violated for {arch_ver}/hops={hops}")

                g_sub = dict(g, h0_E4=np.full_like(g["h0_E4"], 4e-33))
                pack_sub = n3_gnn.pack_gnn_graphs(d, g_sub, cpu, include_targets=False)
                out_sub = n3_gnn.eval_gnn_pack(model, pack_sub)
                self.assertLess(float(np.abs(out_sub).max()), 1e-25, "Subnormal leak amplified!")

            # Open-sky physical boundary for v2_neumann: encl_cap==0 & H0==0 & D>0 -> strictly 0.0!
            if arch_ver == "v2_neumann":
                d_sky = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in d.items()}
                g_sky = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in g.items()}
                d_sky["l_D_unit"][:] = 2.5
                g_sky["vis_proxy"][:] = False
                m_sky = n3_gnn.ZeroConservingAnchorGNN(
                    hops=2, lat_ch=12, edge_h=16, node_h=24, read_h=32, arch_version="v2_neumann",
                ).to(cpu)
                with torch.no_grad():
                    for name, p in m_sky.named_parameters():
                        p.fill_(2.0) if "bias" in name else p.normal_(0.0, 0.5)
                out_sky = n3_gnn.eval_gnn_pack(m_sky, n3_gnn.pack_gnn_graphs(d_sky, g_sky, cpu, include_targets=False))
                self.assertEqual(float(np.abs(out_sky).max()), 0.0, "Open-sky zero-enclosure conservation violated!")

    def test_zero_dead_parameters_via_gradient_flow(self):
        """Every single model parameter must participate in backward gradient flow (hops=2 & hops=3)."""
        torch.manual_seed(3)
        d, g = _make_synthetic_split(n_states=2, a_cnt=16, q_cnt=8, k_deg=4, seed=9)
        cpu = torch.device("cpu")
        pack = n3_gnn.pack_gnn_graphs(d, g, cpu, include_targets=True)
        sl = torch.arange(pack["n_sl"], dtype=torch.long)
        for hops in (2, 3):
            model = n3_gnn.ZeroConservingAnchorGNN(hops=hops, lat_ch=8, edge_h=16, node_h=16, read_h=24).to(cpu)
            opt = torch.optim.Adam(model.parameters(), lr=1e-2)
            # 2 steps: step 1 moves zero-init identity heads off 0; step 2 backprops through every upstream layer
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                out = model(pack, sl)
                loss = ((out - pack["t_ref"]) ** 2).mean()
                loss.backward()
                opt.step()
            dead = [n for n, p in model.named_parameters() if p.grad is None or float(p.grad.abs().max()) == 0.0]
            self.assertEqual(dead, [], f"Dead/unused parameters in hops={hops}: {dead}")

    def test_rigid_translation_and_yaw_rotation_invariance(self):
        """Arbitrary 3D translation + Y-axis yaw rotation of positions & normals must not change GNN output."""
        torch.manual_seed(7)
        d, g = _make_synthetic_split(seed=13)
        cpu = torch.device("cpu")
        model = n3_gnn.ZeroConservingAnchorGNN(hops=2, lat_ch=12, edge_h=16, node_h=24, read_h=32).to(cpu)
        model.eval()

        pack0 = n3_gnn.pack_gnn_graphs(d, g, cpu, include_targets=False)
        out0 = n3_gnn.eval_gnn_pack(model, pack0)

        rad = math.radians(73.0)
        c, s = math.cos(rad), math.sin(rad)
        shift = np.array([4.75, 1.25, -3.5], dtype=np.float32)

        def rot_y(v):
            r = v.copy()
            r[..., 0] = c * v[..., 0] + s * v[..., 2]
            r[..., 2] = -s * v[..., 0] + c * v[..., 2]
            return r

        d2 = dict(d)
        d2["q_pos"] = rot_y(d["q_pos"]) + shift
        d2["q_nrm"] = rot_y(d["q_nrm"])
        d2["feat_E4"] = d["feat_E4"].copy()
        d2["feat_E4"][:, 24:27] = rot_y(d["feat_E4"][:, 24:27])

        g2 = dict(g)
        g2["anchor_pos"] = rot_y(g["anchor_pos"]) + shift
        g2["anchor_normal"] = rot_y(g["anchor_normal"])

        pack2 = n3_gnn.pack_gnn_graphs(d2, g2, cpu, include_targets=False)
        out2 = n3_gnn.eval_gnn_pack(model, pack2)
        self.assertLess(float(np.abs(out0 - out2).max()), 1e-5)

    def test_adversarial_zero_lights_alignment_noncontiguous_and_nan_guards(self):
        """Verifies P1-3 & P1-4 fixes: 0-light states, alignment validation, non-contiguous worlds, NaN clamps."""
        cpu = torch.device("cpu")
        model = n3_gnn.ZeroConservingAnchorGNN(hops=2, lat_ch=8, edge_h=16, node_h=16, read_h=24).to(cpu)
        model.eval()
        ckpt = {
            "arch": "ZeroConservingAnchorGNN",
            "config": model.config_dict(),
            "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "seed": 11,
        }

        # 1. All-0-light state must return empty T (0, 3) and zero G cleanly
        d0, g0 = _make_synthetic_split(n_states=2, lights_per_state=[0, 0], seed=31)
        g_out0, t_out0 = n3_gnn.predict_gnn_model(ckpt, d0, g0, cpu)
        self.assertEqual(t_out0.shape, (0, 3))
        self.assertEqual(g_out0.shape, (16, 3))
        self.assertEqual(float(np.abs(g_out0).max()), 0.0)

        # 2. Permuted l_q_row_idx must raise ValueError (never silently misalign)
        d_bad, g_bad = _make_synthetic_split(n_states=2, seed=32)
        d_bad["l_q_row_idx"] = d_bad["l_q_row_idx"][::-1].copy()
        with self.assertRaises(ValueError):
            n3_gnn.pack_gnn_graphs(d_bad, g_bad, cpu, include_targets=False)

        # 3. Permuted 4-state order (q_state_idx=[0, 3, 1, 2]) must preserve exact state alignment!
        d4a, g4a = _make_synthetic_split(n_states=4, state_ids=[0, 1, 2, 3], seed=33)
        d4b = dict(d4a, q_state_idx=np.repeat(np.array([0, 3, 1, 2], dtype=np.int64), 8))
        out4a = n3_gnn.eval_gnn_pack(model, n3_gnn.pack_gnn_graphs(d4a, g4a, cpu, include_targets=False))
        out4b = n3_gnn.eval_gnn_pack(model, n3_gnn.pack_gnn_graphs(d4b, g4a, cpu, include_targets=False))
        self.assertEqual(float(np.abs(out4a - out4b).max()), 0.0)

        # 4. Non-contiguous world_idx={5, 9} produces sl_w == 1.0 and trains cleanly without NaN
        d_nc, g_nc = _make_synthetic_split(n_states=2, world_ids=[5, 9], state_ids=[0, 0], seed=34)
        p_nc = n3_gnn.pack_gnn_graphs(d_nc, g_nc, cpu, include_targets=True)
        self.assertTrue(np.allclose(p_nc["sl_w"].numpy(), 1.0, atol=1e-6))
        ck_nc = n3_gnn.train_gnn_single_seed(
            p_nc, p_nc, d_nc, seed=11, device=cpu,
            hops=2, lat_ch=8, edge_h=16, node_h=16, read_h=24, max_steps=4, eval_every=2, batch_graphs=2,
        )
        self.assertTrue(math.isfinite(ck_nc["val_world_mse"]))

        # 5. Negative mass raises ValueError in pack_gnn_graphs; negative d_q / H1 stays finite in forward_tensors
        d_neg, g_neg = _make_synthetic_split(n_states=1, seed=35)
        g_neg_mass = dict(g_neg, mass=np.full_like(g_neg["mass"], -0.2))
        with self.assertRaises(ValueError):
            n3_gnn.pack_gnn_graphs(d_neg, g_neg_mass, cpu, include_targets=False)

        pack_ok = n3_gnn.pack_gnn_graphs(d_neg, g_neg, cpu, include_targets=False)
        pack_jit = dict(pack_ok)
        pack_jit["d_q"] = torch.full_like(pack_ok["d_q"], -1e-4)
        f4_jit = pack_ok["f4_q"].clone()
        f4_jit[:, :, 3:6] = -1e-5
        pack_jit["f4_q"] = f4_jit
        out_jit = n3_gnn.eval_gnn_pack(model, pack_jit)
        self.assertTrue(np.isfinite(out_jit).all())

    def test_e6_invariance_and_metadata_leak_negative_control(self):
        """run_e6_gnn must pass with real worldIndex/stateIndex at atol=1e-6 and fail if stateIndex leaks."""
        torch.manual_seed(17)
        cpu = torch.device("cpu")
        model = n3_gnn.ZeroConservingAnchorGNN(hops=2, lat_ch=8, edge_h=16, node_h=16, read_h=24).to(cpu)
        ckpt = {
            "arch": "ZeroConservingAnchorGNN",
            "config": model.config_dict(),
            "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "seed": 11,
        }
        res = n3_gnn.run_e6_gnn(ckpt, cpu, anchor_count=32, neighbors=8)
        self.assertTrue(res["pass"], f"run_e6_gnn failed: {res}")
        self.assertEqual(res["atol"], 1e-6)
        self.assertEqual(res["door_direct_peak"], 0.0)
        self.assertEqual(res["closed_interior_max"], 0.0)
        self.assertEqual(res["max_abs"]["empty"], 0.0)

        # Negative control: inject a deliberate q_state_idx leak -> run_e6_gnn MUST fail!
        def leaky_eval(m, d_dict, b3, dev):
            p = n3_gnn.pack_gnn_graphs(d_dict, b3, dev, include_targets=False)
            t = n3_gnn.eval_gnn_pack(m, p)
            if t.size > 0 and int(d_dict["q_state_idx"][0]) == 3:
                t = t + 0.05
            g = baselines.aggregate_per_light_to_query(t, d_dict["l_intensity"], d_dict["l_q_row_idx"], len(d_dict["q_pos"]))
            return g, t

        res_bad = n3_gnn.run_e6_gnn(ckpt, cpu, anchor_count=32, neighbors=8, eval_override=leaky_eval)
        self.assertFalse(res_bad["pass"], "run_e6_gnn failed to detect injected stateIndex leak!")

    def test_checkpoint_roundtrip_and_onnx_bundle_export(self):
        """Checkpoint save/load must be bit-identical and ONNX ModelBundle must match PyTorch within 1e-5."""
        torch.manual_seed(99)
        d, g = _make_synthetic_split(n_states=1, a_cnt=16, q_cnt=8, k_deg=4, seed=21)
        cpu = torch.device("cpu")
        model = n3_gnn.ZeroConservingAnchorGNN(hops=2, lat_ch=8, edge_h=16, node_h=16, read_h=24).to(cpu)
        model.eval()
        ckpt = {
            "arch": "ZeroConservingAnchorGNN",
            "config": model.config_dict(),
            "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "seed": 11,
        }
        with tempfile.TemporaryDirectory(prefix="mnr_gnn_test_") as tmp:
            p_ck = Path(tmp) / "gnn.npz"
            n3_gnn.save_gnn_checkpoint(ckpt, p_ck)
            ck2 = n3_gnn.load_gnn_checkpoint(p_ck)
            g1, t1 = n3_gnn.predict_gnn_model(ckpt, d, g, cpu)
            g2, t2 = n3_gnn.predict_gnn_model(ck2, d, g, cpu)
            self.assertEqual(float(np.abs(t1 - t2).max()), 0.0)
            self.assertEqual(float(np.abs(g1 - g2).max()), 0.0)

            b_dir = Path(tmp) / "bundle"
            manifest_path = n3_gnn.export_gnn_model_bundle(ck2, d, g, b_dir, bundle_id="test_gnn_unit", sl_index=0)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema_version"], 1)
            self.assertEqual(len(manifest["inputs"]), 10)
            self.assertEqual(len(manifest["outputs"]), 1)
            self.assertLessEqual(manifest["golden"]["max_abs_err"], 1e-5)
            self.assertTrue((b_dir / "model.onnx").exists())

            try:
                import onnxruntime as ort
            except ImportError:
                self.skipTest("onnxruntime not installed")
            sess = ort.InferenceSession(str(b_dir / "model.onnx"), providers=["CPUExecutionProvider"])
            feeds = {}
            for inp, fn in zip(manifest["inputs"], manifest["golden"]["inputs_f64"]):
                arr = np.fromfile(b_dir / fn, dtype=np.float64).reshape(inp["shape"])
                feeds[inp["name"]] = arr.astype(np.int8 if inp["dtype"] == "int8" else np.float32)
            ort_out = sess.run(None, feeds)[0]
            ref_out = np.fromfile(b_dir / manifest["golden"]["outputs_f64"][0], dtype=np.float64).reshape(ort_out.shape)
            self.assertLess(float(np.abs(ort_out.astype(np.float64) - ref_out).max()), 1e-5)

    def test_export_mnrw_rejects_legacy_v1_by_default(self):
        """GPU shaders execute v2_neumann; export_gnn_2h_mnrw must reject v1 checkpoints unless explicitly opted in."""
        from . import export_lab_gnn_weights

        cpu = torch.device("cpu")
        with tempfile.TemporaryDirectory(prefix="mnr_gnn_exp_") as tmp:
            m_v1 = n3_gnn.ZeroConservingAnchorGNN(
                hops=2, lat_ch=16, edge_h=32, node_h=64, read_h=96,
                use_maxpool=True, use_direct=True, arch_version="v1",
            ).to(cpu)
            ck_v1_path = Path(tmp) / "v1.npz"
            n3_gnn.save_gnn_checkpoint({
                "arch": "ZeroConservingAnchorGNN",
                "config": m_v1.config_dict(),
                "state_dict": {k: v.detach().cpu().clone() for k, v in m_v1.state_dict().items()},
                "seed": 11,
            }, ck_v1_path)
            with self.assertRaises(ValueError):
                export_lab_gnn_weights.export_gnn_2h_mnrw(ck_v1_path, Path(tmp) / "bad.mnrw")

            m_v2 = n3_gnn.ZeroConservingAnchorGNN(
                hops=2, lat_ch=16, edge_h=32, node_h=64, read_h=96,
                use_maxpool=True, use_direct=True, arch_version="v2_neumann",
            ).to(cpu)
            ck_v2_path = Path(tmp) / "v2.npz"
            n3_gnn.save_gnn_checkpoint({
                "arch": "ZeroConservingAnchorGNN",
                "config": m_v2.config_dict(),
                "state_dict": {k: v.detach().cpu().clone() for k, v in m_v2.state_dict().items()},
                "seed": 11,
            }, ck_v2_path)
            n = export_lab_gnn_weights.export_gnn_2h_mnrw(ck_v2_path, Path(tmp) / "ok.mnrw")
            self.assertEqual(n, export_lab_gnn_weights.TOTAL_GNN_2H_FLOATS)


if __name__ == "__main__":
    unittest.main()
