"""FP64 multi-bounce path-tracing reference for DynamicGI_Lab (reads C++ exported state.json ONLY)."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .evaluate import LUMA_WEIGHTS, ab_noise_stats
from .geometry import LabObbScene
from .state import (
    load_id_u32,
    load_manifest,
    load_pfm,
    load_state,
    save_pfm_atomic,
    unproject_depth_to_world,
    write_json_atomic,
)


def cosine_hemisphere(n: torch.Tensor, axes: torch.Tensor) -> torch.Tensor:
    u = torch.rand((n.shape[0], 1), device=n.device, dtype=n.dtype)
    v = torch.rand((n.shape[0], 1), device=n.device, dtype=n.dtype)
    r = u.sqrt()
    phi = v * (2.0 * math.pi)
    up = torch.where(n[:, 1:2].abs() > 0.99, axes[0:1], axes[1:2])
    t = torch.linalg.cross(up, n)
    t = t / t.norm(dim=-1, keepdim=True).clamp_min(1e-14)
    b = torch.linalg.cross(n, t)
    return t * (r * phi.cos()) + b * (r * phi.sin()) + n * (1.0 - u).sqrt()


@torch.no_grad()
def trace_indirect_batches(
    scene: LabObbScene,
    positions: np.ndarray,
    normals: np.ndarray,
    obj_ids: Optional[np.ndarray],
    bounces: int,
    spp_per_batch: int,
    seeds: Tuple[int, int] = (17011, 17012),
    eps: float = 1e-5,
    max_rays_per_chunk: int = 131072,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Traces exact FP64 cosine-hemisphere multi-bounce G[b] for N query points across two independent batches.
    Returns (direct_D [N,3], g_batch_A [N,B,3], g_batch_B [N,B,3])."""
    device = scene.device
    dtype = scene.dtype
    n_pts = int(positions.shape[0])
    p_all = torch.tensor(positions, device=device, dtype=dtype)
    n_all = torch.tensor(normals, device=device, dtype=dtype)
    n_all = n_all / n_all.norm(dim=-1, keepdim=True).clamp_min(1e-14)
    id_all = torch.tensor(obj_ids, device=device, dtype=torch.int64) if obj_ids is not None else None

    # Exact direct D in chunks so large images never OOM
    d_out = torch.zeros((n_pts, 3), device=device, dtype=dtype)
    d_chunk = max(1, min(n_pts, 65536))
    for s0 in range(0, n_pts, d_chunk):
        s1 = min(n_pts, s0 + d_chunk)
        excl = id_all[s0:s1] if id_all is not None else None
        d_out[s0:s1] = scene.eval_direct(p_all[s0:s1], n_all[s0:s1], eps=eps, exclude_obj_id=excl)

    batches = []
    if not scene.lights or bounces <= 0 or spp_per_batch <= 0:
        z = np.zeros((n_pts, bounces, 3), dtype=np.float64)
        return d_out.cpu().numpy(), z, z.copy()

    for seed in seeds:
        torch.manual_seed(int(seed))
        g_sum = torch.zeros((n_pts, bounces, 3), device=device, dtype=dtype)

        # Tile over points & spp so active rays <= max_rays_per_chunk
        pts_per_tile = max(1, min(n_pts, max(1, max_rays_per_chunk // max(1, min(spp_per_batch, 256)))))
        spp_per_step = max(1, min(spp_per_batch, max_rays_per_chunk // pts_per_tile))

        for p0 in range(0, n_pts, pts_per_tile):
            p1 = min(n_pts, p0 + pts_per_tile)
            np_tile = p1 - p0
            p_tile = p_all[p0:p1]
            n_tile = n_all[p0:p1]
            id_tile = id_all[p0:p1] if id_all is not None else None

            for sp0 in range(0, spp_per_batch, spp_per_step):
                m = min(spp_per_step, spp_per_batch - sp0)
                x = p_tile.repeat_interleave(m, dim=0)
                n = n_tile.repeat_interleave(m, dim=0)
                cur_id = id_tile.repeat_interleave(m, dim=0) if id_tile is not None else None
                wt = torch.ones_like(x)
                alive = torch.ones((x.shape[0],), device=device, dtype=torch.bool)

                for b in range(bounces):
                    wi = cosine_hemisphere(n, scene.axes)
                    hit, _, x_hit, n_hit, rho, hit_id = scene.first_hit(
                        x + eps * n, wi, exclude_obj_id=cur_id
                    )
                    alive = alive & hit
                    if not alive.any():
                        break
                    wt = wt * rho * alive[:, None].to(dtype)
                    x = x_hit
                    n = n_hit
                    cur_id = hit_id
                    d_hit = scene.eval_direct(x, n, eps=eps, exclude_obj_id=cur_id)
                    contrib = wt * d_hit
                    g_sum[p0:p1, b, :] += contrib.view(np_tile, m, 3).sum(dim=1)

        g_sum /= float(spp_per_batch)
        batches.append(g_sum.cpu().numpy())

    return d_out.cpu().numpy(), batches[0], batches[1]


def compute_frame_reference(
    run_dir: Path,
    frame_idx: int,
    device: torch.device,
    bounces: int = 16,
    spp_probes: int = 4096,
    spp_images: int = 0,
    seeds: Tuple[int, int] = (17011, 17012),
    eps: float = 1e-5,
) -> Dict:
    frame_dir = run_dir / "frames" / f"{frame_idx:06d}"
    state = load_state(frame_dir / "state.json")
    scene = LabObbScene(state, device)
    ref_dir = run_dir / "ref" / f"{frame_idx:06d}"
    ref_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    # 1. Exact world probes
    probes = state.get("probes", [])
    probe_results: List[Dict] = []
    if probes:
        p_pos = np.array([p["position"] for p in probes], dtype=np.float64)
        p_nrm = np.array([p["normal"] for p in probes], dtype=np.float64)
        p_ids = np.array([int(p["surfaceObjectId"]) for p in probes], dtype=np.int64)
        p_D, p_gA, p_gB = trace_indirect_batches(
            scene, p_pos, p_nrm, p_ids, bounces=bounces, spp_per_batch=spp_probes, seeds=seeds, eps=eps
        )
        p_gMean = 0.5 * (p_gA + p_gB)
        for i, pr in enumerate(probes):
            cum_rgb = np.cumsum(p_gMean[i], axis=0)  # [B, 3]
            cum_y = cum_rgb @ LUMA_WEIGHTS
            g1 = p_gMean[i, 0] if bounces >= 1 else np.zeros(3)
            g2p = p_gMean[i, 1:].sum(axis=0) if bounces >= 2 else np.zeros(3)
            gtot = p_gMean[i].sum(axis=0)
            gA_tot = p_gA[i].sum(axis=0)
            gB_tot = p_gB[i].sum(axis=0)
            y_by_b = {str(k): round(float(cum_y[k - 1]), 8) for k in (1, 4, 8, 12, 16, 24, 32) if k <= bounces}
            conv_12_16 = None
            if bounces >= 16 and cum_y[15] > 1e-9:
                conv_12_16 = abs(float(cum_y[15] - cum_y[11])) / float(cum_y[15]) * 100.0
            probe_results.append({
                "name": pr["name"],
                "position": pr["position"],
                "normal": pr["normal"],
                "surfaceObjectId": int(pr["surfaceObjectId"]),
                "D": [round(float(v), 8) for v in p_D[i]],
                "G1": [round(float(v), 8) for v in g1],
                "G2plus": [round(float(v), 8) for v in g2p],
                "G_total": [round(float(v), 8) for v in gtot],
                "G_A_total": [round(float(v), 8) for v in gA_tot],
                "G_B_total": [round(float(v), 8) for v in gB_tot],
                "Y_cum": y_by_b,
                "conv_12_to_16_pct": round(conv_12_16, 4) if conv_12_16 is not None else None,
                "ab_noise": ab_noise_stats(gA_tot, gB_tot),
            })

    # 2. Optional full-image reference evaluated on verified GPU raster (P, N, id)
    img_summary = None
    if spp_images > 0 and (frame_dir / "depth.pfm").exists():
        w, h = int(state["renderExtent"][0]), int(state["renderExtent"][1])
        depth = load_pfm(frame_dir / "depth.pfm")
        nrm = load_pfm(frame_dir / "normal.pfm")
        ids = load_id_u32(frame_dir / "id.u32", w, h)
        cam_doc = state["camera"]
        use_jit_mat = (cam_doc.get("primaryRayMatrix") == "viewProjJittered" and "invViewProjJittered" in cam_doc)
        inv_vp = np.asarray(cam_doc["invViewProjJittered" if use_jit_mat else "invViewProj"], dtype=np.float64)
        world_p = unproject_depth_to_world(depth, inv_vp)

        valid_mask = (depth > 0.0) & (ids > 0)
        flat_idx = np.flatnonzero(valid_mask.reshape(-1))
        vp_flat = world_p.reshape(-1, 3)[flat_idx]
        vn_flat = nrm.reshape(-1, 3)[flat_idx].astype(np.float64)
        vid_flat = ids.reshape(-1)[flat_idx].astype(np.int64)

        d_v, gA_v, gB_v = trace_indirect_batches(
            scene, vp_flat, vn_flat, vid_flat, bounces=bounces, spp_per_batch=spp_images, seeds=seeds, eps=eps
        )
        gA_tot_v = gA_v.sum(axis=1)
        gB_tot_v = gB_v.sum(axis=1)
        gMean_v = 0.5 * (gA_v + gB_v)
        g1_v = gMean_v[:, 0, :] if bounces >= 1 else np.zeros_like(d_v)
        g2p_v = gMean_v[:, 1:, :].sum(axis=1) if bounces >= 2 else np.zeros_like(d_v)
        gtot_v = gMean_v.sum(axis=1)

        def scatter(vals: np.ndarray) -> np.ndarray:
            img = np.zeros((h * w, 3), dtype=np.float32)
            img[flat_idx] = vals.astype(np.float32)
            return img.reshape((h, w, 3))

        save_pfm_atomic(ref_dir / "direct.pfm", scatter(d_v))
        save_pfm_atomic(ref_dir / "g1.pfm", scatter(g1_v))
        save_pfm_atomic(ref_dir / "g2plus.pfm", scatter(g2p_v))
        save_pfm_atomic(ref_dir / "g_total.pfm", scatter(gtot_v))
        save_pfm_atomic(ref_dir / "g_A.pfm", scatter(gA_tot_v))
        save_pfm_atomic(ref_dir / "g_B.pfm", scatter(gB_tot_v))

        # Bounce convergence across valid image pixels
        cum_mean_y = np.cumsum(gMean_v, axis=1).mean(axis=0) @ LUMA_WEIGHTS
        img_conv = {str(k): round(float(cum_mean_y[k - 1]), 8) for k in (1, 4, 8, 12, 16) if k <= bounces}
        img_summary = {
            "width": w,
            "height": h,
            "validPixels": int(flat_idx.size),
            "sppPerBatch": int(spp_images),
            "bounces": int(bounces),
            "meanY_cum": img_conv,
            "ab_noise": ab_noise_stats(gA_tot_v, gB_tot_v),
        }

    ref_meta = {
        "schemaVersion": 1,
        "label": f"ref_B{bounces}" if bounces >= 12 else f"debug_B{bounces}",
        "logicalFrame": int(frame_idx),
        "worldKey": state["worldKey"],
        "viewKey": state["viewKey"],
        "bounces": int(bounces),
        "sppProbesPerBatch": int(spp_probes),
        "sppImagesPerBatch": int(spp_images),
        "seeds": [int(seeds[0]), int(seeds[1])],
        "eps": float(eps),
        "wallSec": round(time.time() - t0, 3),
        "probes": probe_results,
        "imageSummary": img_summary,
    }
    write_json_atomic(ref_dir / "ref.json", ref_meta)
    return ref_meta


def parse_frame_list(spec: str, manifest: Dict) -> List[int]:
    if spec.strip().lower() == "all":
        return [int(e["logicalFrame"]) for e in manifest["frames"]]
    if spec.strip().lower() == "images":
        return [int(e["logicalFrame"]) for e in manifest["frames"] if e.get("hasImages")]
    return [int(tok.strip()) for tok in spec.split(",") if tok.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description="DynamicGI_Lab FP64 Path-Tracing Reference")
    ap.add_argument("--run", required=True, help="Path to C++ --lab-dump run directory")
    ap.add_argument("--frames", default="all", help="Comma-separated frame indices, 'all', or 'images'")
    ap.add_argument("--probes-only", action="store_true", help="Compute exact world probe references only")
    ap.add_argument("--images", action="store_true", help="Also compute full-image references for frames with images")
    ap.add_argument("--spp", type=int, default=4096, help="SPP per independent batch for probes")
    ap.add_argument("--image-spp", type=int, default=256, help="SPP per independent batch for images (when --images)")
    ap.add_argument("--bounces", type=int, default=16, help="Bounce depth B")
    ap.add_argument("--seeds", default="17011,17012", help="Two independent RNG seeds 'sA,sB'")
    ap.add_argument("--cpu", action="store_true", help="Force CPU execution")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    run_dir = Path(args.run)
    manifest = load_manifest(run_dir)
    frames = parse_frame_list(args.frames, manifest)
    s_parts = [int(x.strip()) for x in args.seeds.split(",")]
    if len(s_parts) != 2 or s_parts[0] == s_parts[1]:
        raise ValueError("--seeds must provide two distinct integer seeds")
    seeds = (s_parts[0], s_parts[1])

    img_spp = 0 if args.probes_only else (args.image_spp if args.images else 0)
    print(f"[reference] run={run_dir} device={device} frames={frames} B={args.bounces} probe_spp={args.spp}x2 img_spp={img_spp}x2")
    for fi in frames:
        rm = compute_frame_reference(
            run_dir, fi, device, bounces=args.bounces, spp_probes=args.spp, spp_images=img_spp, seeds=seeds
        )
        print(f"  frame {fi:06d} ({rm['wallSec']:.2f}s):")
        for pr in rm["probes"]:
            if pr["name"] in ("P-", "P+", "Ps", "Po", "Pd"):
                print(f"    {pr['name']:3s} D={pr['D'][0]:.6f} Y={pr['Y_cum']} sigma_rel={pr['ab_noise']['sigma_rel_pct']:.2f}%")
        if rm["imageSummary"]:
            ims = rm["imageSummary"]
            print(f"    IMG {ims['width']}x{ims['height']} valid={ims['validPixels']} meanY={ims['meanY_cum']} sigma_rel={ims['ab_noise']['sigma_rel_pct']:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
