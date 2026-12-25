#!/usr/bin/env python3
"""
Fetch 12 high-detail CC0 1.0 Public Domain PBR materials (Poly Haven + AmbientCG),
install official Arm astc-encoder (astcenc 5.7.1), and build true ASTC 4x4 & 6x6 baselines
(both native mobile mipmapped .mnastc containers and bit-exact desktop preview PNGs).

Also supports importing any custom external PBR texture folder via --import-dir.

Usage:
  python python/fetch_ntc_assets.py
  python python/fetch_ntc_assets.py --import-dir D:/MyPbrTex --slot 12_custom --name "Custom Metal" --category Metal
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / ".tools" / "astcenc"
LAB_DIR = REPO_ROOT / "assets" / "ntc_lab"

ASTCENC_VERSION = "5.7.1"
ASTCENC_URL = f"https://github.com/ARM-software/astc-encoder/releases/download/{ASTCENC_VERSION}/astcenc-{ASTCENC_VERSION}-windows-x64.zip"

# 12 curated CC0 1.0 Public Domain high-frequency photographic PBR materials
# spanning Metal, Plastic/Synthetic, Wood, Brick/Stone, Fabric, and Leather.
CC0_MATERIALS: List[Dict[str, str]] = [
    {
        "slot": "00_metal_plate",
        "display_name": "Brushed Metal Plate",
        "category": "Metal",
        "provider": "polyhaven",
        "asset_id": "metal_plate_02",
        "url": "https://polyhaven.com/a/metal_plate_02",
    },
    {
        "slot": "01_corrugated_iron",
        "display_name": "Corrugated Iron",
        "category": "Metal",
        "provider": "polyhaven",
        "asset_id": "corrugated_iron",
        "url": "https://polyhaven.com/a/corrugated_iron",
    },
    {
        "slot": "02_rusty_metal",
        "display_name": "Rusty Pitted Steel",
        "category": "Metal",
        "provider": "polyhaven",
        "asset_id": "rusty_metal_02",
        "url": "https://polyhaven.com/a/rusty_metal_02",
    },
    {
        "slot": "03_molded_plastic",
        "display_name": "Scratched Molded Plastic",
        "category": "Plastic",
        "provider": "ambientcg",
        "asset_id": "Plastic018B",
        "url": "https://ambientcg.com/view?id=Plastic018B",
    },
    {
        "slot": "04_anti_skid_rubber",
        "display_name": "Anti-Skid PVC/Rubber",
        "category": "Plastic",
        "provider": "polyhaven",
        "asset_id": "dashed_anti_skid_tiles",
        "url": "https://polyhaven.com/a/dashed_anti_skid_tiles",
    },
    {
        "slot": "05_walnut_wood",
        "display_name": "American Walnut Grain",
        "category": "Wood",
        "provider": "polyhaven",
        "asset_id": "american_walnut_veneer",
        "url": "https://polyhaven.com/a/american_walnut_veneer",
    },
    {
        "slot": "06_weathered_planks",
        "display_name": "Weathered Wood Planks",
        "category": "Wood",
        "provider": "polyhaven",
        "asset_id": "weathered_brown_planks",
        "url": "https://polyhaven.com/a/weathered_brown_planks",
    },
    {
        "slot": "07_red_brick",
        "display_name": "Weathered Red Brick",
        "category": "Stone",
        "provider": "polyhaven",
        "asset_id": "red_brick_03",
        "url": "https://polyhaven.com/a/red_brick_03",
    },
    {
        "slot": "08_marble_mosaic",
        "display_name": "Marble Mosaic Tiles",
        "category": "Ceramic",
        "provider": "polyhaven",
        "asset_id": "marble_mosaic_tiles",
        "url": "https://polyhaven.com/a/marble_mosaic_tiles",
    },
    {
        "slot": "09_floral_jacquard",
        "display_name": "Floral Jacquard Weave",
        "category": "Fabric",
        "provider": "polyhaven",
        "asset_id": "floral_jacquard",
        "url": "https://polyhaven.com/a/floral_jacquard",
    },
    {
        "slot": "10_herringbone_wool",
        "display_name": "Herringbone Wool",
        "category": "Fabric",
        "provider": "polyhaven",
        "asset_id": "poly_wool_herringbone",
        "url": "https://polyhaven.com/a/poly_wool_herringbone",
    },
    {
        "slot": "11_brown_leather",
        "display_name": "Pebbled Brown Leather",
        "category": "Leather",
        "provider": "polyhaven",
        "asset_id": "brown_leather",
        "url": "https://polyhaven.com/a/brown_leather",
    },
]

# Compact mipmapped ASTC container format (.mnastc):
#   char[4]  magic = "MNA1"
#   uint32   width, height, blockW, blockH, srgb (0/1), mipLevels
#   repeated mipLevels times:
#     uint32 mipW, mipH, byteSize
#     uint8  astcPayload[byteSize]  (raw ASTC blocks with 16-byte .astc file header stripped!)
MNASTC_MAGIC = b"MNA1"


def http_get(url: str, timeout: int = 45) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "MobileNeuralRenderer/1.0 (CC0 Research)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def ensure_astcenc() -> Path:
    for cand in ("astcenc-avx2.exe", "astcenc-sse4.1.exe", "astcenc-sse2.exe"):
        found = list(TOOLS_DIR.rglob(cand)) if TOOLS_DIR.exists() else []
        if found:
            return found[0]

    print(f"[astcenc] Downloading Arm astc-encoder {ASTCENC_VERSION} ...")
    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    data = http_get(ASTCENC_URL, timeout=90)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(TOOLS_DIR)

    for cand in ("astcenc-avx2.exe", "astcenc-sse4.1.exe", "astcenc-sse2.exe"):
        found = list(TOOLS_DIR.rglob(cand))
        if found:
            print(f"[astcenc] Installed -> {found[0]}")
            return found[0]
    raise RuntimeError("Failed to locate astcenc executable after extraction.")


def normalize_rgb(img: Image.Image, target_res: int) -> np.ndarray:
    if img.size != (target_res, target_res):
        img = img.resize((target_res, target_res), Image.Resampling.LANCZOS)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def normalize_normal_map(img: Image.Image, target_res: int, flip_y: bool = False) -> np.ndarray:
    arr = normalize_rgb(img, target_res).astype(np.float32) / 255.0 * 2.0 - 1.0
    if flip_y:
        arr[:, :, 1] = -arr[:, :, 1]
    arr[:, :, 2] = np.maximum(arr[:, :, 2], 0.05)
    norm = np.linalg.norm(arr, axis=2, keepdims=True)
    arr = arr / np.maximum(norm, 1e-6)
    return np.clip((arr * 0.5 + 0.5) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def normalize_gray(img: Image.Image, target_res: int) -> np.ndarray:
    if img.size != (target_res, target_res):
        img = img.resize((target_res, target_res), Image.Resampling.LANCZOS)
    return np.asarray(img.convert("L"), dtype=np.uint8)


def pick_ph_url(files_json: dict, map_key: str, res: str = "1k") -> Optional[str]:
    entry = files_json.get(map_key, {})
    if not isinstance(entry, dict):
        return None
    res_map = entry.get(res, {})
    if not isinstance(res_map, dict):
        return None
    for ext in ("png", "jpg"):
        if ext in res_map and isinstance(res_map[ext], dict) and "url" in res_map[ext]:
            return res_map[ext]["url"]
    return None


def download_polyhaven_material(mat: Dict[str, str], out_dir: Path, target_res: int) -> None:
    albedo_p = out_dir / "albedo.png"
    normal_p = out_dir / "normal.png"
    orm_p = out_dir / "orm.png"
    if albedo_p.exists() and normal_p.exists() and orm_p.exists():
        return

    aid = mat["asset_id"]
    files = json.loads(http_get(f"https://api.polyhaven.com/files/{aid}").decode("utf-8"))

    diff_url = pick_ph_url(files, "Diffuse") or pick_ph_url(files, "col")
    nor_url = pick_ph_url(files, "nor_gl")
    arm_url = pick_ph_url(files, "arm")
    rough_url = pick_ph_url(files, "Rough")
    ao_url = pick_ph_url(files, "ao")
    metal_url = pick_ph_url(files, "Metal")

    if not diff_url or not nor_url:
        raise RuntimeError(f"Poly Haven asset {aid} missing Diffuse or nor_gl 1k map.")

    out_dir.mkdir(parents=True, exist_ok=True)
    albedo = normalize_rgb(Image.open(io.BytesIO(http_get(diff_url))), target_res)
    normal = normalize_normal_map(Image.open(io.BytesIO(http_get(nor_url))), target_res, flip_y=False)

    if arm_url:
        # Poly Haven ARM is already R=AO, G=Roughness, B=Metalness!
        orm = normalize_rgb(Image.open(io.BytesIO(http_get(arm_url))), target_res).copy()
        if metal_url and int(orm[:, :, 2].max()) == 0:
            orm[:, :, 2] = normalize_gray(Image.open(io.BytesIO(http_get(metal_url))), target_res)
    else:
        ao = normalize_gray(Image.open(io.BytesIO(http_get(ao_url))), target_res) if ao_url else np.full((target_res, target_res), 255, dtype=np.uint8)
        rough = normalize_gray(Image.open(io.BytesIO(http_get(rough_url))), target_res) if rough_url else np.full((target_res, target_res), 160, dtype=np.uint8)
        metal = normalize_gray(Image.open(io.BytesIO(http_get(metal_url))), target_res) if metal_url else np.zeros((target_res, target_res), dtype=np.uint8)
        orm = np.stack([ao, rough, metal], axis=2)

    Image.fromarray(albedo, mode="RGB").save(albedo_p, optimize=True)
    Image.fromarray(normal, mode="RGB").save(normal_p, optimize=True)
    Image.fromarray(orm, mode="RGB").save(orm_p, optimize=True)


def download_ambientcg_material(mat: Dict[str, str], out_dir: Path, target_res: int) -> None:
    albedo_p = out_dir / "albedo.png"
    normal_p = out_dir / "normal.png"
    orm_p = out_dir / "orm.png"
    if albedo_p.exists() and normal_p.exists() and orm_p.exists():
        return

    aid = mat["asset_id"]
    meta = json.loads(http_get(f"https://ambientcg.com/api/v2/full_json?id={aid}&include=downloadData").decode("utf-8"))
    dls = meta["foundAssets"][0]["downloadFolders"]["default"]["downloadFiletypeCategories"]["zip"]["downloads"]
    zip_url = next((x["downloadLink"] for x in dls if "1K-PNG" in x["attribute"]), None)
    if not zip_url:
        raise RuntimeError(f"AmbientCG asset {aid} has no 1K-PNG zip.")

    raw_zip = http_get(zip_url, timeout=90)
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        names = zf.namelist()
        def find_map(tokens: Tuple[str, ...]) -> Optional[bytes]:
            for n in names:
                nl = n.lower()
                if nl.endswith((".png", ".jpg")) and any(t in nl for t in tokens):
                    return zf.read(n)
            return None

        col_b = find_map(("_color.", "_albedo.", "_diffuse."))
        nor_gl_b = find_map(("_normalgl.", "_nor_gl."))
        nor_dx_b = find_map(("_normaldx.", "_nor_dx."))
        rough_b = find_map(("_roughness.", "_rough."))
        metal_b = find_map(("_metalness.", "_metallic."))
        ao_b = find_map(("_ambientocclusion.", "_ao."))

        if not col_b or not (nor_gl_b or nor_dx_b):
            raise RuntimeError(f"AmbientCG zip {aid} missing Color or Normal map: {names}")

        albedo = normalize_rgb(Image.open(io.BytesIO(col_b)), target_res)
        if nor_gl_b:
            normal = normalize_normal_map(Image.open(io.BytesIO(nor_gl_b)), target_res, flip_y=False)
        else:
            normal = normalize_normal_map(Image.open(io.BytesIO(nor_dx_b)), target_res, flip_y=True)

        ao = normalize_gray(Image.open(io.BytesIO(ao_b)), target_res) if ao_b else np.full((target_res, target_res), 255, dtype=np.uint8)
        rough = normalize_gray(Image.open(io.BytesIO(rough_b)), target_res) if rough_b else np.full((target_res, target_res), 120, dtype=np.uint8)
        metal = normalize_gray(Image.open(io.BytesIO(metal_b)), target_res) if metal_b else np.zeros((target_res, target_res), dtype=np.uint8)
        orm = np.stack([ao, rough, metal], axis=2)

    Image.fromarray(albedo, mode="RGB").save(albedo_p, optimize=True)
    Image.fromarray(normal, mode="RGB").save(normal_p, optimize=True)
    Image.fromarray(orm, mode="RGB").save(orm_p, optimize=True)


def import_external_dir(input_dir: Path, out_dir: Path, target_res: int) -> None:
    files = [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tga", ".bmp")]
    def find_file(tokens: Tuple[str, ...]) -> Optional[Path]:
        for p in files:
            pl = p.stem.lower()
            if any(t in pl for t in tokens):
                return p
        return None

    col_p = find_file(("albedo", "diffuse", "diff", "basecolor", "color", "col"))
    nor_gl_p = find_file(("nor_gl", "normalgl", "normal_gl", "normal"))
    nor_dx_p = find_file(("nor_dx", "normaldx", "normal_dx"))
    orm_p = find_file(("orm", "arm"))
    rough_p = find_file(("roughness", "rough"))
    metal_p = find_file(("metallic", "metalness", "metal"))
    ao_p = find_file(("ambientocclusion", "occlusion", "ao"))

    if not col_p:
        raise RuntimeError(f"Could not find Albedo/Diffuse map in {input_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    albedo = normalize_rgb(Image.open(col_p), target_res)
    if nor_gl_p:
        normal = normalize_normal_map(Image.open(nor_gl_p), target_res, flip_y=False)
    elif nor_dx_p:
        normal = normalize_normal_map(Image.open(nor_dx_p), target_res, flip_y=True)
    else:
        normal = np.tile(np.array([[[128, 128, 255]]], dtype=np.uint8), (target_res, target_res, 1))

    if orm_p:
        orm = normalize_rgb(Image.open(orm_p), target_res)
    else:
        ao = normalize_gray(Image.open(ao_p), target_res) if ao_p else np.full((target_res, target_res), 255, dtype=np.uint8)
        rough = normalize_gray(Image.open(rough_p), target_res) if rough_p else np.full((target_res, target_res), 140, dtype=np.uint8)
        metal = normalize_gray(Image.open(metal_p), target_res) if metal_p else np.zeros((target_res, target_res), dtype=np.uint8)
        orm = np.stack([ao, rough, metal], axis=2)

    Image.fromarray(albedo, mode="RGB").save(out_dir / "albedo.png", optimize=True)
    Image.fromarray(normal, mode="RGB").save(out_dir / "normal.png", optimize=True)
    Image.fromarray(orm, mode="RGB").save(out_dir / "orm.png", optimize=True)


def compute_psnr(ref: np.ndarray, test: np.ndarray) -> float:
    diff = ref.astype(np.float64) - test.astype(np.float64)
    mse = float(np.mean(diff * diff))
    return 99.0 if mse < 1e-9 else float(10.0 * math.log10((255.0 * 255.0) / mse))


def compute_normal_angular_error_deg(ref_rgb: np.ndarray, test_rgb: np.ndarray) -> float:
    r = ref_rgb.astype(np.float64) / 255.0 * 2.0 - 1.0
    t = test_rgb.astype(np.float64) / 255.0 * 2.0 - 1.0
    r /= np.maximum(np.linalg.norm(r, axis=2, keepdims=True), 1e-6)
    t /= np.maximum(np.linalg.norm(t, axis=2, keepdims=True), 1e-6)
    cos_a = np.clip(np.sum(r * t, axis=2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_a)).mean())


def encode_map_astc(astcenc: Path, src_png: Path, out_mnastc: Path, out_dec_png: Path,
                    block_w: int, block_h: int, srgb: bool, quality: str = "-medium") -> Tuple[int, np.ndarray]:
    """Encode a full mipmap chain into .mnastc AND write the bit-exact decoded mip0 PNG."""
    base_img = Image.open(src_png).convert("RGB")
    w, h = base_img.size
    mip_levels = int(math.floor(math.log2(max(w, h)))) + 1
    enc_flag = "-cs" if srgb else "-cl"
    dec_flag = "-ds" if srgb else "-dl"
    block_str = f"{block_w}x{block_h}"

    out_mnastc.parent.mkdir(parents=True, exist_ok=True)
    out_dec_png.parent.mkdir(parents=True, exist_ok=True)

    mip_blobs: List[Tuple[int, int, bytes]] = []
    dec_mip0_arr: Optional[np.ndarray] = None

    with tempfile.TemporaryDirectory(prefix="mnr_astc_") as tmp:
        tmp_dir = Path(tmp)
        cur_img = base_img
        for lvl in range(mip_levels):
            mw, mh = cur_img.size
            in_p = tmp_dir / f"mip_{lvl}.png"
            astc_p = tmp_dir / f"mip_{lvl}.astc"
            cur_img.save(in_p)

            cmd_enc = [str(astcenc), enc_flag, str(in_p), str(astc_p), block_str, quality, "-silent"]
            subprocess.run(cmd_enc, check=True)

            raw_astc = astc_p.read_bytes()
            if len(raw_astc) <= 16 or raw_astc[:4] != b"\x13\xAB\xA1\x5C":
                raise RuntimeError(f"Invalid .astc output for {src_png} mip {lvl}")
            mip_blobs.append((mw, mh, raw_astc[16:]))

            if lvl == 0:
                dec_p = tmp_dir / "dec_mip0.png"
                cmd_dec = [str(astcenc), dec_flag, str(astc_p), str(dec_p), "-silent"]
                subprocess.run(cmd_dec, check=True)
                dec_img = Image.open(dec_p).convert("RGB")
                dec_img.save(out_dec_png, optimize=True)
                dec_mip0_arr = np.asarray(dec_img, dtype=np.uint8)

            if mw > 1 or mh > 1:
                cur_img = cur_img.resize((max(1, mw // 2), max(1, mh // 2)), Image.Resampling.LANCZOS)

    total_payload = 0
    with out_mnastc.open("wb") as fh:
        fh.write(MNASTC_MAGIC)
        fh.write(struct.pack("<6I", w, h, block_w, block_h, 1 if srgb else 0, mip_levels))
        for mw, mh, blob in mip_blobs:
            fh.write(struct.pack("<3I", mw, mh, len(blob)))
            fh.write(blob)
            total_payload += len(blob)

    assert dec_mip0_arr is not None
    return total_payload, dec_mip0_arr


def process_material_astc(astcenc: Path, slot: str, force: bool) -> Dict[str, dict]:
    src_dir = LAB_DIR / "source" / slot
    ref_alb = np.asarray(Image.open(src_dir / "albedo.png").convert("RGB"), dtype=np.uint8)
    ref_nor = np.asarray(Image.open(src_dir / "normal.png").convert("RGB"), dtype=np.uint8)
    ref_orm = np.asarray(Image.open(src_dir / "orm.png").convert("RGB"), dtype=np.uint8)

    res: Dict[str, dict] = {}
    for mode_key, bw, bh in (("astc4x4", 4, 4), ("astc6x6", 6, 6), ("astc8x8", 8, 8)):
        bin_dir = LAB_DIR / mode_key / slot
        dec_dir = LAB_DIR / f"{mode_key}_decoded" / slot
        maps = [("albedo", True, ref_alb), ("normal", False, ref_nor), ("orm", False, ref_orm)]
        total_bytes = 0
        dec_arrs: Dict[str, np.ndarray] = {}

        for mname, srgb, _ in maps:
            mn_p = bin_dir / f"{mname}.mnastc"
            dec_p = dec_dir / f"{mname}.png"
            if not force and mn_p.exists() and dec_p.exists():
                total_bytes += mn_p.stat().st_size - 28  # approx payload
                dec_arrs[mname] = np.asarray(Image.open(dec_p).convert("RGB"), dtype=np.uint8)
            else:
                b, arr = encode_map_astc(astcenc, src_dir / f"{mname}.png", mn_p, dec_p, bw, bh, srgb)
                total_bytes += b
                dec_arrs[mname] = arr

        h, w, _ = ref_alb.shape
        bpp_with_mips = (total_bytes * 8.0) / (w * h)
        res[mode_key] = {
            "bytes": int(total_bytes),
            "bpp_total_with_mips": round(bpp_with_mips, 2),
            "albedo_psnr_db": round(compute_psnr(ref_alb, dec_arrs["albedo"]), 2),
            "normal_psnr_db": round(compute_psnr(ref_nor, dec_arrs["normal"]), 2),
            "normal_ang_err_deg": round(compute_normal_angular_error_deg(ref_nor, dec_arrs["normal"]), 3),
            "orm_psnr_db": round(compute_psnr(ref_orm, dec_arrs["orm"]), 2),
        }
    return res


def write_credits(materials: List[Dict[str, str]]) -> None:
    lines = [
        "# CC0 1.0 Public Domain Texture Credits (`assets/ntc_lab`)",
        "",
        "All external photographic PBR textures used in the **Texture Compression Lab**",
        "are licensed under **CC0 1.0 Universal (Public Domain Dedication)** — free for",
        "commercial and non-commercial research without restriction.",
        "",
        "| Slot | Material | Category | Provider | Asset ID | Source URL |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for m in materials:
        lines.append(
            f"| `{m['slot']}` | {m['display_name']} | {m['category']} | {m['provider']} | `{m['asset_id']}` | {m['url']} |"
        )
    lines.append("")
    (LAB_DIR / "CC0_CREDITS.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch CC0 PBR textures & encode Arm ASTC 4x4/6x6 baselines.")
    parser.add_argument("--res", type=int, default=1024, help="Target square resolution (default 1024)")
    parser.add_argument("--force-astc", action="store_true", help="Re-encode all ASTC baselines")
    parser.add_argument("--import-dir", type=str, default="", help="Import an external PBR texture directory")
    parser.add_argument("--slot", type=str, default="", help="Target slot ID when using --import-dir")
    parser.add_argument("--name", type=str, default="Custom Material", help="Display name for --import-dir")
    parser.add_argument("--category", type=str, default="Custom", help="Category for --import-dir")
    args = parser.parse_args()

    LAB_DIR.mkdir(parents=True, exist_ok=True)
    astcenc = ensure_astcenc()

    manifest_path = LAB_DIR / "manifest.json"
    if args.import_dir:
        in_dir = Path(args.import_dir).resolve()
        slot = args.slot or f"custom_{in_dir.name}"
        print(f"[import] Importing external PBR folder {in_dir} -> slot '{slot}' ({args.res}x{args.res})...")
        import_external_dir(in_dir, LAB_DIR / "source" / slot, args.res)
        m_metrics = process_material_astc(astcenc, slot, force=True)
        print(f"  ASTC 4x4: {m_metrics['astc4x4']}")
        print(f"  ASTC 6x6: {m_metrics['astc6x6']}")
        return 0

    print(f"=== 1/2 Fetching {len(CC0_MATERIALS)} CC0 1.0 PBR Materials ({args.res}x{args.res}) ===")
    def _dl(m: Dict[str, str]) -> str:
        out_dir = LAB_DIR / "source" / m["slot"]
        if m["provider"] == "polyhaven":
            download_polyhaven_material(m, out_dir, args.res)
        else:
            download_ambientcg_material(m, out_dir, args.res)
        return m["slot"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(_dl, m): m for m in CC0_MATERIALS}
        for fut in as_completed(futs):
            m = futs[fut]
            slot = fut.result()
            print(f"  [OK] {slot:22s} ({m['category']:8s}) <- {m['provider']}:{m['asset_id']}")

    print(f"\n=== 2/2 Encoding True Arm ASTC 4x4 & 6x6 Mipmap Baselines (astcenc {ASTCENC_VERSION}) ===")
    metrics_per_mat: Dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(process_material_astc, astcenc, m["slot"], args.force_astc): m for m in CC0_MATERIALS}
        for fut in as_completed(futs):
            m = futs[fut]
            metrics_per_mat[m["slot"]] = fut.result()
            a4 = metrics_per_mat[m["slot"]]["astc4x4"]
            a6 = metrics_per_mat[m["slot"]]["astc6x6"]
            a8 = metrics_per_mat[m["slot"]]["astc8x8"]
            print(
                f"  [ASTC] {m['slot']:20s} | "
                f"4x4: {a4['albedo_psnr_db']:5.2f}dB/{a4['normal_ang_err_deg']:.2f}deg | "
                f"6x6: {a6['albedo_psnr_db']:5.2f}dB/{a6['normal_ang_err_deg']:.2f}deg | "
                f"8x8: {a8['albedo_psnr_db']:5.2f}dB/{a8['normal_ang_err_deg']:.2f}deg ({a8['bytes']//1024:4d}KB)"
            )

    summary = {}
    for mk in ("astc4x4", "astc6x6", "astc8x8"):
        vals = [metrics_per_mat[m["slot"]][mk] for m in CC0_MATERIALS]
        summary[mk] = {
            "total_bytes": sum(v["bytes"] for v in vals),
            "total_mb": round(sum(v["bytes"] for v in vals) / (1024.0 * 1024.0), 2),
            "avg_bpp_with_mips": round(sum(v["bpp_total_with_mips"] for v in vals) / len(vals), 2),
            "avg_albedo_psnr_db": round(sum(v["albedo_psnr_db"] for v in vals) / len(vals), 2),
            "avg_normal_psnr_db": round(sum(v["normal_psnr_db"] for v in vals) / len(vals), 2),
            "avg_normal_ang_err_deg": round(sum(v["normal_ang_err_deg"] for v in vals) / len(vals), 3),
            "avg_orm_psnr_db": round(sum(v["orm_psnr_db"] for v in vals) / len(vals), 2),
        }

    # Uncompressed reference stats (3 maps x RGBA8 with mipchain x 1.333)
    raw_bytes_per_mat = int(round(args.res * args.res * 4 * 3 * (4.0 / 3.0)))
    summary["uncompressed"] = {
        "total_bytes": raw_bytes_per_mat * len(CC0_MATERIALS),
        "total_mb": round((raw_bytes_per_mat * len(CC0_MATERIALS)) / (1024.0 * 1024.0), 2),
        "avg_bpp_with_mips": 128.0,
    }

    manifest = {
        "resolution": args.res,
        "material_count": len(CC0_MATERIALS),
        "astcenc_version": ASTCENC_VERSION,
        "summary": summary,
        "materials": [
            {
                **m,
                "metrics": metrics_per_mat[m["slot"]],
            }
            for m in CC0_MATERIALS
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_credits(CC0_MATERIALS)

    print("\n=== Summary (12 x 1K PBR Materials, Full Mipchains) ===")
    print(f"  Uncompressed (RGBA8 x3): {summary['uncompressed']['total_mb']:6.2f} MB | {summary['uncompressed']['avg_bpp_with_mips']:5.1f} bpp")
    print(f"  ASTC 4x4 (HW Mobile):    {summary['astc4x4']['total_mb']:6.2f} MB | {summary['astc4x4']['avg_bpp_with_mips']:5.1f} bpp | "
          f"Alb={summary['astc4x4']['avg_albedo_psnr_db']:.2f} dB, NorErr={summary['astc4x4']['avg_normal_ang_err_deg']:.2f} deg, ORM={summary['astc4x4']['avg_orm_psnr_db']:.2f} dB")
    print(f"  ASTC 6x6 (HW Mobile):    {summary['astc6x6']['total_mb']:6.2f} MB | {summary['astc6x6']['avg_bpp_with_mips']:5.1f} bpp | "
          f"Alb={summary['astc6x6']['avg_albedo_psnr_db']:.2f} dB, NorErr={summary['astc6x6']['avg_normal_ang_err_deg']:.2f} deg, ORM={summary['astc6x6']['avg_orm_psnr_db']:.2f} dB")
    print(f"  ASTC 8x8 (HW Mobile):    {summary['astc8x8']['total_mb']:6.2f} MB | {summary['astc8x8']['avg_bpp_with_mips']:5.1f} bpp | "
          f"Alb={summary['astc8x8']['avg_albedo_psnr_db']:.2f} dB, NorErr={summary['astc8x8']['avg_normal_ang_err_deg']:.2f} deg, ORM={summary['astc8x8']['avg_orm_psnr_db']:.2f} dB")
    print(f"Manifest saved -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
