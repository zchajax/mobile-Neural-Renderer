#!/usr/bin/env python3
"""
Mobile Neural Renderer (MNR) Build-Time Shader Validation & Reflection Gate.

Validates every compiled SPIR-V 1.1 (.spv) and optional MSL 2.4 (.metal) artifact:
  1. SPIR-V capability whitelist (hard-fails on Int16/Float64/Int64/Geometry/Tessellation,
     forbids Float16 in non-_fp16 permutations, and requires Float16 in _fp16 permutations).
  2. Optional Khronos spirv-val (--target-env vulkan1.1) validation.
  3. SPIRV-Cross --reflect extraction into shader_reflection_manifest.json:
     - Enforces push constant size <= 128 bytes (mobile Vulkan / Metal baseline).
     - Checks zero (set, binding) collisions and zero array slot-range collisions.
  4. Cross-checks compute shader [numthreads(x,y,z)] against C++ CreateComputePipeline()
     declarations in src/ so Metal Dispatch workgroup sizes can never drift from HLSL.
  5. Optional MSL 2.4 Tier-2 Argument Buffer ABI verification:
     - 1:1 .spv <-> .metal parity
     - Zero spvBufferSizeConstants buffer-size injection
     - Push constants strictly at [[buffer(29)]]
     - Zero duplicate or array-colliding [[id(N)]] slots inside spvDescriptorSetBuffer*.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SPIRV_MAGIC = 0x07230203
OP_CAPABILITY = 17

# Official Khronos SPIR-V Capability enum names
CAPABILITY_NAMES: Dict[int, str] = {
    0: "Matrix",
    1: "Shader",
    2: "Geometry",
    3: "Tessellation",
    4: "Addresses",
    5: "Linkage",
    6: "Kernel",
    9: "Float16",
    10: "Float64",
    11: "Int64",
    21: "Int64Atomics",
    22: "Int16",
    39: "Int8",
    49: "StorageImageExtendedFormats",
    50: "ImageQuery",
    51: "DerivativeControl",
    52: "InterpolationFunction",
    61: "GroupNonUniform",
    62: "GroupNonUniformVote",
    63: "GroupNonUniformArithmetic",
    64: "GroupNonUniformBallot",
    65: "GroupNonUniformShuffle",
    66: "GroupNonUniformShuffleRelative",
    67: "GroupNonUniformClustered",
    68: "GroupNonUniformQuad",
    4433: "StorageBuffer16BitAccess",
    4434: "UniformAndStorageBuffer16BitAccess",
    4435: "StoragePushConstant16",
    4437: "StorageBuffer8BitAccess",
    4438: "UniformAndStorageBuffer8BitAccess",
    4440: "StoragePushConstant8",
    5309: "RuntimeDescriptorArray",
}

ALLOWED_CAPABILITIES: Set[int] = {
    1,   # Shader
    9,   # Float16 (gated per-permutation below)
    49,  # StorageImageExtendedFormats (r8/rg8/rg16f storage textures)
    50,  # ImageQuery (GetDimensions)
}

TYPE_SIZES: Dict[str, int] = {
    "float": 4, "int": 4, "uint": 4, "bool": 4,
    "vec2": 8, "ivec2": 8, "uvec2": 8,
    "vec3": 12, "ivec3": 12, "uvec3": 12,
    "vec4": 16, "ivec4": 16, "uvec4": 16,
    "mat2": 32, "mat3": 48, "mat4": 64,
    "half": 2, "f16vec2": 4, "f16vec3": 6, "f16vec4": 8,
    "double": 8, "dvec2": 16, "dvec3": 24, "dvec4": 32,
}


def cap_name(cid: int) -> str:
    return CAPABILITY_NAMES.get(cid, f"Capability_{cid}")


def parse_spv_capabilities(spv_path: Path) -> Tuple[List[int], Optional[str]]:
    data = spv_path.read_bytes()
    if len(data) < 20 or (len(data) % 4) != 0:
        return [], f"Invalid SPIR-V binary size ({len(data)} bytes)"
    words = struct.unpack("<" + "I" * (len(data) // 4), data)
    if words[0] != SPIRV_MAGIC:
        return [], f"Invalid SPIR-V magic 0x{words[0]:08x}"
    caps: List[int] = []
    i = 5
    n = len(words)
    while i < n:
        wc = words[i] >> 16
        op = words[i] & 0xFFFF
        if wc == 0:
            return caps, f"Corrupt SPIR-V zero-length instruction at word {i}"
        if op == OP_CAPABILITY and wc >= 2 and i + 1 < n:
            caps.append(int(words[i + 1]))
        i += wc
    return caps, None


def compute_type_size(type_name: str, types_dict: Dict[str, Any]) -> int:
    if type_name in TYPE_SIZES:
        return TYPE_SIZES[type_name]
    tdef = types_dict.get(type_name)
    if not isinstance(tdef, dict):
        return 0
    max_end = 0
    for m in tdef.get("members", []):
        off = int(m.get("offset", 0))
        arr = m.get("array", [])
        if arr:
            stride = int(m.get("array_stride", 0))
            elem_sz = compute_type_size(str(m.get("type", "")), types_dict)
            count = 1
            for d in arr:
                count *= max(int(d), 1)
            sz = stride * count if stride > 0 else elem_sz * count
        else:
            sz = compute_type_size(str(m.get("type", "")), types_dict)
        max_end = max(max_end, off + sz)
    return max_end


def run_spirv_val(val_bin: Path, spv_path: Path) -> Optional[str]:
    proc = subprocess.run(
        [str(val_bin), "--target-env", "vulkan1.1", str(spv_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.returncode != 0:
        return proc.stdout.strip() or f"spirv-val failed (rc={proc.returncode})"
    return None


def run_spirv_reflect(sc_bin: Path, spv_path: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    proc = subprocess.run(
        [str(sc_bin), str(spv_path), "--reflect"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        return None, (proc.stderr or proc.stdout).strip() or f"spirv-cross --reflect failed (rc={proc.returncode})"
    try:
        return json.loads(proc.stdout), None
    except json.JSONDecodeError as exc:
        return None, f"Failed to parse spirv-cross reflection JSON: {exc}"


def extract_struct_members(type_name: str, types_dict: Dict[str, Any],
                           visited: Optional[Set[str]] = None) -> List[Dict[str, Any]]:
    if visited is None:
        visited = set()
    if type_name in visited:
        return []
    tdef = types_dict.get(type_name)
    if not isinstance(tdef, dict):
        return []
    next_visited = visited | {type_name}
    out: List[Dict[str, Any]] = []
    for m in tdef.get("members", []):
        mtype = str(m.get("type", ""))
        rec: Dict[str, Any] = {
            "name": str(m.get("name", "")),
            "type": mtype,
            "offset": int(m.get("offset", 0)),
        }
        if "array" in m and m["array"]:
            rec["array"] = [int(x) for x in m["array"]]
        if "array_stride" in m:
            rec["array_stride"] = int(m["array_stride"])
        nested = extract_struct_members(mtype, types_dict, next_visited)
        if nested:
            rec["members"] = nested
        out.append(rec)
    return out


def extract_shader_bindings(refl: Dict[str, Any]) -> List[Dict[str, Any]]:
    types_dict = refl.get("types", {})
    categories = [
        ("ubos", "uniform_buffer"),
        ("ssbos", "storage_buffer"),
        ("separate_images", "sampled_texture"),
        ("separate_samplers", "sampler"),
        ("images", "storage_texture"),
        ("storage_images", "storage_texture"),
        ("textures", "combined_image_sampler"),
        ("subpass_inputs", "subpass_input"),
    ]
    out: List[Dict[str, Any]] = []
    for key, kind in categories:
        for item in refl.get(key, []):
            arr = item.get("array", [])
            count = 1
            if arr:
                for d in arr:
                    count *= max(int(d), 1)
            type_name = str(item.get("type", ""))
            entry: Dict[str, Any] = {
                "kind": kind,
                "name": item.get("name", ""),
                "type": type_name,
                "set": int(item.get("set", 0)),
                "binding": int(item.get("binding", 0)),
                "count": count,
            }
            if "block_size" in item:
                entry["block_size"] = int(item["block_size"])
            elif kind in ("uniform_buffer", "storage_buffer") and type_name:
                inferred = compute_type_size(type_name, types_dict)
                if inferred > 0:
                    entry["block_size"] = inferred
            if kind in ("uniform_buffer", "storage_buffer") and type_name:
                members = extract_struct_members(type_name, types_dict)
                if members:
                    entry["members"] = members
            if "format" in item:
                entry["format"] = str(item["format"])
            if "readonly" in item:
                entry["readonly"] = bool(item["readonly"])
            out.append(entry)
    out.sort(key=lambda e: (e["set"], e["binding"], e["kind"]))
    return out


def validate_msl_file(msl_path: Path, has_push_constants: bool,
                      expected_bindings: Optional[List[Dict[str, Any]]]) -> List[str]:
    errs: List[str] = []
    if not msl_path.exists():
        return [f"Missing cross-compiled MSL file: {msl_path.name}"]
    text = msl_path.read_text(encoding="utf-8", errors="replace")

    if "spvBufferSizeConstants" in text:
        errs.append("MSL contains forbidden spvBufferSizeConstants injection")

    if has_push_constants and "[[buffer(29)]]" not in text:
        errs.append("MSL shader with push constants missing [[buffer(29)]] binding")

    # Inspect every spvDescriptorSetBuffer struct for duplicate or overlapping [[id(N)]] slots
    struct_re = re.compile(r"struct\s+(spvDescriptorSetBuffer\d*)\s*\{(.*?)\};", re.DOTALL)
    member_re = re.compile(r"([^;\n]+?)\s*\[\[id\((\d+)\)\]\];")
    array_re = re.compile(r"(?:spvUnsafeArray|(?:\bmetal::)?array)\s*<.+,\s*(\d+)\s*>|\[\s*(\d+)\s*\]")

    for sm in struct_re.finditer(text):
        sname = sm.group(1)
        body = sm.group(2)
        occupied: Dict[int, str] = {}
        for mm in member_re.finditer(body):
            decl = mm.group(1).strip()
            base_id = int(mm.group(2))
            count = 1
            am = array_re.search(decl)
            if am:
                count = int(am.group(1) or am.group(2))
            for slot in range(base_id, base_id + count):
                if slot in occupied:
                    errs.append(
                        f"{sname}: Metal argument buffer [[id({slot})]] collision between "
                        f"'{occupied[slot]}' and '{decl}'"
                    )
                else:
                    occupied[slot] = decl

        # Metal Tier-2 Argument Buffers pack struct members sequentially without padding for missing [[id(N)]]
        # indices. If DXC strips an interior unused binding from a shared BindGroupLayout, later members shift
        # down in byte offset and alias the wrong host-encoded buffer/texture pointer on Apple Metal 2.4!
        if occupied:
            max_slot = max(occupied.keys())
            missing = [s for s in range(max_slot + 1) if s not in occupied]
            if missing:
                errs.append(
                    f"{sname}: Metal argument buffer has sparse [[id(N)]] gap(s) {missing} "
                    f"(present={sorted(occupied.keys())}); place optional/unreferenced bindings at the end of the BindGroupLayout"
                )

    # Cross-check set 0 bindings if reflection data is available
    if expected_bindings is not None:
        set0 = [b for b in expected_bindings if b["set"] == 0]
        if set0 and "spvDescriptorSetBuffer0" not in text:
            errs.append("SPIR-V declares set 0 bindings but MSL lacks spvDescriptorSetBuffer0")

    return errs


def scan_cpp_compute_pipelines(src_dir: Path) -> Tuple[List[Tuple[str, Tuple[int, int, int], str]], List[Tuple[str, str]]]:
    """
    Scan src/ for compute pipeline creation calls:
      1. Explicit CreateComputePipeline(...) -> (shader_name, (wx, wy, wz), file:line)
      2. Reflected CreateComputePipelineReflected / CreateComputePipelineWithLayoutReflected -> (shader_name, file:line)
    """
    explicit_results: List[Tuple[str, Tuple[int, int, int], str]] = []
    reflected_results: List[Tuple[str, str]] = []
    # Match inline CreateComputePipeline({ "foo.comp", { ... }, pushBytes, "DebugName" [, wx, wy, wz] })
    inline_re = re.compile(
        r'CreateComputePipeline\s*\(\s*\{\s*"([^"]+\.comp)"\s*,\s*\{[^}]*\}\s*,'
        r'\s*[^,]+,\s*"[^"]*"(?:\s*,\s*(\d+)u?\s*,\s*(\d+)u?\s*,\s*(\d+)u?)?\s*\}\s*\)',
        re.DOTALL,
    )
    # Match struct-based ComputePipelineDesc var{}; var.compShader = "foo.comp"; ... CreateComputePipeline(var)
    struct_re = re.compile(
        r'(\w+)\.compShader\s*=\s*"([^"]+\.comp)"\s*;',
    )
    # Match reflected helper calls: CreateComputePipeline[WithLayout]Reflected(device, "foo.comp", ...)
    reflected_re = re.compile(
        r'CreateComputePipeline(?:WithLayout)?Reflected\s*\(\s*[^,]+,\s*"([^"]+)"',
        re.DOTALL,
    )

    for cpp in sorted(src_dir.rglob("*.cpp")):
        text = cpp.read_text(encoding="utf-8", errors="replace")
        for m in inline_re.finditer(text):
            shader = m.group(1)
            wx = int(m.group(2)) if m.group(2) else 8
            wy = int(m.group(3)) if m.group(3) else 8
            wz = int(m.group(4)) if m.group(4) else 1
            line_no = text.count("\n", 0, m.start()) + 1
            explicit_results.append((shader, (wx, wy, wz), f"{cpp.relative_to(src_dir)}:{line_no}"))

        for m in struct_re.finditer(text):
            var = m.group(1)
            shader = m.group(2)
            # Search window before and after assignment for optional workgroupSizeX/Y/Z overrides
            window = text[max(0, m.start() - 300):min(len(text), m.end() + 500)]
            wx_m = re.search(rf'\b{re.escape(var)}\.workgroupSizeX\s*=\s*(\d+)u?\s*;', window)
            wy_m = re.search(rf'\b{re.escape(var)}\.workgroupSizeY\s*=\s*(\d+)u?\s*;', window)
            wz_m = re.search(rf'\b{re.escape(var)}\.workgroupSizeZ\s*=\s*(\d+)u?\s*;', window)
            wx = int(wx_m.group(1)) if wx_m else 8
            wy = int(wy_m.group(1)) if wy_m else 8
            wz = int(wz_m.group(1)) if wz_m else 1
            line_no = text.count("\n", 0, m.start()) + 1
            explicit_results.append((shader, (wx, wy, wz), f"{cpp.relative_to(src_dir)}:{line_no}"))

        for m in reflected_re.finditer(text):
            shader = m.group(1)
            line_no = text.count("\n", 0, m.start()) + 1
            reflected_results.append((shader, f"{cpp.relative_to(src_dir)}:{line_no}"))

    return explicit_results, reflected_results


def render_cpp_reflection_table(manifest_shaders: Dict[str, Any]) -> str:
    """Emit a deterministic, sorted C++ reflection table included by ShaderReflection.cpp."""
    stage_map = {
        "vert": "ShaderStage::Vertex",
        "frag": "ShaderStage::Fragment",
        "comp": "ShaderStage::Compute",
    }
    kind_map = {
        "uniform_buffer": "BindingType::UniformBuffer",
        "storage_buffer": "BindingType::StorageBuffer",
        "sampled_texture": "BindingType::SampledTexture",
        "storage_texture": "BindingType::StorageTexture",
        "sampler": "BindingType::Sampler",
    }

    def map_tex_type(tname: str) -> str:
        low = tname.lower()
        if "cube" in low:
            return "TextureType::TexCube"
        if "array" in low:
            return "TextureType::Tex2DArray"
        return "TextureType::Tex2D"

    lines: List[str] = [
        "// AUTO-GENERATED by python/validate_shaders.py — DO NOT EDIT.",
        "// Sorted strictly by logical shader stem for O(log N) lookup.",
        "",
    ]

    binding_entries: List[str] = []
    shader_entries: List[str] = []

    for stem in sorted(manifest_shaders.keys()):
        info = manifest_shaders[stem]
        stage_enum = stage_map.get(info.get("stage", ""), "ShaderStage::None")
        wg = info.get("workgroup_size") or [0, 0, 0]
        pc = int(info.get("push_constant_bytes", 0))
        first_idx = len(binding_entries)
        count = 0
        for b in info.get("bindings", []):
            bt = kind_map.get(b.get("kind", ""))
            if not bt:
                continue
            tt = map_tex_type(str(b.get("type", "")))
            binding_entries.append(
                f"    {{{int(b['set'])}u, {int(b['binding'])}u, {int(b['count'])}u, {bt}, {tt}}},"
            )
            count += 1
        escaped = stem.replace("\\", "\\\\").replace('"', '\\"')
        shader_entries.append(
            f'    {{"{escaped}", {stage_enum}, {int(wg[0])}u, {int(wg[1])}u, {int(wg[2])}u, '
            f"{pc}u, {first_idx}u, {count}u}},"
        )

    lines.append("static constexpr ReflectedBindingEntry kReflectedBindings[] = {")
    if binding_entries:
        lines.extend(binding_entries)
    else:
        lines.append("    {0u, 0u, 0u, BindingType::UniformBuffer, TextureType::Tex2D},")
    lines.append("};")
    lines.append("")
    lines.append("static constexpr ReflectedShaderEntry kReflectedShaders[] = {")
    if shader_entries:
        lines.extend(shader_entries)
    else:
        lines.append('    {"", ShaderStage::None, 0u, 0u, 0u, 0u, 0u, 0u},')
    lines.append("};")
    lines.append(f"static constexpr size_t kReflectedShaderCount = {len(shader_entries)}u;")
    lines.append("")
    return "\n".join(lines)


def auto_find_tool(candidates: List[Path]) -> Optional[Path]:
    for c in candidates:
        if c and c.is_file():
            return c
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="MNR Build-Time SPIR-V / MSL Shader Validation & Reflection Gate")
    parser.add_argument("--spv-dir", required=True, help="Directory containing compiled .spv shaders")
    parser.add_argument("--msl-dir", default="", help="Optional directory containing cross-compiled .metal shaders")
    parser.add_argument("--src-dir", default="", help="Optional C++ src/ directory for compute workgroup cross-check")
    parser.add_argument("--spirv-cross", default="", help="Path to spirv-cross executable")
    parser.add_argument("--spirv-val", default="", help="Optional path to spirv-val executable")
    parser.add_argument("--manifest", default="", help="Optional output path for shader_reflection_manifest.json")
    parser.add_argument("--cpp-header", default="", help="Optional output path for generated C++ ShaderReflectionTable.inc")
    parser.add_argument("--require-spirv-val", action="store_true", help="Fail if spirv-val is not found")
    args = parser.parse_args()

    spv_dir = Path(args.spv_dir).resolve()
    msl_dir = Path(args.msl_dir).resolve() if args.msl_dir else None
    src_dir = Path(args.src_dir).resolve() if args.src_dir else None

    if not spv_dir.is_dir():
        print(f"[validate_shaders] ERROR: --spv-dir does not exist: {spv_dir}", file=sys.stderr)
        return 1

    spv_files = sorted(spv_dir.glob("*.spv"))
    if not spv_files:
        print(f"[validate_shaders] ERROR: No .spv files found in {spv_dir}", file=sys.stderr)
        return 1

    sc_bin = Path(args.spirv_cross).resolve() if args.spirv_cross else None
    if args.spirv_cross and (not sc_bin or not sc_bin.is_file()):
        print(f"[validate_shaders] ERROR: --spirv-cross path not found: {args.spirv_cross}", file=sys.stderr)
        return 1
    if args.cpp_header and not sc_bin:
        print("[validate_shaders] ERROR: --cpp-header requires --spirv-cross to extract valid reflection metadata",
              file=sys.stderr)
        return 1

    val_bin = Path(args.spirv_val).resolve() if args.spirv_val else None
    if val_bin and not val_bin.is_file():
        val_bin = None
    if args.require_spirv_val and not val_bin:
        print("[validate_shaders] ERROR: --require-spirv-val set but spirv-val binary not found", file=sys.stderr)
        return 1

    errors: List[str] = []
    manifest_shaders: Dict[str, Any] = {}
    cap_fails = 0
    val_fails = 0
    refl_fails = 0
    msl_fails = 0
    wg_fails = 0

    def process_one(spv_path: Path) -> Dict[str, Any]:
        name = spv_path.name
        stem_with_stage = name[:-4]  # e.g. gi_infill_mlp_fp16.comp
        parts = stem_with_stage.rsplit(".", 1)
        stem = parts[0]
        stage = parts[1] if len(parts) == 2 else "unknown"
        is_fp16_perm = stem.endswith("_fp16")

        rec: Dict[str, Any] = {
            "file": name,
            "stem": stem_with_stage,
            "stage": stage,
            "spv_bytes": spv_path.stat().st_size,
            "cap_errors": [],
            "val_error": None,
            "refl_errors": [],
            "msl_errors": [],
            "capabilities": [],
            "workgroup_size": None,
            "push_constant_bytes": 0,
            "bindings": [],
        }

        # 1. Capability check
        caps, parse_err = parse_spv_capabilities(spv_path)
        if parse_err:
            rec["cap_errors"].append(parse_err)
        rec["capabilities"] = [cap_name(c) for c in caps]
        cap_set = set(caps)
        disallowed = sorted(cap_set - ALLOWED_CAPABILITIES)
        if disallowed:
            names_str = ", ".join(f"{cap_name(c)}({c})" for c in disallowed)
            rec["cap_errors"].append(f"Disallowed SPIR-V capability: {names_str}")
        if is_fp16_perm and 9 not in cap_set:
            rec["cap_errors"].append("FP16 shader permutation does not emit OpCapability Float16")
        if not is_fp16_perm and 9 in cap_set:
            rec["cap_errors"].append("Non-FP16 shader unexpectedly emits OpCapability Float16")

        # 2. spirv-val
        if val_bin:
            rec["val_error"] = run_spirv_val(val_bin, spv_path)

        # 3. spirv-cross --reflect
        refl_bindings: Optional[List[Dict[str, Any]]] = None
        has_pc = False
        if sc_bin:
            refl, r_err = run_spirv_reflect(sc_bin, spv_path)
            if r_err or refl is None:
                rec["refl_errors"].append(r_err or "Empty reflection output")
            else:
                types_dict = refl.get("types", {})
                eps = refl.get("entryPoints", [])
                if eps and "workgroup_size" in eps[0]:
                    rec["workgroup_size"] = [int(x) for x in eps[0]["workgroup_size"]]

                pcs = refl.get("push_constants", [])
                if pcs:
                    has_pc = True
                    pc_bytes = 0
                    for pc in pcs:
                        pc_bytes = max(pc_bytes, compute_type_size(str(pc.get("type", "")), types_dict))
                    rec["push_constant_bytes"] = pc_bytes
                    if pc_bytes > 128:
                        rec["refl_errors"].append(
                            f"Push constant size {pc_bytes} B exceeds 128 B mobile Vulkan/Metal limit"
                        )

                refl_bindings = extract_shader_bindings(refl)
                rec["bindings"] = refl_bindings

                supported_kinds = {
                    "uniform_buffer", "storage_buffer", "sampled_texture", "storage_texture", "sampler"
                }
                # Verify zero (set, binding) overlap including array ranges and all kinds supported by RHI reflection
                occupied_slots: Dict[Tuple[int, int], str] = {}
                for b in refl_bindings:
                    if b["kind"] not in supported_kinds:
                        rec["refl_errors"].append(
                            f"Unsupported descriptor binding kind '{b['kind']}' for '{b['name']}' "
                            f"at set={b['set']} binding={b['binding']}"
                        )
                    for off in range(b["count"]):
                        key = (b["set"], b["binding"] + off)
                        if key in occupied_slots:
                            rec["refl_errors"].append(
                                f"Descriptor slot collision at set={key[0]} binding={key[1]} "
                                f"between '{occupied_slots[key]}' and '{b['name']}'"
                            )
                        else:
                            occupied_slots[key] = b["name"]

        # 4. MSL ABI check
        if msl_dir and msl_dir.is_dir():
            msl_path = msl_dir / f"{stem_with_stage}.metal"
            rec["msl_bytes"] = msl_path.stat().st_size if msl_path.exists() else 0
            rec["msl_errors"] = validate_msl_file(msl_path, has_pc, refl_bindings)

        return rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        recs = list(pool.map(process_one, spv_files))

    for rec in recs:
        stem_key = rec["stem"]
        for e in rec["cap_errors"]:
            cap_fails += 1
            errors.append(f"[CAP] {rec['file']}: {e}")
        if rec["val_error"]:
            val_fails += 1
            errors.append(f"[SPV-VAL] {rec['file']}: {rec['val_error']}")
        for e in rec["refl_errors"]:
            refl_fails += 1
            errors.append(f"[REFLECT] {rec['file']}: {e}")
        for e in rec["msl_errors"]:
            msl_fails += 1
            errors.append(f"[MSL-ABI] {rec['stem']}.metal: {e}")

        manifest_shaders[stem_key] = {
            "stage": rec["stage"],
            "spv_bytes": rec["spv_bytes"],
            **({"msl_bytes": rec["msl_bytes"]} if "msl_bytes" in rec else {}),
            "capabilities": rec["capabilities"],
            **({"workgroup_size": rec["workgroup_size"]} if rec["workgroup_size"] else {}),
            "push_constant_bytes": rec["push_constant_bytes"],
            "bindings": rec["bindings"],
        }

    # Check orphan .metal files if msl_dir is set
    msl_count = 0
    if msl_dir and msl_dir.is_dir():
        msl_files = sorted(msl_dir.glob("*.metal"))
        msl_count = len(msl_files)
        spv_stems = {p.name[:-4] for p in spv_files}
        for mf in msl_files:
            mstem = mf.name[:-6]
            if mstem not in spv_stems:
                msl_fails += 1
                errors.append(f"[MSL-ABI] Orphan MSL file without matching .spv: {mf.name}")

    # 5. Cross-check C++ compute pipeline calls (explicit workgroups + reflected shader existence)
    checked_compute_calls = 0
    if src_dir and src_dir.is_dir() and sc_bin:
        explicit_calls, reflected_calls = scan_cpp_compute_pipelines(src_dir)
        for shader_name, cpp_wg, loc in explicit_calls:
            checked_compute_calls += 1
            entry = manifest_shaders.get(shader_name)
            if not entry:
                wg_fails += 1
                errors.append(f"[WORKGROUP] {loc}: references missing compute shader '{shader_name}'")
                continue
            spv_wg = tuple(entry.get("workgroup_size") or (0, 0, 0))
            if spv_wg != cpp_wg:
                wg_fails += 1
                errors.append(
                    f"[WORKGROUP] {loc}: '{shader_name}' HLSL workgroup_size={list(spv_wg)} "
                    f"!= C++ CreateComputePipeline workgroupSize={list(cpp_wg)}"
                )
        for shader_name, loc in reflected_calls:
            checked_compute_calls += 1
            entry = manifest_shaders.get(shader_name)
            if not entry:
                wg_fails += 1
                errors.append(f"[WORKGROUP] {loc}: reflected call references missing compute shader '{shader_name}'")
                continue
            if entry.get("stage") != "comp":
                wg_fails += 1
                errors.append(
                    f"[WORKGROUP] {loc}: reflected compute call references non-compute shader "
                    f"'{shader_name}' (stage={entry.get('stage')})"
                )
                continue
            spv_wg = tuple(entry.get("workgroup_size") or (0, 0, 0))
            if spv_wg[0] == 0 or spv_wg[1] == 0 or spv_wg[2] == 0:
                wg_fails += 1
                errors.append(f"[WORKGROUP] {loc}: reflected compute shader '{shader_name}' missing valid workgroup_size")

    summary = (
        f"[validate_shaders] SPV={len(spv_files)} MSL={msl_count} "
        f"CAP_FAILS={cap_fails} SPV_VAL_FAILS={val_fails} "
        f"REFLECT_FAILS={refl_fails} MSL_ABI_ISSUES={msl_fails} "
        f"WORKGROUP_MISMATCHES={wg_fails} (checked {checked_compute_calls} C++ compute calls)"
    )
    print(summary)
    if errors:
        for e in errors:
            print(f"  ERROR: {e}", file=sys.stderr)
        return 1

    if args.manifest:
        manifest_path = Path(args.manifest).resolve()
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_obj = {
            "schema_version": 1,
            "spv_count": len(spv_files),
            "msl_count": msl_count,
            "checked_compute_pipelines": checked_compute_calls,
            "spirv_val_enabled": bool(val_bin),
            "spirv_cross_enabled": bool(sc_bin),
            "shaders": manifest_shaders,
        }
        manifest_path.write_text(json.dumps(manifest_obj, indent=2) + "\n", encoding="utf-8")

    if args.cpp_header:
        hdr_path = Path(args.cpp_header).resolve()
        hdr_path.parent.mkdir(parents=True, exist_ok=True)
        new_text = render_cpp_reflection_table(manifest_shaders)
        # Preserve mtime if unchanged to avoid needless C++ recompilation on incremental builds
        if not hdr_path.exists() or hdr_path.read_text(encoding="utf-8", errors="replace") != new_text:
            tmp_path = hdr_path.with_suffix(hdr_path.suffix + ".tmp")
            tmp_path.write_text(new_text, encoding="utf-8")
            tmp_path.replace(hdr_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
