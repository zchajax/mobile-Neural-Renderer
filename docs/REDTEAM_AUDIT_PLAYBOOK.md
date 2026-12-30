# MNR Evidence-Driven Red-Team Audit Playbook

A practical, reproducible protocol for catching real rendering, RHI, shader, neural, and numerical bugs **before commit**. Designed from lessons learned across multi-round external audits (RHI/Vulkan/Metal, Neural GI, Mobile NTC).

---

## Core Principle: Two-Track Review (Read + Actively Break)

Static diff reading alone catches syntax and obvious logic slips, but systematically misses compiler-emitted bytecode violations, non-happy-path state corruption, self-deceiving tests, and numerical edge-case cliffs.

Every substantial change must pass an independent Red-Team audit running **two tracks**:
1. **Track A — Static Contract & Cross-Backend Audit** (strictly read-only on tracked repo files).
2. **Track B — Active Non-Mutating Probing** (compile/inspect artifacts, run Debug Vulkan Validation, execute fault-injection & negative-control experiments inside an isolated `%TEMP%` directory, and run small independent Python numerical stress probes).

The auditor must **never modify tracked repository files**, and must classify every finding by **Severity** (`P0` / `P1` / `P2`) and **Evidence Tier**:
- `[Runtime-Reproduced]`: Confirmed by running the compiled binary or validation layers.
- `[Offline-Recomputed]`: Confirmed by bytecode disassembly, reflection inspection, or independent Python/FP64 verification.
- `[Static-Code-Path]`: Confirmed reachable control flow in source (e.g., Metal/iOS or driver failure path not directly runnable on Windows).

Final verdict must be an explicit **`SHIP`** or **`FIX_REQUIRED`**.

---

## The 7 Bug-Hunting Pillars

### 1. Compiled Bytecode & Artifact Inspection (Never Trust Source Alone)
- Inspect actual compiled SPIR-V & MSL outputs (`build/windows/shader_reflection_manifest.json`, `spirv-val`, `spirv-dis`, generated `.metal`) rather than assuming HLSL behaves as written.
- **Check**: Every SPIR-V `OpCapability` (e.g. `Int16`, `Float16`, `Int8`, `StorageBuffer16BitAccess`) is explicitly enabled in `VulkanContext.cpp` device creation.
- **Check**: UBO/SSBO struct offsets & sizes in `shader_reflection_manifest.json` match C++ `alignas` / `static_assert(sizeof(...))` byte-for-byte.
- **Check**: Mobile limits hold — push constants `<= 128 B`, fragment samplers `<= 16`, compute workgroup size matches C++ dispatch ceil-div.
- **Check**: Packaged artifacts (Windows output dir, Android `.apk`, iOS `.metallib`/`.metal` bundle) contain exact expected shader count and zero stale/duplicate assets.

### 2. Fault Injection & Non-Happy-Path Contract Audit
- Test failure paths in an isolated temp directory (never mutating repo assets):
  - **Bad / mismatched / truncated / empty asset files** (models, weights, textures): verify loader rejects cleanly, does **not** report `active=true, fellBack=false`, and falls back deterministically.
  - **Degenerate inputs**: `--width 0 --height 0`, odd/prime render dimensions (`641x361`), unknown/conflicting CLI flags (must exit non-zero, never silently ignore!).
  - **API & allocation failure tracing**: Trace `CreateBuffer`/`CreateTexture`/`CreatePipeline` returning invalid handle, `BindPipeline(invalid)` (must invalidate bound state so subsequent `Draw`/`Dispatch` becomes a no-op instead of running the previous shader!), `RecreateSwapchain` failure, `MTLCommandBuffer.status != Completed`, and `FlushAndRestartCommandList` partial failure.

### 3. Negative Controls & Mutation-Testing the Test Suite
- Ask: *"If the feature I just built returned all zeros or silently fell back, would my test still PASS?"*
- **Zero-energy / negative controls**: Verify black/closed-door/off-light frames produce strict zero (`<= 1e-6` linear) and never leak default ambient, IBL, sky, or stale history.
- **Anti-tautology check**: Two broken outputs that both produce zero will compare at `99 dB` PSNR — parity tests must first assert non-degenerate signal, valid visibility mask, and `actual_backend == requested_backend`.
- **Error-path test**: Verify invalid CLI args or corrupted assets cause the tool/check to return **non-zero**.

### 4. End-to-End Cross-Stage Invariants & Blast-Radius Audit
- Never validate only an intermediate debug view (`--view gi` or `--view ao`) and assume the final output is clean.
- **Downstream temporal consumers**: After discrete lighting/scene/camera jumps, test the **final post-TAA / post-Upscale / post-Loupe** output against a cold-start reference at the exact same frame & jitter.
- **Same-frame multi-view & pass aliasing**: If any pass runs more than once in the same command buffer (e.g., `TexCompareRefPass` + `Main`), verify per-view UBOs/bind groups (`[frame][viewRole]`), `allowHistoryWrite` guards, and no cross-pass resource clobbering.
- **Blast radius**: Toggle the new feature/mode on and off; confirm unrelated scenes, objects, and non-target pixels do not silently drift.

### 5. Adversarial Numerical & Geometric Edge Probing
- Global mean PSNR hides catastrophic local failures. Write a 20–60 line throwaway Python/FP64 script in `%TEMP%` to stress-test:
  - **Spatial continuity & boundary seams**: Sample pairs separated by `±1 mm` across voxel/grid midplanes, thin walls, door jambs, and adjacent box seams (`tEnter ~ 1e-5 m` self-intersection vs neighbor occlusion!).
  - **Smooth dynamic-motion temporal stability (never rely only on frozen static flicker or single-step jumps!)**: Capture 20–45 consecutive frames across smooth occluder/light motion (e.g., `door f45..f85`) and measure (a) monotonicity / reverse-sign energy drops (`min_dRel`), (b) temporal second-difference jerk (`|G(f+1) - 2*G(f) + G(f-1)| / G(f)`), and (c) static anchor/cache stability across frames.
  - **Physical invariants**: Energy linearity (`2x` light intensity -> `2x` radiance), superposition (`L_a + L_b == L_ab`), order independence (swapping light array indices), bounce convergence (`4/8/12/16` bounces), and two-batch A/B Monte Carlo noise estimates.
  - **NaN / Inf / FP16 safety**: Assert `0 NaN` and `0 Inf` across every exported PFM / tensor / buffer; guard `normalize(0)`, `rsqrt(0)`, `log(0)`, and FP16 overflow (`> 65504`).

### 6. Cross-Backend (Vulkan 1.1 / Metal 2.4) & Offline-vs-Runtime Parity
- **Vulkan 1.1**: Run **Debug Vulkan Validation** across every new scene, view mode, split/loupe combination, readback, and scene-switch cycle -> **0 Validation Errors / 0 Assertions**. Audit `VkRenderPass` compatibility (e.g. read-only depth + `LOAD_OP_CLEAR` is illegal), RAW/WAW barriers (even when image layout is unchanged!), and `TRANSFER_WRITE -> HOST_READ` readback sync.
- **Metal 2.4**: Audit symmetry for every RHI change — ARC lifetimes, `textureView` parent state tracking, `GenerateMipmaps` when `mipLevels <= 1`, `.metallib` precompile + stale-file cleanup + simulator vs device flags, and `MTLCommandBuffer` error checks.
- **Offline vs Runtime contract**: Confirm C++ runtime and Python offline tools share the exact same world coordinates, reversed-Z projection, matrix order, units (`E/π` vs `E`, pre- vs post-albedo), quantization, and fallback behavior.

### 7. Evidence Stratification & Metric Honesty
- Never conflate:
  - `requested_backend` vs `actual_backend` / `actual_hw` / `fell_back`
  - Single-pass GPU timestamp vs end-to-end frame delta
  -EMA log averages vs true per-frame P50/P95/P99
  - Pass-local VRAM vs shared full-resolution render targets
  - Short burst runs vs thermally steady-state runs
- Verify baselines are strong and fair; verify sample filtering never silently discards valid regions and flips algorithm rankings.

---

## Standard Red-Team Subagent Briefing Checklist

When launching an independent Red-Team subagent for any substantial change:
1. Give it exact scope (`git diff` base commit + list of new files + design spec/invariants).
2. Explicitly prohibit modifying any tracked repository file (`git status` must be unchanged when audit finishes).
3. Require it to run at least:
   - Bytecode/reflection manifest inspection (Pillar 1)
   - Debug Vulkan Validation on new & edge-case scenarios (Pillars 2 & 6)
   - At least one fault-injection or negative-control check in `%TEMP%` (Pillars 2 & 3)
   - At least one targeted numerical/seam/parity probe when math, geometry, or shaders changed (Pillars 4 & 5)
   - Cross-backend Vulkan/Metal symmetry & lifecycle check (Pillar 6)
4. Require structured output:
   - `Verdict`: `SHIP` or `FIX_REQUIRED`
   - `Findings`: grouped by `P0` / `P1` / `P2`, each with `[Evidence Tier]`, exact `file:line`, reproduction command or counterexample, and concrete fix + close condition.
   - `Checks Executed`: table of every probe run and observed output.
