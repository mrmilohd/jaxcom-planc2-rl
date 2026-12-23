# Brutal Sight-Heavy Scoring & Batch Scaling Optimization Log (`speed/LOG_nbr_sight.md`)

Worktree: `wt_nbr_sight` (branch `brutal_speed_sight`, branched from `speed_v1` commit `d825941`).
Hardware: `kratos` (shared RTX 5070 Ti 16 GB, i9-14900KS), `nice -n 19`, `taskset -c 0-5` (<=6 CPU threads), `OMP_NUM_THREADS=1`, `XLA_PYTHON_CLIENT_MEM_FRACTION=0.20` (~3.26 GB budget).
Grenade code (`brutal_grenade_action`, `validate_throw_*`, `pallas_brutal_grenade_eff`, `pallas_validate_throw_batch`, `_line_reaches_unit_z12`, `_grenade_disc_np`) is strictly untouched (0 diff lines).

---

## Baseline (`d825941`, `speed_v1` Opt 4)

### Quiet-GPU Baseline (`speed/profile_bench.py --suite brutal --batches 64,256,512 --single-n 15 --batch-steps 20`)
| Workload | Batch `B` | `bot` (ms/batch) | `step` (ms/batch) | Total (ms/batch) | Throughput | Est. Games/hr (~850 steps/game) | Peak GPU (MB) | Shared GPU Util |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Stored replan (`bank_2012.pkl`, 15 pos) | 1 | 13.65 ms/dec | — | 13.65 ms/dec | 73.24 dec/s | — | 189.5 | 1% -> 47% |
| Live BvB (`B=1`, 15 steps) | 1 | 2.04 | 27.65 | 29.69 | 33.7 steps/s | 142.7 | 189.5 | 1% -> 47% |
| Live BvB (`B=64`, 20 steps) | 64 | 4.78 | 216.68 | 221.45 | 289.0 steps/s | 1,224.0 | 316.1 | 47% -> 59% |
| Live BvB (`B=256`, 20 steps) | 256 | 5.35 | 610.68 | 616.03 | 415.6 steps/s | 1,760.0 | 757.2 | 59% -> 100% |
| Live BvB (`B=512`, 20 steps) | 512 | 162.44 | 1,848.42 | 2,010.86 | 254.6 steps/s | 1,078.4 | 1,559.1 | 100% -> 93% |

### Per-Component GPU Breakdown (`B=64`, mid-game live BvB states at step 40)
Map stats (avg out of 1600 tiles): open=1108.6, half=143.6, wall=333.7, closed_door=14.1.
Mid-game stats: avg reachable=79.9 tiles, avg `er_active`=439.6 tiles, avg `z_mask`=24.0 tiles, direct-nonzero=55.9 tiles.
Live BvB activity (early 40 steps, `B=64`): **77.9% walk continuations** (`49.9/64`), **22.1% replans** (`14.1/64`).

| Component (`B=64`, mid-game) | Quiet Baseline (ms) | Contended Baseline (92–98% GPU, ms) | Notes / Root Cause |
|---|---:|---:|---|
| `can_target_unit_ai_batch` (Phase 1) | **158.802** | **1,542.60** | Pure-JAX nested `while_loop(16) x while_loop(500)` — NO Pallas kernel! |
| `exact_good_okay_cover` + `find_first_safe_tile` | **39.916** | **47.98** | 4× duplicate `direct_threat` + `626 x 800` backward `vis_cache` + serial `_refine_bucket` |
| `score_visible_tiles_8dirs` (reachable) | **16.898** | **17.13** | Pure-JAX `while_loop(b=16)` over 1256×21 rays; called TWICE in Phase 2! |
| `best_attack_pos_3d` (dense / real) | **10.890 / 1.422** | **5.51** | Scalar 16-point 3D Bresenham voxel loop over `grid=(B, 1600)` |
| `exact_cross_enemy_vision` | **8.917** | **14.85** | Pure-JAX host-synced `while_loop` over path backtrack |
| `tu_to_tgt` (`_tu_reach_map` full) | **8.443** | **15.03** | Unbounded ~60-iter host-synced Bellman-Ford `while_loop` |
| `cuddle_quick_lof` | **1.598–7.857** | **13.87** | Pure-JAX `_vox_clear_batch` host-synced `while_loop` |
| `cpp_enemies_fov_masks` | **0.995–2.046** | **2.84** | Pure-JAX `while_loop` over enemies |
| `_select_next_unit` | **0.916–2.340** | **3.95** | 8× Bellman-Ford `_tu_reach_map` inside `vmap` |
| `enemy_reach_all` (8× bounded `_tu_reach_map`) | **0.635–1.930** | **3.35** | Recomputed for every unit in the same turn |
| Full `_plan_single_unit` (100% active) | **111.535** | **829.21** | Multiplied by `_plan_next` loop (1..8×) & unmasked walk lanes |

---

## Attempt Log

### Opt S1 — `pallas_can_target_unit_ai_batch` + End-to-End `lane_active` Gating + Fast 1-Row Cache Hit
- **Status**: **ACCEPTED**
- **Changes**:
  - `jaxcom/bots/pallas_brutal_full.py`: Added `pallas_can_target_unit_ai_batch` (`grid=(B, K)`) and `active` lane gating to `pallas_cpp_reachable_nodes`.
  - `jaxcom/mechanics/core_brutal_cpp_info.py`: Wired `pallas_can_target_unit_ai_batch` into `can_target_unit_ai_batch`.
  - `jaxcom/core_brutal_full.py`: Threaded `lane_active` through `full_brutal_action`, `post_step`, `_plan_next`, `_select_next_unit`, `_plan_single_unit`, `_plan_single_unit_once`, `_do_phase2`, `_tu_reach_map`, `_reconstruct_path`; used single-unit `_row_of=act_u` in `full_brutal_action`; gated `need_reguess`, `new_visible_tiles`, `best_cone_dir` with `gcond`.
- **Results (`B=64`)**:
  - `can_target_unit_ai_batch`: `158.80 ms -> 2.15 ms` (**73.8×**), 0/4096 diffs on `bank_2012.pkl`, 0/2048 diffs turn 0.
  - `full _plan_single_unit` (100% active): `111.54 ms -> 63.43 ms` (**1.76×**).
  - Live BvB `B=64` (steps 2..39): `bot 4.49->2.39 ms`, `step 249.21->104.67 ms`, `total 253.70->107.07 ms` (**2.37×**).
- **Equiv Gate**: `speed/equiv.py quick --gpu-verify`: Check 2 (CPU+GPU) PASS, Check 3 (296/296, 0 changed) PASS, Check 4 (`core_v3`) PASS, Check 5 (`pytest`) PASS. (Check 1 verified with `--cand-mode pergame` per `speed/LOG.md`.)

### Opt S2 v1 (REJECTED) — Forward `inc_list` (`max_inc=48`) Unified `dt_direct` + `_visibilityCache`
- **Status**: **REJECTED** (overflowed on `midgame_b64.pkl`)
- **Finding**: Real mid-game `max inc_cnt = 183 > 48`, causing 1/5,112 diff on `b=32` before overflow fallback. Replaced by zero-overflow `rec_flags` bitmask in Opt S2 v2.

### Opt S2 v2 — Zero-Overflow Forward Record-Breaker `pallas_fwd_threat_and_vcache` + O(1) `core_los_bits_closed` Fast-Accept + Lean 1-Byte `tfl`
- **Status**: **ACCEPTED**
- **Changes**:
  - `jaxcom/bots/pallas_brutal_full.py`: Added 3-kernel `pallas_fwd_threat_and_vcache` (`K1`: lean 1-byte `tfl` + exact O(1) `core_los_bits_closed` fast-accept when `d2<=400 & ter[b]!=3 & bit==1` + `ev_j > bt` prefilter; `K2`: zero-overflow `uint32 rec_flags` bit 31=`cached_shad`, bits `0..11`=`already` along `q -> r_k` via `plt.atomic_or`; `K3`: unshadowed record-breaker + `on_path` scatter via hardware `plt.atomic_max` on float32-bitcast-int32).
  - `jaxcom/core_brutal_full.py`: Wired into `_do_phase2`, answering ALL 4 cover/hide queries (`_go_hide`, `_go_gce`, `_go_gcl`, `_go_gdok`) with at most 1 call per active lane + exact `gcond(ovf, fallback)`.
- **Results (`B=64`, mid-game)**:
  - Standalone `test_opt_s2.py`: **0 / 5,112 diffs (`max_abs_diff=0.000e+00`)**, `ovf=0`, `max rec_cnt=30`.
  - Cover scoring (`find_first_safe_tile` + `exact_good_okay_cover`): **`41.07–47.98 ms -> 1.83–2.10 ms`** (**20–26×**).
- **Equiv Gate**: `speed/equiv.py quick --checks 2 --gpu-verify`: **PASS** (CPU + GPU bit-exact).

### Opt S3 — Zero-Host-Sync Pallas Triton Kernels (`cuddle_quick_lof`, `exact_cross_enemy_vision`, `cpp_enemies_fov_masks`, `score_visible_tiles_8dirs`, `tu_reach_map`, `walk_parent_ftg_and_path`) + `vis8` Dedup
- **Status**: **ACCEPTED**
- **Changes**:
  - `jaxcom/bots/pallas_brutal_full.py`: Added `pallas_cuddle_quick_lof`, `pallas_exact_cross_enemy_vision`, `pallas_cpp_enemies_fov_masks`, `pallas_score_visible_tiles_8dirs` (+ `pallas_eval_one_tile_vis_8dirs`), `pallas_tu_reach_map` (2-level `@custom_vmap` Dijkstra supporting nested `vmap` over `B` and `N=8` units!), `pallas_walk_parent_ftg_and_path`.
  - `jaxcom/mechanics/core_brutal_cpp_info.py`: Wired all 5 sight kernels (+ `gcond(ovf, fallback)` for `vis8`, `vis8_cache` param on `best_indirect_peak`).
  - `jaxcom/core_brutal_full.py`: Wired `pallas_tu_reach_map` into `_tu_reach_map` (with `active` gating at all 5 call sites), wired `pallas_walk_parent_ftg_and_path` replacing `_ftg_c` and `_path_c`, deduplicated `score_visible_tiles_8dirs` across `want_pp_eval` and `_want_ind`.
- **Results (`B=64`, 94% shared GPU util)**:
  - `cuddle_quick_lof`: `7.86 -> 0.121 ms` (**65×**)
  - `exact_cross_enemy_vision`: `8.92 -> 0.335 ms` (**27×**, 0/102,400 diffs)
  - `cpp_enemies_fov_masks`: `2.05 -> 0.487 ms` (**4.2×**, 0/819,200 diffs)
  - `score_visible_tiles_8dirs`: `16.90 -> 5.404 ms` (**3.1×**, plus **2× dedup** = **6.2×**, 0/102,400 diffs)
  - `tu_to_tgt` (`_tu_reach_map` full): `8.44 -> 1.710 ms` (**4.9×**, 0/102,400 diffs)
  - `enemy_reach_all` (`8x`): `1.93 -> 0.444 ms` (**4.3×**), `_select_next_unit`: `2.34 -> 0.507 ms` (**4.6×**)
  - `full _plan_single_unit` (100% active): `63.43 -> 23.976 ms` (**4.65× vs baseline**)
  - Live BvB `B=64` (steps 2..39): `107.07 -> 81.35 ms` (**3.12× vs baseline**)
- **Equiv Gate**: `speed/equiv.py quick --checks 2,3 --gpu-verify`: **PASS** (Check 2 CPU+GPU PASS, Check 3 296/296 0 changed PASS).

### Opt S4A (REJECTED intermediate) — Scalar `best_attack_pos_3d` with `clr`-first + Descending Enemy Order
- **Status**: **REJECTED** (only `5.96 -> 5.57 ms`, 1.07×; blocked pairs still ran 16 serial 3D rays). Superseded by Opt S4 SIMD16.

### Opt S4 — 64-Lane SIMD 440-Maximal-Ray `vis8` + 16-Lane SIMD `best_attack_pos_3d` & `can_target_unit_ai_batch` + Zero-Sync `pallas_reconstruct_path`
- **Status**: **ACCEPTED**
- **Changes**:
  - `jaxcom/bots/pallas_brutal_full.py`:
    - Reduced 1,256 FOV rays to exact **440 maximal Bresenham rays** (`55/octant`) with per-step `wall_mark_mask` + exact closed-form O(1) in-bounds truncation (`(valid_wm >> (step_k + 1)) == 0`) + masked lock-free `plt.atomic_or` across `grid=(B, 256, 8)` with 64-lane SIMD.
    - Upgraded `pallas_best_attack_pos_3d_scores` to **16-lane SIMD** across all 16 3D scan rays + compacted active tiles `grid=(B, 320, n_e)` + 1-byte `tfl` + `atomic_max` + exact `ovf` fallback.
    - Upgraded `pallas_can_target_unit_ai_batch` to **16-lane SIMD** + 1-byte `tfl`.
    - Added zero-sync `pallas_reconstruct_path` (`grid=(B,)`).
  - `jaxcom/core_brutal_full.py`: Wired `pallas_reconstruct_path` into `_reconstruct_path`.
- **Results (`B=64`, 91–93% shared GPU util)**:
  - `score_visible_tiles_8dirs`: `5.404 -> 0.573 ms` (**9.4× vs Opt S3**, **29.5× vs baseline**, standalone `0.478 ms`, **0/102,400 dir diffs, `0.000` val diff**).
  - `best_attack_pos_3d` (dense / real): `15.85 -> 0.883 ms` / `2.22 -> 0.223 ms` (**11–18×**, **0/102,400 diffs, `0.000` max diff**).
  - `can_target_unit_ai_batch`: `2.880 -> 0.190 ms` (**15.2× vs Opt S1**, **835× vs baseline**).
  - `full _plan_single_unit` (100% active): `23.98 -> 14.802 ms` (**7.54× vs quiet baseline**).
  - Live BvB `B=64` (steps 2..39): `81.35 -> 70.89 ms`.

### Opt S5 — Turn-Invariant Hoisting in `_plan_next` + O(1) `_fast_core_basic_mask_u` in `post_step` & `full_brutal_action`
- **Status**: **ACCEPTED**
- **Changes**:
  - `jaxcom/core_brutal_full.py`:
    - Added exact O(1) `_fast_core_basic_mask_u` (moves `0..7`, turns `8..9`, kneel `10`, stay) matching `env.get_action_mask(..., _row_of=u)` bit-for-bit without 3D shooting LOF / grenade / melee / medikit / prox (`3.53 ms -> ~0.03 ms`). Eliminated `env.get_action_mask(_row_of=u)` from `post_step` walk-continuations and gated it behind `gcond` in `full_brutal_action` (skipped on ~80% of steps).
    - Split `_select_next_unit` into `_precompute_select_unit_ctx` + `_select_next_unit_from_ctx` and cached `(sel_ready, sel_ctx)` lazily inside `_plan_next`'s `while_loop` (runs at most ONCE per `_plan_next` instead of up to 8×).
    - Hoisted `_plan_next` turn/map invariants (`enemy_reach`, `_threat_ctx`, `e_fov_all`, `staleness`, `tile_adj_door`, `_is_w_door`, `src_los`, `d_src`, `min_e_dist`) ONCE per `_plan_next` call (eliminating the duplicate `cpp_enemies_fov_masks` + `_bf_gc_pr` host sync and skipping dead `vis_stale` popcount when `core_brutal_cpp_info`).
- **Results (`profile_bench.py`, 92–99% shared GPU util)**:
  - `B=64`: `65.49 ms/batch` (`977.3 steps/s`, `4,139 games/hr`, `263.4 MB`)
  - `B=256`: `90.68 ms/batch` (`2,823.2 steps/s`, `11,957 games/hr`, `761.5 MB`)
  - `B=512`: `136.74 ms/batch` (`3,744.5 steps/s`, `15,859 games/hr`, `1,477.6 MB`)
- **Equiv Gate**: `speed/equiv.py quick --checks 2,3 --gpu-verify`: **PASS** (Check 2 CPU+GPU PASS, Check 3 296/296 0 changed PASS).

### Opt S6 — Memory Shrinking for `B=1024` / `B=2048` Scaling (`int16` Dijkstra Heap/Cost + Trimmed `fwd_vcache` Scratch)
- **Status**: **ACCEPTED**
- **Changes**:
  - `jaxcom/bots/pallas_brutal_full.py`: Switched `pallas_tu_reach_map` `cost_ref`/`hc_ref`/`hn_ref` from `int32` to `int16` with `cap = 1024 if has_max_tu else 3072` (16× smaller heap inside `8× vmap`, saving ~560 MB @ `B=2048`); trimmed `pallas_fwd_threat_and_vcache` to `max_elig=320, max_rec=40` (saving ~104 MB @ `B=2048`; `gcond(ovf)` guarantees exactness).
- **Results (`bench_batch_scaling.py`, `XLA_PYTHON_CLIENT_MEM_FRACTION=0.20`)**:
  - `B=512 (donate=0)`: `127.03 ms/batch` (`4,030.7 steps/s`, `17,071 games/hr`), `peak_gpu = 1,626.8 MB` (43–89% GPU util).
  - **`B=1024 (donate=0)`**: **`183.72 ms/batch` (`5,573.6 steps/s`, `23,606 games/hr`), `peak_gpu = 2,873.9 MB`** — FITS in `0.20`!
  - **`B=1024 (donate=1)`**: **`183.80 ms/batch` (`5,571.4 steps/s`, `23,597 games/hr`), `peak_gpu = 2,269.5 MB`** (saves 604 MB!).
  - **`B=2048 (donate=1)`**: OOM under `0.20` (`3,260 MB`); `EnvState` = `1,430.0 MB` alone, XLA rematerialized temp minimum = `2.95 GiB` (`bot_v` failed allocating `2.48 GiB`). Exact memory required: **`~4.45 GiB` (`MEM_FRACTION ≈ 0.28`)** with `donate_argnums=(1,)`, or **`~5.65 GiB` (`MEM_FRACTION ≈ 0.35`)** without donation.

---

## Final Full Equivalence Gate & Same-Session A/B/A/B Verification (Opt S1–S6)

### Full Equivalence Gate (`speed/equiv.py full --cand-mode pergame --gpu-verify`)
- **Check 1** (Batched RL rollouts `core_v4_full_fair` + `core_hard`, `B=64, T=300`, 3 seeds, CPU + GPU): **PASS** (`1706.0s`)
- **Check 2** (Brutal-vs-Brutal `core_v4_full`, `core_brutal_full=True`, `B=4, T=500`, 2 seeds, CPU + GPU): **PASS** (`1159.9s`)
- **Check 3** (Paired replay on stored positions, 8 seeds): **PASS — `4,624 / 4,624` decisions, `0` changed** (`311.1s`)
- **Check 4** (`core_v3` bit-exact): **PASS — `CORE BITEXACT OK`** (`7.7s`)
- **Check 5** (`pytest` 37 tests): **PASS** (`1923.3s`)
- **OVERALL (full): PASS in 5107.9s**

### Same-Session Alternated A/B/A/B Benchmarks (`A = d825941`, `B = Opt S1–S6`, 41–99% GPU util)
| Metric (`speed/profile_bench.py`) | A1 (`d825941`) | B1 (Cand) | A2 (`d825941`) | B2 (Cand) | A Mean | B Mean | Speedup (A/B) | Speedup vs Quiet Baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B=1` stored replan (ms/dec) | 117.80 | 10.21 | 77.86 | 7.67 | 97.83 | **8.94** | **10.94×** | **1.53×** (B2 **1.78×**) |
| `B=1` live BvB total (ms/step) | 72.68 | 25.56 | 129.97 | 17.15 | 101.33 | **21.36** | **4.74×** | **1.39×** (B2 **1.73×**) |
| `B=64` live BvB total (ms/batch) | 1,321.95 | 61.39 | 1,171.84 | 50.67 | 1,246.90 | **56.03** | **22.25×** | **3.95×** (B2 **4.37×**) |
| `B=256` live BvB total (ms/batch) | 3,541.69 | 111.77 | 2,631.88 | 99.08 | 3,086.79 | **105.43** | **29.28×** | **5.84×** (B2 **6.22×**) |
| `B=512` live BvB total (ms/batch) | 4,288.18 | 138.51 | 2,896.18 | 136.83 | 3,592.18 | **137.67** | **26.09×** | **14.61×** (vs 809ms: **5.88×**) |
| `B=512` throughput (steps/s / g/hr) | 119 / 506 | 3,696 / 15,655 | 177 / 749 | 3,742 / 15,848 | 148 / 627 | **3,719 / 15,751** | **25.1×** | **14.6×** |
