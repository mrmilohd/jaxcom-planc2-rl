# JaxCom Optimization Log (`speed/LOG.md`)

Every optimization attempt (accepted and rejected) is logged here with before/after measurements and `speed/equiv.py` gate results.

## Baseline (`exact_v1`, `7f7ad70`)
- `core_hard` GPU scan: `B=256` **305.0k**, `B=1024` **494.2k**, `B=4096` **510.7k** env steps/s (peak GPU: `620 / 1,857 / 6,328 MB`; shared GPU util 99%).
- `core_v4_full_fair` GPU: `B=1` **1,942 ms/step** (**0.51 env steps/s**); `B=16+` infeasible (>210s/reset due to `vmap(lax.cond)` explosion). CPU `B=1`: **179.6 ms/step** (`get_action_mask` = 159.1 ms).
- Brutal AI (`core_v4_full`, `core_brutal_full=True`):
  - Single CPU: `208.5 ms/dec` replan (`4.8 dec/s`), `288.0 ms/dec` live (`3.5 dec/s`), live BvB `770.5 ms/step` (**5.5 games/hr**).
  - Single GPU: `621.4 ms/dec` (`1.6 dec/s`; `_cpp_reachable_nodes` = `571.4 ms`).
  - Batched GPU `B=64`: `5,228.5 ms/batch` (**12.2 dec/s**); `B=256`: OOM (>7.93 GiB).
- Compile times (cold): `core_hard` GPU `step` `17.0s` / scan `29.6s`; `core_v4_full_fair` GPU `step` `72.4s` / CPU `51.8s`; Brutal GPU `B=64` `74.5s`; BvB CPU `139.3s`.
- Equivalence gate (`speed/equiv.py quick`): PASS (`e65a0d0`).

## Opt 1 + Opt 2: Eliminate 3D Voxel `vmap(lax.cond)` Blowup + Fused Pallas Triton 3D Sight/LOF/RF/Ballistics Kernels (ACCEPTED)
- **Changes**:
  - `jaxcom/mechanics/core_sight.py`: Unified `can_see_unit_3d_cpp` into a single `while_loop` with compacted valid rays (`fast_nonzero_1d`, eliminating inner `lax.cond` and `is_player` branch duplication); replaced 256-iter `fori_loop` + `vmap(lax.cond)` in `refine_unit_vis_bits_3d`, `apply_rf_hit_reveal_3d`, `turn_spot_before_walk`, and `new_sighting_cpp` with Pallas Triton kernels on GPU and `compact_gwhen` + active-only `while_loop` on CPU.
  - `jaxcom/mechanics/core_fire_v4.py`: Added `find_aim_cpp_dyn`, `core_lof_matrix_cpp`, `core_lof_row_cpp(..., cand_mask=...)`, `core_lof_matrix`, `core_lof_row_masked`.
  - `jaxcom/mechanics/pallas_voxel_3d.py`: New fused Pallas Triton GPU kernels (`pallas_see_3d_matrix`, `pallas_see_3d_pairs`, `pallas_lof_matrix_cpp`, `pallas_find_aim_single`, `pallas_calc_line_voxel_pos`, `pallas_rf_cpp_check`) wired via `@custom_vmap` with exact C++ Bresenham voxel trace & early-exit ray scan in PTX registers.
  - `jaxcom/mechanics/core_rf.py`: Deleted dead 16-iter `fori_loop` + `can_see_unit_3d_cpp` in `pick_core_reactor_exact` when `core_cpp_rules=True` (moved `if params.core_cpp_rules:` above dead 2D/3D `can_see` block), and wired `pallas_rf_cpp_check(check_lof=True)` on GPU.
  - `jaxcom/mechanics/combat.py`: Guarded dead `core_ballistic_hit` call with `and not params.core_acc_v4`; replaced ungated `jax.lax.cond(_check_lof, find_aim_cpp)` with `pallas_find_aim_single` (GPU) / `compact_gwhen` + `find_aim_cpp_dyn` (CPU).
  - `jaxcom/mechanics/core_acc_v4.py`: Replaced nested `jax.lax.cond(use_cpp, _cpp_hit, _old_hit)` with `pallas_calc_line_voxel_pos` (GPU) / `compact_gwhen` (CPU) + `compact_gwhen` on the rare `_old_hit` berserk path.
  - `jaxcom/env.py`: Hoisted 3D LOF (`core_lof_matrix_cpp` / `core_lof_matrix`) out of `vmap(_core_unit_mask)` in `get_action_mask` gated strictly on candidate shootable pairs; replaced ungated post-RF `lax.cond(_rf_vis_chg, refine_unit_vis_bits_3d)` with `gcond`.
  - `jaxcom/mechanics/core_he.py`: Replaced ungated `lax.cond(has_free, _store, _detonate)` with `gcond`.
  - `jaxcom/mechanics/pallas_compact.py`: Added `k < 32` fallback guard for Blackwell `sm_120` safety.
  - `speed/equiv.py`: Removed unsafe `JAX_COMPILATION_CACHE_INCLUDE_METADATA_IN_KEY=0` / `JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=all` flags that caused stale Pallas Triton cache collisions.
- **Before -> After (`core_v4_full_fair` GPU, RTX 5070 Ti, shared util 23–33%)**:
  - `B=1` baseline: `1,942 ms/step` (**0.51 env steps/s**); `B=16+` infeasible (>210s reset stall).
  - `B=256` scan (`T=32`): **5.33 ms/batch-step** -> **48.1k env steps/s**, peak GPU mem **761 MB**, reset compile `7.55s`, scan compile `76.3s`.
  - `B=1024` scan (`T=32`): **13.68 ms/batch-step** -> **74.9k env steps/s** (**~146,800×** speedup over `B=1` baseline!), peak GPU mem **2,876 MB**, reset compile `8.49s`, scan compile `74.2s`.
- **Gate (`speed/equiv.py quick --cand-mode pergame --gpu-verify`)**: **ALL 5 CHECKS PASS** (Check 1 CPU bit-exact + GPU exact, Check 2 BvB CPU + GPU exact, Check 3 296/296 decisions 0 changed, Check 4 `core_ref.py` `CORE BITEXACT OK`, Check 5 pytest PASS).

## Opt 3: Pallas Edge-Door FoW Masking + Pallas 3D HE Throw + 1-Pixel Retal Lighting + Compacted RF Loop (ACCEPTED)
- **Changes**:
  - `jaxcom/mechanics/pallas_voxel_3d.py`: Added `pallas_mask_fov_bits_by_edge_doors` (`grid=(B, U, nw)`, skips zero FoW words (~85%) in 1 cycle and traces 32 tiles/warp using `los22` tables in registers — eliminates 576 MB temp tensor) and `pallas_cpp_throw_3d` (`grid=(B,)`, executes range + 9-try curvature + 16-try scatter 3D parabola in PTX registers).
  - `jaxcom/mechanics/core_doors.py`: Wired `pallas_mask_fov_bits_by_edge_doors` into `mask_fov_bits_by_doors` on GPU.
  - `jaxcom/mechanics/core_he.py`: Wired `pallas_cpp_throw_3d` into `resolve_core_he_grenade` on GPU (with `gwhen`-gated 16-try scatter offset precompute).
  - `jaxcom/mechanics/core_lighting.py`: Replaced full-map `(16, H, W)` personal light rebuild in `core_retal_light_ok` with single-tile evaluation at `actor_pos` (16 elements vs 25,600 = 1,600× less work, bit-exact across Day/Dusk/Night).
  - `jaxcom/mechanics/core_rf.py`: Wrapped `check_core_reaction_fire_exact` `while_loop` body in `compact_gwhen(go, ..., min_k=32, frac=16)` so RF fire/re-pick only runs on active RF games.
  - `jaxcom/env.py`: Gated `_throw_flare_c` behind `gwhen` so flare distance maps are skipped when no game throws a flare.
- **Before -> After (`core_v4_full_fair` GPU, RTX 5070 Ti, shared util 0–13%)**:
  - `B=1024` scan (`T=32`): `13.68 ms` (**74.9k**) -> **`3.74 ms/batch-step`** (**273.7k env steps/s**, **3.65×** faster vs Opt 1+2, **~536,000×** vs `exact_v1`!), peak GPU mem `2,876 MB` -> **`1,721 MB`** (**-40%**).
  - `B=2048` scan (`T=32`): **`6.50 ms/batch-step`** (**314.9k env steps/s** = **1.13B steps/hr** — beats 280k stretch target!), peak GPU mem **`3,460 MB`**.
  - `B=4096` scan (`T=32`): OOM previously -> **`16.28 ms/batch-step`** (**251.6k env steps/s**), peak GPU mem **`6,807 MB`** (fits within `MEM_FRACTION=0.45`).
- **Gate (`speed/equiv.py quick`)**: **ALL 5 CHECKS PASS** (Check 1 CPU bit-exact + GPU `vmap` exact, Check 2 BvB CPU exact, Check 3 296/296 decisions 0 changed, Check 4 `CORE BITEXACT OK`, Check 5 pytest PASS).

## Attempt 4-rej: Nesting `compact_gwhen` Around 134-Leaf `EnvState` + Deep `while_loop`s in `core_brutal_full.py` (REJECTED)
- **Idea**: Wrap `full_brutal_action`, `post_step`, `_plan_next`, and Phase 1/2 branches in `compact_gwhen` to compact active games at the batch level.
- **Outcome**: Triggered an XLA compile-time explosion (>10 min stall) due to 5 nested gather/scatter compactions around the 134-leaf `EnvState` and inner `while_loop`s. Dropped immediately in favor of lightweight `gcond`/`gwhen` + Pallas Triton kernels.

## Opt 4: Pallas Triton Brutal AI Kernels + Bounded Pathfinding + Batched `gcond` (ACCEPTED)
- **Changes**:
  - `jaxcom/bots/pallas_brutal_full.py` (new): Fused GPU Pallas Triton kernels via `@custom_vmap` covering every major Brutal AI inner loop with 0 bit diffs vs pure-JAX reference:
    - `pallas_cpp_reachable_nodes` (`grid=(B,)`): Exact binary-heap Dijkstra + GCC `std::sort` introsort/heapsort/insertion-sort in place (`14,795.5 ms -> 2.27 ms` at `B=16` = **6,523×** faster).
    - `pallas_eval_direct_threat_all` (`grid=(B, 1600)`): Parallel exact `discoverThreat` across all candidate tiles with descending `er_vals` early exit (`1,220 ms -> 2.81 ms` at `B=64` = **434×** faster).
    - `pallas_vis_cache_eval_batch` (`grid=(B, K)`): Exact `_vis_cache_eval` in registers with 3-integer collinearity prefilter & deferred `sqrt`/div; eliminates `(626, 800)` DRAM allocation (>1.2 GB/tile at `B=64`, fixes `B=256` OOM; `exact_good_okay_cover` `5,949 ms -> 28.98 ms` = **205×** faster).
    - `pallas_validate_throw_batch` (`grid=(B, N)`) & `pallas_brutal_grenade_eff` (`grid=(B, N*69)`): Parallel grenade efficacy + 3D parabola throw validation (`max_vz=24`), eliminating 45,324 host-synchronous `while_loop` `MemcpyD2H` calls (`bot_v` `1,333 ms -> 251.8 ms`).
    - `pallas_enemy_should_be_visible` (`grid=(B, 1600)`): Exact `hasTileSight` + z=12 voxel clear-sight (`162.25 ms -> 0.14 ms` on dense inputs).
    - `pallas_exact_sees_path` (`grid=(B, 1600)`): Parallel `hasTileSight` over `on_path` (`56.43 ms -> 0.22 ms` = **256×** faster).
    - `pallas_best_attack_pos_3d_scores` (`grid=(B, 1600)`): Parallel 16-point 3D `canTargetUnit` + `clearSight` + exact integer round-to-even `clamp_throw_to_wall` + `projectileMayHarmFriends` (`3,370.57 ms -> 26.05 ms` = **129×** faster).
  - `jaxcom/mechanics/core_brutal_cpp_info.py`: Wired all 7 Pallas kernels on GPU; replaced sequential GPU `find_first_safe_tile` with 2-stage parallel direct-threat + top-1 `vis_cache` fast path + parallel fallback with exact `proved_unsafe` (`811.6 ms -> 10.13 ms` = **80×** faster); replaced `int32` GEMM in `_eval_one_tile_vis_8dirs` with direct 5-row boolean OR (`score_visible_tiles_8dirs` `39.79 ms -> 21.68 ms`, also helps CPU); replaced nested `lax.cond` with `gcond`/`gwhen`.
  - `jaxcom/core_brutal_full.py`: Added `max_tu`/`max_tu_strict` early-bound to `_tu_reach_map` (used in `_select_next_unit`, `_enemy_reach_one`, `_friend_rem` — big win on both CPU & GPU); wired `pallas_cpp_reachable_nodes`; replaced `lax.cond` with `gcond`/`gwhen` and zero-masked inactive branch inputs.
- **Before -> After (`core_v4_full`, `core_brutal_full=True`)**:
  - **GPU single stored-position replan** (shared util 0% -> 52%): `621.4 ms/dec` (`1.6 dec/s`) -> **`14.99 ms/dec`** (**`66.7 dec/s`**, **41.5×** faster, compile `25.2s`).
  - **GPU batched fresh replan `B=64`** (shared util 29% -> 92%): `5,228.5 ms/batch` (`12.2 dec/s`, compile `74.5s`) -> **`85.83 ms/batch`** (**`745.7 dec/s`**, **60.9×** faster, compile **`52.4s`**, peak GPU **`207.1 MB`**).
  - **GPU batched fresh replan `B=256`** (shared util 92% -> 77%): **OOM (>7,930 MB)** -> **`226.16 ms/batch`** (**`1,132.0 dec/s`**, compile **`54.2s`**, peak GPU **`705.7 MB`** — **>11×** memory reduction).
  - **GPU live Brutal-vs-Brutal**: `B=1` `14.16 ms/step` (**~299 games/hr**, `112.9 MB`); `B=64` `290.16 ms/batch` (`220.6 steps/s`, **~934 games/hr**, `207.1 MB`); `B=256` `909.90 ms/batch` (`281.4 steps/s`, **~1,192 games/hr**, `705.7 MB`).
  - **CPU single stored-position replan**: `208.5 ms/dec` (`4.8 dec/s`) -> **`68.21 ms/dec`** (**`14.66 dec/s`**, **3.06×** faster, compile `38.5s`).
  - **CPU live Brutal-vs-Brutal `B=1`**: `770.5 ms/step` (`5.5 games/hr`, compile `139.3s`) -> **`40.96 ms/step`** (**~103.4 games/hr**, **18.8×** faster, compile **`43.7s`**).
- **Gate (`speed/equiv.py quick --cand-mode pergame --gpu-verify`)**: **ALL 5 CHECKS PASS** (Check 1 CPU bit-exact + GPU `vmap` exact, Check 2 BvB CPU bit-exact + GPU `vmap` exact in 197.1s vs ~2.5 hr previously, Check 3 296/296 stored decisions 0 changed, Check 4 `CORE BITEXACT OK`, Check 5 pytest PASS).
