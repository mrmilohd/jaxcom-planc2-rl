"""Pure-JAX OpenXcom Skirmish environment (Stage 0 MicroSkirmish -> Stage 1 Tactical FoW+Overwatch).

Supports:
- Exact OpenXcom X-COM 1 ruleset stats & formulas (TUs, accuracy, directional armor, damage, morale)
- Toggleable Fog of War with exact 90-degree vision cones & smoke decay
- Toggleable deterministic multi-shot Reaction Fire
- Commander-interleaving flat discrete action space with strict binary action masks
- Unbiased Informed Asymmetric Actor-Critic observations (partial obs + privileged state)
- Native per-episode emergent behavioral telemetry inside jit/vmap/scan
"""

from __future__ import annotations

import os
from typing import Dict, Any, Optional, Tuple
import jax
import jax.numpy as jnp
from jaxcom.state import (
    EnvParams,
    EnvState,
    TILE_OPEN,
    TILE_HALF_COVER,
    TILE_FULL_WALL,
    TILE_DOOR_CLOSED,
    MODE_SNAP,
    MODE_AIMED,
    MODE_AUTO,
    init_tactical_stats,
)
from jaxcom.mechanics.los import (
    DIR_DY,
    DIR_DX,
    MAX_VIEW_DISTANCE_SQR,
    turn_steps,
    has_los,
    fast_has_los,
    fast_has_los_pair,
    fast_unit_tile_visibility,
    fast_unit_tiles_visibility,
    build_geometry_tables,
    pack_tile_bitmask,
    is_adjacent_to_cover,
)
from jaxcom.mechanics.combat import (
    get_action_tu_cost,
    get_weapon_mode_stats,
    get_melee_accuracy,
    is_valid_melee_pair,
    resolve_fire_action,
    resolve_melee_attack,
    resolve_free_fire_tile,
    hatch_dead_zombies,
    apply_casualty_morale,
    trigger_chained_terrain_explosions,
    get_carried_body_mask,
    get_effective_alien_strength,
)
from jaxcom.mechanics.reaction import check_reaction_fire
from jaxcom.mechanics.inventory import (
    init_inventory_slots, draw_extra_tu, swap_extra_tu, pickup_extra_tu, reload_extra_tu, after_use, charge_extra,
    reload_apply, sync_inventory, inv_move_mask, inv_move_apply, N_INV_ACTIONS, after_use_fused, all_action_extra_tu,
    K_HE, K_SMOKE, K_FLARE, K_PROX, K_MEDIKIT,
)
from jaxcom.mechanics.explosives import (
    GRENADE_THROW_TU_PCT,
    GRENADE_MAX_RANGE,
    get_grenade_tu_cost,
    get_max_throw_range,
    validate_throw_arc,
    clamp_throw_to_wall,
    resolve_he_grenade,
    resolve_smoke_grenade,
    resolve_electro_flare,
    resolve_proximity_mine_throw,
    check_proximity_mine_trigger,
    detonate_primed_grenades,
    update_fire_and_smoke,
    THROW_ITEM_HE,
    THROW_ITEM_SMOKE,
    THROW_ITEM_FLARE,
    THROW_ITEM_PROX,
)
from jaxcom.rules import (
    WEAPON_HEAVY_PLASMA,
    WEAPON_PLASMA_PISTOL,
    WEAPON_PISTOL,
    WEAPON_AUTO_CANNON_HE,
    WEAPON_ROCKET_LAUNCHER,
    WEAPON_PLASMA_RIFLE,
    WEAPON_STUN_LAUNCHER,
    WEAPON_CYBERDISC_PLASMA,
    WEAPON_SECTOPOD_LASER,
    WEAPON_LASER_PISTOL,
    WEAPON_HEAVY_LASER,
    WEAPON_HEAVY_CANNON,
    WEAPON_INCENDIARY_ROCKET,
    WEAPON_CELATID_ACID,
    ARMOR_POWER_SUIT,
    ARMOR_FLYING_SUIT,
    ARMOR_MUTON,
    ARMOR_CHRYSSALID,
    ARMOR_ETHEREAL,
    ARMOR_SECTOPOD,
    ARMOR_HWP,
    ARMOR_CYBERDISC,
    ARMOR_FLOATER,
    ARMOR_SNAKEMAN,
    ARMOR_REAPER,
    ARMOR_SILACOID,
    ARMOR_CELATID,
    ARMOR_HOVERTANK,
    SPECIES_SOLDIER,
    SPECIES_SECTOID,
    SPECIES_MUTON,
    SPECIES_CHRYSSALID,
    SPECIES_ETHEREAL,
    SPECIES_HWP,
    SPECIES_HOVERTANK,
    SPECIES_CYBERDISC,
    SPECIES_SECTOPOD,
    SPECIES_ZOMBIE,
    SPECIES_SILACOID,
    SPECIES_FLOATER,
    SPECIES_SNAKEMAN,
    SPECIES_REAPER,
    SPECIES_CELATID,
)
from jaxcom.mechanics.psionics import PSI_TU_COST, PSI_MODE_PANIC, PSI_MODE_MC, resolve_psi_attack
from jaxcom.mechanics.medikit import (
    MEDIKIT_MODE_HEAL,
    MEDIKIT_MODE_STIMULANT,
    MEDIKIT_MODE_PAINKILLER,
    get_medikit_charges,
    get_morale_restored,
    apply_medikit_mode,
)
from jaxcom.mechanics.lighting import (
    compute_effective_shade,
    compute_effective_shade_from_state,
    compute_lamp_light,
    compute_fire_light,
    has_dynamic_lighting,
)
from jaxcom.mechanics.turn_cache import TurnCache, init_turn_cache, refresh_turn_light_cache
from jaxcom.mechanics.multistorey import (
    can_move_horizontal_3d,
    can_move_vertical_3d,
    apply_gravity_3d,
    has_los_3d,
    unit_vis_3d,
    explode_3d,
    generate_multistorey_map,
    compute_roof_mask_3d,
)
from jaxcom.mechanics.equipment import (
    MOTION_SCANNER_TU_PCT,
    BLASTER_WAYPOINT_MAX_STEPS,
    PICKUP_TU_COST,
    SWAP_WEAPON_TU_COST,
    swap_secondary_weapon,
    motion_points_for_step,
    use_motion_scanner,
    blaster_missile_distance_field,
    blaster_missile_reach,
    pack_passable_words,
    blaster_missile_reach_packed,
    resolve_blaster_launch,
    drop_dead_unit_weapons,
    pickup_ground_weapon,
    compute_carried_weight,
    apply_encumbrance_tu,
    update_unit_spotting_memory,
    compute_strafe_run_costs,
    apply_killer_reveal,
    drop_held_weapon,
    DROP_WEAPON_TU_COST,
    MIND_PROBE_TU_PCT,
    C4_WEIGHT,
    resolve_c4_throw,
    update_ai_danger_map,
    toggle_carry_unconscious_body,
    sync_carried_body_positions,
    unload_held_weapon,
    prime_held_grenade,
    drop_dead_man_primed_grenades,
    pickup_live_grenade,
)
from jaxcom.packed import pack_state
from jaxcom.mechanics.batching import (
    _select_tree, gcond, gwhen, compact_gwhen, clear_grid_at, last_writer_map, compact_map, set_at, add_at, any_at_2d,
    footprint_any_inb_2d,
    stamp_grid_unit, clear_grid_footprint, last_writer_footprint_map, any_footprint_tile,
)
from jaxcom.mechanics import edge_walls as EW
from jaxcom.mechanics import r3cache as _R3
# Eager-import the lazily used Pallas modules so their module-level jnp constants are created outside any jit trace.
from jaxcom.mechanics import pallas_mask_rays as _pmr, pallas_obs as _pob, pallas_lighting as _plt  # noqa: F401
from jaxcom.mechanics.mapgen import generate_skirmish_map, generate_random_ufo_map, generate_random_urban_map
from jaxcom.mechanics.openxcom_map_loader import build_classic_ufo_scout_arena, build_urban_terror_arena
from jaxcom.rules import WEAPON_HEAVY_PLASMA, WEAPON_BLASTER_LAUNCHER, WEAPON_HWP_LASER, WEAPON_HWP_PLASMA, WEAPON_HWP_FUSION, WEAPON_HC_HE


_MIND_PROBE_HIDE_MASK = jnp.array(
    [i in {6, 7, 9, 10, 11, 12, 13, 14, 18, 21, 22, 28, 29} for i in range(32)],
    dtype=jnp.bool_,
)


class JaxComEnv:
    """Stateless pure-JAX OpenXcom Skirmish environment."""

    def __init__(
        self,
        height: int = 12,
        width: int = 12,
        units_per_team: int = 3,
        enable_fow: bool | None = None,
        enable_multi_storey: bool = False,
        enable_inventory_actions: bool = False,
        incremental_obs: bool = False,
        enable_cpp_actions: bool = False,
    ):
        self.height = height
        self.width = width
        self.units_per_team = units_per_team
        self.max_units = 2 * units_per_team
        # Static compile-time FoW toggle + L2-cache precomputed Bresenham ray/cone tables & classic arenas!
        self.static_fow = enable_fow
        self.enable_multi_storey_actions = bool(enable_multi_storey)
        self.incremental_obs = bool(incremental_obs)
        self.geom = build_geometry_tables(height, width)
        self._ufo_terrain, self._ufo_elev = build_classic_ufo_scout_arena(height, width)
        self._urban_terrain, self._urban_elev = build_urban_terror_arena(height, width)
        # Per unit: 8 moves/open-door + 2 turns + 1 kneel + 3*N fire + N HE + 1 Smoke + 1 Flare + 1 Reload + 1 Melee + 1 Medikit + 1 ProxMine + 1 Psi (+ 2 vertical Ascend/Descend if enable_multi_storey)
        self.actions_per_unit = (20 if self.enable_multi_storey_actions else 18) + 4 * units_per_team
        # C++ rules (make_core_env_params sets this when params.core_cpp_rules): + STAY (1 slot) = unit ends its turn
        # in place keeping its TU (C++ BA_WALK to myPos, BattlescapeGame.cpp:419-455). Off: layout unchanged.
        self.enable_cpp_actions = bool(enable_cpp_actions)
        self.cpp_stay_slot = self.actions_per_unit if self.enable_cpp_actions else -1
        if self.enable_cpp_actions:
            self.actions_per_unit += 1
        # enable_full_inventory free item moves / drops: MAX_ITEMS x 8 targets appended per unit (mechanics/inventory.py)
        self.enable_inventory_actions = bool(enable_inventory_actions)
        self.inv_action_base = self.actions_per_unit
        if self.enable_inventory_actions:
            self.actions_per_unit += N_INV_ACTIONS
        self.end_turn_action = units_per_team * self.actions_per_unit
        self.num_actions = self.end_turn_action + 1

    def _vis_facing(self, state: EnvState, params: EnvParams) -> jnp.ndarray:
        """Return HWP turret-aware unit facing for vision cones (BattleUnit.cpp:569, 803-877)."""
        if params.enable_hwp_turret and state.unit_turret_facing is not None:
            return jnp.where(
                (state.unit_species == SPECIES_HWP) | (state.unit_species == SPECIES_HOVERTANK),
                state.unit_turret_facing.astype(jnp.int32),
                state.unit_facing,
            )
        return state.unit_facing

    def _ecode(self, state, params: EnvParams):
        """Flat (H*W,) int32 packed edge-wall code for LoS/FoV (enable_edge_walls), else None."""
        if params.enable_edge_walls and state.edge_w is not None:
            return EW.state_code(state).reshape(-1)
        return None

    def _edge_move_info(self, state, params: EnvParams, ec2, uid, pos, d, need_blocked: bool = True):
        """enable_edge_walls move rules for unit uid stepping from pos in direction d:
        Pathfinding::isBlocked edge/corner rules (Pathfinding.cpp:747-817), getTUCost wall cost (405-435),
        unitOpensDoor (TileEngine.cpp:2003-2150): a closed UFO door met is opened in place (4 TU, the walk waits,
        UnitWalkBState.cpp:353-366); a closed hinged door is opened and walked through (cost includes the door TU).
        2x2 units (footprint flags): every part is checked, they cannot pass hinged doors (Tile.cpp:344) nor end
        with the (1,1) part on a door edge (Pathfinding.cpp:437-445).
        Returns (blocked, wall_tu, ufo_open, ufo_tu, door_found, door_slot, door_y, door_x)."""
        y, x = pos[0], pos[1]
        wallc = EW.wall_tu_cost(state.edge_w, state.edge_n, y, x, d)
        found, is_ufo, slot, fy, fx, pid = EW.find_closed_door(state.edge_w, state.edge_n, y, x, d)
        ufo_open = found & is_ufo
        if not need_blocked:
            return jnp.bool_(False), wallc, ufo_open, EW.TU_WALK[pid], found, slot, fy, fx
        hinged = found & (~is_ufo)
        _mb = (
            (lambda yy, xx: EW.move_blocked(ec2, yy, xx, d))
            if ec2 is not None
            else (lambda yy, xx: EW.move_blocked_direct(state.edge_w, state.edge_n, yy, xx, d))
        )
        blocked = _mb(y, x)
        lg = state.unit_is_large[uid] & (
            jnp.bool_(params.enable_large_unit_footprint) | jnp.asarray(params.enable_true_2x2_footprint, dtype=jnp.bool_)
        )
        b4 = blocked
        for oy, ox in ((0, 1), (1, 0), (1, 1)):
            b4 = b4 | _mb(y + oy, x + ox)
        ny1 = y + DIR_DY[d] + 1
        nx1 = x + DIR_DX[d] + 1
        door11 = EW.IS_ANY_DOOR[EW._get(state.edge_w, ny1, nx1)] | EW.IS_ANY_DOOR[EW._get(state.edge_n, ny1, nx1)]
        blocked = jnp.where(lg, b4 | door11 | hinged, blocked)
        return blocked, wallc, ufo_open, EW.TU_WALK[pid], found, slot, fy, fx

    def _compute_eff_shade(self, light_map: jnp.ndarray, params: EnvParams, state: EnvState | None = None) -> jnp.ndarray:
        if state is not None and (
            params.enable_personal_light
            or params.enable_fire_light
            or params.enable_roof_shade
            or params.enable_oxce_vision_and_flammability
            or params.enable_static_lamps_and_oxce_hand_detonation
        ):
            return compute_effective_shade_from_state(state, params)
        return jnp.clip(jnp.int32(params.world_shade) - light_map.astype(jnp.int32), 0, 15)

    def _compute_full_vis(
        self, terrain, smoke, light_map, unit_pos, unit_facing, unit_team, unit_alive, params: EnvParams,
        eff_shade_override=None, edge_code=None,
    ):
        h, w = self.height, self.width
        if self.static_fow is False:
            uvis = jnp.ones((self.max_units, h, w), dtype=jnp.bool_)
            tvis = jnp.ones((2, h, w), dtype=jnp.bool_)
            return uvis, tvis
        if params.core_mode:
            from jaxcom.mechanics.core_tables import (
                precompute_core_los_bits,
                precompute_core_lit_bits,
                unit_fov_bits,
                team_vis_bits_from_units,
                unpack_bits_hw,
            )
            los_bits = precompute_core_los_bits(terrain, cpp_los=bool(params.core_cpp_rules))
            lit_bits = precompute_core_lit_bits(light_map, bool(params.core_night))
            u_flats = unit_pos[:, 0] * jnp.int32(w) + unit_pos[:, 1]
            # --- V4 HOOK lighting begin ---
            if params.core_lighting_v4:
                from jaxcom.mechanics.core_lighting import compute_core_effective_shade, compute_core_light_bitsets
                eff_sh = compute_core_effective_shade(light_map, unit_pos, unit_team, unit_alive, params)
                lit_bits, dusk_bits = compute_core_light_bitsets(eff_sh)
                darkvis = (unit_team == 1) if params.asymmetric_mode else None
                uvis_bits = unit_fov_bits(
                    los_bits, u_flats, unit_facing, unit_alive, h, w,
                    core_lit_bits=lit_bits, is_night=True, core_dusk_bits=dusk_bits, has_darkvision=darkvis,
                )
            else:
                uvis_bits = unit_fov_bits(
                    los_bits, u_flats, unit_facing, unit_alive, h, w,
                    core_lit_bits=lit_bits, is_night=bool(params.core_night),
                )
            # --- V4 HOOK lighting end ---
            tvis_bits = team_vis_bits_from_units(uvis_bits, unit_team, unit_alive)
            uvis = unpack_bits_hw(uvis_bits, h, w)
            fow_tvis = unpack_bits_hw(tvis_bits, h, w)
            if self.static_fow is True or params.enable_fow:
                return uvis, fow_tvis
            return uvis, jnp.ones((2, h, w), dtype=jnp.bool_)
        eff_shade = eff_shade_override if eff_shade_override is not None else self._compute_eff_shade(light_map, params)
        darkvis = params.asymmetric_mode & (unit_team == 1)
        # Hoist wall_bits & has_smoke ONCE outside unit vmap (zero-cost skip on DDA large maps!)
        t_flat = terrain.reshape(-1)
        wall_bits = pack_tile_bitmask((t_flat == TILE_FULL_WALL) | (t_flat == TILE_DOOR_CLOSED), self.geom.ray_bitmask.shape[-1]) if self.geom.use_table else None if self.geom.use_table else None
        has_smoke = jnp.any(smoke > 0)
        uvis = jax.vmap(
            lambda p, f, a, dv: fast_unit_tile_visibility(
                self.geom, terrain, smoke, p, f, a,
                eff_shade=eff_shade, has_darkvision=dv, wall_bits=wall_bits, has_smoke=has_smoke,
                near_smoke_halving=params.enable_oxce_vision_and_flammability,
                oxce_night_smoke_scale=params.enable_exact_zombify_psi_and_blast,
                edge_code=edge_code,
            )
        )(unit_pos, unit_facing, unit_alive, darkvis)
        t0 = jnp.any(uvis & (unit_team == 0)[:, None, None], axis=0)
        t1 = jnp.any(uvis & (unit_team == 1)[:, None, None], axis=0)
        fow_tvis = jnp.stack([t0, t1], axis=0)
        full_tvis = jnp.ones((2, h, w), dtype=jnp.bool_)
        if self.static_fow is True:
            return uvis, fow_tvis
        return uvis, jnp.where(params.enable_fow, fow_tvis, full_tvis)

    def _update_single_unit_vis(
        self, old_uvis, terrain, smoke, light_map, unit_pos, unit_facing, unit_team, unit_alive, uid, params: EnvParams,
        eff_shade_override=None, edge_code=None,
    ):
        """Ultra-fast single-gather L2-cache incremental FoW update for 1 moved/turned unit!"""
        h, w = self.height, self.width
        if self.static_fow is False:
            return old_uvis, jnp.ones((2, h, w), dtype=jnp.bool_)
        if params.core_mode:
            new_u = fast_unit_tile_visibility(
                self.geom, terrain, smoke, unit_pos[uid], unit_facing[uid], unit_alive[uid],
                eff_shade=None, has_darkvision=None, has_smoke=False,
                near_smoke_halving=False, oxce_night_smoke_scale=False, edge_code=None,
            )
            uvis = set_at(old_uvis, uid, new_u) & unit_alive[:, None, None]
            t0 = jnp.any(uvis & (unit_team == 0)[:, None, None], axis=0)
            t1 = jnp.any(uvis & (unit_team == 1)[:, None, None], axis=0)
            fow_tvis = jnp.stack([t0, t1], axis=0)
            if self.static_fow is True or params.enable_fow:
                return uvis, fow_tvis
            return uvis, jnp.ones((2, h, w), dtype=jnp.bool_)
        eff_shade = eff_shade_override if eff_shade_override is not None else self._compute_eff_shade(light_map, params)
        dv = params.asymmetric_mode & (unit_team[uid] == 1)
        new_u = fast_unit_tile_visibility(
            self.geom, terrain, smoke, unit_pos[uid], unit_facing[uid], unit_alive[uid],
            eff_shade=eff_shade, has_darkvision=dv,
            near_smoke_halving=params.enable_oxce_vision_and_flammability,
            oxce_night_smoke_scale=params.enable_exact_zombify_psi_and_blast,
            edge_code=edge_code,
        )
        uvis = set_at(old_uvis, uid, new_u) & unit_alive[:, None, None]
        t0 = jnp.any(uvis & (unit_team == 0)[:, None, None], axis=0)
        t1 = jnp.any(uvis & (unit_team == 1)[:, None, None], axis=0)
        fow_tvis = jnp.stack([t0, t1], axis=0)
        if self.static_fow is True:
            return uvis, fow_tvis
        return uvis, jnp.where(params.enable_fow, fow_tvis, jnp.ones((2, h, w), dtype=jnp.bool_))

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def reset(self, key: jnp.ndarray, params: EnvParams) -> Tuple[Dict[str, jnp.ndarray], EnvState]:
        if params.core_mode:
            # Static JaxCom-Core reset: procedural skirmish map, precomputed static episode tables
            # (LOS bitsets, directional cover, walk_adj, static AI score, optional static Night lamps),
            # 3 unit classes (Rifle/Sniper/Shotgun), magazine ammo, simple morale.
            from jaxcom.core_config import default_core_squad, CORE_MORALE_INIT
            from jaxcom.mechanics.core_tables import (
                precompute_core_los_bits,
                precompute_core_lit_bits,
                precompute_core_tile_tables,
                generate_core_night_light_map,
                unit_fov_bits,
                team_vis_bits_from_units,
                unpack_bits_hw,
            )

            k_map, k_s0, k_s1, k_night, k_rng = jax.random.split(key, 5)
            n = self.units_per_team
            h, w = self.height, self.width
            rules = params.rules

            if getattr(params, "core_map_gen", "buildings") == "buildings":
                from jaxcom.mechanics.core_mapgen import generate_core_procedural_map
                terrain, _, spawns0, spawns1 = generate_core_procedural_map(
                    k_map,
                    h,
                    w,
                    n,
                    wall_density=params.wall_density,
                    cover_density=params.cover_density,
                    close_start_prob=params.close_start_prob,
                )
            # --- V4 HOOK mapblocks begin ---
            elif str(getattr(params, "core_map_gen", "")).startswith("blocks_v2"):
                from jaxcom.mechanics import mapgen_blocks_v2 as MB2
                _g = params.core_map_gen
                terrain, spawns0, spawns1, _ = MB2.generate_block_map(
                    MB2.seed_from_key(jax.random.fold_in(k_map, 0xB10C), _g.endswith("_eval")),
                    h, w, n, fair=("fair" in _g),
                )
                terrain = jnp.where((terrain == TILE_DOOR_CLOSED) & ~jnp.asarray(params.enable_doors, dtype=jnp.bool_),
                                    jnp.uint8(TILE_OPEN), terrain)
            # --- V4 HOOK mapblocks end ---
            # --- V5 HOOK oxc_real begin ---
            elif str(getattr(params, "core_map_gen", "")).startswith("oxc_real"):
                from jaxcom.mechanics import mapgen_oxc_real as M_OXC
                _g = params.core_map_gen
                terrain, spawns0, spawns1, _ = M_OXC.generate_oxc_map(
                    M_OXC.seed_from_key(jax.random.fold_in(k_map, 0x0CC1), _g.endswith("_eval")),
                    h, w, n, fair=("fair" in _g),
                )
                terrain = jnp.where((terrain == TILE_DOOR_CLOSED) & ~jnp.asarray(params.enable_doors, dtype=jnp.bool_),
                                    jnp.uint8(TILE_OPEN), terrain)
            # --- V5 HOOK oxc_real end ---
            elif str(getattr(params, "core_map_gen", "")).startswith("blocks"):
                # OpenXcom-style 10x10-block maps: "blocks" craft vs UFO, "blocks_fair" mirrored crafts,
                # "*_eval" = held-out eval seeds (jaxcom/mechanics/mapgen_blocks.py)
                from jaxcom.mechanics import mapgen_blocks as MB
                _g = params.core_map_gen
                terrain, spawns0, spawns1, _ = MB.generate_block_map(
                    MB.seed_from_key(jax.random.fold_in(k_map, 0xB10C), _g.endswith("_eval")),
                    h, w, n, fair=("fair" in _g),
                )
                # without doors a door tile is an open doorway
                terrain = jnp.where((terrain == TILE_DOOR_CLOSED) & ~jnp.asarray(params.enable_doors, dtype=jnp.bool_),
                                    jnp.uint8(TILE_OPEN), terrain)
            else:
                terrain, _, spawns0, spawns1 = generate_skirmish_map(
                    k_map,
                    h,
                    w,
                    n,
                    wall_density=params.wall_density,
                    cover_density=params.cover_density,
                    close_start_prob=params.close_start_prob,
                    enable_doors=False,
                    enable_elevation=False,
                )

            def _sample_core_soldiers(k):
                k1, k2, k3, k4 = jax.random.split(k, 4)
                tu = jax.random.randint(k1, (n,), rules.soldier_tu_range[0], rules.soldier_tu_range[1] + 1)
                hp = jax.random.randint(k2, (n,), rules.soldier_hp_range[0], rules.soldier_hp_range[1] + 1)
                react = jax.random.randint(k3, (n,), rules.soldier_react_range[0], rules.soldier_react_range[1] + 1)
                fire = jax.random.randint(k4, (n,), rules.soldier_firing_range[0], rules.soldier_firing_range[1] + 1)
                return tu, hp, react, fire

            tu0, hp0, react0, fire0 = _sample_core_soldiers(k_s0)
            tu1, hp1, react1, fire1 = _sample_core_soldiers(k_s1)

            unit_pos = jnp.concatenate([spawns0, spawns1], axis=0)
            unit_facing = jnp.concatenate([
                jnp.full((n,), 2, dtype=jnp.int32),
                jnp.full((n,), 6, dtype=jnp.int32),
            ])
            # --- V4 HOOK spawns begin ---
            from jaxcom.mechanics.core_spawns import apply_core_spawns_hook as _apply_core_spawns_hook
            spawns0, spawns1, unit_pos, unit_facing = _apply_core_spawns_hook(
                k_map, terrain, spawns0, spawns1, unit_pos, unit_facing, params
            )
            # --- V4 HOOK spawns end ---
            unit_team = jnp.concatenate([
                jnp.zeros((n,), dtype=jnp.int32),
                jnp.ones((n,), dtype=jnp.int32),
            ])
            unit_alive = jnp.ones((self.max_units,), dtype=jnp.bool_)
            unit_kneeling = jnp.zeros((self.max_units,), dtype=jnp.bool_)

            hp_mult_u = jnp.where(
                unit_team == 0,
                jnp.asarray(params.team0_hp_mult, dtype=jnp.float32),
                jnp.asarray(params.team1_hp_mult, dtype=jnp.float32),
            )
            stat_mult_u = jnp.where(
                unit_team == 0,
                jnp.asarray(params.team0_stat_mult, dtype=jnp.float32),
                jnp.asarray(params.team1_stat_mult, dtype=jnp.float32),
            )
            unit_max_hp = jnp.maximum(
                jnp.int32(10), jnp.round(jnp.concatenate([hp0, hp1]).astype(jnp.float32) * hp_mult_u).astype(jnp.int32)
            )
            unit_max_tu = jnp.maximum(
                jnp.int32(25), jnp.round(jnp.concatenate([tu0, tu1]).astype(jnp.float32) * stat_mult_u).astype(jnp.int32)
            )
            unit_reactions = jnp.maximum(
                jnp.int32(15), jnp.round(jnp.concatenate([react0, react1]).astype(jnp.float32) * stat_mult_u).astype(jnp.int32)
            )
            unit_firing = jnp.maximum(
                jnp.int32(25), jnp.round(jnp.concatenate([fire0, fire1]).astype(jnp.float32) * stat_mult_u).astype(jnp.int32)
            )

            # Per-side configurable unit classes (0=Rifle, 1=Sniper, 2=Shotgun)
            def _norm_squad(sq_tuple):
                if len(sq_tuple) == n:
                    return sq_tuple
                if len(sq_tuple) > 0:
                    return tuple(sq_tuple[i % len(sq_tuple)] for i in range(n))
                return default_core_squad(n)

            sq0 = _norm_squad(params.core_squad_team0)
            sq1 = _norm_squad(params.core_squad_team1)
            unit_weapon_id = jnp.array(list(sq0) + list(sq1), dtype=jnp.int32)

            armor0 = jnp.broadcast_to(rules.armor_sides[params.team0_armor_id], (n, 4))
            armor1 = jnp.broadcast_to(rules.armor_sides[params.team1_armor_id], (n, 4))
            unit_armor = jnp.concatenate([armor0, armor1], axis=0)
            # --- V4 HOOK species begin ---
            unit_species_c = jnp.full((self.max_units,), SPECIES_SOLDIER, dtype=jnp.int8)
            unit_bravery_c = jnp.full((self.max_units,), 60, dtype=jnp.int32)
            unit_energy_c = jnp.full((self.max_units,), 60, dtype=jnp.int32)
            unit_throwing_c = jnp.full((self.max_units,), 65, dtype=jnp.int32)
            if params.enable_core_species:
                from jaxcom.mechanics.core_species import apply_core_species_stats
                (unit_max_hp, unit_max_tu, unit_reactions, unit_firing, unit_armor,
                 unit_species_c, unit_bravery_c, unit_energy_c, unit_throwing_c) = apply_core_species_stats(
                    n, params, unit_max_hp, unit_max_tu, unit_reactions, unit_firing, unit_armor, hp_mult_u, stat_mult_u
                )
            # --- V4 HOOK species end ---
            unit_armor_id = jnp.concatenate([
                jnp.full((n,), params.team0_armor_id, dtype=jnp.int8),
                jnp.full((n,), params.team1_armor_id, dtype=jnp.int8),
            ])
            # --- V4 HOOK armor begin ---
            if params.enable_core_armor:
                from jaxcom.mechanics.core_armor import apply_core_armor_reset as _v4_armor_reset
                unit_armor, unit_armor_id = _v4_armor_reset(n, params, unit_armor, unit_armor_id, unit_species_c)
            # --- V4 HOOK armor end ---
            clips = rules.weapon_clip_size[unit_weapon_id]
            unit_ammo = jnp.where(clips < 0, jnp.int32(12), clips)
            unit_spare_clips = (
                jnp.full((self.max_units,), 99, dtype=jnp.int32)
                if params.enable_reload
                else jnp.zeros((self.max_units,), dtype=jnp.int32)
            )
            unit_he_grenades = (
                jnp.ones((self.max_units,), dtype=jnp.int32)
                if params.enable_grenades
                else jnp.zeros((self.max_units,), dtype=jnp.int32)
            )

            unit_grid = jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8)
            unit_grid = unit_grid.at[unit_pos[:, 0], unit_pos[:, 1]].set(
                jnp.arange(self.max_units, dtype=jnp.int8)
            )

            z_u8 = jnp.zeros((h, w), dtype=jnp.uint8)
            z_i16 = jnp.zeros((h, w), dtype=jnp.int16)
            z_i8 = jnp.zeros((h, w), dtype=jnp.int8)
            m1_i8 = jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8)
            z_b_hw = jnp.zeros((h, w), dtype=jnp.bool_)
            z_u_i32 = jnp.zeros((self.max_units,), dtype=jnp.int32)
            z_u_b = jnp.zeros((self.max_units,), dtype=jnp.bool_)
            z_u_i8 = jnp.zeros((self.max_units,), dtype=jnp.int8)

            # Static Night variant: fixed per-episode static light map (NO flares!)
            # --- V4 HOOK lighting begin ---
            unit_flares_c = z_u_i32
            core_dusk_bits = None
            if params.core_lighting_v4:
                from jaxcom.mechanics.core_lighting import init_core_lighting
                core_los_bits = precompute_core_los_bits(terrain, cpp_los=bool(params.core_cpp_rules))
                light_map, unit_flares_c, core_lit_bits, core_dusk_bits, core_unit_vis_bits = init_core_lighting(
                    k_night, terrain, unit_pos, unit_facing, unit_team, unit_alive, core_los_bits, params,
                )
                core_tile_info, core_walk_adj, core_static_score = precompute_core_tile_tables(
                    terrain, light_map, True, core_los_bits,
                )
            else:
                if params.core_night:
                    n_lamps = 4 if h <= 20 else (5 if h <= 30 else 6)
                    light_map_u8 = generate_core_night_light_map(k_night, terrain, n_lamps=n_lamps, radius=5)
                    light_map = light_map_u8.astype(jnp.int16)
                else:
                    light_map = z_i16

                # Precompute static per-episode bitsets & geometry lookup tables ONCE at reset!
                core_los_bits = precompute_core_los_bits(terrain, cpp_los=bool(params.core_cpp_rules))
                core_lit_bits = precompute_core_lit_bits(light_map, bool(params.core_night))
                core_tile_info, core_walk_adj, core_static_score = precompute_core_tile_tables(
                    terrain, light_map, bool(params.core_night), core_los_bits,
                )
                u_flats = unit_pos[:, 0] * jnp.int32(w) + unit_pos[:, 1]
                core_unit_vis_bits = unit_fov_bits(
                    core_los_bits, u_flats, unit_facing, unit_alive, h, w,
                    core_lit_bits=core_lit_bits, is_night=bool(params.core_night),
                )
            # --- V4 HOOK lighting end ---
            # --- V4 HOOK doors begin ---
            door_orig_mask = z_b_hw
            core_los_bits_closed, core_door_pos, core_door_closed = None, None, None
            core_door_west, core_door_north = None, None
            if params.enable_core_doors:
                from jaxcom.mechanics.core_doors import (
                    compute_edge_door_walk_adj,
                    infer_door_edges_from_terrain,
                    init_core_doors_state,
                    mask_fov_bits_by_doors,
                )
                door_orig_mask, core_los_bits, core_los_bits_closed, core_door_pos, core_door_closed, core_walk_adj = (
                    init_core_doors_state(terrain, core_los_bits, core_walk_adj, cpp_los=bool(params.core_cpp_rules))
                )
                if params.core_cpp_rules:
                    core_door_west, core_door_north = infer_door_edges_from_terrain(terrain)
                    core_walk_adj = compute_edge_door_walk_adj(terrain)
                u_flats = unit_pos[:, 0] * jnp.int32(w) + unit_pos[:, 1]
                core_unit_vis_bits = mask_fov_bits_by_doors(
                    core_unit_vis_bits, core_door_pos, core_door_closed, u_flats, h, w,
                    door_w=core_door_west, door_n=core_door_north, terrain=terrain,
                )
            # --- V4 HOOK doors end ---
            core_vis_bits = team_vis_bits_from_units(core_unit_vis_bits, unit_team, unit_alive)
            core_explored_bits = core_vis_bits

            unit_visible = unpack_bits_hw(core_unit_vis_bits, h, w)
            if self.static_fow is True or params.enable_fow:
                visible = unpack_bits_hw(core_vis_bits, h, w)
            else:
                visible = jnp.ones((2, h, w), dtype=jnp.bool_)
            explored = visible
            last_seen, spotted = self._update_enemy_sightings(
                jnp.zeros((2, h, w), dtype=jnp.float32),
                jnp.zeros((2, self.max_units), dtype=jnp.bool_),
                visible, unit_pos, unit_team, unit_alive,
            )

            state = EnvState(
                terrain=terrain,
                terrain_hp=z_i16,
                terrain_elev=z_i8,
                smoke=z_u8,
                fire=z_u8,
                prox_mine=m1_i8,
                door_orig_mask=door_orig_mask,
                ground_grenade_timer=m1_i8,
                ground_grenade_owner=m1_i8,
                light_map=light_map,
                unit_grid=unit_grid,
                explored=explored,
                visible=visible,
                unit_visible=unit_visible,
                last_seen_enemy=last_seen,
                unit_pos=unit_pos,
                unit_facing=unit_facing,
                unit_team=unit_team,
                unit_orig_team=unit_team,
                unit_alive=unit_alive,
                unit_kneeling=unit_kneeling,
                unit_hp=unit_max_hp,
                unit_max_hp=unit_max_hp,
                unit_tu=unit_max_tu,
                unit_max_tu=unit_max_tu,
                unit_energy=unit_energy_c,
                unit_max_energy=unit_energy_c,
                unit_reactions=unit_reactions,
                unit_firing=unit_firing,
                unit_bravery=unit_bravery_c,
                unit_morale=jnp.full((self.max_units,), CORE_MORALE_INIT, dtype=jnp.int32),
                unit_stun=z_u_i32,
                unit_wounds=z_u_i32,
                unit_panicked=z_u_b,
                unit_armor=unit_armor,
                unit_weapon_id=unit_weapon_id,
                unit_ammo=unit_ammo,
                unit_he_grenades=unit_he_grenades,
                unit_smoke_grenades=z_u_i32,
                # --- V4 HOOK lighting begin ---
                unit_flares=unit_flares_c,
                # --- V4 HOOK lighting end ---
                unit_spare_clips=unit_spare_clips,
                unit_medikit=z_u_i32,
                unit_prox_mines=z_u_i32,
                unit_psi_skill=z_u_i32,
                unit_psi_strength=jnp.full((self.max_units,), 50, dtype=jnp.int32),
                unit_mind_controlled=z_u_b,
                unit_is_large=z_u_b,
                unit_throwing=unit_throwing_c,
                unit_fire_turns=z_u_i8,
                unit_unconscious=z_u_b,
                unit_species=unit_species_c,
                unit_armor_id=unit_armor_id,
                unit_is_flying=z_u_b,
                civ_pos=jnp.zeros((3, 2), dtype=jnp.int32),
                civ_alive=jnp.zeros((3,), dtype=jnp.bool_),
                unit_got_hit=z_u_b,
                unit_damaged_this_turn=z_u_b,
                unit_spotted_ever=spotted,
                active_team=jnp.int32(0),
                turn_count=jnp.int32(0),
                team_step_count=jnp.int32(0),
                total_steps=jnp.int32(0),
                done=jnp.bool_(False),
                winner=jnp.int32(-1),
                rng=k_rng,
                stats=init_tactical_stats(),
                core_los_bits=core_los_bits,
                core_unit_vis_bits=core_unit_vis_bits,
                core_vis_bits=core_vis_bits,
                core_explored_bits=core_explored_bits,
                core_lit_bits=core_lit_bits,
                core_tile_info=core_tile_info,
                core_walk_adj=core_walk_adj,
                core_static_score=core_static_score,
                # --- V4 HOOK doors begin ---
                core_los_bits_closed=core_los_bits_closed,
                core_door_pos=core_door_pos,
                core_door_closed=core_door_closed,
                core_door_west=core_door_west,
                core_door_north=core_door_north,
                # --- V4 HOOK doors end ---
                # --- V4 HOOK lighting begin ---
                core_dusk_bits=core_dusk_bits,
                # --- V4 HOOK lighting end ---
            )
            # --- V4 HOOK objectives begin ---
            if params.core_objective:
                from jaxcom.core_objectives import init_state as _v4_obj_init
                state = _v4_obj_init(state, params, self.units_per_team)
            # --- V4 HOOK objectives end ---
            # --- V4 HOOK wounds begin ---
            if params.core_wounds:
                from jaxcom.mechanics.core_wounds import init_core_wounds as _v4_wounds_init
                state = _v4_wounds_init(state)
            # --- V4 HOOK wounds end ---
            # --- V4 HOOK medikit begin ---
            if params.core_medikit:
                from jaxcom.mechanics.core_medikit import init_core_medikit as _v4_medikit_init
                state = _v4_medikit_init(state)
            # --- V4 HOOK medikit end ---
            # --- V4 HOOK he begin ---
            if params.core_exact_he:
                from jaxcom.mechanics.core_he import init_core_he as _v4_he_init
                state = _v4_he_init(state, params)
            # --- V4 HOOK he end ---
            # --- V4 HOOK prox begin ---
            if params.core_prox:
                from jaxcom.mechanics.core_prox import init_core_prox as _v4_prox_init
                state = _v4_prox_init(state, params)
            # --- V4 HOOK prox end ---
            # --- V4 HOOK morale begin ---
            if params.core_exact_morale:
                from jaxcom.mechanics import core_morale as _v4_mor
                state = _v4_mor.init_fields(state)
            # --- V4 HOOK morale end ---
            # --- V4 HOOK rf_sight begin ---
            if params.core_cpp_rules and (state.core_unit_vis_bits is not None):
                from jaxcom.mechanics import core_sight as _v4_sight_3d
                state = _v4_sight_3d.refresh_state_vis_3d(state, params)
            if params.core_exact_sight:
                from jaxcom.mechanics import core_sight as _v4_sight
                state = _v4_sight.init_fields(state)
            # --- V4 HOOK rf_sight end ---
            # --- V4 HOOK brutal_full begin ---
            if params.core_brutal_full:
                from jaxcom import core_brutal_full as _v4_bf
                state = state.replace(core_ai_mem=_v4_bf.init_mem(self, params, state))
            # --- V4 HOOK brutal_full end ---
            obs = self.get_obs(state, params)
            if self.incremental_obs or params.incremental_obs:
                state = state.replace(
                    obs_buf_spatial=obs["spatial"],
                    obs_buf_priv_spatial=obs["priv_spatial"],
                    obs_buf_team=state.active_team,
                )
            return obs, state

        k_map, k_ufo, k_urb, k_mm, k_s0, k_s1, k_psi, k_civ, k_rng = jax.random.split(key, 9)
        n = self.units_per_team
        h, w = self.height, self.width
        rules = params.rules

        # Multi-map randomized arena selection: 0=procedural, 1=Random UFO Crash, 2=Random Urban Terror, 3=uniform mix!
        chosen_mode = jnp.where(
            jnp.int32(params.map_mode) == 3,
            jax.random.randint(k_mm, (), 0, 3),
            jnp.int32(params.map_mode),
        )
        proc_terrain, proc_elev, spawns0, spawns1 = generate_skirmish_map(
            k_map,
            h,
            w,
            n,
            wall_density=params.wall_density,
            cover_density=params.cover_density,
            close_start_prob=params.close_start_prob,
            enable_doors=params.enable_doors,
            enable_elevation=params.enable_elevation,
        )
        need_ufo = chosen_mode == 1
        need_urb = chosen_mode == 2
        if params.enable_edge_walls:
            ufo_terrain, ufo_elev, ufo_hull = gcond(
                need_ufo,
                lambda _: generate_random_ufo_map(
                    k_ufo, h, w, enable_doors=params.enable_doors, enable_elevation=params.enable_elevation, return_hull=True
                ),
                lambda _: (
                    jnp.zeros((h, w), dtype=jnp.uint8),
                    jnp.zeros((h, w), dtype=jnp.int8),
                    jnp.zeros((h, w), dtype=jnp.bool_),
                ),
                None,
            )
        else:
            ufo_terrain, ufo_elev = gcond(
                need_ufo,
                lambda _: generate_random_ufo_map(
                    k_ufo, h, w, enable_doors=params.enable_doors, enable_elevation=params.enable_elevation
                ),
                lambda _: (jnp.zeros((h, w), dtype=jnp.uint8), jnp.zeros((h, w), dtype=jnp.int8)),
                None,
            )
        urb_terrain, urb_elev = gcond(
            need_urb,
            lambda _: generate_random_urban_map(
                k_urb, h, w, enable_doors=params.enable_doors, enable_elevation=params.enable_elevation
            ),
            lambda _: (jnp.zeros((h, w), dtype=jnp.uint8), jnp.zeros((h, w), dtype=jnp.int8)),
            None,
        )
        terrain = jnp.where(
            need_ufo,
            ufo_terrain,
            jnp.where(need_urb, urb_terrain, proc_terrain),
        )
        terrain_elev = jnp.where(
            jnp.asarray(params.enable_elevation, dtype=jnp.bool_),
            jnp.where(need_ufo, ufo_elev, jnp.where(need_urb, urb_elev, proc_elev)),
            jnp.zeros((h, w), dtype=jnp.int8),
        )
        # Guarantee spawn tiles and 2x2 spawn footprints (so HWP Tanks/Cyberdiscs/Sectopods never spawn wedged!) are open
        # Coalesced into 1 vectorized scatter instead of 8-9 sequential scatters.
        s0y, s0x = spawns0[:, 0], spawns0[:, 1]
        s1y, s1x = spawns1[:, 0], spawns1[:, 1]
        s0y1 = jnp.minimum(h - 1, s0y + 1)
        s1y1 = jnp.minimum(h - 1, s1y + 1)
        s0x1 = jnp.minimum(w - 1, s0x + 1)
        s1xm = jnp.maximum(0, s1x - 1)
        s1x1 = jnp.minimum(w - 1, s1x + 1)
        clr_ys = [s0y, s1y, s0y, s1y, s0y1, s0y1, s1y1, s1y1]
        clr_xs = [s0x, s1x, s0x1, s1xm, s0x, s0x1, s1x, s1x1]
        if params.enable_large_unit_footprint:
            clr_ys.append(s1y)
            clr_xs.append(s1x1)
        terrain = terrain.at[jnp.concatenate(clr_ys), jnp.concatenate(clr_xs)].set(jnp.uint8(TILE_OPEN))
        if params.enable_edge_walls:
            # OpenXcom maps are built from W/N wall parts: thin-wall buildings, UFO hulls with sliding doors, fences
            terrain, init_edge_w, init_edge_n = EW.edgeify_terrain(
                jax.random.fold_in(k_map, 0xED6E), terrain, chosen_mode, ufo_hull, params.enable_doors
            )
        else:
            init_edge_w = init_edge_n = None

        # Sample soldier stats from exact soldiers.rul min/max ranges
        def _sample_soldiers(k):
            k1, k2, k3, k4, k5, k6 = jax.random.split(k, 6)
            tu = jax.random.randint(k1, (n,), rules.soldier_tu_range[0], rules.soldier_tu_range[1] + 1)
            hp = jax.random.randint(k2, (n,), rules.soldier_hp_range[0], rules.soldier_hp_range[1] + 1)
            stam = jax.random.randint(k3, (n,), rules.soldier_stamina_range[0], rules.soldier_stamina_range[1] + 1)
            react = jax.random.randint(k4, (n,), rules.soldier_react_range[0], rules.soldier_react_range[1] + 1)
            fire = jax.random.randint(k5, (n,), rules.soldier_firing_range[0], rules.soldier_firing_range[1] + 1)
            brav = jax.random.randint(k6, (n,), rules.soldier_bravery_range[0], rules.soldier_bravery_range[1] + 1)
            return tu, hp, stam, react, fire, brav

        tu0, hp0, stam0, react0, fire0, brav0 = _sample_soldiers(k_s0)
        tu1_s, hp1_s, stam1_s, react1_s, fire1_s, brav1_s = _sample_soldiers(k_s1)

        # Optional asymmetric mode: Team 1 = Sectoid Soldiers from units.rul ([tu, hp, stamina, react, firing, bravery, en_rec])
        sec = rules.sectoid_stats
        tu1 = jnp.where(params.asymmetric_mode, jnp.full((n,), sec[0], dtype=jnp.int32), tu1_s)
        hp1 = jnp.where(params.asymmetric_mode, jnp.full((n,), sec[1], dtype=jnp.int32), hp1_s)
        stam1 = jnp.where(params.asymmetric_mode, jnp.full((n,), sec[2], dtype=jnp.int32), stam1_s)
        react1 = jnp.where(params.asymmetric_mode, jnp.full((n,), sec[3], dtype=jnp.int32), react1_s)
        fire1 = jnp.where(params.asymmetric_mode, jnp.full((n,), sec[4], dtype=jnp.int32), fire1_s)
        brav1 = jnp.where(params.asymmetric_mode, jnp.full((n,), sec[5], dtype=jnp.int32), brav1_s)

        unit_pos = jnp.concatenate([spawns0, spawns1], axis=0)
        # Team 0 spawns West facing East (2); Team 1 spawns East facing West (6)
        unit_facing = jnp.concatenate([
            jnp.full((n,), 2, dtype=jnp.int32),
            jnp.full((n,), 6, dtype=jnp.int32),
        ])
        unit_team = jnp.concatenate([
            jnp.zeros((n,), dtype=jnp.int32),
            jnp.ones((n,), dtype=jnp.int32),
        ])
        unit_alive = jnp.ones((self.max_units,), dtype=jnp.bool_)
        unit_kneeling = jnp.zeros((self.max_units,), dtype=jnp.bool_)

        unit_max_tu = jnp.concatenate([tu0, tu1])
        unit_max_hp = jnp.concatenate([hp0, hp1])
        unit_max_energy = jnp.concatenate([stam0, stam1])
        unit_reactions = jnp.concatenate([react0, react1])
        unit_firing = jnp.concatenate([fire0, fire1])
        unit_bravery = jnp.concatenate([brav0, brav1])

        unit_weapon_id = jnp.concatenate([
            jnp.full((n,), params.team0_weapon_id, dtype=jnp.int32),
            jnp.full((n,), params.team1_weapon_id, dtype=jnp.int32),
        ])
        armor_tbl = rules.armor_sides_exact if params.enable_exact_damage_types else rules.armor_sides
        armor0 = jnp.broadcast_to(armor_tbl[params.team0_armor_id], (n, 4))
        armor1 = jnp.broadcast_to(armor_tbl[params.team1_armor_id], (n, 4))
        unit_armor = jnp.concatenate([armor0, armor1], axis=0)
        unit_armor_id = jnp.concatenate([
            jnp.full((n,), params.team0_armor_id, dtype=jnp.int8),
            jnp.full((n,), params.team1_armor_id, dtype=jnp.int8),
        ])
        unit_species = jnp.where(
            jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (unit_team == 1),
            jnp.int8(SPECIES_SECTOID),
            jnp.int8(SPECIES_SOLDIER),
        )
        unit_throwing = jnp.where(
            jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (unit_team == 1),
            jnp.int32(58),
            jnp.int32(65),
        )
        unit_is_flying = jnp.zeros((self.max_units,), dtype=jnp.bool_)

        # Stage 4: Optional 2x2 Large Units (1 per team for N<6, 2 per team for N>=6 full Skyranger squads!)
        if n >= 6:
            large_idx_mask = (
                (jnp.arange(self.max_units) == (n - 1))
                | (jnp.arange(self.max_units) == (n - 2))
                | (jnp.arange(self.max_units) == (2 * n - 1))
                | (jnp.arange(self.max_units) == (2 * n - 2))
            )
            psi_slot_mask = (
                (jnp.arange(self.max_units) == 0)
                | (jnp.arange(self.max_units) == 1)
                | (jnp.arange(self.max_units) == n)
                | (jnp.arange(self.max_units) == (n + 1))
            )
        else:
            large_idx_mask = (jnp.arange(self.max_units) == (n - 1)) | (jnp.arange(self.max_units) == (2 * n - 1))
            psi_slot_mask = (jnp.arange(self.max_units) == 0) | (jnp.arange(self.max_units) == n)
        unit_is_large = jnp.asarray(params.enable_large_units, dtype=jnp.bool_) & large_idx_mask
        is_cyberdisc = unit_is_large & jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (unit_team == 1)
        is_hwp = unit_is_large & (~is_cyberdisc)
        unit_max_hp = jnp.where(is_cyberdisc, jnp.int32(120), jnp.where(is_hwp, jnp.int32(90), unit_max_hp))
        unit_max_tu = jnp.where(is_cyberdisc, jnp.int32(62), jnp.where(is_hwp, jnp.int32(70), unit_max_tu))
        unit_max_energy = jnp.where(is_cyberdisc, jnp.int32(90), jnp.where(is_hwp, jnp.int32(100), unit_max_energy))
        unit_bravery = jnp.where(unit_is_large, jnp.int32(110), unit_bravery)
        # Exact units.rul stats: STR_TANK_LASER_CANNON (reactions=20, firing=60) & STR_CYBERDISC_TERRORIST (reactions=64, firing=60)!
        unit_reactions = jnp.where(is_cyberdisc, jnp.int32(64), jnp.where(is_hwp, jnp.int32(20), unit_reactions))
        unit_firing = jnp.where(unit_is_large, jnp.int32(60), unit_firing)
        unit_throwing = jnp.where(unit_is_large, jnp.int32(0), unit_throwing)
        unit_species = jnp.where(is_cyberdisc, jnp.int8(SPECIES_CYBERDISC), jnp.where(is_hwp, jnp.int8(SPECIES_HWP), unit_species))
        unit_armor_id = jnp.where(is_cyberdisc, jnp.int8(ARMOR_CYBERDISC), jnp.where(is_hwp, jnp.int8(ARMOR_HWP), unit_armor_id))
        unit_is_flying = unit_is_flying | is_cyberdisc
        # Exact OpenXcom HWP Tank carries heavy turret cannon (Laser/Plasma Rifle equiv), Cyberdisc carries Heavy Plasma!
        unit_weapon_id = jnp.where(
            is_cyberdisc,
            jnp.int32(WEAPON_CYBERDISC_PLASMA if params.enable_exact_species_abilities else WEAPON_HEAVY_PLASMA),
            jnp.where(is_hwp, jnp.int32(WEAPON_PLASMA_RIFLE), unit_weapon_id),
        )
        hwp_arm = jnp.array([90, 75, 60, 75], dtype=jnp.int32)
        cyb_arm = jnp.array([34, 34, 34, 34], dtype=jnp.int32)
        unit_armor = jnp.where(is_cyberdisc[:, None], cyb_arm[None, :], jnp.where(is_hwp[:, None], hwp_arm[None, :], unit_armor))

        # Stage 5: Full Alien Roster & Late-Game X-COM Tech (Muton, Chryssalid, Ethereal, Sectopod, Flying Suit, Auto-Cannon HE, Rocket!)
        roster_on = jnp.asarray(params.enable_alien_roster, dtype=jnp.bool_) & jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_)
        u_idx_arr = jnp.arange(self.max_units, dtype=jnp.int32)
        local_idx = jnp.where(unit_team == 0, u_idx_arr, u_idx_arr - n)
        # Alien mixed terror squad slots: slot 0=Ethereal (Flight+Psi), slot 1=Chryssalid (110 TU melee zombifier!),
        # slot 2=Muton (125 HP Heavy Plasma), large slot (if n>=6 second large)=Sectopod (210 HP, 150% Laser weakness)!
        is_eth = roster_on & (unit_team == 1) & (~unit_is_large) & (local_idx == 0)
        is_chry = roster_on & (unit_team == 1) & (~unit_is_large) & (local_idx == 1)
        is_mut = roster_on & (unit_team == 1) & (~unit_is_large) & (local_idx == 2)
        is_sectopod = roster_on & is_cyberdisc & (local_idx == (n - 2))
        # X-COM late-game Terror Mission squad parity (when facing Sectopods/Ethereals/Mutons/Chryssalids!):
        # slot 0=Flying Suit Cmdr (Laser for Sectopod 150% Laser weakness!), slot 1=Auto-Cannon HE Heavy (Power Suit),
        # slot 2,3=Power Suit Plasma Rifle, slot 4,5=Power Suit Laser Rifle, large slots=HWP Tanks (Plasma Rifle)!
        is_x_fly = roster_on & (unit_team == 0) & (~unit_is_large) & (local_idx == 0)
        is_x_ac = roster_on & (unit_team == 0) & (~unit_is_large) & (local_idx == 1)
        is_x_pwr_pl = roster_on & (unit_team == 0) & (~unit_is_large) & ((local_idx == 2) | (local_idx == 3))
        is_x_pwr_all = roster_on & (unit_team == 0) & (~unit_is_large) & (local_idx >= 1)

        unit_species = jnp.where(
            is_eth, jnp.int8(SPECIES_ETHEREAL),
            jnp.where(is_chry, jnp.int8(SPECIES_CHRYSSALID),
            jnp.where(is_mut, jnp.int8(SPECIES_MUTON),
            jnp.where(is_sectopod, jnp.int8(SPECIES_SECTOPOD), unit_species)))
        )
        sp_tbl = rules.species_stats_exact if params.enable_exact_xcom1_rules_and_cqc else rules.species_stats  # [tu, hp, stamina, react, firing, throwing, bravery, psi_skill, psi_str]
        is_spec_override = is_eth | is_chry | is_mut | is_sectopod
        unit_max_tu = jnp.where(is_spec_override, sp_tbl[unit_species, 0], unit_max_tu)
        sp_hp_src = rules.species_hp_exact[unit_species] if params.enable_exact_damage_types else sp_tbl[unit_species, 1]
        unit_max_hp = jnp.where(is_spec_override, sp_hp_src, unit_max_hp)
        unit_max_energy = jnp.where(is_spec_override, sp_tbl[unit_species, 2], unit_max_energy)
        unit_reactions = jnp.where(is_spec_override, sp_tbl[unit_species, 3], unit_reactions)
        unit_firing = jnp.where(is_spec_override, sp_tbl[unit_species, 4], unit_firing)
        unit_throwing = jnp.where(is_spec_override, sp_tbl[unit_species, 5], unit_throwing)
        unit_bravery = jnp.where(is_spec_override, sp_tbl[unit_species, 6], unit_bravery)
        unit_armor_id = jnp.where(
            is_eth, jnp.int8(ARMOR_ETHEREAL),
            jnp.where(is_chry, jnp.int8(ARMOR_CHRYSSALID),
            jnp.where(is_mut, jnp.int8(ARMOR_MUTON),
            jnp.where(is_sectopod, jnp.int8(ARMOR_SECTOPOD),
            jnp.where(is_x_fly, jnp.int8(ARMOR_FLYING_SUIT),
            jnp.where(is_x_pwr_all, jnp.int8(ARMOR_POWER_SUIT), unit_armor_id)))))
        )
        unit_armor = jnp.where((is_spec_override | is_x_fly | is_x_pwr_all)[:, None], armor_tbl[unit_armor_id], unit_armor)
        unit_weapon_id = jnp.where(
            is_sectopod,
            jnp.int32(WEAPON_SECTOPOD_LASER if params.enable_exact_species_abilities else WEAPON_HEAVY_PLASMA),
            jnp.where(
                is_eth | is_mut, jnp.int32(WEAPON_HEAVY_PLASMA),
                jnp.where(is_x_ac, jnp.int32(WEAPON_AUTO_CANNON_HE),
                jnp.where(is_x_pwr_pl, jnp.int32(WEAPON_PLASMA_RIFLE), unit_weapon_id))
            ),
        )
        unit_is_flying = unit_is_flying | is_eth | is_x_fly
        if params.enable_full_xcom1_roster:
            # OpenXcom xcom1/units.rul, armors.rul, items.rul: complete vanilla X-COM 1 species & late-game weapons!
            # Alien slots (n>=6): slot 3=Floater (flying), slot 4=Snakeman, slot 5=Celatid (arcing 140-pow DT_ACID);
            # X-COM slots (n>=4): slot 3=Incendiary Rocket, slot 4=Heavy Laser, slot 5=Small Launcher (Stun Bomb).
            full_on = roster_on
            is_flt = full_on & (unit_team == 1) & (~unit_is_large) & (local_idx == 3)
            is_snk = full_on & (unit_team == 1) & (~unit_is_large) & (local_idx == 4)
            is_cel = full_on & (unit_team == 1) & (~unit_is_large) & (local_idx == 5)
            is_x_inc = full_on & (unit_team == 0) & (~unit_is_large) & (local_idx == 3)
            is_x_hl = full_on & (unit_team == 0) & (~unit_is_large) & (local_idx == 4)
            is_x_stun = full_on & (unit_team == 0) & (~unit_is_large) & (local_idx == 5)
            unit_species = jnp.where(
                is_flt, jnp.int8(SPECIES_FLOATER),
                jnp.where(is_snk, jnp.int8(SPECIES_SNAKEMAN),
                jnp.where(is_cel, jnp.int8(SPECIES_CELATID), unit_species)),
            )
            full_spec_ov = is_flt | is_snk | is_cel
            unit_max_tu = jnp.where(full_spec_ov, sp_tbl[unit_species, 0], unit_max_tu)
            unit_max_hp = jnp.where(full_spec_ov, rules.species_hp_exact[unit_species], unit_max_hp)
            unit_max_energy = jnp.where(full_spec_ov, sp_tbl[unit_species, 2], unit_max_energy)
            unit_reactions = jnp.where(full_spec_ov, sp_tbl[unit_species, 3], unit_reactions)
            unit_firing = jnp.where(full_spec_ov, sp_tbl[unit_species, 4], unit_firing)
            unit_throwing = jnp.where(full_spec_ov, sp_tbl[unit_species, 5], unit_throwing)
            unit_bravery = jnp.where(full_spec_ov, sp_tbl[unit_species, 6], unit_bravery)
            unit_armor_id = jnp.where(
                is_flt, jnp.int8(ARMOR_FLOATER),
                jnp.where(is_snk, jnp.int8(ARMOR_SNAKEMAN),
                jnp.where(is_cel, jnp.int8(ARMOR_CELATID), unit_armor_id)),
            )
            unit_armor = jnp.where(full_spec_ov[:, None], rules.armor_sides_exact[unit_armor_id], unit_armor)
            unit_weapon_id = jnp.where(
                is_flt, jnp.int32(WEAPON_PLASMA_RIFLE),
                jnp.where(is_snk, jnp.int32(WEAPON_HEAVY_PLASMA),
                jnp.where(is_cel, jnp.int32(WEAPON_CELATID_ACID),
                jnp.where(is_x_inc, jnp.int32(WEAPON_INCENDIARY_ROCKET),
                jnp.where(is_x_hl, jnp.int32(WEAPON_HEAVY_LASER),
                jnp.where(is_x_stun, jnp.int32(WEAPON_STUN_LAUNCHER), unit_weapon_id))))),
            )
            unit_is_flying = unit_is_flying | is_flt

        if params.enable_hwp_variants_and_ammo:
            # OpenXcom xcom1/units.rul:65-105, armors.rul:296-321, items.rul:120-199, 305-403:
            # Team 0 HWP upgrades to Hovertank/Plasma (flying 2x2, 100 TU, 130 armor) when roster_on else Tank/Laser;
            # Team 0 heavy soldier slot 2 carries Heavy Cannon HE (52 pow DT_HE) when full_xcom1_roster;
            # Team 1 slot 0 non-large alien spawns as Commander (Sectoid Cmdr psiSkill=60/psiStr=50, Ethereal Cmdr psiSkill=50/psiStr=65)!
            is_ht = is_hwp & roster_on
            is_tl = is_hwp & (~roster_on)
            unit_species = jnp.where(is_ht, jnp.int8(SPECIES_HOVERTANK), unit_species)
            unit_max_tu = jnp.where(is_ht, sp_tbl[SPECIES_HOVERTANK, 0], unit_max_tu)
            unit_reactions = jnp.where(is_ht, sp_tbl[SPECIES_HOVERTANK, 3], unit_reactions)
            unit_armor_id = jnp.where(is_ht, jnp.int8(ARMOR_HOVERTANK), unit_armor_id)
            unit_armor = jnp.where(is_ht[:, None], rules.armor_sides_exact[ARMOR_HOVERTANK][None, :], unit_armor)
            unit_weapon_id = jnp.where(
                is_ht, jnp.int32(WEAPON_HWP_PLASMA),
                jnp.where(is_tl, jnp.int32(WEAPON_HWP_LASER), unit_weapon_id),
            )
            unit_is_flying = unit_is_flying | is_ht
            if params.enable_full_xcom1_roster:
                is_x_hche = roster_on & (unit_team == 0) & (~unit_is_large) & (local_idx == 2)
                unit_weapon_id = jnp.where(is_x_hche, jnp.int32(WEAPON_HC_HE), unit_weapon_id)

        # Dynamic OpenXcom difficulty / curriculum multipliers (Beginner 0.6x -> Standard 1.0x -> Superhuman 1.4x)
        hp_mult_u = jnp.where(
            unit_team == 0,
            jnp.asarray(params.team0_hp_mult, dtype=jnp.float32),
            jnp.asarray(params.team1_hp_mult, dtype=jnp.float32),
        )
        stat_mult_u = jnp.where(
            unit_team == 0,
            jnp.asarray(params.team0_stat_mult, dtype=jnp.float32),
            jnp.asarray(params.team1_stat_mult, dtype=jnp.float32),
        )
        unit_max_hp = jnp.maximum(jnp.int32(10), jnp.round(unit_max_hp.astype(jnp.float32) * hp_mult_u).astype(jnp.int32))
        unit_max_tu = jnp.maximum(jnp.int32(25), jnp.round(unit_max_tu.astype(jnp.float32) * stat_mult_u).astype(jnp.int32))
        unit_reactions = jnp.maximum(jnp.int32(15), jnp.round(unit_reactions.astype(jnp.float32) * stat_mult_u).astype(jnp.int32))
        unit_firing = jnp.maximum(jnp.int32(25), jnp.round(unit_firing.astype(jnp.float32) * stat_mult_u).astype(jnp.int32))

        # Stage 4/5: Psionics (Psi Commanders / Sectoid Leaders=50; Stage 5 Ethereals preserve true units.rul psiSkill=95 & species psiStrength!)
        base_psi_skill = jnp.where(
            jnp.asarray(params.enable_psionics, dtype=jnp.bool_) & psi_slot_mask & (~unit_is_large),
            jnp.int32(50),
            jnp.int32(0),
        )
        unit_psi_skill = jnp.where(
            jnp.asarray(params.enable_psionics, dtype=jnp.bool_) & is_spec_override,
            sp_tbl[unit_species, 7],
            base_psi_skill,
        )
        human_psi_str = jax.random.randint(k_psi, (self.max_units,), 20, 85)
        base_psi_str = jnp.where(
            unit_is_large,
            jnp.int32(100),
            jnp.where(
                jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (unit_team == 1),
                jnp.where(psi_slot_mask, jnp.int32(50), jnp.int32(40)),
                jnp.where(psi_slot_mask & jnp.asarray(params.enable_psionics, dtype=jnp.bool_), jnp.int32(65), human_psi_str),
            ),
        )
        unit_psi_strength = jnp.where(is_spec_override, sp_tbl[unit_species, 8], base_psi_str)
        if params.enable_hwp_variants_and_ammo:
            # OpenXcom xcom1/units.rul:261-277, 786-802: Alien Commander rank (slot 0 on Team 1)
            is_al_cmdr = jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (unit_team == 1) & (local_idx == 0) & (~unit_is_large)
            is_eth_cmdr = is_al_cmdr & (unit_species == SPECIES_ETHEREAL)
            is_sec_cmdr = is_al_cmdr & (unit_species == SPECIES_SECTOID)
            unit_psi_skill = jnp.where(
                jnp.asarray(params.enable_psionics, dtype=jnp.bool_) & is_sec_cmdr, jnp.int32(60),
                jnp.where(jnp.asarray(params.enable_psionics, dtype=jnp.bool_) & is_eth_cmdr, jnp.int32(50), unit_psi_skill),
            )
            unit_psi_strength = jnp.where(
                is_eth_cmdr, jnp.int32(65),
                jnp.where(is_sec_cmdr, jnp.int32(50), unit_psi_strength),
            )
        if params.enable_exact_alien_ai_rules or params.enable_difficulty_scaling:
            # OpenXcom xcom1/difficulty.rul:1-14: exact per-stat alien growth (tu+4%, stamina+4%, react+6%, firing+6%,
            # psiStr+4%, psiSkill+4%, health+0%, bravery+0%) & Beginner (level 0) 0.5x aim and armor!
            diff_c = max(0, min(4, int(params.difficulty_level)))
            is_al_diff = jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (unit_team == 1)
            unit_max_tu = jnp.where(is_al_diff, unit_max_tu + (unit_max_tu * diff_c * 4) // 100, unit_max_tu)
            unit_max_energy = jnp.where(is_al_diff, unit_max_energy + (unit_max_energy * diff_c * 4) // 100, unit_max_energy)
            unit_reactions = jnp.where(is_al_diff, unit_reactions + (unit_reactions * diff_c * 6) // 100, unit_reactions)
            unit_firing = jnp.where(is_al_diff, unit_firing + (unit_firing * diff_c * 6) // 100, unit_firing)
            unit_psi_strength = jnp.where(is_al_diff, unit_psi_strength + (unit_psi_strength * diff_c * 4) // 100, unit_psi_strength)
            unit_psi_skill = jnp.where(is_al_diff, unit_psi_skill + (unit_psi_skill * diff_c * 4) // 100, unit_psi_skill)
            if diff_c == 0:
                unit_firing = jnp.where(is_al_diff, unit_firing // 2, unit_firing)
                unit_armor = jnp.where(is_al_diff[:, None], unit_armor // 2, unit_armor)

        # Stage 4: Terror-Site Civilians (3 roaming neutral civilians on interior open tiles)
        k_cy, k_cx = jax.random.split(k_civ)
        civ_y = jax.random.randint(k_cy, (3,), 1, max(2, h - 1))
        civ_x = jax.random.randint(k_cx, (3,), max(2, w // 4), max(3, w - w // 4))
        civ_pos = jnp.stack([civ_y, civ_x], axis=-1)
        civ_alive = jnp.full((3,), jnp.asarray(params.enable_civilians, dtype=jnp.bool_), dtype=jnp.bool_)

        clips = rules.weapon_clip_size[unit_weapon_id]
        melee_only_sp = (
            (unit_species == SPECIES_CHRYSSALID) | (unit_species == SPECIES_REAPER) | (unit_species == SPECIES_SILACOID)
            if params.enable_full_xcom1_roster
            else (unit_species == SPECIES_CHRYSSALID)
        )
        unit_ammo = jnp.where(melee_only_sp, jnp.int32(0), jnp.where(clips < 0, jnp.int32(99), clips))

        if params.enable_large_unit_footprint:
            # OpenXcom SavedBattleGame.cpp:1584-1638: stamp all 4 tiles of every 2x2 unit into unit_grid
            unit_grid = last_writer_footprint_map((h, w), unit_pos, unit_is_large, unit_alive).astype(jnp.int8)
        else:
            unit_grid = jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8)
            unit_grid = unit_grid.at[unit_pos[:, 0], unit_pos[:, 1]].set(
                jnp.arange(self.max_units, dtype=jnp.int8)
            )

        smoke = jnp.zeros((h, w), dtype=jnp.uint8)
        fire = jnp.zeros((h, w), dtype=jnp.uint8)
        prox_mine = jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8)
        if params.enable_door_types:
            # OpenXcom Tile.cpp:342-383: only UFO sliding doors auto-close (map_mode 1 = UFO Crash);
            # urban/procedural doors are hinged doors that stay open and block 2x2 units from opening them.
            door_orig_mask = (terrain == TILE_DOOR_CLOSED) & (chosen_mode == 1)
        else:
            door_orig_mask = terrain == TILE_DOOR_CLOSED
        ground_grenade_timer = jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8)
        ground_grenade_owner = jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8)
        light_map = jnp.zeros((h, w), dtype=jnp.int16)
        terrain_hp = jnp.where(
            terrain == TILE_FULL_WALL,
            jnp.int16(60),
            jnp.where(
                terrain == TILE_HALF_COVER,
                jnp.int16(30),
                jnp.where(terrain == TILE_DOOR_CLOSED, jnp.int16(25), jnp.int16(0)),
            ),
        )

        init_roof_mask = (terrain_elev > 0) if params.enable_roof_shade else None
        init_static_light = None
        if params.enable_static_lamps_and_oxce_hand_detonation:
            # OpenXcom TileEngine.cpp:128-140 (calculateTerrainLighting):
            # Street lamps on Urban/Procedural cover tiles & UFO interior power/console lights (power=15).
            ys_lm = jnp.arange(h, dtype=jnp.int32)[:, None]
            xs_lm = jnp.arange(w, dtype=jnp.int32)[None, :]
            ufo_lamps = (chosen_mode == 1) & (terrain == TILE_HALF_COVER) & (jnp.abs(ys_lm - h // 2) <= 3) & (jnp.abs(xs_lm - w // 2) <= 3)
            street_lamps = (chosen_mode != 1) & (terrain == TILE_HALF_COVER) & ((ys_lm % 8 == 3) | (xs_lm % 8 == 3))
            init_static_light = jnp.where(ufo_lamps | street_lamps, jnp.uint8(15), jnp.uint8(0))
        init_u_fire = jnp.zeros((self.max_units,), dtype=jnp.int8)
        init_eff_shade = (
            compute_effective_shade(
                light_map, fire, terrain_elev, unit_pos, unit_team, unit_alive, init_u_fire, params,
                roof_mask=init_roof_mask, static_light_map=init_static_light, unit_is_large=unit_is_large,
            )
            if (
                params.enable_personal_light
                or params.enable_fire_light
                or params.enable_roof_shade
                or params.enable_oxce_vision_and_flammability
                or params.enable_static_lamps_and_oxce_hand_detonation
            )
            else None
        )
        init_ec2 = EW.build_code(terrain, init_edge_w, init_edge_n) if params.enable_edge_walls else None
        unit_visible, visible = self._compute_full_vis(
            terrain, smoke, light_map, unit_pos, unit_facing, unit_team, unit_alive, params,
            eff_shade_override=init_eff_shade,
            edge_code=(init_ec2.reshape(-1) if init_ec2 is not None else None),
        )
        explored = visible

        # Initial last_seen_enemy & spotted tracking
        last_seen = jnp.zeros((2, h, w), dtype=jnp.float32)
        last_seen, spotted = self._update_enemy_sightings(
            last_seen, jnp.zeros((2, self.max_units), dtype=jnp.bool_), visible, unit_pos, unit_team, unit_alive,
            unit_is_large=unit_is_large if params.enable_large_unit_footprint else None,
        )

        # Electro-Flares for night missions (world_shade > 9): humans get 2 flares each; Sectoids have darkvision (0)
        is_night = jnp.int32(params.world_shade) > 9
        not_asym = jnp.logical_not(jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_))
        flares0 = jnp.where(is_night, jnp.full((n,), 2, dtype=jnp.int32), jnp.zeros((n,), dtype=jnp.int32))
        flares1 = jnp.where(
            is_night & not_asym,
            jnp.full((n,), 2, dtype=jnp.int32),
            jnp.zeros((n,), dtype=jnp.int32),
        )
        not_large = (~unit_is_large) & (unit_species != SPECIES_CHRYSSALID)
        unit_flares = jnp.where(~not_large, jnp.int32(0), jnp.concatenate([flares0, flares1]))
        unit_he_grenades = jnp.where(params.enable_grenades & not_large, jnp.ones((self.max_units,), dtype=jnp.int32), jnp.zeros((self.max_units,), dtype=jnp.int32))
        unit_smoke_grenades = jnp.where(params.enable_grenades & not_large, jnp.ones((self.max_units,), dtype=jnp.int32), jnp.zeros((self.max_units,), dtype=jnp.int32))
        unit_spare_clips = jnp.where(params.enable_reload & not_large, jnp.full((self.max_units,), 2, dtype=jnp.int32), jnp.zeros((self.max_units,), dtype=jnp.int32))
        unit_medikit = jnp.where(params.enable_medikit & not_large, jnp.full((self.max_units,), 10, dtype=jnp.int32), jnp.zeros((self.max_units,), dtype=jnp.int32))
        unit_prox_mines = jnp.where(params.enable_proximity_mines & not_large, jnp.ones((self.max_units,), dtype=jnp.int32), jnp.zeros((self.max_units,), dtype=jnp.int32))

        # Multi-storey 3D state initialization (all None when enable_multi_storey=False -> 0 extra PyTree leaves!)
        if params.enable_multi_storey:
            n_z = max(1, int(params.n_floors))
            t3, thp3, f3, e3, dorig3 = generate_multistorey_map(
                k_map, n_z, h, w, map_mode=chosen_mode, enable_doors=params.enable_doors
            )
            # Clear spawns on Z=0
            t3_0 = t3[0].at[unit_pos[:, 0], unit_pos[:, 1]].set(jnp.uint8(TILE_OPEN))
            t3 = t3.at[0].set(t3_0)
            e3 = e3.at[0, unit_pos[:, 0], unit_pos[:, 1]].set(jnp.uint8(0))
            terrain = t3[0]
            terrain_hp = thp3[0]
            door_orig_mask = dorig3
            unit_z_init = jnp.zeros((self.max_units,), dtype=jnp.int32)
            g3 = jnp.full((n_z, h, w), jnp.int8(-1), dtype=jnp.int8)
            g3 = g3.at[0].set(unit_grid)
            smoke_3d = jnp.zeros((n_z, h, w), dtype=jnp.uint8)
            fire_3d = jnp.zeros((n_z, h, w), dtype=jnp.uint8)
            eff_sh_3d_2d = (
                init_eff_shade
                if init_eff_shade is not None
                else jnp.clip(jnp.int32(params.world_shade) - light_map.astype(jnp.int32), 0, 15)
            )
            if self.static_fow is False:
                uvis_3d = jnp.ones((self.max_units, n_z, h, w), dtype=jnp.bool_)
                vis_3d = jnp.ones((2, n_z, h, w), dtype=jnp.bool_)
            else:
                dv_all = jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (unit_team == 1)
                uvis_3d = jax.vmap(
                    lambda uz_i, p_i, f_i, a_i, dv_i: unit_vis_3d(
                        t3, f3, e3, smoke_3d, eff_sh_3d_2d, uz_i, p_i, f_i, a_i, dv_i
                    )
                )(unit_z_init, unit_pos, unit_facing, unit_alive, dv_all)
                t0_3 = jnp.any(uvis_3d & (unit_team == 0)[:, None, None, None], axis=0)
                t1_3 = jnp.any(uvis_3d & (unit_team == 1)[:, None, None, None], axis=0)
                vis_3d = jnp.where(
                    jnp.asarray(params.enable_fow, dtype=jnp.bool_) if self.static_fow is None else jnp.bool_(True),
                    jnp.stack([t0_3, t1_3], axis=0),
                    jnp.ones((2, n_z, h, w), dtype=jnp.bool_),
                )
            exp_3d = vis_3d
            unit_visible = jnp.any(uvis_3d, axis=1)
            visible = jnp.any(vis_3d, axis=1)
            explored = visible
        else:
            t3 = thp3 = f3 = e3 = g3 = smoke_3d = fire_3d = vis_3d = exp_3d = uvis_3d = unit_z_init = None

        if params.enable_exact_spotting_memory:
            init_kp, init_kt = update_unit_spotting_memory(
                unit_visible, unit_pos, unit_team, unit_alive, unit_species, unit_is_large,
                jnp.zeros((self.max_units, 2), dtype=jnp.int16),
                jnp.zeros((self.max_units,), dtype=jnp.int8),
                params,
            )
        else:
            init_kp = init_kt = None

        init_explosive_terrain = (
            # Place volatile UFO Power Source (power=120) inside UFO hull on UFO maps (chosen_mode==1, incl. map_mode==3 mix)
            jnp.where(
                (jnp.arange(h, dtype=jnp.int32)[:, None] == (h // 2))
                & (jnp.arange(w, dtype=jnp.int32)[None, :] == (w // 2))
                & (chosen_mode == 1)
                & (terrain[h // 2, w // 2] != TILE_OPEN),
                jnp.uint8(120),
                jnp.uint8(0),
            )
            if params.enable_exact_terrain_armor
            else None
        )
        init_tile_flammability = (
            # OpenXcom Tile.cpp:550-619: UFO metal is fireproof (255); urban/procedural cover is flammable (30..60)
            jnp.where(
                (terrain == TILE_FULL_WALL) | (terrain == TILE_DOOR_CLOSED),
                jnp.uint8(255),
                jnp.where(
                    terrain == TILE_HALF_COVER,
                    jnp.where(chosen_mode == 1, jnp.uint8(60), jnp.uint8(30)),
                    jnp.where(chosen_mode == 1, jnp.uint8(255), jnp.uint8(70)),
                ),
            )
            if params.enable_oxce_vision_and_flammability
            else None
        )
        init_tile_fuel = (
            jnp.where(
                (terrain == TILE_FULL_WALL) | (terrain == TILE_DOOR_CLOSED),
                jnp.uint8(0),
                jnp.where(
                    terrain == TILE_HALF_COVER,
                    jnp.where(chosen_mode == 1, jnp.uint8(2), jnp.uint8(4)),
                    jnp.where(chosen_mode == 1, jnp.uint8(0), jnp.uint8(2)),
                ),
            )
            if params.enable_oxce_vision_and_flammability
            else None
        )
        init_objective_mask = (
            # BattlescapeGame.cpp:2056-2085: place a MUST_DESTROY objective tile (Alien Brain / Control Console) in enemy half
            (
                (jnp.arange(h, dtype=jnp.int32)[:, None] == (h // 2))
                & (jnp.arange(w, dtype=jnp.int32)[None, :] == min(w - 2, max(2, (w * 3) // 4)))
            )
            if params.enable_mission_objectives
            else None
        )
        if params.enable_mission_objectives and init_objective_mask is not None:
            # Ensure objective tile starts as destructible TILE_HALF_COVER (hp=30) so it can be destroyed!
            state_terrain = jnp.where(init_objective_mask, jnp.uint8(TILE_HALF_COVER), terrain)
            state_terrain_hp = jnp.where(init_objective_mask, jnp.int16(30), terrain_hp)
        else:
            state_terrain = terrain
            state_terrain_hp = terrain_hp

        state = EnvState(
            terrain=state_terrain,
            terrain_hp=state_terrain_hp,
            terrain_elev=terrain_elev,
            smoke=smoke,
            fire=fire,
            prox_mine=prox_mine,
            door_orig_mask=door_orig_mask,
            ground_grenade_timer=ground_grenade_timer,
            ground_grenade_owner=ground_grenade_owner,
            light_map=light_map,
            unit_grid=unit_grid,
            explored=explored,
            visible=visible,
            unit_visible=unit_visible,
            last_seen_enemy=last_seen,
            unit_pos=unit_pos,
            unit_facing=unit_facing,
            unit_team=unit_team,
            unit_orig_team=unit_team,
            unit_alive=unit_alive,
            unit_kneeling=unit_kneeling,
            unit_hp=unit_max_hp,
            unit_max_hp=unit_max_hp,
            unit_tu=unit_max_tu,
            unit_max_tu=unit_max_tu,
            unit_energy=unit_max_energy,
            unit_max_energy=unit_max_energy,
            unit_reactions=unit_reactions,
            unit_firing=unit_firing,
            unit_bravery=unit_bravery,
            unit_morale=jnp.full((self.max_units,), 100, dtype=jnp.int32),
            unit_stun=jnp.zeros((self.max_units,), dtype=jnp.int32),
            unit_wounds=jnp.zeros((self.max_units,), dtype=jnp.int32),
            unit_panicked=jnp.zeros((self.max_units,), dtype=jnp.bool_),
            unit_armor=unit_armor,
            unit_weapon_id=unit_weapon_id,
            unit_ammo=unit_ammo,
            unit_he_grenades=unit_he_grenades,
            unit_smoke_grenades=unit_smoke_grenades,
            unit_flares=unit_flares,
            unit_spare_clips=unit_spare_clips,
            unit_medikit=unit_medikit,
            unit_prox_mines=unit_prox_mines,
            unit_psi_skill=unit_psi_skill,
            unit_psi_strength=unit_psi_strength,
            unit_mind_controlled=jnp.zeros((self.max_units,), dtype=jnp.bool_),
            unit_is_large=unit_is_large,
            unit_throwing=unit_throwing,
            unit_fire_turns=jnp.zeros((self.max_units,), dtype=jnp.int8),
            unit_unconscious=jnp.zeros((self.max_units,), dtype=jnp.bool_),
            unit_species=unit_species,
            unit_armor_id=unit_armor_id,
            unit_is_flying=unit_is_flying,
            civ_pos=civ_pos,
            civ_alive=civ_alive,
            unit_got_hit=jnp.zeros((self.max_units,), dtype=jnp.bool_),
            unit_damaged_this_turn=jnp.zeros((self.max_units,), dtype=jnp.bool_),
            unit_spotted_ever=spotted,
            active_team=jnp.int32(0),
            turn_count=jnp.int32(0),
            team_step_count=jnp.int32(0),
            total_steps=jnp.int32(0),
            done=jnp.bool_(False),
            winner=jnp.int32(-1),
            rng=k_rng,
            stats=init_tactical_stats(),
            unit_under_armor=(
                jnp.where(
                    jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (unit_team == 1),
                    rules.armor_under[unit_armor_id] // 2,
                    rules.armor_under[unit_armor_id],
                )
                if ((params.enable_exact_alien_ai_rules or params.enable_difficulty_scaling) and max(0, min(4, int(params.difficulty_level))) == 0)
                else rules.armor_under[unit_armor_id]
            ) if params.enable_under_armor else None,
            unit_medikit_charges=(
                jnp.broadcast_to(unit_medikit[:, None], (self.max_units, 3))
                if params.enable_exact_medikit
                else None
            ),
            unit_morale_restored=(
                jnp.zeros((self.max_units,), dtype=jnp.int32)
                if params.enable_exact_medikit
                else None
            ),
            unit_body_wounds=(
                jnp.zeros((self.max_units, 6), dtype=jnp.int32)
                if (params.enable_exact_accuracy or params.enable_body_part_wounds)
                else None
            ),
            unit_offhand_occupied=(
                jnp.zeros((self.max_units,), dtype=jnp.bool_)
                if params.enable_exact_accuracy
                else None
            ),
            roof_mask=init_roof_mask,
            terrain_3d=t3,
            terrain_hp_3d=thp3,
            floor_mask_3d=f3,
            edge_walls_3d=e3,
            unit_grid_3d=g3,
            smoke_3d=smoke_3d,
            fire_3d=fire_3d,
            visible_3d=vis_3d,
            explored_3d=exp_3d,
            unit_visible_3d=uvis_3d,
            unit_z=unit_z_init,
            unit_motion_points=jnp.zeros((self.max_units,), dtype=jnp.int16) if params.enable_motion_scanner else None,
            scanner_ping_map=jnp.zeros((2, h, w), dtype=jnp.uint8) if params.enable_motion_scanner else None,
            ground_weapon_id=jnp.full((h, w), -1, dtype=jnp.int8) if params.enable_ground_loot else None,
            ground_weapon_ammo=jnp.zeros((h, w), dtype=jnp.int16) if params.enable_ground_loot else None,
            explosive_terrain=init_explosive_terrain,
            terrain_tu_cost=jnp.zeros((h, w), dtype=jnp.uint8) if params.enable_terrain_tu_costs else None,
            unit_rank=(
                # OpenXcom SavedBattleGame.cpp:1742-1783: assign squad officer ranks 0..5 (slot 0=Commander(5), 1=Colonel(4), 2=Captain(3), 3=Sergeant(2), rest=Rookie/Squaddie)
                jnp.where(
                    unit_is_large,
                    jnp.int8(0),
                    jnp.maximum(jnp.int32(0), jnp.int32(5) - local_idx).astype(jnp.int8),
                )
                if params.enable_officer_morale_and_full_panic
                else None
            ),
            unit_known_enemy_pos=init_kp,
            unit_known_enemy_turns=init_kt,
            unit_sec_weapon_id=(
                # OpenXcom Inventory.cpp: non-large soldiers carry a holstered sidearm (Laser Pistol / Pistol); alien shooters carry Plasma Pistol!
                jnp.where(
                    unit_is_large | melee_only_sp,
                    jnp.int8(-1),
                    jnp.where(
                        unit_team == 0,
                        jnp.where(jnp.asarray(params.enable_alien_roster, dtype=jnp.bool_), jnp.int8(WEAPON_LASER_PISTOL), jnp.int8(WEAPON_PISTOL)),
                        jnp.where(jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_), jnp.int8(WEAPON_PLASMA_PISTOL), jnp.int8(WEAPON_PISTOL)),
                    ),
                )
                if params.enable_secondary_inventory
                else None
            ),
            unit_sec_ammo=(
                jnp.where(
                    unit_is_large | melee_only_sp,
                    jnp.int16(0),
                    jnp.where(
                        unit_team == 0,
                        jnp.where(jnp.asarray(params.enable_alien_roster, dtype=jnp.bool_), jnp.int16(99), jnp.int16(12)),
                        jnp.where(jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_), jnp.int16(26), jnp.int16(12)),
                    ),
                )
                if params.enable_secondary_inventory
                else None
            ),
            unit_turret_facing=unit_facing.astype(jnp.int8) if params.enable_hwp_turret else None,
            tile_flammability=init_tile_flammability,
            tile_fuel=init_tile_fuel,
            objective_mask=init_objective_mask,
            evac_zone_mask=(
                # AbortMissionState.cpp: Skyranger extraction ramp zone in Team 0 spawn (x <= 2 around center Y)
                (
                    (jnp.arange(h, dtype=jnp.int32)[:, None] >= max(0, h // 2 - 2))
                    & (jnp.arange(h, dtype=jnp.int32)[:, None] <= min(h - 1, h // 2 + 2))
                    & (jnp.arange(w, dtype=jnp.int32)[None, :] <= 2)
                )
                if params.enable_mission_objectives
                else None
            ),
            unit_probed=jnp.zeros((self.max_units,), dtype=jnp.bool_) if params.enable_mind_probe_and_c4 else None,
            unit_c4_count=(
                jnp.where(not_large & (unit_team == 0), jnp.int8(1), jnp.int8(0))
                if params.enable_mind_probe_and_c4
                else None
            ),
            ai_danger_map=jnp.zeros((2, h, w), dtype=jnp.float32) if params.enable_mind_probe_and_c4 else None,
            unit_carrying_body=jnp.full((self.max_units,), -1, dtype=jnp.int8) if params.enable_carry_and_unload else None,
            unit_primed_grenade=jnp.full((self.max_units,), -1, dtype=jnp.int8) if (params.enable_carry_and_unload or params.enable_grenade_throwback or params.enable_static_lamps_and_oxce_hand_detonation) else None,
            static_light_map=init_static_light,
            unit_was_hit_by=jnp.zeros((self.max_units, self.max_units), dtype=jnp.bool_) if params.enable_exact_hit_memory_and_berserk else None,
            unit_did_psi=jnp.zeros((self.max_units,), dtype=jnp.bool_) if params.enable_exact_zombify_psi_and_blast else None,
            unit_just_woke=jnp.zeros((self.max_units,), dtype=jnp.bool_) if params.enable_exact_zombify_psi_and_blast else None,
            edge_w=init_edge_w,
            edge_n=init_edge_n,
        )
        if params.enable_full_inventory:
            # BattlescapeGenerator.cpp:1426-1520: weapon in the right hand, everything else auto-placed; left hand empty.
            state = init_inventory_slots(state, params)
        # R5.25: objective tile is set before EnvState is built (state_terrain); reuse the reset shade map and
        # edge code for the first observation (edge code only when terrain is unchanged after build_code).
        reuse_ec2 = init_ec2 if (not params.enable_mission_objectives and not params.enable_multi_storey) else None
        obs = self.get_obs(state, params, eff_shade_override=init_eff_shade, edge_code_override=reuse_ec2)
        if self.incremental_obs or params.incremental_obs:
            state = state.replace(
                obs_buf_spatial=obs["spatial"],
                obs_buf_priv_spatial=obs["priv_spatial"],
                obs_buf_team=state.active_team,
            )
        return obs, state

    # ------------------------------------------------------------------
    # Visibility & Sighting helpers
    # ------------------------------------------------------------------
    def _update_enemy_sightings(
        self,
        last_seen: jnp.ndarray,
        spotted_ever: jnp.ndarray,
        visible: jnp.ndarray,
        unit_pos: jnp.ndarray,
        unit_team: jnp.ndarray,
        unit_alive: jnp.ndarray,
        unit_is_large: jnp.ndarray | None = None,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Update decayed last_seen_enemy maps and newly-spotted enemy flags."""
        def _for_team(t):
            vis_t = visible[t]
            # Clear stale sightings on tiles we currently see with no enemy
            ls = jnp.where(vis_t, jnp.float32(0.0), last_seen[t])
            if unit_is_large is not None:
                in_vis = any_footprint_tile(vis_t, unit_pos, unit_is_large)
            else:
                in_vis = vis_t[unit_pos[:, 0], unit_pos[:, 1]]
            is_vis_enemy = unit_alive & (unit_team != t) & in_vis
            # Mark visible enemies as 1.0 on last_seen map (vectorised; every write is 1.0 so order is irrelevant)
            hit = any_at_2d(ls.shape, unit_pos, is_vis_enemy)
            ls = jnp.where(hit, jnp.float32(1.0), ls)
            new_spot = spotted_ever[t] | is_vis_enemy
            return ls, new_spot

        ls0, sp0 = _for_team(0)
        ls1, sp1 = _for_team(1)
        return jnp.stack([ls0, ls1], axis=0), jnp.stack([sp0, sp1], axis=0)

    # ------------------------------------------------------------------
    # Dynamic Team Slot Mapping (Mind Control & Zombification)
    # ------------------------------------------------------------------
    def _get_slot_maps(
        self, state: EnvState, params: EnvParams, team: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Return (ally_ids (n,), enemy_ids (n,)) unit indices for `team`.

        When enable_exact_mind_control and enable_exact_zombification are both OFF,
        returns static [team*n .. team*n+n-1] and [(1-team)*n ..] (100% parity, zero cost).
        When ON, dynamically maps units by current `state.unit_team` so mind-controlled
        enemies and zombified soldiers are immediately commandable & targetable!
        """
        n = self.units_per_team
        if not (params.enable_exact_mind_control or params.enable_exact_zombification):
            return (
                team * n + jnp.arange(n, dtype=jnp.int32),
                (1 - team) * n + jnp.arange(n, dtype=jnp.int32),
            )
        all_u = jnp.arange(self.max_units, dtype=jnp.int32)
        is_ally = state.unit_team == team
        is_conv = is_ally & ((state.unit_team != state.unit_orig_team) | ((all_u // n) != team))
        ready = is_ally & state.unit_alive & (~state.unit_panicked) & (state.unit_tu > 0)
        ally_prio = (
            is_ally.astype(jnp.int32) * 100
            + (is_ally & state.unit_alive).astype(jnp.int32) * 1000
            + (is_conv & state.unit_alive).astype(jnp.int32) * 2000
            + ready.astype(jnp.int32) * 10000
            - all_u
        )
        def _top_n_unique(prio):
            if self.max_units <= 100:
                # prio values are strictly unique (bonus multiples of 100 minus all_u in 0..max_units-1):
                # rank[u] is exact descending position -> zero HLO sort op, fusible elementwise gather.
                rank = jnp.sum(prio[None, :] > prio[:, None], axis=1)
                slots = jnp.arange(n, dtype=jnp.int32)[:, None]
                return jnp.sum(jnp.where(rank[None, :] == slots, all_u[None, :], jnp.int32(0)), axis=1)
            return jax.lax.top_k(prio, n)[1].astype(jnp.int32)

        ally_ids = _top_n_unique(ally_prio)

        is_enemy = state.unit_team != team
        is_traitor_e = is_enemy & ((state.unit_team != state.unit_orig_team) | ((all_u // n) == team))
        e_vis = state.visible[team, state.unit_pos[:, 0], state.unit_pos[:, 1]]
        enemy_prio = (
            is_enemy.astype(jnp.int32) * 100
            + (is_enemy & state.unit_alive).astype(jnp.int32) * 1000
            + (is_traitor_e & state.unit_alive).astype(jnp.int32) * 2000
            + (is_enemy & state.unit_alive & e_vis).astype(jnp.int32) * 10000
            - all_u
        )
        enemy_ids = _top_n_unique(enemy_prio)
        return ally_ids, enemy_ids

    # ------------------------------------------------------------------
    # Action Masking (Exact OpenXcom Legality)
    # ------------------------------------------------------------------
    def action_valid(self, state: EnvState, params: EnvParams, action: jnp.ndarray) -> jnp.ndarray:
        """R3: == get_action_mask(state, params)[action] (same index semantics: a negative index wraps once, then
        it is clamped into range; the end-turn entry is always True), but only the acting unit's mask row is
        evaluated (1/n of the per-unit mask work). JAXCOM_R3_ROWMASK=0 restores the full mask."""
        if os.environ.get("JAXCOM_R3_ROWMASK", "1") == "0":
            return self.get_action_mask(state, params, _for_validity=True)[action]
        n, k = self.units_per_team, self.actions_per_unit
        na, nk = self.num_actions, self.end_turn_action
        a = jnp.asarray(action).astype(jnp.int32)
        idx = jnp.clip(jnp.where(a < 0, a + na, a), 0, na - 1)
        u = jnp.clip(idx // k, 0, n - 1)
        row = self.get_action_mask(state, params, _row_of=u, _for_validity=True)
        valid = jnp.where(idx >= nk, jnp.bool_(True), row[jnp.clip(idx - u * k, 0, k - 1)])
        if _R3.selfcheck_on():
            _R3.check_equal("action_valid_row", valid, self.get_action_mask(state, params, _for_validity=True)[action])
        return valid

    def get_action_mask(
        self,
        state: EnvState,
        params: EnvParams,
        _row_of=None,
        slot_maps: tuple[jnp.ndarray, jnp.ndarray] | None = None,
        edge_code_override: jnp.ndarray | None = None,
        _for_validity: bool = False,
    ) -> jnp.ndarray:
        """Return (num_actions,) bool mask of strictly legal actions for state.active_team.

        `_for_validity=True` (env.step via action_valid only): under core_cpp_rules a shot with no exact 3D LOF is
        still accepted, so combat.py cancels it as a no-op (C++ STR_NO_LINE_OF_FIRE, no TU spent) instead of
        env.step turning it into END_TURN; the policy-facing mask keeps the exact canTargetUnit LOF test.
        Likewise THROW_HE: step validity uses the widened C++ validThrowRange mask (aborted throws resolve as no-ops in
        resolve_core_he_grenade), while the policy-facing mask keeps the 2D LOS/wall throw mask.
        _row_of (traced local unit index): return only that unit's (actions_per_unit,) mask row.
        slot_maps (R2.8): precomputed _get_slot_maps(state, params, state.active_team), reused from get_obs."""
        n = self.units_per_team
        team = state.active_team
        ally_ids, enemy_ids = slot_maps if slot_maps is not None else self._get_slot_maps(state, params, team)
        if params.core_mode:
            # Static JaxCom-Core action mask: PURE O(1) precomputed bitset & walk_adj lookups!
            # ZERO ray marching, ZERO Pallas ray kernel launch!
            # Layout (18 + 4*N per unit):
            #   0..7         : 8-dir move (1-byte core_walk_adj lookup)
            #   8..9         : turn L/R
            #   10           : kneel / stand
            #   11..11+3N-1  : snap / aimed / auto (requires ammo > 0 when enable_reload)
            #   11+3N..11+4N-1: throw HE grenade (O(1) core_los_bits check + range)
            #   11+4N        : reload (when enable_reload: ammo < clip_size & tu >= CORE_RELOAD_TU)
            #   12+4N..17+4N : 6 static False slots (dropped smoke/flare/melee/medikit/prox/psi)
            from jaxcom.core_config import CORE_RELOAD_TU
            from jaxcom.mechanics.core_tables import has_los_bitset, test_bit

            rules = params.rules
            use_tbl = (state.core_los_bits is not None) and (state.core_walk_adj is not None)
            a_alive_all = state.unit_alive[ally_ids] & (~state.done)
            a_pos_all = state.unit_pos[ally_ids]
            a_tu_all = state.unit_tu[ally_ids]
            a_max_tu_all = state.unit_max_tu[ally_ids]
            a_wid_raw_all = state.unit_weapon_id[ally_ids]
            if params.core_cpp_rules:
                a_has_wpn_all = a_wid_raw_all >= 0
                a_wid_all = jnp.maximum(jnp.int32(0), a_wid_raw_all)
            else:
                a_has_wpn_all = jnp.ones_like(a_alive_all)
                a_wid_all = a_wid_raw_all
            if params.core_cpp_rules and params.core_weapon_set != "classic":
                from jaxcom.mechanics.core_weapons import XCOM1_CPP_WPN_MAX_RANGE, XCOM1_NUM_WEAPONS
                _a_mr_all = jnp.where(
                    a_wid_all < jnp.int32(XCOM1_NUM_WEAPONS),
                    jnp.maximum(rules.weapon_max_range[a_wid_all], jnp.int32(XCOM1_CPP_WPN_MAX_RANGE)),
                    rules.weapon_max_range[a_wid_all],
                )
                a_mrsq_all = _a_mr_all ** 2
            else:
                a_mrsq_all = rules.weapon_max_range[a_wid_all] ** 2
            a_ammo_all = state.unit_ammo[ally_ids]
            a_clip_all = jnp.maximum(jnp.int32(1), rules.weapon_clip_size[a_wid_all])
            e_pos_all = state.unit_pos[enemy_ids]
            e_alive_all = state.unit_alive[enemy_ids]
            e_flats = e_pos_all[:, 0] * jnp.int32(self.width) + e_pos_all[:, 1]
            if state.core_vis_bits is not None and (self.static_fow is True or params.enable_fow):
                t_vbits = state.core_vis_bits[team]
                e_vis_all = jax.vmap(lambda ef: test_bit(t_vbits, ef))(e_flats)
            else:
                e_vis_all = state.visible[team][e_pos_all[:, 0], e_pos_all[:, 1]]
            if params.core_cpp_rules and state.core_spotted_turn is not None:
                # AIModule.cpp:3186, TileEngine.cpp:1456, SavedBattleGame.cpp:1573-1579:
                # any enemy seen by any unit on `team` during the current turn (turns_since_seen == 0) is targetable.
                _team_sp_bits = jnp.bitwise_or.reduce(
                    jnp.where(state.unit_team == team, state.core_spotted_turn, jnp.uint32(0)),
                    axis=0,
                )
                e_vis_all = e_vis_all | (((_team_sp_bits >> enemy_ids.astype(jnp.uint32)) & jnp.uint32(1)) != jnp.uint32(0))
            e_vis_alive = e_alive_all & e_vis_all

            he_max_r_sq = jnp.int32(GRENADE_MAX_RANGE * GRENADE_MAX_RANGE)
            if params.enable_throw_arc_block:
                he_r_f = get_max_throw_range(jnp.int32(30), weight=3)
                he_max_r_sq = jnp.floor(he_r_f * he_r_f).astype(jnp.int32)

            _dropped_6 = jnp.zeros((6,), dtype=jnp.bool_)
            dir_bits_8 = jnp.arange(8, dtype=jnp.int32)
            is_diag_8 = (dir_bits_8 & 1) == 1
            move_tu_8 = jnp.where(is_diag_8, jnp.int32(6), jnp.int32(4))

            if not use_tbl:
                t_flat = state.terrain.reshape(-1)
                wall_bits = pack_tile_bitmask(t_flat == TILE_FULL_WALL, self.geom.ray_bitmask.shape[-1]) if self.geom.use_table else None
                _s_dummy = state.smoke.reshape(-1)

            def _core_unit_mask(local_u):
                uid = ally_ids[local_u]
                alive = a_alive_all[local_u]
                pos = a_pos_all[local_u]
                facing = state.unit_facing[uid]
                tu = a_tu_all[local_u]
                max_tu = a_max_tu_all[local_u]
                kneeling = state.unit_kneeling[uid]
                wid = a_wid_all[local_u]

                # 0..7: 8-dir moves (O(1) precomputed walk_adj bitmask!)
                ny = pos[0] + DIR_DY
                nx = pos[1] + DIR_DX
                cy = jnp.clip(ny, 0, self.height - 1)
                cx = jnp.clip(nx, 0, self.width - 1)
                unocc = state.unit_grid[cy, cx] == -1
                if use_tbl:
                    wadj = state.core_walk_adj[pos[0], pos[1]].astype(jnp.int32)
                    walk_ok = (((wadj >> dir_bits_8) & jnp.int32(1)) != jnp.int32(0)) & unocc
                else:
                    in_b = (ny >= 0) & (ny < self.height) & (nx >= 0) & (nx < self.width)
                    walk_ok = in_b & (state.terrain[cy, cx] == TILE_OPEN) & unocc
                    if params.enable_diag_clip:
                        c1_blk = state.terrain[pos[0], cx] == TILE_FULL_WALL
                        c2_blk = state.terrain[cy, pos[1]] == TILE_FULL_WALL
                        walk_ok = walk_ok & ((~is_diag_8) | (~(c1_blk | c2_blk)))
                if params.enable_terrain_tu_costs and state.terrain_tu_cost is not None:
                    raw_m8 = state.terrain_tu_cost[cy, cx].astype(jnp.int32)
                    orth_m8 = jnp.where(raw_m8 <= jnp.int32(0), jnp.int32(4), raw_m8)
                    diag_m8 = (orth_m8 * jnp.int32(3)) // jnp.int32(2)
                    step_tu_8 = jnp.minimum(jnp.int32(100), jnp.where(is_diag_8, diag_m8, orth_m8))
                else:
                    step_tu_8 = move_tu_8
                if params.enable_free_walk_turn:
                    t_cost = step_tu_8
                else:
                    t_cost = jax.vmap(lambda d: turn_steps(facing, d))(dir_bits_8) + step_tu_8
                if params.enable_kneel_standup:
                    t_cost = t_cost + jnp.where(kneeling, jnp.int32(8), jnp.int32(0))
                moves = alive & walk_ok & (tu >= t_cost)
                # --- V4 HOOK doors begin ---
                if params.enable_core_doors:
                    from jaxcom.mechanics.core_doors import core_doors_move_mask_overlay
                    moves = core_doors_move_mask_overlay(
                        state, params, pos, facing, tu, alive, moves, self.height, self.width,
                        unocc=unocc, t_cost=t_cost,
                    )
                # --- V4 HOOK doors end ---

                # 8..9: Turn L/R
                can_turn = alive & (tu >= (1 if params.enable_free_walk_turn else 4))
                turns = jnp.array([can_turn, can_turn], dtype=jnp.bool_)

                # 10: Kneel (4 TU) / Stand (8 TU)
                kneel_cost = jnp.where(kneeling, jnp.int32(8), jnp.int32(4))
                # --- V4 HOOK kneel begin ---
                is_alien_non_kneeler = jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (state.unit_orig_team[uid] == 1)
                can_kneel = jnp.array(
                    [alive & (~state.unit_is_large[uid]) & (~is_alien_non_kneeler) & (tu >= kneel_cost)],
                    dtype=jnp.bool_,
                )
                # --- V4 HOOK kneel end ---

                # 11..11+3N-1: Snap, Aimed, Auto (O(1) bitset LOS + magazine ammo check!)
                snap_tu = get_action_tu_cost(max_tu, rules.weapon_tu_snap[wid])
                aimed_tu = get_action_tu_cost(max_tu, rules.weapon_tu_aimed[wid])
                auto_tu_pct = rules.weapon_tu_auto[wid]
                auto_tu = get_action_tu_cost(max_tu, auto_tu_pct)
                max_r_sq = a_mrsq_all[local_u]
                u_flat = pos[0] * jnp.int32(self.width) + pos[1]
                d2_all = jnp.sum((e_pos_all - pos[None, :]) ** 2, axis=-1)

                if use_tbl:
                    # --- V4 HOOK doors begin ---
                    if params.enable_core_doors and state.core_los_bits_closed is not None:
                        from jaxcom.mechanics.core_doors import has_los_core_doors
                        _dw_m = getattr(state, "core_door_west", None)
                        _dn_m = getattr(state, "core_door_north", None)
                        los_all = jax.vmap(lambda ef: has_los_core_doors(
                            state.core_los_bits, state.core_los_bits_closed, state.core_door_pos, state.core_door_closed, u_flat, ef, self.width,
                            door_w=_dw_m, door_n=_dn_m, terrain=state.terrain,
                        ))(e_flats)
                    else:
                        los_all = jax.vmap(lambda ef: has_los_bitset(state.core_los_bits, u_flat, ef))(e_flats)
                    # --- V4 HOOK doors end ---
                else:
                    if params.core_cpp_rules:
                        _max_d_f = jnp.sqrt(max_r_sq.astype(jnp.float32))
                        los_all = jax.vmap(
                            lambda ef: fast_has_los(
                                self.geom, t_flat, _s_dummy, u_flat, ef,
                                wall_bits=wall_bits, has_smoke=False,
                                max_dist=_max_d_f, ignore_view_limit=True,
                            )
                        )(e_flats)
                    else:
                        los_all = jax.vmap(
                            lambda ef: fast_has_los(self.geom, t_flat, _s_dummy, u_flat, ef, wall_bits=wall_bits, has_smoke=False)
                        )(e_flats)

                has_ammo = (a_ammo_all[local_u] > 0) if params.enable_reload else jnp.bool_(True)
                # --- V4 HOOK weapons begin ---
                if params.core_weapon_set != "classic" and params.enable_reload:
                    has_ammo = has_ammo | (rules.weapon_clip_size[wid] < 0)
                # --- V4 HOOK weapons end ---
                if params.core_cpp_rules:
                    has_ammo = a_has_wpn_all[local_u] & has_ammo
                    # core_los_bits/core_los_bits_closed are capped at MAX_VIEW_DISTANCE=20 (core_tables.py:266,314);
                    # beyond 20 tiles, use full-range LOF/unbounded LOS (RuleItem.cpp:179 maxRange=200).
                    if params.core_ballistics_v4:
                        shot_los_all = jnp.where(d2_all > jnp.int32(MAX_VIEW_DISTANCE_SQR), jnp.bool_(True), los_all)
                    elif use_tbl:
                        _long_los = jax.vmap(
                            lambda ep: has_los(state.terrain, state.smoke, pos, ep, ignore_view_limit=True)
                        )(e_pos_all)
                        shot_los_all = jnp.where(d2_all > jnp.int32(MAX_VIEW_DISTANCE_SQR), _long_los, los_all)
                    else:
                        shot_los_all = los_all
                    tgt_ok = alive & has_ammo & e_vis_alive & (d2_all <= max_r_sq) & shot_los_all
                else:
                    tgt_ok = alive & has_ammo & e_vis_alive & (d2_all <= max_r_sq) & los_all
                # --- V4 HOOK brutal begin ---
                snap_can_tu = (snap_tu > 0) & (tu >= snap_tu)
                aimed_can_tu = (aimed_tu > 0) & (tu >= aimed_tu)
                auto_can_tu = (auto_tu_pct > 0) & (tu >= auto_tu)
                if params.core_ballistics_v4 and (_row_of is not None):
                    _lof_cand_u = tgt_ok & (snap_can_tu | aimed_can_tu | auto_can_tu)
                    if params.core_cpp_rules and not _for_validity:
                        from jaxcom.mechanics.core_fire_v4 import core_lof_row_cpp
                        tgt_ok = tgt_ok & core_lof_row_cpp(state, uid, enemy_ids, cand_mask=_lof_cand_u)
                    else:
                        from jaxcom.mechanics.core_fire_v4 import core_lof_row_masked
                        tgt_ok = tgt_ok & core_lof_row_masked(state, uid, enemy_ids, _lof_cand_u, full_range=bool(params.core_cpp_rules))
                # --- V4 HOOK brutal end ---
                snap_ok = tgt_ok & snap_can_tu
                aimed_ok = tgt_ok & aimed_can_tu
                auto_ok = tgt_ok & auto_can_tu

                # 11+3N..11+4N-1: Throw HE Grenade (O(1) wall-blocked check via precomputed core_los_bits!)
                if params.enable_grenades:
                    throw_tu = get_grenade_tu_cost(max_tu, params)  # == throw-only TU unless enable_grenade_prime_tu
                    has_he = (state.unit_he_grenades[uid] > 0) & (tu >= throw_tu)
                    if params.enable_throw_arc_block:
                        he_ok = alive & has_he & e_vis_alive & los_all & (d2_all >= 4) & (d2_all <= he_max_r_sq)
                    else:
                        he_ok = alive & has_he & e_vis_alive & (d2_all >= 4) & (d2_all <= he_max_r_sq)
                    # --- V4 HOOK he begin ---
                    if params.core_exact_he:
                        from jaxcom.mechanics.core_he import core_he_mask as _v4_he_mask
                        he_ok = _v4_he_mask(
                            alive, has_he, e_vis_alive, los_all, d2_all, he_max_r_sq,
                            terrain=state.terrain, origin_pos=pos, target_pos=e_pos_all,
                            cpp_rules=bool(params.core_cpp_rules) and _for_validity, kneeling=state.unit_kneeling[uid],
                        )
                    # --- V4 HOOK he end ---
                else:
                    he_ok = jnp.zeros((n,), dtype=jnp.bool_)

                # 11+4N: Reload (magazine refill, costs CORE_RELOAD_TU = 15 TU)
                if params.enable_reload:
                    can_reload = jnp.array(
                        [alive & (a_ammo_all[local_u] < a_clip_all[local_u]) & (tu >= jnp.int32(CORE_RELOAD_TU))],
                        dtype=jnp.bool_,
                    )
                    # --- V4 HOOK weapons begin ---
                    if params.core_weapon_set != "classic":
                        can_reload = can_reload & (rules.weapon_clip_size[wid] > 0)
                    # --- V4 HOOK weapons end ---
                    if params.core_cpp_rules:
                        can_reload = can_reload & a_has_wpn_all[local_u]
                else:
                    can_reload = jnp.array([False], dtype=jnp.bool_)

                # --- V4 HOOK lighting begin ---
                if params.core_lighting_v4 and params.core_enable_flares:
                    from jaxcom.mechanics.core_lighting import core_flare_mask
                    _d6_u = _dropped_6.at[0].set(core_flare_mask(state, params, uid, alive, tu, max_tu))
                else:
                    _d6_u = _dropped_6
                # --- V4 HOOK lighting end ---
                # --- V4 HOOK doors begin ---
                if params.enable_core_doors:
                    from jaxcom.mechanics.core_doors import CORE_DOOR_TOGGLE_SLOT, core_door_toggle_mask
                    _d6_u = _d6_u.at[CORE_DOOR_TOGGLE_SLOT].set(
                        core_door_toggle_mask(state, pos, facing, tu, alive, self.height, self.width, uid=uid, params=params)
                    )
                # --- V4 HOOK doors end ---

                _parts = [moves, turns, can_kneel, snap_ok, aimed_ok, auto_ok, he_ok, can_reload, _d6_u]
                if self.enable_cpp_actions:  # STAY (BattlescapeGame.cpp:316: a unit with < 1 TU is not reselected)
                    _parts.append(jnp.array([bool(params.core_cpp_rules)], dtype=jnp.bool_) & alive & (tu >= jnp.int32(1)))
                return jnp.concatenate(_parts, axis=0)

            # --- V4 HOOK melee begin ---
            if params.core_melee:
                from jaxcom.mechanics.core_melee import wrap_mask as _v4_melee_mask
                _core_unit_mask = _v4_melee_mask(_core_unit_mask, state, params, ally_ids, enemy_ids, n)
            # --- V4 HOOK melee end ---
            # --- V4 HOOK stamina begin ---
            if params.core_stamina:
                from jaxcom.mechanics.core_stamina import wrap_mask as _v4_stamina_mask
                _core_unit_mask = _v4_stamina_mask(_core_unit_mask, state, params, ally_ids, move_tu_8)
            # --- V4 HOOK stamina end ---
            # --- V4 HOOK medikit begin ---
            if params.core_medikit:
                from jaxcom.mechanics.core_medikit import wrap_mask as _v4_medikit_mask
                _core_unit_mask = _v4_medikit_mask(_core_unit_mask, state, params, ally_ids, n)
            # --- V4 HOOK medikit end ---
            # --- V4 HOOK prox begin ---
            if params.core_prox:
                from jaxcom.mechanics.core_prox import wrap_mask as _v4_prox_mask
                _core_unit_mask = _v4_prox_mask(_core_unit_mask, state, params, ally_ids, n)
            # --- V4 HOOK prox end ---
            if _row_of is not None:
                return _core_unit_mask(jnp.asarray(_row_of, dtype=jnp.int32))
            per_unit = jax.vmap(_core_unit_mask)(jnp.arange(n, dtype=jnp.int32))
            # Game-level batch-compacted 3D LOF check ONLY for candidate (ally, enemy) shooting pairs
            if params.core_ballistics_v4:
                _s_sl = per_unit[:, 11 : 11 + n]
                _a_sl = per_unit[:, 11 + n : 11 + 2 * n]
                _u_sl = per_unit[:, 11 + 2 * n : 11 + 3 * n]
                _lof_cand_mat = _s_sl | _a_sl | _u_sl
                if params.core_cpp_rules and not _for_validity:
                    from jaxcom.mechanics.core_fire_v4 import core_lof_matrix_cpp
                    _lof_ok = core_lof_matrix_cpp(state, ally_ids, enemy_ids, _lof_cand_mat)
                else:
                    from jaxcom.mechanics.core_fire_v4 import core_lof_matrix
                    _lof_ok = core_lof_matrix(state, ally_ids, enemy_ids, _lof_cand_mat, full_range=bool(params.core_cpp_rules))
                per_unit = (
                    per_unit.at[:, 11 : 11 + n].set(_s_sl & _lof_ok)
                    .at[:, 11 + n : 11 + 2 * n].set(_a_sl & _lof_ok)
                    .at[:, 11 + 2 * n : 11 + 3 * n].set(_u_sl & _lof_ok)
                )
            # --- V4 HOOK morale begin ---
            if params.core_exact_morale:
                from jaxcom.mechanics import core_morale as _v4_mor
                return _v4_mor.force_mask(state, jnp.concatenate([per_unit.reshape(-1), jnp.array([True], dtype=jnp.bool_)]), n, self.actions_per_unit)
            # --- V4 HOOK morale end ---
            return jnp.concatenate([per_unit.reshape(-1), jnp.array([True], dtype=jnp.bool_)], axis=0)

        dyn_slots = params.enable_exact_mind_control or params.enable_exact_zombification
        rules = params.rules
        vis_team = state.visible[team]
        _team_sp_bits_fb = (
            jnp.bitwise_or.reduce(
                jnp.where(state.unit_team == team, state.core_spotted_turn, jnp.uint32(0)),
                axis=0,
            )
            if (params.core_cpp_rules and state.core_spotted_turn is not None)
            else None
        )
        # Hoist flat maps, uint32 wall_bits, passable words & has_smoke ONCE outside nested unit x enemy vmaps
        t_flat = state.terrain.reshape(-1)
        s_flat = state.smoke.reshape(-1)
        wall_bits = pack_tile_bitmask((t_flat == TILE_FULL_WALL) | (t_flat == TILE_DOOR_CLOSED), self.geom.ray_bitmask.shape[-1]) if self.geom.use_table else None
        map_has_smoke = jnp.any(s_flat > 0)
        if edge_code_override is not None:
            ec2_m = edge_code_override
        else:
            ec2_m = EW.state_code(state) if (params.enable_edge_walls and state.edge_w is not None) else None
        ec_flat_m = ec2_m.reshape(-1) if ec2_m is not None else None
        blaster_pw = pack_passable_words(state.terrain) if params.enable_blaster_waypoints else None

        from jaxcom.mechanics.pallas_mask_rays import pallas_mask_rays_enabled, mask_rays_pallas
        _use_pallas_mr = pallas_mask_rays_enabled(
            self.geom.use_table, bool(params.enable_multi_storey and state.terrain_3d is not None)
        )
        if _use_pallas_mr:
            _a_pos = state.unit_pos[ally_ids]
            _a_tok = (state.unit_team[ally_ids] == team) if dyn_slots else jnp.ones((n,), dtype=jnp.bool_)
            _a_al = state.unit_alive[ally_ids] & _a_tok & (~state.unit_panicked[ally_ids]) & (~state.done)
            if params.enable_exact_throw_facing_and_blast_cleanup:
                _a_wid_r = state.unit_weapon_id[ally_ids]
                _a_hw = _a_wid_r >= 0
                _a_wid = jnp.maximum(jnp.int32(0), _a_wid_r)
                _a_hammo = _a_hw & ((rules.weapon_clip_size[_a_wid] < 0) | (state.unit_ammo[ally_ids] > 0))
            else:
                _a_wid = state.unit_weapon_id[ally_ids]
                _a_hammo = (rules.weapon_clip_size[_a_wid] < 0) | (state.unit_ammo[ally_ids] > 0)
            _a_mrsq = rules.weapon_max_range[_a_wid] ** 2
            _a_thr_tu = get_action_tu_cost(state.unit_max_tu[ally_ids], jnp.int32(GRENADE_THROW_TU_PCT))
            _a_has_he = jnp.asarray(params.enable_grenades, dtype=jnp.bool_) & (state.unit_he_grenades[ally_ids] > 0) & (state.unit_tu[ally_ids] >= _a_thr_tu)
            _a_fac = state.unit_facing[ally_ids]
            _a_py = jnp.clip(_a_pos[:, 0] + DIR_DY[_a_fac] * 2, 0, self.height - 1)
            _a_px = jnp.clip(_a_pos[:, 1] + DIR_DX[_a_fac] * 2, 0, self.width - 1)
            _a_prox_base = (state.terrain[_a_py, _a_px] == TILE_OPEN) & (state.prox_mine[_a_py, _a_px] < 0) & (state.unit_grid[_a_py, _a_px] < 0)
            _a_has_prox = jnp.asarray(params.enable_proximity_mines, dtype=jnp.bool_) & (state.unit_prox_mines[ally_ids] > 0) & _a_prox_base
            if params.enable_throw_arc_block:
                _a_str_he = get_effective_alien_strength(state.unit_species[ally_ids], state.unit_orig_team[ally_ids], params)
                _a_str_px = _a_str_he if params.enable_exact_xcom1_rules_and_cqc else rules.species_strength[state.unit_species[ally_ids]]
                _a_he_mr = get_max_throw_range(_a_str_he, weight=3)
                _a_px_mr = get_max_throw_range(_a_str_px, weight=3)
            else:
                _a_he_mr = jnp.zeros((n,), dtype=jnp.float32)
                _a_px_mr = jnp.zeros((n,), dtype=jnp.float32)
            _e_pos = state.unit_pos[enemy_ids]
            _e_al = state.unit_alive[enemy_ids] & ((state.unit_team[enemy_ids] != team) if dyn_slots else jnp.ones((n,), dtype=jnp.bool_))
            _e_lrg = state.unit_is_large[enemy_ids]
            _e_vis_he = any_footprint_tile(vis_team, _e_pos, _e_lrg) if params.enable_large_unit_footprint else vis_team[_e_pos[:, 0], _e_pos[:, 1]]
            if params.enable_free_fire:
                _e_vis_he = _e_vis_he | (state.last_seen_enemy[team, _e_pos[:, 0], _e_pos[:, 1]] > 0.05)
            _mr_los, _mr_he, _mr_prox = mask_rays_pallas(
                t_flat, s_flat, vis_team, state.last_seen_enemy[team], ec_flat_m, map_has_smoke,
                _a_pos, _a_al, _a_hammo, _a_mrsq, _a_has_he, _a_has_prox, _a_he_mr, _a_px_mr, _a_py, _a_px,
                _e_pos, _e_al, _e_lrg, _e_al & _e_vis_he,
                self.height, self.width,
                large_fp=bool(params.enable_large_unit_footprint),
                use_free_fire=bool(params.enable_free_fire),
                use_throw_arc=bool(params.enable_throw_arc_block),
            )

        from jaxcom.mechanics.pallas_move_mask import move_mask_pallas_enabled, move_mask_pallas
        _use_move_pallas = move_mask_pallas_enabled() and not (params.enable_multi_storey and state.terrain_3d is not None)
        if _use_move_pallas:
            _a_tok_mv = (state.unit_team[ally_ids] == team) if dyn_slots else jnp.ones((n,), dtype=jnp.bool_)
            _a_alive_mv = state.unit_alive[ally_ids] & _a_tok_mv & (~state.unit_panicked[ally_ids]) & (~state.done)
            _moves_all = move_mask_pallas(state, params, ally_ids, _a_alive_mv)
        else:
            _moves_all = None

        # Precompute hoisted side-level predicates to gate rare/expensive mask sub-blocks:
        # 1) 192 extra 2x2-footprint LOS rays (offsets 1..3) -> skipped unless an alive enemy is large
        # 2) 8x blaster_missile_reach BFS -> skipped unless an active ally holds a ready blaster & sees/knows an enemy
        # 3) 64x HE validate_throw_arc -> skipped unless an active ally has an HE grenade+TU & an enemy is known
        a_team_ok_all = (state.unit_team[ally_ids] == team) if dyn_slots else jnp.ones((n,), dtype=jnp.bool_)
        a_alive_all = state.unit_alive[ally_ids] & a_team_ok_all & (~state.unit_panicked[ally_ids]) & (~state.done)
        a_pos_all = state.unit_pos[ally_ids]
        a_tu_all = state.unit_tu[ally_ids]
        a_max_tu_all = state.unit_max_tu[ally_ids]
        if params.enable_exact_throw_facing_and_blast_cleanup:
            a_wid_raw_all = state.unit_weapon_id[ally_ids]
            a_has_wpn_all = a_wid_raw_all >= 0
            a_wid_all = jnp.maximum(jnp.int32(0), a_wid_raw_all)
            a_has_ammo_all = a_has_wpn_all & ((rules.weapon_clip_size[a_wid_all] < 0) | (state.unit_ammo[ally_ids] > 0))
        else:
            a_wid_all = state.unit_weapon_id[ally_ids]
            a_has_ammo_all = (rules.weapon_clip_size[a_wid_all] < 0) | (state.unit_ammo[ally_ids] > 0)
        e_pos_all = state.unit_pos[enemy_ids]
        e_alive_all = state.unit_alive[enemy_ids] & ((state.unit_team[enemy_ids] != team) if dyn_slots else jnp.ones((n,), dtype=jnp.bool_))
        e_lrg_all = state.unit_is_large[enemy_ids]

        # Hoisted extra 2x2-footprint LOS offsets (1..3): 0 rays when no alive enemy is 2x2 large!
        if params.enable_large_unit_footprint and not _use_pallas_mr:
            # (R5.26: the Pallas mask-ray kernel covers the 2x2 extra LOS rays itself)
            _lrg_offs3 = jnp.array([[0, 1], [1, 0], [1, 1]], dtype=jnp.int32)

            def _lrg_extra_for_u(local_u):
                pos_u = a_pos_all[local_u]
                uf = pos_u[0] * self.width + pos_u[1]
                max_r2_u = rules.weapon_max_range[a_wid_all[local_u]] ** 2

                def _per_e(local_e):
                    ep = e_pos_all[local_e]
                    el = e_lrg_all[local_e]

                    def _off_ok(k_o):
                        tp = jnp.array([
                            jnp.minimum(self.height - 1, ep[0] + _lrg_offs3[k_o, 0]),
                            jnp.minimum(self.width - 1, ep[1] + _lrg_offs3[k_o, 1]),
                        ], dtype=jnp.int32)
                        tv = vis_team[tp[0], tp[1]]
                        tf = tp[0] * self.width + tp[1]
                        td2 = jnp.sum((tp - pos_u) ** 2)
                        tlos = fast_has_los(self.geom, t_flat, s_flat, uf, tf, wall_bits=wall_bits, has_smoke=map_has_smoke, edge_code=ec_flat_m)
                        return tv & (td2 <= max_r2_u) & tlos & el

                    return jnp.any(jax.vmap(_off_ok)(jnp.arange(3, dtype=jnp.int32)))

                return jax.vmap(_per_e)(jnp.arange(n, dtype=jnp.int32))

            if _row_of is not None:
                _u_ro = jnp.asarray(_row_of, dtype=jnp.int32)
                any_large_enemy = jnp.any(e_alive_all & e_lrg_all) & a_alive_all[_u_ro] & a_has_ammo_all[_u_ro]
                large_extra_ok_row = gwhen(any_large_enemy, lambda _: _lrg_extra_for_u(_u_ro), jnp.zeros((n,), dtype=jnp.bool_))
                large_extra_ok_all = None
            else:
                any_large_enemy = jnp.any(e_alive_all & e_lrg_all) & jnp.any(a_alive_all & a_has_ammo_all)
                large_extra_ok_all = gwhen(
                    any_large_enemy,
                    lambda _: jax.vmap(_lrg_extra_for_u)(jnp.arange(n, dtype=jnp.int32)),
                    jnp.zeros((n, n), dtype=jnp.bool_),
                )
                large_extra_ok_row = None
        else:
            large_extra_ok_all = None
            large_extra_ok_row = None

        # Hoisted blaster reach BFS: 0 BFSes when no ally holds a ready blaster (or no enemy is known),
        # and loops ONLY over the blaster-armed allies (typically 1 instead of 8; single-unit when _row_of is set)!
        if params.enable_blaster_waypoints:
            tu_aimed_tbl_h = rules.weapon_tu_aimed_exact if params.enable_exact_xcom1_rules_and_cqc else rules.weapon_tu_aimed
            a_aimed_tu_all = get_action_tu_cost(a_max_tu_all, tu_aimed_tbl_h[a_wid_all])
            a_is_blaster_all = (a_wid_all == WEAPON_BLASTER_LAUNCHER) | (a_wid_all == WEAPON_HWP_FUSION)
            a_need_blaster = a_alive_all & a_is_blaster_all & a_has_ammo_all & (a_aimed_tu_all > 0) & (a_tu_all >= a_aimed_tu_all)
            e_known_all = vis_team[e_pos_all[:, 0], e_pos_all[:, 1]] | (state.last_seen_enemy[team, e_pos_all[:, 0], e_pos_all[:, 1]] > 0.05)
            e_blaster_cand = e_alive_all & e_known_all
            if _row_of is not None:
                _u_ro = jnp.asarray(_row_of, dtype=jnp.int32)
                any_blaster_cand = a_need_blaster[_u_ro] & jnp.any(e_blaster_cand)

                def _compute_blaster_row(_):
                    rmap = blaster_missile_reach(state.terrain, a_pos_all[_u_ro], iters=20)
                    return e_blaster_cand & rmap[e_pos_all[:, 0], e_pos_all[:, 1]]

                blaster_tgt_ok_row = gwhen(any_blaster_cand, _compute_blaster_row, jnp.zeros((n,), dtype=jnp.bool_))
                blaster_tgt_ok_all = None
            else:
                any_blaster_cand = jnp.any(a_need_blaster) & jnp.any(e_blaster_cand)

                def _compute_blaster_tgt(_):
                    n_b = jnp.sum(a_need_blaster.astype(jnp.int32))
                    b_idx = jnp.nonzero(a_need_blaster, size=n, fill_value=0)[0].astype(jnp.int32)

                    def _bbody(carry):
                        k, out = carry
                        lu = b_idx[k]
                        rmap = blaster_missile_reach(state.terrain, a_pos_all[lu], iters=20)
                        row = e_blaster_cand & rmap[e_pos_all[:, 0], e_pos_all[:, 1]]
                        out = jnp.where((k < n_b) & (jnp.arange(n, dtype=jnp.int32)[:, None] == lu), row[None, :], out)
                        return k + jnp.int32(1), out

                    _, out_b = jax.lax.while_loop(lambda c: c[0] < n_b, _bbody, (jnp.int32(0), jnp.zeros((n, n), dtype=jnp.bool_)))
                    return out_b

                blaster_tgt_ok_all = gwhen(any_blaster_cand, _compute_blaster_tgt, jnp.zeros((n, n), dtype=jnp.bool_))
                blaster_tgt_ok_row = None
        else:
            blaster_tgt_ok_all = None
            blaster_tgt_ok_row = None

        # Hoisted HE grenade throw-arc check: 0 raymarches when no ally can throw HE or no enemy is visible/known!
        if params.enable_throw_arc_block and not _use_pallas_mr:
            # (R5.26: the Pallas mask-ray kernel computes the HE throw arcs itself)
            a_throw_tu_all = get_action_tu_cost(a_max_tu_all, jnp.int32(GRENADE_THROW_TU_PCT))
            a_gren_tu_all = get_grenade_tu_cost(a_max_tu_all, params)
            a_he_tu_min = (
                jnp.where(state.unit_primed_grenade[ally_ids] >= 0, a_throw_tu_all, a_gren_tu_all)
                if ((params.enable_carry_and_unload or params.enable_grenade_throwback or params.enable_static_lamps_and_oxce_hand_detonation) and state.unit_primed_grenade is not None)
                else a_gren_tu_all
            )
            a_he_rough = params.enable_grenades & a_alive_all & (state.unit_he_grenades[ally_ids] > 0) & (a_tu_all >= a_he_tu_min)
            if params.enable_large_unit_footprint:
                e_vis_he_all = any_footprint_tile(vis_team, e_pos_all, e_lrg_all)
            else:
                e_vis_he_all = vis_team[e_pos_all[:, 0], e_pos_all[:, 1]]
            if params.enable_free_fire:
                e_vis_he_all = e_vis_he_all | (state.last_seen_enemy[team, e_pos_all[:, 0], e_pos_all[:, 1]] > 0.05)
            e_he_cand = e_alive_all & e_vis_he_all

            def _he_arc_for_u(local_u):
                uid_u = ally_ids[local_u]
                pos_u = a_pos_all[local_u]
                u_str_u = get_effective_alien_strength(state.unit_species[uid_u], state.unit_orig_team[uid_u], params)

                def _per_e(local_e):
                    ep = e_pos_all[local_e]
                    d2_e = jnp.sum((ep - pos_u) ** 2)
                    arc_ok_e = validate_throw_arc(state.terrain, pos_u, ep, u_str_u, weight=3)
                    return e_he_cand[local_e] & arc_ok_e & (d2_e >= 4)

                return jax.vmap(_per_e)(jnp.arange(n, dtype=jnp.int32))

            if _row_of is not None:
                _u_ro = jnp.asarray(_row_of, dtype=jnp.int32)
                any_he_arc_cand = a_he_rough[_u_ro] & jnp.any(e_he_cand)
                he_arc_ok_row = gwhen(any_he_arc_cand, lambda _: _he_arc_for_u(_u_ro), jnp.zeros((n,), dtype=jnp.bool_))
                he_arc_ok_all = None
            else:
                any_he_arc_cand = jnp.any(a_he_rough) & jnp.any(e_he_cand)
                he_arc_ok_all = gwhen(
                    any_he_arc_cand,
                    lambda _: jax.vmap(_he_arc_for_u)(jnp.arange(n, dtype=jnp.int32)),
                    jnp.zeros((n, n), dtype=jnp.bool_),
                )
                he_arc_ok_row = None
        else:
            he_arc_ok_all = None
            he_arc_ok_row = None

        def _unit_mask(local_u):
            uid = ally_ids[local_u]
            team_ok = (state.unit_team[uid] == team) if dyn_slots else jnp.bool_(True)
            alive = state.unit_alive[uid] & team_ok & (~state.unit_panicked[uid]) & (~state.done)
            pos = state.unit_pos[uid]
            facing = state.unit_facing[uid]
            tu = state.unit_tu[uid]
            max_tu = state.unit_max_tu[uid]
            kneeling = state.unit_kneeling[uid]
            if params.enable_exact_throw_facing_and_blast_cleanup:
                wid_raw = state.unit_weapon_id[uid]
                has_wpn = wid_raw >= 0
                wid = jnp.maximum(jnp.int32(0), wid_raw)
                ammo = state.unit_ammo[uid]
                has_ammo = has_wpn & ((rules.weapon_clip_size[wid] < 0) | (ammo > 0))
            else:
                has_wpn = jnp.bool_(True)
                wid = state.unit_weapon_id[uid]
                ammo = state.unit_ammo[uid]
                has_ammo = (rules.weapon_clip_size[wid] < 0) | (ammo > 0)

            # 0..7: 8-dir atomic moves (turn + walk TU + stamina EU) OR open adjacent closed door!
            energy = state.unit_energy[uid]

            def _can_move(d):
                if params.enable_multi_storey and state.terrain_3d is not None:
                    # True 3D multi-storey move legality (4-part edge walls, upper floors, flying over walls in TILE_AIR)
                    geom_ok = can_move_horizontal_3d(state, params, uid, d)
                    ny_3 = jnp.clip(pos[0] + DIR_DY[d], 0, self.height - 1)
                    nx_3 = jnp.clip(pos[1] + DIR_DX[d], 0, self.width - 1)
                    is_closed_door_3 = params.enable_doors & (state.terrain_3d[state.unit_z[uid], ny_3, nx_3] == TILE_DOOR_CLOSED)
                    move_tu_3 = jnp.where(is_closed_door_3, jnp.int32(4), jnp.where((d % 2) == 1, jnp.int32(6), jnp.int32(4)))
                    cost_3 = move_tu_3 if params.enable_free_walk_turn else (turn_steps(facing, d) + move_tu_3)
                    if params.enable_kneel_standup:
                        cost_3 = cost_3 + jnp.where(kneeling & (~is_closed_door_3), jnp.int32(8), jnp.int32(0))
                    eu_cost_3 = jnp.where(params.enable_stamina & (~is_closed_door_3), move_tu_3 // 2, jnp.int32(0))
                    return alive & geom_ok & (tu >= cost_3) & ((~jnp.asarray(params.enable_stamina, dtype=jnp.bool_)) | (energy >= eu_cost_3))
                ny = pos[0] + DIR_DY[d]
                nx = pos[1] + DIR_DX[d]
                in_b = (ny >= 0) & (ny < self.height) & (nx >= 0) & (nx < self.width)
                cy = jnp.clip(ny, 0, self.height - 1)
                cx = jnp.clip(nx, 0, self.width - 1)
                is_closed_door = params.enable_doors & (state.terrain[cy, cx] == TILE_DOOR_CLOSED)
                if params.enable_door_types:
                    # OpenXcom Tile.cpp:344: 2x2 large units cannot open hinged (non-UFO) doors.
                    is_ufo_door = state.door_orig_mask[cy, cx]
                    can_open_door = is_closed_door & (~(state.unit_is_large[uid] & (~is_ufo_door)))
                else:
                    can_open_door = is_closed_door
                # Stage 5: True 2x2 footprint clearance (HWP Tanks/Cyberdiscs/Sectopods cannot squeeze through 1-tile doors/corridors!)
                ny1 = jnp.clip(cy + 1, 0, self.height - 1)
                nx1 = jnp.clip(cx + 1, 0, self.width - 1)
                clear_2x2 = (
                    (cy + 1 < self.height)
                    & (cx + 1 < self.width)
                    & (state.terrain[cy, cx] == TILE_OPEN)
                    & (state.terrain[cy, nx1] != TILE_FULL_WALL)
                    & (state.terrain[ny1, cx] != TILE_FULL_WALL)
                    & (state.terrain[ny1, nx1] != TILE_FULL_WALL)
                    & (state.terrain[cy, nx1] != TILE_DOOR_CLOSED)
                    & (state.terrain[ny1, cx] != TILE_DOOR_CLOSED)
                    & (state.terrain[ny1, nx1] != TILE_DOOR_CLOSED)
                )
                if params.enable_large_unit_footprint:
                    # OpenXcom SavedBattleGame.cpp:1584-1638: all 4 tiles of a 2x2 unit must be open and not occupied by another unit
                    g00 = state.unit_grid[cy, cx]
                    g01 = state.unit_grid[cy, nx1]
                    g10 = state.unit_grid[ny1, cx]
                    g11 = state.unit_grid[ny1, nx1]
                    uid_i8 = uid.astype(jnp.int8)
                    occ_ok_2x2 = (
                        ((g00 == -1) | (g00 == uid_i8))
                        & ((g01 == -1) | (g01 == uid_i8))
                        & ((g10 == -1) | (g10 == uid_i8))
                        & ((g11 == -1) | (g11 == uid_i8))
                    )
                    terr_ok_2x2 = (
                        (cy + 1 < self.height)
                        & (cx + 1 < self.width)
                        & (state.terrain[cy, cx] == TILE_OPEN)
                        & (state.terrain[cy, nx1] == TILE_OPEN)
                        & (state.terrain[ny1, cx] == TILE_OPEN)
                        & (state.terrain[ny1, nx1] == TILE_OPEN)
                    )
                    walk_small = ((state.terrain[cy, cx] == TILE_OPEN) & (g00 == -1)) | can_open_door
                    walk_large = (terr_ok_2x2 & occ_ok_2x2) | can_open_door
                    walkable = jnp.where(state.unit_is_large[uid], walk_large, walk_small)
                else:
                    large_ok = (~(jnp.asarray(params.enable_true_2x2_footprint, dtype=jnp.bool_) & state.unit_is_large[uid])) | clear_2x2 | can_open_door
                    walkable = (((state.terrain[cy, cx] == TILE_OPEN) & (state.unit_grid[cy, cx] == -1)) | can_open_door) & large_ok
                if params.enable_diag_clip:
                    # OpenXcom Pathfinding.cpp:766-807 (isBlocked corner rule):
                    # Diagonal step is blocked if either orthogonal corner tile is a solid wall or closed door.
                    t_c1 = state.terrain[pos[0], cx]
                    t_c2 = state.terrain[cy, pos[1]]
                    c1_block = (t_c1 == TILE_FULL_WALL) | (t_c1 == TILE_DOOR_CLOSED)
                    c2_block = (t_c2 == TILE_FULL_WALL) | (t_c2 == TILE_DOOR_CLOSED)
                    diag_ok = ((d % 2) == 0) | (~(c1_block | c2_block))
                    walkable = walkable & diag_ok
                # Stage 4/5: +2 TU climb cost when stepping up onto elevated balcony/rooftop (flying units ignore climb!)
                climb_tu = jnp.where(
                    jnp.asarray(params.enable_elevation, dtype=jnp.bool_) & (~is_closed_door) & (~state.unit_is_flying[uid])
                    & (state.terrain_elev[cy, cx] > state.terrain_elev[pos[0], pos[1]]),
                    jnp.int32(2),
                    jnp.int32(0),
                )
                if params.enable_terrain_tu_costs and state.terrain_tu_cost is not None:
                    # Pathfinding.cpp:258-559: ground units pay tile TUWalk (rubble=6 orth / 9 diag); flying units pay flat 4/6 TUFly!
                    tile_orth = jnp.where(
                        state.unit_is_flying[uid],
                        jnp.int32(4),
                        jnp.maximum(jnp.int32(4), state.terrain_tu_cost[cy, cx].astype(jnp.int32)),
                    )
                    step_tu = jnp.where((d % 2) == 1, (tile_orth * 3) // 2, tile_orth)
                    move_tu = jnp.where(is_closed_door, jnp.int32(4), step_tu + climb_tu)
                else:
                    move_tu = jnp.where(is_closed_door, jnp.int32(4), jnp.where((d % 2) == 1, jnp.int32(6), jnp.int32(4)) + climb_tu)
                eu_cost = jnp.where(is_closed_door, jnp.int32(0), move_tu // 2)
                if params.enable_free_walk_turn:
                    # OpenXcom UnitWalkBState.cpp:340-348: turning during walking costs 0 TU.
                    t_cost = move_tu
                else:
                    t_cost = turn_steps(facing, d) + move_tu
                if params.enable_kneel_standup:
                    # OpenXcom UnitWalkBState.cpp:85-101 & BattlescapeGame.cpp:331:
                    # Walking while kneeling forces an 8-TU stand-up (0 EU) first.
                    t_cost = t_cost + jnp.where(kneeling & (~is_closed_door), jnp.int32(8), jnp.int32(0))
                has_eu = jnp.logical_not(jnp.asarray(params.enable_stamina, dtype=jnp.bool_)) | (energy >= eu_cost)
                if ec2_m is not None:
                    e_blk, e_wallc, e_ufo, e_ufo_tu, _, _, _, _ = self._edge_move_info(state, params, ec2_m, uid, pos, d)
                    # getTUCost: wall cost is added after the diagonal x1.5 (Pathfinding.cpp:470-478); energy = tu / 2
                    t_cost_e = t_cost + jnp.where(is_closed_door, jnp.int32(0), e_wallc)
                    eu_e = jnp.where(is_closed_door, jnp.int32(0), (move_tu + e_wallc) // 2)
                    has_eu_e = jnp.logical_not(jnp.asarray(params.enable_stamina, dtype=jnp.bool_)) | (energy >= eu_e)
                    walk_ok = alive & in_b & walkable & (is_closed_door | (~e_blk)) & (tu >= t_cost_e) & has_eu_e
                    ufo_cost = e_ufo_tu if params.enable_free_walk_turn else (turn_steps(facing, d) + e_ufo_tu)
                    return jnp.where(e_ufo & (~is_closed_door), alive & (tu >= ufo_cost), walk_ok)
                return alive & in_b & walkable & (tu >= t_cost) & has_eu

            if _moves_all is not None:
                moves = _moves_all[local_u]
            else:
                moves = jax.vmap(_can_move)(jnp.arange(8, dtype=jnp.int32))

            # 8, 9: Turn L / Turn R (1 TU cost; base requires tu >= 4, OpenXcom UnitTurnBState.cpp:100 requires tu >= 1)
            can_turn = alive & (tu >= (1 if params.enable_free_walk_turn else 4))
            turns = jnp.array([can_turn, can_turn], dtype=jnp.bool_)

            # 10: Kneel (4 TU) / Stand (8 TU) — Exact OpenXcom BattlescapeGame.cpp#L332:
            # Only humanoid soldiers can kneel (2x2 Tanks/Cyberdiscs & Sectoids cannot kneel!).
            kneel_cost = jnp.where(kneeling, jnp.int32(8), jnp.int32(4))
            is_alien_non_kneeler = jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (state.unit_orig_team[uid] == 1)
            can_kneel = jnp.array(
                [alive & (~state.unit_is_large[uid]) & (~is_alien_non_kneeler) & (tu >= kneel_cost)],
                dtype=jnp.bool_,
            )

            # 11..11+3N-1: Snap, Aimed, Auto at each enemy slot
            tu_snap_tbl = rules.weapon_tu_snap_exact if params.enable_exact_xcom1_rules_and_cqc else rules.weapon_tu_snap
            tu_aimed_tbl = rules.weapon_tu_aimed_exact if params.enable_exact_xcom1_rules_and_cqc else rules.weapon_tu_aimed
            snap_tu = get_action_tu_cost(max_tu, tu_snap_tbl[wid])
            aimed_tu = get_action_tu_cost(max_tu, tu_aimed_tbl[wid])
            auto_tu_pct = rules.weapon_tu_auto[wid]
            auto_tu = get_action_tu_cost(max_tu, auto_tu_pct)
            if params.core_cpp_rules and params.core_weapon_set != "classic":
                from jaxcom.mechanics.core_weapons import XCOM1_CPP_WPN_MAX_RANGE, XCOM1_NUM_WEAPONS
                max_r_sq = jnp.where(
                    wid < jnp.int32(XCOM1_NUM_WEAPONS),
                    jnp.maximum(rules.weapon_max_range[wid], jnp.int32(XCOM1_CPP_WPN_MAX_RANGE)),
                    rules.weapon_max_range[wid],
                ) ** 2
            else:
                max_r_sq = rules.weapon_max_range[wid] ** 2

            u_flat = pos[0] * self.width + pos[1]

            def _enemy_targetable(local_e):
                eid = enemy_ids[local_e]
                epos = state.unit_pos[eid]
                e_alive = state.unit_alive[eid] & ((state.unit_team[eid] != team) if dyn_slots else jnp.bool_(True))
                if params.enable_hwp_turret:
                    # OpenXcom TileEngine.cpp:2599 (NO_LINE_OF_FIRE): prevent direct fire when an alive unit
                    # occupies the immediately adjacent tile directly along the firing line (except arcing/blaster)!
                    cheb_lof = jnp.maximum(jnp.abs(epos[0] - pos[0]), jnp.abs(epos[1] - pos[1]))
                    adj_y = jnp.clip(pos[0] + jnp.sign(epos[0] - pos[0]), 0, self.height - 1)
                    adj_x = jnp.clip(pos[1] + jnp.sign(epos[1] - pos[1]), 0, self.width - 1)
                    adj_u = state.unit_grid[adj_y, adj_x].astype(jnp.int32)
                    adj_blocked = (
                        (~rules.weapon_arcing[wid])
                        & (cheb_lof >= 2)
                        & (adj_u >= 0)
                        & (adj_u != uid)
                        & (adj_u != eid)
                        & state.unit_alive[jnp.maximum(0, adj_u)]
                    )
                    no_lof_ok = ~adj_blocked
                else:
                    no_lof_ok = jnp.bool_(True)
                if _use_pallas_mr:
                    return alive & e_alive & has_ammo & no_lof_ok & _mr_los[local_u, local_e]
                if params.enable_large_unit_footprint:
                    # OpenXcom TileEngine.cpp:312-337: 2x2 target is visible/targetable if ANY of its 4 tiles is visible,
                    # in range, and has LOS. Base tile (0,0) + blind-fire share ONE fast_has_los_pair raymarch;
                    # offsets (0,1),(1,0),(1,1) are hoisted & gated on any_large_enemy (0 extra rays when no 2x2 enemy).
                    e_flat0 = epos[0] * self.width + epos[1]
                    d2_0 = jnp.sum((epos - pos) ** 2)
                    tv0 = vis_team[epos[0], epos[1]]
                    _lrg_ex_e = large_extra_ok_row[local_e] if large_extra_ok_row is not None else large_extra_ok_all[local_u, local_e]
                    if params.enable_free_fire:
                        tlos0, los_ns_lg = fast_has_los_pair(
                            self.geom, t_flat, s_flat, u_flat, e_flat0,
                            wall_bits=wall_bits, has_smoke=map_has_smoke, edge_code=ec_flat_m,
                        )
                        e_blind_lg = state.last_seen_enemy[team, epos[0], epos[1]] > 0.05
                        any_ok = (tv0 & (d2_0 <= max_r_sq) & tlos0) | _lrg_ex_e | ((d2_0 <= max_r_sq) & e_blind_lg & los_ns_lg)
                    else:
                        tlos0 = fast_has_los(self.geom, t_flat, s_flat, u_flat, e_flat0, wall_bits=wall_bits, has_smoke=map_has_smoke, edge_code=ec_flat_m)
                        any_ok = (tv0 & (d2_0 <= max_r_sq) & tlos0) | _lrg_ex_e
                    return alive & e_alive & has_ammo & no_lof_ok & any_ok
                e_vis = (
                    state.visible_3d[team, state.unit_z[eid], epos[0], epos[1]]
                    if (params.enable_multi_storey and state.visible_3d is not None)
                    else vis_team[epos[0], epos[1]]
                )
                if _team_sp_bits_fb is not None:
                    e_vis = e_vis | (((_team_sp_bits_fb >> eid.astype(jnp.uint32)) & jnp.uint32(1)) != jnp.uint32(0))
                e_flat = epos[0] * self.width + epos[1]
                d2 = jnp.sum((epos - pos) ** 2)
                if params.enable_multi_storey and state.terrain_3d is not None:
                    los = has_los_3d(
                        state.terrain_3d, state.floor_mask_3d, state.edge_walls_3d, state.smoke_3d,
                        state.unit_z[uid], pos[0], pos[1], state.unit_z[eid], epos[0], epos[1],
                    )
                    if params.enable_free_fire:
                        e_blind = state.last_seen_enemy[team, epos[0], epos[1]] > 0.05
                        los_no_smoke = fast_has_los(self.geom, t_flat, jnp.zeros_like(s_flat), u_flat, e_flat, wall_bits=wall_bits, has_smoke=jnp.bool_(False), edge_code=ec_flat_m)
                        return alive & e_alive & has_ammo & no_lof_ok & (d2 <= max_r_sq) & ((e_vis & los) | (e_blind & los_no_smoke))
                    return alive & e_alive & e_vis & has_ammo & no_lof_ok & (d2 <= max_r_sq) & los
                if params.enable_free_fire:
                    # OpenXcom TileEngine.cpp:643-804: blind-fire into smoke/darkness at last_seen_enemy (single raymarch!)
                    e_blind = state.last_seen_enemy[team, epos[0], epos[1]] > 0.05
                    los, los_no_smoke = fast_has_los_pair(
                        self.geom, t_flat, s_flat, u_flat, e_flat,
                        wall_bits=wall_bits, has_smoke=map_has_smoke, edge_code=ec_flat_m,
                        max_dist=(jnp.sqrt(max_r_sq.astype(jnp.float32)) if params.core_cpp_rules else None),
                        ignore_view_limit=bool(params.core_cpp_rules),
                    )
                    return alive & e_alive & has_ammo & no_lof_ok & (d2 <= max_r_sq) & ((e_vis & los) | (e_blind & los_no_smoke))
                los = fast_has_los(
                    self.geom, t_flat, s_flat, u_flat, e_flat,
                    wall_bits=wall_bits, has_smoke=map_has_smoke, edge_code=ec_flat_m,
                    max_dist=(jnp.sqrt(max_r_sq.astype(jnp.float32)) if params.core_cpp_rules else None),
                    ignore_view_limit=bool(params.core_cpp_rules),
                )
                return alive & e_alive & e_vis & has_ammo & no_lof_ok & (d2 <= max_r_sq) & los

            tgt_ok = jax.vmap(_enemy_targetable)(jnp.arange(n, dtype=jnp.int32))
            snap_ok = tgt_ok & (snap_tu > 0) & (tu >= snap_tu)
            if params.enable_blaster_waypoints:
                _bl_row = blaster_tgt_ok_row if blaster_tgt_ok_row is not None else blaster_tgt_ok_all[local_u]
                aimed_ok = (tgt_ok | _bl_row) & (aimed_tu > 0) & (tu >= aimed_tu)
            else:
                aimed_ok = tgt_ok & (aimed_tu > 0) & (tu >= aimed_tu)
            auto_ok = tgt_ok & (auto_tu_pct > 0) & (tu >= auto_tu)

            # 11+3N .. 11+4N-1: Throw HE Grenade at enemy slot (within range <= 8, visible!)
            throw_tu = get_action_tu_cost(max_tu, jnp.int32(GRENADE_THROW_TU_PCT))
            grenade_tu = get_grenade_tu_cost(max_tu, params)
            he_tu_req = (
                jnp.where(state.unit_primed_grenade[uid] >= 0, throw_tu, grenade_tu)
                if ((params.enable_carry_and_unload or params.enable_grenade_throwback or params.enable_static_lamps_and_oxce_hand_detonation) and state.unit_primed_grenade is not None)
                else grenade_tu
            )
            inv_on = params.enable_full_inventory and state.unit_inv_slot is not None
            if inv_on:
                # inventories.rul: + TU to bring the item from its section into the left hand (0 if already there)
                belt_in = bool(params.enable_oxce_rf_threshold_and_killer_reveal)
                pre_pr = (state.unit_primed_grenade[uid] >= 0) if state.unit_primed_grenade is not None else jnp.bool_(False)
                ex_he, ex_smoke, ex_flare, ex_med, ex_prox, ex_swap, ex_rel, ex_pick = all_action_extra_tu(
                    state, uid, belt_in, pre_pr, params.inventory_ai_teams, SWAP_WEAPON_TU_COST)
            else:
                ex_he = ex_smoke = ex_flare = ex_prox = ex_med = ex_rel = ex_swap = ex_pick = jnp.int32(0)
            has_he = params.enable_grenades & (state.unit_he_grenades[uid] > 0) & (tu >= he_tu_req + ex_he)
            has_smoke = params.enable_grenades & (state.unit_smoke_grenades[uid] > 0) & (tu >= grenade_tu + ex_smoke)

            if params.enable_throw_arc_block and _use_pallas_mr:
                # R5.26: HE throw arcs from the Pallas mask-ray kernel
                def _enemy_throwable_p(local_e):
                    eid = enemy_ids[local_e]
                    epos = state.unit_pos[eid]
                    e_alive = state.unit_alive[eid] & ((state.unit_team[eid] != team) if dyn_slots else jnp.bool_(True))
                    if params.enable_large_unit_footprint:
                        e_vis = any_footprint_tile(vis_team, epos, state.unit_is_large[eid])
                    else:
                        e_vis = vis_team[epos[0], epos[1]]
                    if params.enable_free_fire:
                        e_vis = e_vis | (state.last_seen_enemy[team, epos[0], epos[1]] > 0.05)
                    if _team_sp_bits_fb is not None:
                        e_vis = e_vis | (((_team_sp_bits_fb >> eid.astype(jnp.uint32)) & jnp.uint32(1)) != jnp.uint32(0))
                    d2 = jnp.sum((epos - pos) ** 2)
                    return alive & has_he & e_alive & e_vis & _mr_he[local_u, local_e] & (d2 >= 4)

                he_ok = jax.vmap(_enemy_throwable_p)(jnp.arange(n, dtype=jnp.int32))
            elif params.enable_throw_arc_block:
                _he_row = he_arc_ok_row if he_arc_ok_row is not None else he_arc_ok_all[local_u]
                he_ok = alive & has_he & _he_row
            else:
                def _enemy_throwable(local_e):
                    eid = enemy_ids[local_e]
                    epos = state.unit_pos[eid]
                    e_alive = state.unit_alive[eid] & ((state.unit_team[eid] != team) if dyn_slots else jnp.bool_(True))
                    if params.enable_large_unit_footprint:
                        e_vis = any_footprint_tile(vis_team, epos, state.unit_is_large[eid])
                    else:
                        e_vis = vis_team[epos[0], epos[1]]
                    if params.enable_free_fire:
                        e_vis = e_vis | (state.last_seen_enemy[team, epos[0], epos[1]] > 0.05)
                    if _team_sp_bits_fb is not None:
                        e_vis = e_vis | (((_team_sp_bits_fb >> eid.astype(jnp.uint32)) & jnp.uint32(1)) != jnp.uint32(0))
                    d2 = jnp.sum((epos - pos) ** 2)
                    return alive & has_he & e_alive & e_vis & (d2 <= (GRENADE_MAX_RANGE ** 2)) & (d2 >= 4)

                he_ok = jax.vmap(_enemy_throwable)(jnp.arange(n, dtype=jnp.int32))
            smoke_ok = jnp.array([alive & has_smoke], dtype=jnp.bool_)
            # 12+4N: Throw Electro-Flare forward (night missions only: world_shade > 9)
            has_flare = (jnp.int32(params.world_shade) > 9) & (state.unit_flares[uid] > 0) & (tu >= throw_tu + ex_flare)
            flare_ok = jnp.array([alive & has_flare], dtype=jnp.bool_)

            # 13+4N: Reload Weapon (Stage 3.5: 15 TU) OR Motion Scanner (25% TU when enable_motion_scanner=True & not reloading)
            clip_sz = rules.weapon_clip_size[wid]
            can_reload_std = (
                alive
                & has_wpn
                & jnp.asarray(params.enable_reload, dtype=jnp.bool_)
                & (clip_sz > 0)
                & (ammo < clip_sz)
                & (state.unit_spare_clips[uid] > 0)
                & (tu >= rules.reload_tu + ex_rel)
            )
            if params.enable_motion_scanner:
                scan_tu = get_action_tu_cost(max_tu, jnp.int32(MOTION_SCANNER_TU_PCT))
                can_scan = alive & (team == 0) & (~state.unit_is_large[uid]) & (tu >= scan_tu)
                can_reload = can_reload_std | can_scan
            else:
                can_reload = can_reload_std
            if params.enable_ground_loot and state.ground_weapon_id is not None:
                # OpenXcom Inventory.cpp: standing on a dropped weapon allows picking it up / swapping (8 TU)!
                can_pickup = alive & (~state.unit_is_large[uid]) & (state.ground_weapon_id[pos[0], pos[1]] >= 0) & (tu >= PICKUP_TU_COST + ex_pick)
                can_reload = can_reload | can_pickup
            if params.enable_secondary_inventory and state.unit_sec_weapon_id is not None:
                # OpenXcom xcom1/inventories.rul: 4-TU hand swap with secondary/sidearm weapon!
                can_swap = alive & (~state.unit_is_large[uid]) & (state.unit_sec_weapon_id[uid] >= 0) & (tu >= SWAP_WEAPON_TU_COST + ex_swap)
                can_reload = can_reload | can_swap
            reload_ok = jnp.array([can_reload], dtype=jnp.bool_)

            # 14+4N: Melee / Stun Rod nearest adjacent visible enemy (Chebyshev == 1, 30% TU or 15 flat TU for Chryssalid/Zombie)
            if params.enable_exact_zombification or params.enable_exact_melee or params.enable_full_xcom1_roster:
                is_cz_m = (state.unit_species[uid] == SPECIES_CHRYSSALID) | (state.unit_species[uid] == SPECIES_ZOMBIE)
                if params.enable_full_xcom1_roster:
                    is_cz_m = is_cz_m | (state.unit_species[uid] == SPECIES_REAPER) | (state.unit_species[uid] == SPECIES_SILACOID)
                melee_tu = jnp.where(is_cz_m, jnp.int32(15), get_action_tu_cost(max_tu, jnp.int32(rules.stun_rod_tu_pct)))
            else:
                melee_tu = get_action_tu_cost(max_tu, jnp.int32(rules.stun_rod_tu_pct))
            e_ids = enemy_ids
            ep_all = state.unit_pos[e_ids]
            e_is_hostile = (state.unit_team[e_ids] != team) if dyn_slots else jnp.ones((n,), dtype=jnp.bool_)
            if params.enable_large_unit_footprint:
                offs = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32)
                ep4 = ep_all[:, None, :] + offs[None, :, :]  # (n, 4, 2)
                ep4_y = jnp.minimum(self.height - 1, ep4[:, :, 0])
                ep4_x = jnp.minimum(self.width - 1, ep4[:, :, 1])
                t_act = jnp.array([True, False, False, False], dtype=jnp.bool_)[None, :] | state.unit_is_large[e_ids][:, None]
                if params.enable_exact_melee:
                    ep4_cl = jnp.stack([ep4_y, ep4_x], axis=-1)
                    adj4 = is_valid_melee_pair(state.terrain, pos, ep4_cl) & t_act
                else:
                    adj4 = (jnp.maximum(jnp.abs(ep4_y - pos[0]), jnp.abs(ep4_x - pos[1])) == 1) & t_act
                vis4 = vis_team[ep4_y, ep4_x] & t_act
                e_adj = state.unit_alive[e_ids] & e_is_hostile & jnp.any(vis4, axis=-1) & jnp.any(adj4, axis=-1)
            else:
                if params.enable_exact_melee:
                    adj_ok = is_valid_melee_pair(state.terrain, pos, ep_all)
                else:
                    adj_ok = jnp.maximum(jnp.abs(ep_all[:, 0] - pos[0]), jnp.abs(ep_all[:, 1] - pos[1])) == 1
                e_adj = (
                    state.unit_alive[e_ids]
                    & e_is_hostile
                    & vis_team[ep_all[:, 0], ep_all[:, 1]]
                    & adj_ok
                )
            if params.enable_full_xcom1_roster:
                # OpenXcom xcom1/items.rul:1230: 2x2 Reapers are melee-only beasts (can melee despite unit_is_large=True)!
                is_reaper_u = state.unit_species[uid] == SPECIES_REAPER
                can_melee_size = (~state.unit_is_large[uid]) | is_reaper_u
                if params.enable_large_unit_footprint:
                    # Also allow 2x2 Reaper to strike enemies adjacent to ANY of the Reaper's 4 occupied tiles
                    # (against ANY of the target's 4 occupied tiles if target is also 2x2)!
                    r_offs = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32)
                    r_tiles = jnp.minimum(jnp.array([self.height - 1, self.width - 1], dtype=jnp.int32), pos[None, :] + r_offs)
                    ep4_m = jnp.minimum(jnp.array([self.height - 1, self.width - 1], dtype=jnp.int32), ep_all[:, None, :] + r_offs[None, :, :])
                    t_act_m = jnp.array([True, False, False, False], dtype=jnp.bool_)[None, :] | state.unit_is_large[e_ids, None]
                    vis4_m = jnp.any(vis_team[ep4_m[:, :, 0], ep4_m[:, :, 1]] & t_act_m, axis=-1)
                    if params.enable_exact_melee:
                        r_adj44 = jax.vmap(lambda rt: is_valid_melee_pair(state.terrain, rt, ep4_m) & t_act_m)(r_tiles)
                    else:
                        r_adj44 = jax.vmap(lambda rt: (jnp.maximum(jnp.abs(ep4_m[:, :, 0] - rt[0]), jnp.abs(ep4_m[:, :, 1] - rt[1])) == 1) & t_act_m)(r_tiles)
                    e_adj = e_adj | (is_reaper_u & state.unit_alive[e_ids] & e_is_hostile & vis4_m & jnp.any(r_adj44, axis=(0, 2)))
                can_melee = alive & can_melee_size & jnp.asarray(params.enable_melee, dtype=jnp.bool_) & (tu >= melee_tu) & jnp.any(e_adj)
            else:
                can_melee = alive & (~state.unit_is_large[uid]) & jnp.asarray(params.enable_melee, dtype=jnp.bool_) & (tu >= melee_tu) & jnp.any(e_adj)
            melee_ok = jnp.array([can_melee], dtype=jnp.bool_)

            # 15+4N: Medikit Heal (10 TU)
            a_ids = ally_ids
            ap_all = state.unit_pos[a_ids]
            a_is_friendly = (state.unit_team[a_ids] == team) if dyn_slots else jnp.ones((n,), dtype=jnp.bool_)
            if params.enable_exact_medikit:
                # OpenXcom ActionMenuState.cpp:237-274 & MedikitState.cpp:216-334:
                # No self-heal; target must be woundable (~is_large), non-self, adjacent (or same-tile unconscious).
                # Requires at least one mode with charges + valid medical need (no free unwounded HP healing!).
                ch_m = get_medikit_charges(state, uid)
                mr_all = get_morale_restored(state)
                cheb_a = jnp.maximum(jnp.abs(ap_all[:, 0] - pos[0]), jnp.abs(ap_all[:, 1] - pos[1]))
                is_unc_a = jnp.asarray(params.enable_unconscious_wakeup, dtype=jnp.bool_) & state.unit_unconscious[a_ids] & (~get_carried_body_mask(state, params)[a_ids])
                # ActionMenuState.cpp:244-263: unconscious targets must be on the SAME tile (cheb == 0); conscious targets adjacent (cheb == 1)!
                unc_reach_a = (cheb_a == 0) if params.enable_exact_zombify_psi_and_blast else (cheb_a <= 1)
                in_reach_a = a_is_friendly & ((state.unit_alive[a_ids] & (cheb_a == 1)) | (is_unc_a & unc_reach_a)) & (a_ids != uid) & (~state.unit_is_large[a_ids])
                need_heal_a = (ch_m[0] > 0) & (state.unit_wounds[a_ids] > 0)
                need_stim_a = (ch_m[1] > 0) & ((state.unit_stun[a_ids] > 0) | is_unc_a | (state.unit_energy[a_ids] < state.unit_max_energy[a_ids]))
                lost_hp_a = jnp.maximum(0, state.unit_max_hp[a_ids] - state.unit_hp[a_ids])
                need_pk_a = (ch_m[2] > 0) & (state.unit_morale[a_ids] < 100) & (lost_hp_a > mr_all[a_ids])
                a_needs_heal = in_reach_a & (need_heal_a | need_stim_a | need_pk_a)
                can_heal = (
                    alive
                    & jnp.asarray(params.enable_medikit, dtype=jnp.bool_)
                    & (tu >= rules.medikit_tu + ex_med)
                    & jnp.any(a_needs_heal)
                )
            else:
                a_needs_heal = (
                    (state.unit_alive[a_ids] | (jnp.asarray(params.enable_unconscious_wakeup, dtype=jnp.bool_) & state.unit_unconscious[a_ids]))
                    & (jnp.maximum(jnp.abs(ap_all[:, 0] - pos[0]), jnp.abs(ap_all[:, 1] - pos[1])) <= 1)
                    & ((state.unit_wounds[a_ids] > 0) | (state.unit_stun[a_ids] > 0) | (state.unit_hp[a_ids] < state.unit_max_hp[a_ids]) | state.unit_unconscious[a_ids])
                )
                can_heal = (
                    alive
                    & jnp.asarray(params.enable_medikit, dtype=jnp.bool_)
                    & (state.unit_medikit[uid] > 0)
                    & (tu >= rules.medikit_tu + ex_med)
                    & jnp.any(a_needs_heal)
                )
            heal_ok = jnp.array([can_heal], dtype=jnp.bool_)

            # 16+4N: Throw Proximity Grenade 2 tiles forward onto open tile without existing mine
            py = jnp.clip(pos[0] + DIR_DY[facing] * 2, 0, self.height - 1)
            px = jnp.clip(pos[1] + DIR_DX[facing] * 2, 0, self.width - 1)
            prox_open = (state.terrain[py, px] == TILE_OPEN) & (state.prox_mine[py, px] < 0) & (state.unit_grid[py, px] < 0)
            if params.enable_throw_arc_block:
                if _use_pallas_mr:
                    prox_open = prox_open & _mr_prox[local_u]
                else:
                    u_str_p = (
                        get_effective_alien_strength(state.unit_species[uid], state.unit_orig_team[uid], params)
                        if params.enable_exact_xcom1_rules_and_cqc
                        else rules.species_strength[state.unit_species[uid]]
                    )
                    prox_open = prox_open & validate_throw_arc(state.terrain, pos, jnp.array([py, px], dtype=jnp.int32), u_str_p, weight=3)
            can_prox = (
                alive
                & jnp.asarray(params.enable_proximity_mines, dtype=jnp.bool_)
                & (state.unit_prox_mines[uid] > 0)
                & (tu >= grenade_tu + ex_prox)
                & prox_open
            )
            prox_ok = jnp.array([can_prox], dtype=jnp.bool_)

            # 17+4N: Stage 4 Psionics (Panic / Mind Control, 25 TU, targets visible non-large, non-MC/panicked enemy!)
            if params.enable_exact_zombify_psi_and_blast:
                # SupSuper AIModule.cpp:1901,1905,1914,2017 & ActionMenuState.cpp:126:
                # - Alien psi requires target spotted (visible or spotted_ever or Turn-20/<=2 omni) & max 1 psi/turn per alien!
                # - Counter-MC enabled (can target MC'd units); player-controlled MC'd psi units can cast psi!
                al_round_p = state.turn_count // 2
                al_live_p = jnp.sum(state.unit_alive & (state.unit_orig_team == 1))
                al_omni_p = jnp.bool_(params.enable_exact_alien_ai_rules) & ((al_round_p >= 20) | ((al_round_p > 10) & (al_live_p <= 2)))
                alien_sp_ok = jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (team == 1) & (state.unit_spotted_ever[1, e_ids] | al_omni_p)
                psi_vis_ok = vis_team[ep_all[:, 0], ep_all[:, 1]] | alien_sp_ok
                psi_tgts = state.unit_alive[e_ids] & e_is_hostile & (~state.unit_is_large[e_ids]) & psi_vis_ok
                not_used_psi = (~state.unit_did_psi[uid]) if (state.unit_did_psi is not None) else jnp.bool_(True)
                alien_psi_lim = (~(jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (team == 1))) | not_used_psi
                mc_caster_ok = (team == 0) | (~state.unit_mind_controlled[uid])
                can_psi = (
                    alive
                    & jnp.asarray(params.enable_psionics, dtype=jnp.bool_)
                    & (state.unit_psi_skill[uid] > 0)
                    & mc_caster_ok
                    & alien_psi_lim
                    & (tu >= PSI_TU_COST)
                    & jnp.any(psi_tgts)
                )
            elif params.enable_exact_mind_control:
                # OpenXcom PsiAttackBState.cpp & AIModule.cpp:1884-1989:
                # Can target already-panicked enemies; aliens (team 1 in asymmetric_mode) have no LOS requirement!
                alien_nols = jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (team == 1)
                psi_vis_ok = alien_nols | vis_team[ep_all[:, 0], ep_all[:, 1]]
                psi_tgts = (
                    state.unit_alive[e_ids]
                    & e_is_hostile
                    & (~state.unit_is_large[e_ids])
                    & (~state.unit_mind_controlled[e_ids])
                    & psi_vis_ok
                )
                can_psi = (
                    alive
                    & jnp.asarray(params.enable_psionics, dtype=jnp.bool_)
                    & (state.unit_psi_skill[uid] > 0)
                    & (~state.unit_mind_controlled[uid])
                    & (tu >= PSI_TU_COST)
                    & jnp.any(psi_tgts)
                )
            else:
                psi_tgts = (
                    state.unit_alive[e_ids]
                    & e_is_hostile
                    & (~state.unit_is_large[e_ids])
                    & (~state.unit_mind_controlled[e_ids])
                    & (~state.unit_panicked[e_ids])
                    & vis_team[ep_all[:, 0], ep_all[:, 1]]
                )
                can_psi = (
                    alive
                    & jnp.asarray(params.enable_psionics, dtype=jnp.bool_)
                    & (state.unit_psi_skill[uid] > 0)
                    & (~state.unit_mind_controlled[uid])
                    & (tu >= PSI_TU_COST)
                    & jnp.any(psi_tgts)
                )
            psi_ok = jnp.array([can_psi], dtype=jnp.bool_)

            base_parts = [
                moves, turns, can_kneel, snap_ok, aimed_ok, auto_ok,
                he_ok, smoke_ok, flare_ok, reload_ok, melee_ok, heal_ok, prox_ok, psi_ok,
            ]
            if self.enable_multi_storey_actions:
                if params.enable_multi_storey and state.terrain_3d is not None:
                    asc_ok, _, _ = can_move_vertical_3d(state, params, uid, jnp.int32(1))
                    desc_ok, _, _ = can_move_vertical_3d(state, params, uid, jnp.int32(-1))
                    vert_ok = jnp.array([alive & asc_ok, alive & desc_ok], dtype=jnp.bool_)
                else:
                    vert_ok = jnp.array([False, False], dtype=jnp.bool_)
                base_parts.append(vert_ok)
            if self.enable_inventory_actions:
                if params.enable_full_inventory and state.unit_inv_slot is not None:
                    base_parts.append(inv_move_mask(state, uid, alive & (~state.unit_is_large[uid])))
                else:
                    base_parts.append(jnp.zeros((N_INV_ACTIONS,), dtype=jnp.bool_))
            return jnp.concatenate(base_parts)

        if _row_of is not None:
            return _unit_mask(_row_of)
        unit_masks = jax.vmap(_unit_mask)(jnp.arange(n, dtype=jnp.int32)).reshape(-1)
        end_ok = jnp.array([True], dtype=jnp.bool_)
        return jnp.concatenate([unit_masks, end_ok])

    # ------------------------------------------------------------------
    # Observations (Actor Partial FoW + Unbiased Informed Asymmetric Critic)
    # ------------------------------------------------------------------
    def get_obs(
        self,
        state: EnvState,
        params: EnvParams,
        eff_shade_override: jnp.ndarray | None = None,
        edge_code_override: jnp.ndarray | None = None,
    ) -> Dict[str, jnp.ndarray]:
        """Build team-egocentric partial observations + privileged critic observations."""
        return self.get_obs_for_team(
            state,
            params,
            state.active_team,
            eff_shade_override=eff_shade_override,
            _reuse_slots=True,
            edge_code_override=edge_code_override,
        )

    def _scatter_team_maps_opt(
        self,
        state: EnvState,
        params: EnvParams,
        team: jnp.ndarray,
        vis: jnp.ndarray,
        ids: jnp.ndarray,
        expect_ally: bool,
        mask_by_vis: bool,
        want_tu_kn: bool = True,
        want_dir: bool = True,
    ):
        """Vectorised per-team spatial unit maps (highest-index writer wins; bit-exact with sequential scatter)."""
        h, w = self.height, self.width
        dyn_slots = params.enable_exact_mind_control or params.enable_exact_zombification
        pos = state.unit_pos[ids]
        ok = state.unit_alive[ids]
        if dyn_slots:
            ok = ok & ((state.unit_team[ids] == team) if expect_ally else (state.unit_team[ids] != team))
        if mask_by_vis:
            if params.enable_large_unit_footprint:
                ok = ok & any_footprint_tile(vis, pos, state.unit_is_large[ids])
            else:
                ok = ok & vis[pos[:, 0], pos[:, 1]]
        hp_f = state.unit_hp[ids].astype(jnp.float32) / jnp.maximum(state.unit_max_hp[ids].astype(jnp.float32), 1.0)
        if params.enable_large_unit_footprint:
            win = last_writer_footprint_map((h, w), pos, state.unit_is_large[ids], ok)
        else:
            win = last_writer_map((h, w), pos, ok)
        has = win >= 0
        wi = jnp.maximum(win, 0)
        zero = jnp.float32(0.0)
        p = jnp.where(has, jnp.float32(1.0), zero)
        hm = jnp.where(has, hp_f[wi], zero)
        tm = km = sm = cm = None
        if want_tu_kn:
            tu_f = state.unit_tu[ids].astype(jnp.float32) / jnp.maximum(state.unit_max_tu[ids].astype(jnp.float32), 1.0)
            kn_f = state.unit_kneeling[ids].astype(jnp.float32)
            tm = jnp.where(has, tu_f[wi], zero)
            km = jnp.where(has, kn_f[wi], zero)
        if want_dir:
            ang = state.unit_facing[ids].astype(jnp.float32) * (jnp.pi / 4.0)
            sm = jnp.where(has, jnp.sin(ang)[wi], zero)
            cm = jnp.where(has, jnp.cos(ang)[wi], zero)
        return (p, hm, tm, km, sm, cm)

    def _build_obs_from_spatial(
        self,
        state: EnvState,
        params: EnvParams,
        team: jnp.ndarray,
        spatial: jnp.ndarray,
        priv_spatial: jnp.ndarray,
        _reuse_slots: bool = False,
        edge_code_override: jnp.ndarray | None = None,
    ) -> Dict[str, jnp.ndarray]:
        """Assemble full observation dict from pre-built (spatial, priv_spatial) buffers.
        _reuse_slots (R2.8): team is state.active_team, so the slot maps are shared with get_action_mask."""
        h, w = self.height, self.width
        ally_ids, enemy_ids = self._get_slot_maps(state, params, team)
        if params.core_mode:
            # Static JaxCom-Core entity & turn_info features:
            #   entities / priv_entities: (2N, 20) — includes ammo_frac, morale_frac, is_frozen, class_id;
            #     unseen enemies are strictly zeroed across ALL 20 features (zero FoW leak).
            #   turn_info: (5,)
            vis = state.visible[team]
            rules = params.rules

            def _core_entity_feat(uid, is_ally_flag, hide_if_unseen: bool):
                pos = state.unit_pos[uid]
                alive = state.unit_alive[uid]
                u_vis = vis[pos[0], pos[1]]
                shown = alive & (is_ally_flag | jnp.bool_(not hide_if_unseen) | u_vis)
                ang = state.unit_facing[uid].astype(jnp.float32) * (jnp.pi / 4.0)
                # --- V4 HOOK weapons begin ---
                if params.core_weapon_set != "classic":
                    from jaxcom.mechanics.core_weapons import XCOM1_NUM_WEAPONS
                    wid = jnp.clip(state.unit_weapon_id[uid], 0, XCOM1_NUM_WEAPONS - 1)
                    raw_clip = rules.weapon_clip_size[wid]
                    clip = jnp.maximum(jnp.float32(1.0), raw_clip.astype(jnp.float32))
                    ammo_frac = jnp.where(raw_clip < 0, jnp.float32(1.0), state.unit_ammo[uid].astype(jnp.float32) / clip)
                else:
                    wid = jnp.clip(state.unit_weapon_id[uid], 0, 2)
                    clip = jnp.maximum(jnp.float32(1.0), rules.weapon_clip_size[wid].astype(jnp.float32))
                    ammo_frac = state.unit_ammo[uid].astype(jnp.float32) / clip
                # --- V4 HOOK weapons end ---
                feat = jnp.array([
                    1.0,
                    is_ally_flag.astype(jnp.float32),
                    pos[0].astype(jnp.float32) / float(h),
                    pos[1].astype(jnp.float32) / float(w),
                    jnp.sin(ang),
                    jnp.cos(ang),
                    state.unit_hp[uid].astype(jnp.float32) / jnp.maximum(state.unit_max_hp[uid].astype(jnp.float32), 1.0),
                    state.unit_tu[uid].astype(jnp.float32) / jnp.maximum(state.unit_max_tu[uid].astype(jnp.float32), 1.0),
                    state.unit_kneeling[uid].astype(jnp.float32),
                    state.unit_reactions[uid].astype(jnp.float32) / 100.0,
                    state.unit_firing[uid].astype(jnp.float32) / 100.0,
                    state.unit_armor[uid, 0].astype(jnp.float32) / 100.0,
                    state.unit_armor[uid, 1].astype(jnp.float32) / 100.0,
                    state.unit_armor[uid, 2].astype(jnp.float32) / 100.0,
                    state.unit_armor[uid, 3].astype(jnp.float32) / 100.0,
                    state.unit_he_grenades[uid].astype(jnp.float32),
                    ammo_frac,
                    state.unit_morale[uid].astype(jnp.float32) / 100.0,
                    state.unit_panicked[uid].astype(jnp.float32),
                    wid.astype(jnp.float32) / 2.0,
                ], dtype=jnp.float32)
                # --- V4 HOOK stamina begin ---
                if params.core_stamina:
                    from jaxcom.mechanics.core_stamina import append_stamina_obs as _v4_stamina_obs
                    feat = _v4_stamina_obs(feat, state, uid)
                # --- V4 HOOK stamina end ---
                # --- V4 HOOK wounds begin ---
                if params.core_wounds:
                    from jaxcom.mechanics.core_wounds import append_wounds_obs as _v4_wounds_obs
                    feat = _v4_wounds_obs(feat, state, uid)
                # --- V4 HOOK wounds end ---
                # --- V4 HOOK medikit begin ---
                if params.core_medikit:
                    from jaxcom.mechanics.core_medikit import append_medikit_obs as _v4_medikit_obs
                    feat = _v4_medikit_obs(feat, state, uid)
                # --- V4 HOOK medikit end ---
                # --- V4 HOOK stun begin ---
                if params.core_stun:
                    from jaxcom.mechanics.core_stun import append_stun_obs as _v4_stun_obs
                    feat = _v4_stun_obs(feat, state, uid)
                # --- V4 HOOK stun end ---
                # --- V4 HOOK prox begin ---
                if params.core_prox:
                    from jaxcom.mechanics.core_prox import append_prox_entity_obs as _v4_prox_eobs
                    feat = _v4_prox_eobs(feat, state, uid, params)
                # --- V4 HOOK prox end ---
                return jnp.where(shown, feat, jnp.zeros_like(feat))

            ally_ent = jax.vmap(lambda u: _core_entity_feat(u, jnp.bool_(True), False))(ally_ids)
            enemy_ent_vis = jax.vmap(lambda u: _core_entity_feat(u, jnp.bool_(False), True))(enemy_ids)
            enemy_ent_priv = jax.vmap(lambda u: _core_entity_feat(u, jnp.bool_(False), False))(enemy_ids)

            entities = jnp.concatenate([ally_ent, enemy_ent_vis], axis=0)         # (2N, 20)
            priv_entities = jnp.concatenate([ally_ent, enemy_ent_priv], axis=0)   # (2N, 20)

            ally_alive_frac = jnp.mean(state.unit_alive[ally_ids].astype(jnp.float32))
            enemy_vis_frac = jnp.mean((enemy_ent_vis[:, 0] > 0.5).astype(jnp.float32))
            turn_info = jnp.array([
                state.turn_count.astype(jnp.float32) / jnp.maximum(jnp.asarray(params.max_turns, dtype=jnp.float32), 1.0),
                state.team_step_count.astype(jnp.float32) / jnp.maximum(jnp.asarray(params.max_steps_per_turn, dtype=jnp.float32), 1.0),
                team.astype(jnp.float32),
                ally_alive_frac,
                enemy_vis_frac,
            ], dtype=jnp.float32)

            action_mask = self.get_action_mask(
                state,
                params,
                slot_maps=(ally_ids, enemy_ids) if _reuse_slots else None,
            )
            # --- V4 HOOK objectives begin ---
            if params.core_objective:
                from jaxcom.core_objectives import append_obs_channel as _v4_obj_obs
                spatial = _v4_obj_obs(spatial, state, params)
            # --- V4 HOOK objectives end ---
            # --- V4 HOOK prox begin ---
            if params.core_prox:
                from jaxcom.mechanics.core_prox import append_prox_spatial_obs as _v4_prox_sobs
                spatial = _v4_prox_sobs(spatial, state, team)
            # --- V4 HOOK prox end ---
            return {
                "spatial": spatial,
                "entities": entities,
                "priv_spatial": priv_spatial,
                "priv_entities": priv_entities,
                "turn_info": turn_info,
                "action_mask": action_mask,
            }
        dyn_slots = params.enable_exact_mind_control or params.enable_exact_zombification
        vis = state.visible[team]

        # Entity feature table: [allies..., enemies...] -> 32 pure symbolic features (exact multiple of 8 for T4 Tensor Cores!)
        def _entity_feat(uid, is_ally_flag, hide_if_unseen: bool):
            pos = state.unit_pos[uid]
            alive = state.unit_alive[uid]
            if params.enable_large_unit_footprint:
                u_vis = any_footprint_tile(vis, pos, state.unit_is_large[uid])
            else:
                u_vis = vis[pos[0], pos[1]]
            if dyn_slots:
                team_match = jnp.where(is_ally_flag, state.unit_team[uid] == team, state.unit_team[uid] != team)
                shown = alive & team_match & (is_ally_flag | jnp.bool_(not hide_if_unseen) | u_vis)
            else:
                shown = alive & (is_ally_flag | jnp.bool_(not hide_if_unseen) | u_vis)
            ang = state.unit_facing[uid].astype(jnp.float32) * (jnp.pi / 4.0)
            wid_raw = state.unit_weapon_id[uid]
            wid = jnp.maximum(jnp.int32(0), wid_raw)
            has_wpn_f = wid_raw >= 0
            clip = params.rules.weapon_clip_size[wid]
            ammo_frac = jnp.where(
                ~has_wpn_f,
                jnp.float32(0.0),
                jnp.where(
                    clip < 0,
                    jnp.float32(1.0),
                    state.unit_ammo[uid].astype(jnp.float32) / jnp.maximum(clip.astype(jnp.float32), 1.0),
                ),
            )
            energy_frac = state.unit_energy[uid].astype(jnp.float32) / jnp.maximum(
                state.unit_max_energy[uid].astype(jnp.float32), 1.0
            )
            w_pow_norm = jnp.where(has_wpn_f, params.rules.weapon_power[wid].astype(jnp.float32) / 120.0, jnp.float32(0.0))
            is_alien = (params.asymmetric_mode & (state.unit_team[uid] == 1)).astype(jnp.float32)
            stun_frac = state.unit_stun[uid].astype(jnp.float32) / jnp.maximum(
                state.unit_max_hp[uid].astype(jnp.float32), 1.0
            )
            feat = jnp.array([
                1.0,
                is_ally_flag.astype(jnp.float32),
                pos[0].astype(jnp.float32) / float(h),
                pos[1].astype(jnp.float32) / float(w),
                jnp.sin(ang),
                jnp.cos(ang),
                state.unit_hp[uid].astype(jnp.float32) / jnp.maximum(state.unit_max_hp[uid].astype(jnp.float32), 1.0),
                state.unit_tu[uid].astype(jnp.float32) / jnp.maximum(state.unit_max_tu[uid].astype(jnp.float32), 1.0),
                state.unit_kneeling[uid].astype(jnp.float32),
                state.unit_reactions[uid].astype(jnp.float32) / 100.0,
                state.unit_firing[uid].astype(jnp.float32) / 100.0,
                state.unit_morale[uid].astype(jnp.float32) / 100.0,
                state.unit_armor[uid, 0].astype(jnp.float32) / 100.0,
                state.unit_armor[uid, 2].astype(jnp.float32) / 100.0,
                ammo_frac,
                state.unit_he_grenades[uid].astype(jnp.float32),
                state.unit_smoke_grenades[uid].astype(jnp.float32),
                state.unit_flares[uid].astype(jnp.float32) * 0.5,
                energy_frac,
                w_pow_norm,
                is_alien,
                state.unit_wounds[uid].astype(jnp.float32) / 5.0,
                stun_frac,
                state.unit_panicked[uid].astype(jnp.float32),
                state.unit_spare_clips[uid].astype(jnp.float32) * 0.5,
                state.unit_medikit[uid].astype(jnp.float32) / 10.0,
                state.unit_prox_mines[uid].astype(jnp.float32),
                (
                    state.unit_z[uid].astype(jnp.float32) / max(1.0, float(params.n_floors - 1))
                    if (params.enable_multi_storey and state.unit_z is not None)
                    else state.terrain_elev[pos[0], pos[1]].astype(jnp.float32) / 2.0
                ),
                state.unit_psi_skill[uid].astype(jnp.float32) / 100.0,
                state.unit_psi_strength[uid].astype(jnp.float32) / 100.0,
                state.unit_mind_controlled[uid].astype(jnp.float32),
                state.unit_is_large[uid].astype(jnp.float32),
            ], dtype=jnp.float32)
            if params.enable_mind_probe_and_c4 and state.unit_probed is not None and hide_if_unseen:
                # xcom1/items.rul:594-605 (BT_MINDPROBE): mask unprobed enemy internal stats as -1.0 until Mind Probed!
                hide_int = (~is_ally_flag) & (~state.unit_probed[uid])
                feat = jnp.where(hide_int & _MIND_PROBE_HIDE_MASK, jnp.float32(-1.0), feat)
            return jnp.where(shown, feat, jnp.zeros_like(feat))

        ally_ent = jax.vmap(lambda u: _entity_feat(u, jnp.bool_(True), False))(ally_ids)
        enemy_ent_vis = jax.vmap(lambda u: _entity_feat(u, jnp.bool_(False), True))(enemy_ids)
        enemy_ent_priv = jax.vmap(lambda u: _entity_feat(u, jnp.bool_(False), False))(enemy_ids)

        entities = jnp.concatenate([ally_ent, enemy_ent_vis], axis=0)         # (2N, 32)
        priv_entities = jnp.concatenate([ally_ent, enemy_ent_priv], axis=0)   # (2N, 32)

        # 8 global summary features (exact multiple of 8 for T4 Tensor Core alignment!)
        ally_alive_frac = jnp.mean(state.unit_alive[ally_ids].astype(jnp.float32))
        enemy_vis_frac = jnp.mean((enemy_ent_vis[:, 0] > 0.5).astype(jnp.float32))
        turn_info = jnp.array([
            state.turn_count.astype(jnp.float32) / jnp.maximum(jnp.asarray(params.max_turns, dtype=jnp.float32), 1.0),
            state.team_step_count.astype(jnp.float32) / jnp.maximum(jnp.asarray(params.max_steps_per_turn, dtype=jnp.float32), 1.0),
            team.astype(jnp.float32),
            ally_alive_frac,
            enemy_vis_frac,
            jnp.asarray(params.world_shade, dtype=jnp.float32) / 15.0,
            jnp.asarray(params.asymmetric_mode, dtype=jnp.float32),
            jnp.asarray(params.enable_grenades, dtype=jnp.float32),
        ], dtype=jnp.float32)

        action_mask = self.get_action_mask(
            state,
            params,
            slot_maps=(ally_ids, enemy_ids) if _reuse_slots else None,
            edge_code_override=edge_code_override,
        )
        obs = {
            "spatial": spatial,
            "entities": entities,
            "priv_spatial": priv_spatial,
            "priv_entities": priv_entities,
            "turn_info": turn_info,
            "action_mask": action_mask,
        }
        if params.enable_multi_storey and state.terrain_3d is not None:
            # Per-level 3D observation channels: spatial_3d (Z, H, W, 12) & priv_spatial_3d (Z, H, W, 4)
            t3 = state.terrain_3d
            f3 = state.floor_mask_3d
            e3 = state.edge_walls_3d
            v3 = state.visible_3d[team]
            ex3 = state.explored_3d[team]
            g3 = state.unit_grid_3d
            is_ally_g = (g3 >= 0) & (state.unit_team[jnp.maximum(0, g3)] == team) & state.unit_alive[jnp.maximum(0, g3)]
            is_enemy_g = (g3 >= 0) & (state.unit_team[jnp.maximum(0, g3)] != team) & state.unit_alive[jnp.maximum(0, g3)]
            obs["spatial_3d"] = jnp.stack([
                ((t3 == TILE_OPEN) & ex3).astype(jnp.float32),
                ((t3 == TILE_HALF_COVER) & ex3).astype(jnp.float32),
                ((t3 == TILE_FULL_WALL) & ex3).astype(jnp.float32),
                ((t3 == TILE_DOOR_CLOSED) & ex3).astype(jnp.float32),
                (((t3 == 4) | (t3 == 5)) & ex3).astype(jnp.float32),
                (f3 & ex3).astype(jnp.float32),
                jnp.where(ex3, e3.astype(jnp.float32) / 63.0, 0.0),
                is_ally_g.astype(jnp.float32),
                (is_enemy_g & v3).astype(jnp.float32),
                jnp.where(ex3, state.smoke_3d.astype(jnp.float32) / 15.0, 0.0),
                jnp.where(ex3, state.fire_3d.astype(jnp.float32) / 6.0, 0.0),
                v3.astype(jnp.float32),
            ], axis=-1)
            e_hp_3d = jnp.where(
                is_enemy_g,
                state.unit_hp[jnp.maximum(0, g3)].astype(jnp.float32) / jnp.maximum(state.unit_max_hp[jnp.maximum(0, g3)].astype(jnp.float32), 1.0),
                0.0,
            )
            obs["priv_spatial_3d"] = jnp.stack([
                ((t3 == TILE_FULL_WALL) | (t3 == TILE_DOOR_CLOSED) | (e3 != 0)).astype(jnp.float32),
                f3.astype(jnp.float32),
                is_enemy_g.astype(jnp.float32),
                e_hp_3d,
            ], axis=-1)
        return obs

    def update_obs_spatial_incremental(
        self,
        prev_state: EnvState,
        next_state: EnvState,
        prev_spatial: jnp.ndarray,
        prev_priv_spatial: jnp.ndarray,
        prev_team: jnp.ndarray,
        params: EnvParams,
        eff_shade_override: Optional[jnp.ndarray] = None,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Incrementally update only changed planes of (spatial, priv_spatial) (R3.2, bit-exact with get_obs_for_team).

        Groups spatial planes by exact state dependencies and runs each dirty group via ``compact_gwhen`` so
        clean planes (and clean games in a vmapped batch) skip recomputation—including JFA lighting, edge-wall
        channels, terrain planes, and unchanged privileged enemy maps.
        """
        h, w = self.height, self.width
        team = next_state.active_team
        if params.core_mode:
            # Static JaxCom-Core incremental spatial update: 12-ch spatial + 8-ch priv_spatial.
            # Terrain never changes after reset in Core, and smoke/fire/light/doors/prox/civ/edges do not exist.
            ally_ids, enemy_ids = self._get_slot_maps(next_state, params, team)
            live = ~prev_state.done
            team_changed = live & (team != prev_team)
            exp = next_state.explored[team]
            vis = next_state.visible[team]
            lse = next_state.last_seen_enemy[team]
            exp_changed = live & (team_changed | jnp.any(exp != prev_state.explored[team]))
            # --- V4 HOOK doors begin ---
            if params.enable_core_doors:
                exp_changed = exp_changed | (live & jnp.any(next_state.terrain != prev_state.terrain))
            # --- V4 HOOK doors end ---
            vis_changed = live & (team_changed | jnp.any(vis != prev_state.visible[team]))
            lse_changed = live & (team_changed | jnp.any(lse != prev_state.last_seen_enemy[team]))

            ally_unit_changed = live & (
                jnp.any(next_state.unit_pos[ally_ids] != prev_state.unit_pos[ally_ids])
                | jnp.any(next_state.unit_alive[ally_ids] != prev_state.unit_alive[ally_ids])
                | jnp.any(next_state.unit_hp[ally_ids] != prev_state.unit_hp[ally_ids])
                | jnp.any(next_state.unit_tu[ally_ids] != prev_state.unit_tu[ally_ids])
                | jnp.any(next_state.unit_kneeling[ally_ids] != prev_state.unit_kneeling[ally_ids])
            )
            enemy_core_changed = live & (
                jnp.any(next_state.unit_pos[enemy_ids] != prev_state.unit_pos[enemy_ids])
                | jnp.any(next_state.unit_alive[enemy_ids] != prev_state.unit_alive[enemy_ids])
                | jnp.any(next_state.unit_hp[enemy_ids] != prev_state.unit_hp[enemy_ids])
            )
            enemy_priv_extra_changed = live & (
                jnp.any(next_state.unit_tu[enemy_ids] != prev_state.unit_tu[enemy_ids])
                | jnp.any(next_state.unit_kneeling[enemy_ids] != prev_state.unit_kneeling[enemy_ids])
                | jnp.any(next_state.unit_facing[enemy_ids] != prev_state.unit_facing[enemy_ids])
            )

            spatial = prev_spatial
            priv_spatial = prev_priv_spatial

            def _upd_terr_exp(sp):
                # --- V4 HOOK lighting begin ---
                if params.core_lighting_v4 and next_state.core_lit_bits is not None:
                    from jaxcom.mechanics.core_tables import unpack_bits_hw
                    is_lit_hw = unpack_bits_hw(next_state.core_lit_bits, h, w)
                else:
                    is_lit_hw = (next_state.light_map > 0) if params.core_night else jnp.ones((h, w), dtype=jnp.bool_)
                # --- V4 HOOK lighting end ---
                blk04 = jnp.stack([
                    ((next_state.terrain == TILE_OPEN) & exp).astype(jnp.float32),
                    ((next_state.terrain == TILE_HALF_COVER) & exp).astype(jnp.float32),
                    ((next_state.terrain == TILE_FULL_WALL) & exp).astype(jnp.float32),
                    exp.astype(jnp.float32),
                ], axis=-1)
                sp2 = jax.lax.dynamic_update_slice(sp, blk04, (0, 0, 0))
                return jax.lax.dynamic_update_slice(sp2, (is_lit_hw & exp).astype(jnp.float32)[:, :, None], (0, 0, 12))

            spatial = compact_gwhen(exp_changed, _upd_terr_exp, spatial)

            def _upd_vis_lse(sp):
                return jax.lax.dynamic_update_slice(sp, jnp.stack([vis.astype(jnp.float32), lse], axis=-1), (0, 0, 4))

            spatial = compact_gwhen(vis_changed | lse_changed, _upd_vis_lse, spatial)

            def _upd_ally_c(sp):
                a_p, a_hp, a_tu, a_kn, _, _ = self._scatter_team_maps_opt(
                    next_state, params, team, vis, ally_ids, expect_ally=True, mask_by_vis=False,
                    want_tu_kn=True, want_dir=False,
                )
                return jax.lax.dynamic_update_slice(sp, jnp.stack([a_p, a_hp, a_tu, a_kn], axis=-1), (0, 0, 6))

            spatial = compact_gwhen(team_changed | ally_unit_changed, _upd_ally_c, spatial)

            def _upd_evis_c(sp):
                e_p, e_hp, _, _, _, _ = self._scatter_team_maps_opt(
                    next_state, params, team, vis, enemy_ids, expect_ally=False, mask_by_vis=True,
                    want_tu_kn=False, want_dir=False,
                )
                return jax.lax.dynamic_update_slice(sp, jnp.stack([e_p, e_hp], axis=-1), (0, 0, 10))

            spatial = compact_gwhen(team_changed | vis_changed | enemy_core_changed, _upd_evis_c, spatial)

            def _upd_pe_c(psp):
                pe_p, pe_hp, pe_tu, pe_kn, pe_sin, pe_cos = self._scatter_team_maps_opt(
                    next_state, params, team, vis, enemy_ids, expect_ally=False, mask_by_vis=False,
                    want_tu_kn=True, want_dir=True,
                )
                return jax.lax.dynamic_update_slice(
                    psp, jnp.stack([pe_p, pe_hp, pe_tu, pe_kn, pe_sin, pe_cos], axis=-1), (0, 0, 2)
                )

            priv_spatial = compact_gwhen(team_changed | enemy_core_changed | enemy_priv_extra_changed, _upd_pe_c, priv_spatial)
            # --- V4 HOOK terrain begin ---
            if params.core_destruct:
                from jaxcom.mechanics.core_terrain import refresh_obs_planes as _v4_terrain_obs
                spatial, priv_spatial = _v4_terrain_obs(spatial, priv_spatial, prev_state, next_state, exp)
            # --- V4 HOOK terrain end ---
            return spatial, priv_spatial

        prev_ally_ids, prev_enemy_ids = self._get_slot_maps(prev_state, params, prev_team)
        ally_ids, enemy_ids = self._get_slot_maps(next_state, params, team)
        has_ew = bool(params.enable_edge_walls and next_state.edge_w is not None)

        live = ~prev_state.done
        team_changed = live & (team != prev_team)
        terrain_changed = live & jnp.any(next_state.terrain != prev_state.terrain)
        if has_ew:
            edge_changed = live & jnp.any((next_state.edge_w != prev_state.edge_w) | (next_state.edge_n != prev_state.edge_n))
        else:
            edge_changed = jnp.bool_(False)

        exp = next_state.explored[team]
        vis = next_state.visible[team]
        lse = next_state.last_seen_enemy[team]

        exp_changed = live & (team_changed | jnp.any(exp != prev_state.explored[team]))
        vis_changed = live & (team_changed | jnp.any(vis != prev_state.visible[team]))
        lse_changed = live & (team_changed | jnp.any(lse != prev_state.last_seen_enemy[team]))
        smoke_changed = live & jnp.any(next_state.smoke != prev_state.smoke)
        fire_changed = live & jnp.any(next_state.fire != prev_state.fire)
        prox_changed = live & jnp.any(next_state.prox_mine != prev_state.prox_mine)
        civ_changed = live & (
            jnp.any(next_state.civ_alive != prev_state.civ_alive)
            | jnp.any(next_state.civ_pos != prev_state.civ_pos)
        )

        # Exact dependency audit for tile_light (_compute_eff_shade / lighting.compute_effective_shade_from_state)
        light_in_changed = live & jnp.any(next_state.light_map != prev_state.light_map)
        if params.enable_fire_light:
            light_in_changed = light_in_changed | fire_changed
        if params.enable_static_lamps_and_oxce_hand_detonation and next_state.static_light_map is not None:
            light_in_changed = light_in_changed | (live & jnp.any(next_state.static_light_map != prev_state.static_light_map))
        if params.enable_roof_shade and next_state.roof_mask is not None:
            light_in_changed = light_in_changed | (live & jnp.any(next_state.roof_mask != prev_state.roof_mask))
        if params.enable_personal_light:
            p_prev = prev_state.unit_alive & (prev_state.unit_team == 0)
            p_next = next_state.unit_alive & (next_state.unit_team == 0)
            p_changed = jnp.any(p_prev != p_next) | jnp.any(p_next[:, None] & (next_state.unit_pos != prev_state.unit_pos))
            light_in_changed = light_in_changed | (live & p_changed)
        if params.enable_fire_light or params.enable_oxce_vision_and_flammability:
            up_prev = (prev_state.unit_alive | prev_state.unit_unconscious) if prev_state.unit_unconscious is not None else prev_state.unit_alive
            up_next = (next_state.unit_alive | next_state.unit_unconscious) if next_state.unit_unconscious is not None else next_state.unit_alive
            b_prev = up_prev & (prev_state.unit_fire_turns > 0)
            b_next = up_next & (next_state.unit_fire_turns > 0)
            b_changed = jnp.any(b_prev != b_next) | jnp.any(b_next[:, None] & (next_state.unit_pos != prev_state.unit_pos))
            if params.enable_oxce_vision_and_flammability:
                ba_prev = prev_state.unit_alive & (prev_state.unit_fire_turns > 0)
                ba_next = next_state.unit_alive & (next_state.unit_fire_turns > 0)
                b_changed = b_changed | jnp.any(ba_prev != ba_next)
            light_in_changed = light_in_changed | (live & b_changed)

        # Unit-plane dirty checks (O(N) comparisons over 8 slots)
        ally_unit_changed = live & (
            jnp.any(ally_ids != prev_ally_ids)
            | jnp.any(next_state.unit_pos[ally_ids] != prev_state.unit_pos[ally_ids])
            | jnp.any(next_state.unit_alive[ally_ids] != prev_state.unit_alive[ally_ids])
            | jnp.any(next_state.unit_team[ally_ids] != prev_state.unit_team[ally_ids])
            | jnp.any(next_state.unit_hp[ally_ids] != prev_state.unit_hp[ally_ids])
            | jnp.any(next_state.unit_max_hp[ally_ids] != prev_state.unit_max_hp[ally_ids])
            | jnp.any(next_state.unit_tu[ally_ids] != prev_state.unit_tu[ally_ids])
            | jnp.any(next_state.unit_max_tu[ally_ids] != prev_state.unit_max_tu[ally_ids])
            | jnp.any(next_state.unit_kneeling[ally_ids] != prev_state.unit_kneeling[ally_ids])
            | jnp.any(next_state.unit_is_large[ally_ids] != prev_state.unit_is_large[ally_ids])
        )
        enemy_core_changed = live & (
            jnp.any(enemy_ids != prev_enemy_ids)
            | jnp.any(next_state.unit_pos[enemy_ids] != prev_state.unit_pos[enemy_ids])
            | jnp.any(next_state.unit_alive[enemy_ids] != prev_state.unit_alive[enemy_ids])
            | jnp.any(next_state.unit_team[enemy_ids] != prev_state.unit_team[enemy_ids])
            | jnp.any(next_state.unit_hp[enemy_ids] != prev_state.unit_hp[enemy_ids])
            | jnp.any(next_state.unit_max_hp[enemy_ids] != prev_state.unit_max_hp[enemy_ids])
            | jnp.any(next_state.unit_is_large[enemy_ids] != prev_state.unit_is_large[enemy_ids])
        )
        enemy_priv_extra_changed = live & (
            jnp.any(next_state.unit_tu[enemy_ids] != prev_state.unit_tu[enemy_ids])
            | jnp.any(next_state.unit_max_tu[enemy_ids] != prev_state.unit_max_tu[enemy_ids])
            | jnp.any(next_state.unit_kneeling[enemy_ids] != prev_state.unit_kneeling[enemy_ids])
            | jnp.any(next_state.unit_facing[enemy_ids] != prev_state.unit_facing[enemy_ids])
        )

        static_map_dirty = team_changed | terrain_changed | edge_changed | exp_changed
        light_dirty = team_changed | exp_changed | light_in_changed
        fow_haz_dirty = team_changed | exp_changed | vis_changed | lse_changed | smoke_changed | fire_changed | prox_changed | civ_changed
        ally_dirty = team_changed | ally_unit_changed
        enemy_vis_dirty = team_changed | vis_changed | enemy_core_changed
        priv_terrain_dirty = terrain_changed | edge_changed
        priv_enemy_dirty = team_changed | enemy_core_changed | enemy_priv_extra_changed

        spatial = prev_spatial
        priv_spatial = prev_priv_spatial

        # Group 1: Static terrain + explored + edge-wall channels (12 of 25 spatial planes)
        def _upd_static_map(sp):
            blk04 = jnp.stack([
                ((next_state.terrain == TILE_OPEN) & exp).astype(jnp.float32),
                ((next_state.terrain == TILE_HALF_COVER) & exp).astype(jnp.float32),
                ((next_state.terrain == TILE_FULL_WALL) & exp).astype(jnp.float32),
                exp.astype(jnp.float32),
            ], axis=-1)
            sp = jax.lax.dynamic_update_slice(sp, blk04, (0, 0, 0))
            sp = sp.at[:, :, 13].set(((next_state.terrain == TILE_DOOR_CLOSED) & exp).astype(jnp.float32))
            sp = sp.at[:, :, 17].set(jnp.where(exp, next_state.terrain_elev.astype(jnp.float32) / 2.0, 0.0))
            if has_ew:
                sp = jax.lax.dynamic_update_slice(sp, EW.obs_channels(next_state.edge_w, next_state.edge_n, exp), (0, 0, 19))
            return sp

        spatial = compact_gwhen(static_map_dirty, _upd_static_map, spatial)

        # Group 2: Lighting channel 14 (skips JFA fire/lamp/radial lighting when light inputs unchanged;
        # R6.11: reuses step-carried eff_shade_override when provided -> zero redundant JFA lighting!)
        def _upd_light(sp):
            eff_shade = (
                eff_shade_override
                if eff_shade_override is not None
                else self._compute_eff_shade(next_state.light_map, params, state=next_state)
            )
            tile_light = jnp.where(exp, (15.0 - eff_shade.astype(jnp.float32)) / 15.0, 0.0)
            return sp.at[:, :, 14].set(tile_light)

        spatial = compact_gwhen(light_dirty, _upd_light, spatial)

        # Group 3: FoW / hazard / civilian channels (4, 5, 12, 15, 16, 18)
        def _upd_fow_haz(sp):
            blk46 = jnp.stack([vis.astype(jnp.float32), lse], axis=-1)
            sp = jax.lax.dynamic_update_slice(sp, blk46, (0, 0, 4))
            sp = sp.at[:, :, 12].set(jnp.where(exp, next_state.smoke.astype(jnp.float32) / 15.0, 0.0))
            blk1517 = jnp.stack([
                jnp.where(exp, next_state.fire.astype(jnp.float32) / 6.0, 0.0),
                jnp.where((next_state.prox_mine == team) | (vis & (next_state.prox_mine >= 0)), 1.0, 0.0),
            ], axis=-1)
            sp = jax.lax.dynamic_update_slice(sp, blk1517, (0, 0, 15))
            civ_ok = next_state.civ_alive & vis[next_state.civ_pos[:, 0], next_state.civ_pos[:, 1]]
            civ_map = any_at_2d((h, w), next_state.civ_pos, civ_ok).astype(jnp.float32)
            sp = sp.at[:, :, 18].set(civ_map)
            return sp

        spatial = compact_gwhen(fow_haz_dirty, _upd_fow_haz, spatial)

        # Group 4: Ally unit channels (6..9)
        def _upd_ally(sp):
            a_p, a_hp, a_tu, a_kn, _, _ = self._scatter_team_maps_opt(
                next_state, params, team, vis, ally_ids, expect_ally=True, mask_by_vis=False,
                want_tu_kn=True, want_dir=False,
            )
            return jax.lax.dynamic_update_slice(sp, jnp.stack([a_p, a_hp, a_tu, a_kn], axis=-1), (0, 0, 6))

        spatial = compact_gwhen(ally_dirty, _upd_ally, spatial)

        # Group 5: Visible enemy unit channels (10..11)
        def _upd_enemy_vis(sp):
            e_p, e_hp, _, _, _, _ = self._scatter_team_maps_opt(
                next_state, params, team, vis, enemy_ids, expect_ally=False, mask_by_vis=True,
                want_tu_kn=False, want_dir=False,
            )
            return jax.lax.dynamic_update_slice(sp, jnp.stack([e_p, e_hp], axis=-1), (0, 0, 10))

        spatial = compact_gwhen(enemy_vis_dirty, _upd_enemy_vis, spatial)

        # Group 6: Privileged terrain + edge-wall channels (0..1, 8..9; team-independent!)
        def _upd_priv_terrain(psp):
            blk02 = jnp.stack([
                (next_state.terrain == TILE_HALF_COVER).astype(jnp.float32),
                ((next_state.terrain == TILE_FULL_WALL) | (next_state.terrain == TILE_DOOR_CLOSED)).astype(jnp.float32),
            ], axis=-1)
            psp = jax.lax.dynamic_update_slice(psp, blk02, (0, 0, 0))
            if has_ew:
                psp = jax.lax.dynamic_update_slice(psp, EW.priv_channels(next_state.edge_w, next_state.edge_n), (0, 0, 8))
            return psp

        priv_spatial = compact_gwhen(priv_terrain_dirty, _upd_priv_terrain, priv_spatial)

        # Group 7: Privileged enemy unit channels (2..7; unchanged on ~75-85% of steps!)
        def _upd_priv_enemy(psp):
            pe_p, pe_hp, pe_tu, pe_kn, pe_sin, pe_cos = self._scatter_team_maps_opt(
                next_state, params, team, vis, enemy_ids, expect_ally=False, mask_by_vis=False,
                want_tu_kn=True, want_dir=True,
            )
            blk = jnp.stack([pe_p, pe_hp, pe_tu, pe_kn, pe_sin, pe_cos], axis=-1)
            return jax.lax.dynamic_update_slice(psp, blk, (0, 0, 2))

        priv_spatial = compact_gwhen(priv_enemy_dirty, _upd_priv_enemy, priv_spatial)
        return spatial, priv_spatial

    def get_obs_for_team(
        self,
        state: EnvState,
        params: EnvParams,
        team: jnp.ndarray,
        eff_shade_override: jnp.ndarray | None = None,
        _reuse_slots: bool = False,
        edge_code_override: jnp.ndarray | None = None,
    ) -> Dict[str, jnp.ndarray]:
        h, w = self.height, self.width
        ally_ids, enemy_ids = self._get_slot_maps(state, params, team)

        exp = state.explored[team]
        vis = state.visible[team]
        lse = state.last_seen_enemy[team]

        if params.core_mode:
            # Static JaxCom-Core spatial obs: 13-ch spatial (incl. static tile_lit) + 8-ch priv_spatial.
            # Reads compact uint32 visibility/explored/light bitsets directly when available!
            from jaxcom.mechanics.pallas_obs import pallas_obs_enabled, obs_spatial_core_pallas
            use_obs_bits = (
                state.core_explored_bits is not None
                and state.core_vis_bits is not None
                and state.core_lit_bits is not None
                and (self.static_fow is True or params.enable_fow)
            )
            if pallas_obs_enabled():
                a_pos = state.unit_pos[ally_ids]
                a_ok = state.unit_alive[ally_ids]
                a_hp_f = state.unit_hp[ally_ids].astype(jnp.float32) / jnp.maximum(state.unit_max_hp[ally_ids].astype(jnp.float32), 1.0)
                a_tu_f = state.unit_tu[ally_ids].astype(jnp.float32) / jnp.maximum(state.unit_max_tu[ally_ids].astype(jnp.float32), 1.0)
                a_kn_f = state.unit_kneeling[ally_ids].astype(jnp.float32)

                e_pos = state.unit_pos[enemy_ids]
                e_ok = state.unit_alive[enemy_ids]
                e_vis_ok = e_ok & vis[e_pos[:, 0], e_pos[:, 1]]
                e_hp_f = state.unit_hp[enemy_ids].astype(jnp.float32) / jnp.maximum(state.unit_max_hp[enemy_ids].astype(jnp.float32), 1.0)
                e_tu_f = state.unit_tu[enemy_ids].astype(jnp.float32) / jnp.maximum(state.unit_max_tu[enemy_ids].astype(jnp.float32), 1.0)
                e_kn_f = state.unit_kneeling[enemy_ids].astype(jnp.float32)
                e_ang = state.unit_facing[enemy_ids].astype(jnp.float32) * (jnp.pi / 4.0)

                if use_obs_bits:
                    spatial, priv_spatial = obs_spatial_core_pallas(
                        state.terrain, state.core_explored_bits[team], state.core_vis_bits[team], state.core_lit_bits, lse,
                        a_pos, a_ok, a_hp_f, a_tu_f, a_kn_f,
                        e_pos, e_ok, e_vis_ok, e_hp_f, e_tu_f, e_kn_f, jnp.sin(e_ang), jnp.cos(e_ang),
                        use_bitsets=True,
                    )
                else:
                    # --- V4 HOOK lighting begin ---
                    if params.core_lighting_v4 and state.core_lit_bits is not None:
                        from jaxcom.mechanics.core_tables import unpack_bits_hw
                        lit_hw = unpack_bits_hw(state.core_lit_bits, h, w)
                    else:
                        lit_hw = (state.light_map > 0) if params.core_night else jnp.ones((h, w), dtype=jnp.bool_)
                    # --- V4 HOOK lighting end ---
                    spatial, priv_spatial = obs_spatial_core_pallas(
                        state.terrain, exp, vis, lit_hw, lse,
                        a_pos, a_ok, a_hp_f, a_tu_f, a_kn_f,
                        e_pos, e_ok, e_vis_ok, e_hp_f, e_tu_f, e_kn_f, jnp.sin(e_ang), jnp.cos(e_ang),
                        use_bitsets=False,
                    )
            else:
                # --- V4 HOOK lighting begin ---
                if params.core_lighting_v4 and state.core_lit_bits is not None:
                    from jaxcom.mechanics.core_tables import unpack_bits_hw
                    lit_hw = unpack_bits_hw(state.core_lit_bits, h, w)
                else:
                    lit_hw = (state.light_map > 0) if params.core_night else jnp.ones((h, w), dtype=jnp.bool_)
                # --- V4 HOOK lighting end ---
                t_open = ((state.terrain == TILE_OPEN) & exp).astype(jnp.float32)
                t_cov = ((state.terrain == TILE_HALF_COVER) & exp).astype(jnp.float32)
                t_wall = ((state.terrain == TILE_FULL_WALL) & exp).astype(jnp.float32)
                t_lit = (lit_hw & exp).astype(jnp.float32)
                a_p, a_hp, a_tu, a_kn, _, _ = self._scatter_team_maps_opt(
                    state, params, team, vis, ally_ids, expect_ally=True, mask_by_vis=False, want_tu_kn=True, want_dir=False
                )
                e_p, e_hp, _, _, _, _ = self._scatter_team_maps_opt(
                    state, params, team, vis, enemy_ids, expect_ally=False, mask_by_vis=True, want_tu_kn=False, want_dir=False
                )
                pe_p, pe_hp, pe_tu, pe_kn, pe_sin, pe_cos = self._scatter_team_maps_opt(
                    state, params, team, vis, enemy_ids, expect_ally=False, mask_by_vis=False, want_tu_kn=True, want_dir=True
                )
                spatial = jnp.stack([
                    t_open, t_cov, t_wall,
                    exp.astype(jnp.float32), vis.astype(jnp.float32), lse,
                    a_p, a_hp, a_tu, a_kn,
                    e_p, e_hp, t_lit,
                ], axis=-1)  # (H, W, 13)
                priv_spatial = jnp.stack([
                    (state.terrain == TILE_HALF_COVER).astype(jnp.float32),
                    (state.terrain == TILE_FULL_WALL).astype(jnp.float32),
                    pe_p, pe_hp, pe_tu, pe_kn, pe_sin, pe_cos,
                ], axis=-1)  # (H, W, 8)
            return self._build_obs_from_spatial(
                state, params, team, spatial, priv_spatial,
                _reuse_slots=_reuse_slots,
            )

        # Actor spatial terrain (masked on unexplored tiles under FoW)
        t_open = ((state.terrain == TILE_OPEN) & exp).astype(jnp.float32)
        t_cov = ((state.terrain == TILE_HALF_COVER) & exp).astype(jnp.float32)
        t_wall = ((state.terrain == TILE_FULL_WALL) & exp).astype(jnp.float32)
        t_door = ((state.terrain == TILE_DOOR_CLOSED) & exp).astype(jnp.float32)
        eff_shade = (
            eff_shade_override
            if eff_shade_override is not None
            else self._compute_eff_shade(state.light_map, params, state=state)
        )
        tile_light = jnp.where(exp, (15.0 - eff_shade.astype(jnp.float32)) / 15.0, 0.0)

        from jaxcom.mechanics.pallas_obs import pallas_obs_enabled, obs_spatial_pallas
        if pallas_obs_enabled():
            # R5.13: one fused Pallas/Triton kernel builds spatial (19+6ch) + priv_spatial (8+2ch) (GPU, or CPU with
            # JAXCOM_PALLAS_INTERPRET=1; JAXCOM_PALLAS_OBS=0 disables). Same per-unit inputs as _scatter_team_maps_opt.
            dyn_slots = params.enable_exact_mind_control or params.enable_exact_zombification

            def _u_stats(ids, expect_ally: bool):
                pos = state.unit_pos[ids]
                ok = state.unit_alive[ids]
                if dyn_slots:
                    ok = ok & ((state.unit_team[ids] == team) if expect_ally else (state.unit_team[ids] != team))
                lg = state.unit_is_large[ids]
                ang = state.unit_facing[ids].astype(jnp.float32) * (jnp.pi / 4.0)
                hp_f = state.unit_hp[ids].astype(jnp.float32) / jnp.maximum(state.unit_max_hp[ids].astype(jnp.float32), 1.0)
                tu_f = state.unit_tu[ids].astype(jnp.float32) / jnp.maximum(state.unit_max_tu[ids].astype(jnp.float32), 1.0)
                kn_f = state.unit_kneeling[ids].astype(jnp.float32)
                return pos, lg, ok, hp_f, tu_f, kn_f, jnp.sin(ang), jnp.cos(ang)

            a_pos, a_lg, a_ok, a_hp_f, a_tu_f, a_kn_f, _, _ = _u_stats(ally_ids, True)
            e_pos, e_lg, e_ok, e_hp_f, e_tu_f, e_kn_f, e_sin, e_cos = _u_stats(enemy_ids, False)
            if params.enable_large_unit_footprint:
                e_vis_ok = e_ok & any_footprint_tile(vis, e_pos, e_lg)
            else:
                e_vis_ok = e_ok & vis[e_pos[:, 0], e_pos[:, 1]]
            civ_ok_p = state.civ_alive & vis[state.civ_pos[:, 0], state.civ_pos[:, 1]]
            use_ew_obs = params.enable_edge_walls and (state.edge_w is not None)
            spatial, priv_spatial = obs_spatial_pallas(
                state.terrain, state.smoke, state.fire, state.prox_mine, state.terrain_elev,
                exp, vis, lse, eff_shade, team,
                a_pos, a_lg, a_ok, a_hp_f, a_tu_f, a_kn_f,
                e_pos, e_lg, e_ok, e_vis_ok, e_hp_f, e_tu_f, e_kn_f, e_sin, e_cos,
                state.civ_pos, civ_ok_p,
                state.edge_w if use_ew_obs else None,
                state.edge_n if use_ew_obs else None,
                large_fp=bool(params.enable_large_unit_footprint),
            )
            return self._build_obs_from_spatial(
                state, params, team, spatial, priv_spatial,
                _reuse_slots=_reuse_slots,
                edge_code_override=edge_code_override,
            )

        a_p, a_hp, a_tu, a_kn, _, _ = self._scatter_team_maps_opt(
            state, params, team, vis, ally_ids, expect_ally=True, mask_by_vis=False, want_tu_kn=True, want_dir=False
        )
        e_p, e_hp, _, _, _, _ = self._scatter_team_maps_opt(
            state, params, team, vis, enemy_ids, expect_ally=False, mask_by_vis=True, want_tu_kn=False, want_dir=False
        )
        # Privileged ground-truth enemy spatial channels (for Unbiased Informed AAC!)
        pe_p, pe_hp, pe_tu, pe_kn, pe_sin, pe_cos = self._scatter_team_maps_opt(
            state, params, team, vis, enemy_ids, expect_ally=False, mask_by_vis=False, want_tu_kn=True, want_dir=True
        )

        # Stage 4: Scatter civilian positions onto pure symbolic spatial map (masked by FoW visibility!)
        civ_ok = state.civ_alive & vis[state.civ_pos[:, 0], state.civ_pos[:, 1]]
        civ_map = any_at_2d((h, w), state.civ_pos, civ_ok).astype(jnp.float32)

        spatial = jnp.stack([
            t_open,
            t_cov,
            t_wall,
            exp.astype(jnp.float32),
            vis.astype(jnp.float32),
            lse,
            a_p,
            a_hp,
            a_tu,
            a_kn,
            e_p,
            e_hp,
            jnp.where(exp, state.smoke.astype(jnp.float32) / 15.0, 0.0),
            t_door,
            tile_light,
            jnp.where(exp, state.fire.astype(jnp.float32) / 6.0, 0.0),
            jnp.where((state.prox_mine == team) | (vis & (state.prox_mine >= 0)), 1.0, 0.0),
            jnp.where(exp, state.terrain_elev.astype(jnp.float32) / 2.0, 0.0),
            civ_map,
        ], axis=-1)  # (H, W, 19) -> auto-padded to 24 with CoordConv in network for T4 Tensor Cores!

        priv_spatial = jnp.stack([
            (state.terrain == TILE_HALF_COVER).astype(jnp.float32),
            ((state.terrain == TILE_FULL_WALL) | (state.terrain == TILE_DOOR_CLOSED)).astype(jnp.float32),
            pe_p,
            pe_hp,
            pe_tu,
            pe_kn,
            pe_sin,
            pe_cos,
        ], axis=-1)  # (H, W, 8)
        if params.enable_edge_walls and state.edge_w is not None:
            # 4-part edge walls: +6 spatial channels (W/N wall, W/N partial-cover edge, W/N closed door) and
            # +2 critic channels; with the flag OFF the observation layout is unchanged.
            spatial = jnp.concatenate([spatial, EW.obs_channels(state.edge_w, state.edge_n, exp)], axis=-1)
            priv_spatial = jnp.concatenate([priv_spatial, EW.priv_channels(state.edge_w, state.edge_n)], axis=-1)

        return self._build_obs_from_spatial(
            state, params, team, spatial, priv_spatial,
            _reuse_slots=_reuse_slots,
            edge_code_override=edge_code_override,
        )

    # ------------------------------------------------------------------
    # Forced-action / no-decision detection & Victory helper
    # ------------------------------------------------------------------
    def has_any_unit_action(self, state: EnvState, params: EnvParams) -> jnp.ndarray:
        """Exact O(N) check for whether state.active_team has any legal non-end-turn action.

        Bit-exact with ``jnp.any(self.get_action_mask(state, params)[:-1])``:
        - ``can_turn`` needs only ``alive & (tu >= turn_min)`` (1 if enable_free_walk_turn else 4),
          so any active unit with ``tu >= turn_min`` guarantees a legal action without rays/masks.
        - Every non-end-turn action costs >= 1 TU (provided ``max_tu >= 10`` for percentage TU costs),
          so if all active units have ``tu <= 0`` (and ``max_tu >= 10``), no unit action is legal.
        - In the rare ambiguous band (e.g. ``1 <= max_tu_alive < 4`` when ``not enable_free_walk_turn``,
          or synthetic ``max_tu < 10``), falls back via ``gcond`` to ``get_action_mask``.
        """
        team = state.active_team
        ally_ids, _ = self._get_slot_maps(state, params, team)
        dyn_slots = params.enable_exact_mind_control or params.enable_exact_zombification
        team_ok = (state.unit_team[ally_ids] == team) if dyn_slots else jnp.ones((self.units_per_team,), dtype=jnp.bool_)
        alive = state.unit_alive[ally_ids] & team_ok & (~state.unit_panicked[ally_ids]) & (~state.done)
        tu = state.unit_tu[ally_ids]
        turn_min = jnp.int32(1 if params.enable_free_walk_turn else 4)
        definitely_has = jnp.any(alive & (tu >= turn_min))
        tu_safe_zero = jnp.all((~alive) | (state.unit_max_tu[ally_ids] >= jnp.int32(10)))
        definitely_none = (~jnp.any(alive)) | (tu_safe_zero & (~jnp.any(alive & (tu >= jnp.int32(1)))))
        ambiguous = (~state.done) & (~definitely_has) & (~definitely_none)
        return gcond(
            ambiguous,
            lambda s: jnp.any(self.get_action_mask(s, params)[:-1]),
            lambda _: definitely_has,
            state,
        )

    def is_forced_end_turn(self, state: EnvState, params: EnvParams) -> jnp.ndarray:
        """True iff the game is live and the active team has no real decision (only end_turn is legal,
        or team_step_count has already reached max_steps_per_turn so step() forces end_turn)."""
        # --- V4 HOOK morale begin ---
        if params.core_exact_morale:
            state = state.replace(done=state.done | (state.core_panic_ctl[0] >= 0))
        # --- V4 HOOK morale end ---
        return (~state.done) & (
            (state.team_step_count >= params.max_steps_per_turn)
            | (~self.has_any_unit_action(state, params))
        )

    def _apply_victory(
        self,
        prev_done: jnp.ndarray,
        prev_winner: jnp.ndarray,
        next_state: EnvState,
        rewards: jnp.ndarray,
        params: EnvParams,
    ) -> Tuple[EnvState, jnp.ndarray]:
        """Exact OpenXcom Victory / Termination check + terminal reward update."""
        n = self.units_per_team
        if params.enable_exact_zombify_psi_and_blast:
            # SupSuper BattlescapeGame.cpp:2065-2070 (allowPsionicCapture=false):
            # MC'd aliens still count as liveAliens (unit_orig_team == 1) until killed or reverted!
            t0_alive = jnp.any(next_state.unit_alive & (next_state.unit_orig_team == 0))
            t1_alive = jnp.any(next_state.unit_alive & (next_state.unit_orig_team == 1))
        elif params.enable_exact_mind_control or params.enable_exact_zombification:
            # BattlescapeGame.cpp:2056-2085 (tallyUnits): count alive units by actual unit_team!
            t0_alive = jnp.any(next_state.unit_alive & (next_state.unit_team == 0))
            t1_alive = jnp.any(next_state.unit_alive & (next_state.unit_team == 1))
        else:
            t0_alive = jnp.any(next_state.unit_alive[:n])
            t1_alive = jnp.any(next_state.unit_alive[n:])
        timeout = next_state.turn_count >= params.max_turns
        obj_victory = (
            (jnp.any(next_state.objective_mask) & (~jnp.any(next_state.objective_mask & (next_state.terrain != TILE_OPEN))))
            if (params.enable_mission_objectives and next_state.objective_mask is not None)
            else jnp.bool_(False)
        )

        # --- V4 HOOK objectives begin ---
        if params.core_objective:
            from jaxcom.core_objectives import objective_outcome as _v4_obj_out
            next_state, obj_victory, t1_alive, timeout = _v4_obj_out(next_state, params, n, t1_alive, timeout)
        # --- V4 HOOK objectives end ---
        newly_done = (~prev_done) & ((~t0_alive) | (~t1_alive) | timeout | obj_victory)
        # --- V4 HOOK cpp_rules begin ---
        # BattlescapeGame.cpp:699-730,1577: finishBattle checks unit counts at endTurn after all panicking units finish.
        if params.core_cpp_rules and params.core_exact_morale and (next_state.core_panic_ctl is not None):
            newly_done = newly_done & (next_state.core_panic_ctl[0] < jnp.int32(0))
        # --- V4 HOOK cpp_rules end ---
        winner = jnp.where(
            obj_victory & t0_alive, jnp.int32(0),
            jnp.where(
                t0_alive & (~t1_alive), jnp.int32(0),
                jnp.where(
                    t1_alive & (~t0_alive), jnp.int32(1),
                    jnp.where(
                        (~t0_alive) & (~t1_alive), jnp.int32(2),
                        jnp.where(timeout, jnp.int32(2), jnp.int32(-1)),
                    ),
                ),
            ),
        )
        # Terminal win/loss reward:
        # Full squad wipeout = +win_reward / -win_reward.
        # Timeout stalemate (winner=2, enemies still alive!) = -draw_penalty_mult * win_reward to BOTH teams!
        draw_pen = -params.draw_penalty_mult * params.win_reward
        term_r0 = jnp.where(winner == 0, params.win_reward, jnp.where(winner == 1, -params.win_reward, draw_pen))
        term_r1 = jnp.where(winner == 1, params.win_reward, jnp.where(winner == 0, -params.win_reward, draw_pen))
        # --- V4 HOOK trunc begin ---
        if params.core_trunc_v4:  # time-limit truncation: no terminal reward, the trainer bootstraps V(s_T)
            from jaxcom.mechanics.core_acc_v4 import no_draw_reward_on_trunc
            term_r0, term_r1 = no_draw_reward_on_trunc(next_state, params, t0_alive, t1_alive, obj_victory, term_r0, term_r1)
        # --- V4 HOOK trunc end ---
        rewards = jnp.where(
            newly_done,
            rewards + jnp.array([term_r0, term_r1], dtype=jnp.float32),
            rewards,
        )
        next_packed = next_state.replace(
            done=prev_done | newly_done,
            winner=jnp.where(prev_done, prev_winner, jnp.where(newly_done, winner, jnp.int32(-1))),
        )
        return next_packed, rewards

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------
    def init_turn_cache(self, state: EnvState, params: EnvParams) -> TurnCache:
        """Create a `TurnCache` for cross-step lighting & AI BFS reuse (separate from `EnvState`)."""
        return init_turn_cache(state, params)

    def step_with_cache(
        self,
        key: jnp.ndarray,
        state: EnvState,
        action: jnp.ndarray,
        params: EnvParams,
        turn_cache: TurnCache,
        *,
        prev_obs: Dict[str, jnp.ndarray] | None = None,
    ) -> Tuple[Dict[str, jnp.ndarray], EnvState, jnp.ndarray, jnp.ndarray, Dict[str, Any], TurnCache]:
        """Bit-exact `step()` carrying a `TurnCache` across steps to skip redundant JFA light recomputes (R3.3)."""
        return self._step_impl(key, state, action, params, prev_obs=prev_obs, turn_cache=turn_cache)

    def step(
        self,
        key: jnp.ndarray,
        state: EnvState,
        action: jnp.ndarray,
        params: EnvParams,
        *,
        prev_obs: Dict[str, jnp.ndarray] | None = None,
        return_obs: bool = True,
        skip_forced: bool = False,
        max_skips: int = 2,
        skip_keys: Optional[jnp.ndarray] = None,
        brutal_think=None,
        throw_tile=None,
        skip_brutal_post_step: bool = False,
    ) -> Tuple[Dict[str, jnp.ndarray] | None, EnvState, jnp.ndarray, jnp.ndarray, Dict[str, Any]]:
        """Execute one atomic Skirmish action for state.active_team.

        brutal_think: pass True (or a traced bool, e.g. per game in a vmapped batch) only when `action` comes from
            the built-in Brutal-full policy (`brutal_ai_action` / `full_brutal_action`). The acting unit then runs
            C++ `BattleUnit::think()` -> `reloadAmmo()` first (empty gun reloaded for 15 TU, persisted in the state).
            Default None: a plain game step (scripted / RL actions, game judge), never auto-reloaded.
        throw_tile: Brutal-only, not part of the RL action space. Flat tile y*W+x (int32, traced OK; -1 = none) from
            `full_brutal_action(..., return_throw_tile=True)` / `brutal_ai_action(..., return_throw_tile=True)`.
            When >= 0 and `action` is an HE throw slot, the grenade is thrown at that tile instead of at the slot's
            enemy (C++ brutalGrenadeAction, AIModule.cpp:5747-5850). Legality is re-checked for the tile: unit able
            to throw (alive, grenade, throw TU), tile on the map, not a wall, 1 <= d2 <= 400; then the throw itself
            runs the exact C++ validThrowRange / validateThrow (resolve_core_he_grenade) and aborts if it fails.

        Returns:
            obs: dict for the NEXT active_team
            next_state: updated EnvState (auto-reset NOT applied here; see step_auto_reset)
            rewards: float32 (2,) zero-sum/shaped rewards for [team0, team1]
            done: bool ()
            info: dict with winner & behavioral metrics
        """
        obs, next_state, rewards, done, info, _ = self._step_impl(
            key, state, action, params, prev_obs=prev_obs, turn_cache=None,
            return_obs=return_obs, skip_forced=skip_forced, max_skips=max_skips, skip_keys=skip_keys,
            brutal_think=brutal_think, throw_tile=throw_tile,
            skip_brutal_post_step=skip_brutal_post_step,
        )
        return obs, next_state, rewards, done, info

    def _step_impl(
        self,
        key: jnp.ndarray,
        state: EnvState,
        action: jnp.ndarray,
        params: EnvParams,
        *,
        prev_obs: Dict[str, jnp.ndarray] | None = None,
        turn_cache: TurnCache | None = None,
        return_obs: bool = True,
        skip_forced: bool = False,
        max_skips: int = 2,
        skip_keys: Optional[jnp.ndarray] = None,
        brutal_think=None,
        throw_tile=None,
        skip_brutal_post_step: bool = False,
        brutal_cache=None,
        brutal_active_lane=True,
    ):
        # --- V4 HOOK brutal_full begin ---
        _bf_mem = state.core_ai_mem
        if _bf_mem is not None:
            state = state.replace(core_ai_mem=None)  # not part of the packed layout
        # --- V4 HOOK brutal_full end ---
        prev_state = state
        team = state.active_team
        opp = 1 - team
        n = self.units_per_team
        k_per_u = self.actions_per_unit

        # Replace state rng with fresh step key
        state = state.replace(rng=key)

        # R3.3: lamp / fire JFA light fields of the input state, reused from the TurnCache when unchanged.
        has_dyn_light_step = has_dynamic_lighting(params)
        _use_lamp_step = bool(params.enable_static_lamps_and_oxce_hand_detonation and state.static_light_map is not None)
        _use_fire_step = bool(params.enable_fire_light)
        _z_light_step = jnp.zeros((self.height, self.width), dtype=jnp.int32)
        if turn_cache is not None and has_dyn_light_step:
            _cache_ll_in, _cache_fl_in, turn_cache = refresh_turn_light_cache(state, params, turn_cache)
        else:
            _cache_ll_in = None
            _cache_fl_in = None

        is_end_turn = (action == self.end_turn_action) | (state.team_step_count >= params.max_steps_per_turn)

        # --- V4 HOOK morale begin ---
        if params.core_exact_morale:
            from jaxcom.mechanics import core_morale as _v4_mor
            action, is_end_turn = _v4_mor.force_action(state, action, is_end_turn, n, k_per_u)
        # --- V4 HOOK morale end ---
        local_u = jnp.clip(action // k_per_u, 0, n - 1)
        local_a = action % k_per_u
        ally_ids, enemy_ids = self._get_slot_maps(state, params, team)
        dyn_slots = params.enable_exact_mind_control or params.enable_exact_zombification
        uid = ally_ids[local_u]
        # --- HOOK cpp_info begin (BattleUnit.cpp:3674-3680 think -> reloadAmmo) ---
        # AI think step, not a game rule: only when the caller says the action comes from the Brutal-full policy
        # (brutal_think). Scripted / RL / game-judge steps (brutal_think=None) are never auto-reloaded.
        if brutal_think is not None:
            from jaxcom.core_brutal_full import brutal_think_reload as _brutal_think_reload
            state = _brutal_think_reload(self, state, params, action, brutal_think)
        # --- HOOK cpp_info end ---

        # Validate action against mask (invalid falls back to end_turn safely)
        valid = self.action_valid(state, params, action)
        # --- V4 HOOK morale begin ---
        if params.core_exact_morale:
            valid = valid | _v4_mor.pending(state)
        # --- V4 HOOK morale end ---
        # --- HOOK cpp_info begin (Brutal-only HE throw at a tile, see step(throw_tile=...)) ---
        _tt_on = None
        if throw_tile is not None and params.core_mode and params.enable_grenades:
            from jaxcom.mechanics.explosives import get_grenade_tu_cost as _tt_tu
            _tt = jnp.asarray(throw_tile, dtype=jnp.int32)
            _tt_on = (~is_end_turn) & (local_a >= jnp.int32(11 + 3 * n)) & (local_a < jnp.int32(11 + 4 * n)) & (_tt >= 0) & (_tt < jnp.int32(self.height * self.width))
            if params.core_exact_morale:
                _tt_on = _tt_on & (~_v4_mor.pending(state))
            _tt_c = jnp.clip(_tt, 0, self.height * self.width - 1)
            _tt_pos = jnp.stack([_tt_c // jnp.int32(self.width), _tt_c % jnp.int32(self.width)]).astype(jnp.int32)
            _tt_d = _tt_pos - state.unit_pos[uid].astype(jnp.int32)
            _tt_d2 = _tt_d[0] * _tt_d[0] + _tt_d[1] * _tt_d[1]
            _tt_ok = (
                state.unit_alive[uid] & (~state.done)
                & (state.unit_he_grenades[uid] > jnp.int32(0))
                & (state.unit_tu[uid] >= _tt_tu(state.unit_max_tu[uid], params))
                & (state.terrain[_tt_pos[0], _tt_pos[1]] != jnp.uint8(TILE_FULL_WALL))
                & (_tt_d2 >= jnp.int32(1)) & (_tt_d2 <= jnp.int32(400))
            )
            valid = jnp.where(_tt_on, _tt_ok, valid)
        # --- HOOK cpp_info end ---
        not_done = ~state.done
        # Per-game routing (exactly the original done / end-turn / valid / invalid cond nesting):
        do_act = not_done & (~is_end_turn) & valid
        do_et = not_done & (is_end_turn | (~valid))

        def _exec_valid(s: EnvState):
            if params.core_mode:
                # Static JaxCom-Core action execution: ONLY 6 uniform branches (move, turn, kneel, shoot, HE, reload),
                # O(1) bitset FoW updates (ZERO ray marching, ZERO compact_map, ZERO host D2H syncs!).
                from jaxcom.core_config import CORE_RELOAD_TU
                from jaxcom.mechanics.core_tables import (
                    unit_fov_bits,
                    team_vis_bits_from_units,
                    unpack_bits_hw,
                    test_bit,
                )

                branch_idx_c = jnp.where(
                    local_a < 8, 0,
                    jnp.where(
                        local_a < 10, 1,
                        jnp.where(
                            local_a == 10, 2,
                            jnp.where(
                                local_a < 11 + 3 * n, 3,
                                jnp.where(local_a < 11 + 4 * n, 4, 5),
                            ),
                        ),
                    ),
                )

                def _move_c(s_in: EnvState):
                    d = jnp.clip(local_a, 0, 7)
                    old_pos = s_in.unit_pos[uid]
                    new_pos = jnp.clip(
                        old_pos + jnp.array([DIR_DY[d], DIR_DX[d]], dtype=jnp.int32),
                        jnp.array([0, 0], dtype=jnp.int32),
                        jnp.array([self.height - 1, self.width - 1], dtype=jnp.int32),
                    )
                    if params.enable_terrain_tu_costs and s_in.terrain_tu_cost is not None:
                        raw_m = s_in.terrain_tu_cost[new_pos[0], new_pos[1]].astype(jnp.int32)
                        orth_m = jnp.where(raw_m <= jnp.int32(0), jnp.int32(4), raw_m)
                        diag_m = (orth_m * jnp.int32(3)) // jnp.int32(2)
                        move_tu = jnp.minimum(jnp.int32(100), jnp.where((d % 2) == 1, diag_m, orth_m))
                    else:
                        move_tu = jnp.where((d % 2) == 1, jnp.int32(6), jnp.int32(4))
                    cost = move_tu if params.enable_free_walk_turn else (turn_steps(s_in.unit_facing[uid], d) + move_tu)
                    if params.enable_kneel_standup:
                        cost = cost + jnp.where(s_in.unit_kneeling[uid], jnp.int32(8), jnp.int32(0))
                    new_grid = set_at(
                        set_at(s_in.unit_grid, (old_pos[0], old_pos[1]), jnp.int8(-1)),
                        (new_pos[0], new_pos[1]), uid.astype(jnp.int8),
                    )
                    upd_m = dict(
                        unit_pos=set_at(s_in.unit_pos, uid, new_pos),
                        unit_facing=set_at(s_in.unit_facing, uid, d),
                        unit_tu=set_at(s_in.unit_tu, uid, jnp.maximum(0, s_in.unit_tu[uid] - cost)),
                        unit_grid=new_grid,
                        stats=s_in.stats.replace(tiles_moved=add_at(s_in.stats.tiles_moved, team, jnp.int32(1))),
                    )
                    if params.enable_kneel_standup:
                        upd_m["unit_kneeling"] = set_at(s_in.unit_kneeling, uid, jnp.bool_(False))
                    s_mv_out = s_in.replace(**upd_m)
                    # --- V4 HOOK doors begin ---
                    if params.enable_core_doors:
                        from jaxcom.mechanics.core_doors import resolve_core_move_or_open_door
                        s_mv_out = resolve_core_move_or_open_door(s_in, params, uid, team, d, s_mv_out, self.height, self.width)
                    # --- V4 HOOK doors end ---
                    # --- V4 HOOK rf_sight begin ---
                    if params.core_cpp_rules and params.core_exact_sight and (s_in.core_spotted_turn is not None) and (s_in.core_los_bits is not None):
                        from jaxcom.mechanics import core_sight as _v4_sight_mv
                        stand_cost_mv = jnp.where(s_in.unit_kneeling[uid], jnp.int32(8), jnp.int32(0)) if params.enable_kneel_standup else jnp.int32(0)
                        mv_stopped, f_stop, tu_stop = _v4_sight_mv.turn_spot_before_walk(
                            s_in, params, uid, team, d, stand_cost_mv, self.height, self.width,
                            active=do_act & (branch_idx_c == jnp.int32(0)),
                        )
                        upd_stop = dict(
                            unit_facing=set_at(s_in.unit_facing, uid, f_stop),
                            unit_tu=set_at(s_in.unit_tu, uid, jnp.maximum(0, s_in.unit_tu[uid] - tu_stop)),
                        )
                        if params.enable_kneel_standup:
                            upd_stop["unit_kneeling"] = set_at(s_in.unit_kneeling, uid, jnp.bool_(False))
                        s_stop = s_in.replace(**upd_stop)
                        s_mv_out = jax.tree_util.tree_map(
                            lambda a, b: a if a is b else jnp.where(mv_stopped, a, b),
                            s_stop, s_mv_out,
                        )
                    # --- V4 HOOK rf_sight end ---
                    return s_mv_out, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)

                def _turn_c(s_in: EnvState):
                    delta = jnp.where(local_a == 8, jnp.int32(-1), jnp.int32(1))
                    new_f = (s_in.unit_facing[uid] + delta) % 8
                    s_o = s_in.replace(
                        unit_facing=set_at(s_in.unit_facing, uid, new_f),
                        unit_tu=set_at(s_in.unit_tu, uid, jnp.maximum(0, s_in.unit_tu[uid] - 1)),
                    )
                    return s_o, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)

                def _kneel_c(s_in: EnvState):
                    kn = s_in.unit_kneeling[uid]
                    cost = jnp.where(kn, jnp.int32(8), jnp.int32(4))
                    if params.core_cpp_rules:
                        # BattlescapeGame.cpp:147,544 (BattleActionCost::haveTU): stun >= hp blocks kneel without spending TU.
                        can_k = s_in.unit_stun[uid].astype(jnp.int32) < s_in.unit_hp[uid].astype(jnp.int32)
                        s_o = s_in.replace(
                            unit_kneeling=set_at(s_in.unit_kneeling, uid, jnp.where(can_k, ~kn, kn)),
                            unit_tu=set_at(
                                s_in.unit_tu,
                                uid,
                                jnp.where(can_k, jnp.maximum(0, s_in.unit_tu[uid] - cost), s_in.unit_tu[uid]),
                            ),
                        )
                        return s_o, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)
                    s_o = s_in.replace(
                        unit_kneeling=set_at(s_in.unit_kneeling, uid, ~kn),
                        unit_tu=set_at(s_in.unit_tu, uid, jnp.maximum(0, s_in.unit_tu[uid] - cost)),
                    )
                    return s_o, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)

                def _shoot_c(s_in: EnvState):
                    fire_idx = jnp.clip(local_a - 11, 0, 3 * n - 1)
                    mode = fire_idx // n
                    local_e = fire_idx % n
                    eid = enemy_ids[local_e]
                    # --- V4 HOOK morale begin ---
                    if params.core_exact_morale:
                        eid = _v4_mor.shot_target(s_in, eid)
                    # --- V4 HOOK morale end ---
                    s_o, dd, kd = resolve_fire_action(
                        s_in, params, uid, eid, mode, jnp.bool_(False), act=do_act & (branch_idx_c == 3)
                    )
                    return s_o, dd, kd, jnp.int32(0), jnp.int32(0)

                def _throw_he_c(s_in: EnvState):
                    if not params.enable_grenades:
                        return s_in, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)
                    local_e = jnp.clip(local_a - (11 + 3 * n), 0, n - 1)
                    eid = enemy_ids[local_e]
                    he_tpos = s_in.unit_pos[eid] if _tt_on is None else jnp.where(_tt_on, _tt_pos, s_in.unit_pos[eid])
                    return resolve_he_grenade(s_in, params, uid, he_tpos, act=do_act & (branch_idx_c == 4))

                def _reload_c(s_in: EnvState):
                    if not params.enable_reload:
                        return s_in, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)
                    # --- V4 HOOK weapons begin ---
                    if params.core_weapon_set != "classic":
                        from jaxcom.mechanics.core_weapons import XCOM1_NUM_WEAPONS
                        wid = jnp.clip(s_in.unit_weapon_id[uid], 0, XCOM1_NUM_WEAPONS - 1)
                    else:
                        wid = jnp.clip(s_in.unit_weapon_id[uid], 0, 2)
                    # --- V4 HOOK weapons end ---
                    full_clip = jnp.maximum(jnp.int32(1), params.rules.weapon_clip_size[wid])
                    s_o = s_in.replace(
                        unit_ammo=set_at(s_in.unit_ammo, uid, full_clip),
                        unit_tu=set_at(s_in.unit_tu, uid, jnp.maximum(0, s_in.unit_tu[uid] - jnp.int32(CORE_RELOAD_TU))),
                    )
                    return s_o, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)

                _outs_c = [_move_c(s), _turn_c(s), _kneel_c(s), _shoot_c(s), _throw_he_c(s), _reload_c(s)]
                _which_c = jnp.clip(branch_idx_c, 0, 5).astype(jnp.int32)
                # --- V4 HOOK lighting begin ---
                if params.core_lighting_v4 and params.core_enable_flares:
                    from jaxcom.mechanics.core_lighting import resolve_core_flare_action
                    _flare_act = do_act & (local_a == 12 + 4 * n)
                    def _throw_flare_c(s_in: EnvState):
                        s_o = gwhen(_flare_act, lambda ss: resolve_core_flare_action(ss, params, uid, self.height, self.width), s_in)
                        return s_o, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)
                    branch_idx_c = jnp.where(local_a == 12 + 4 * n, jnp.int32(6), branch_idx_c)
                    _outs_c.append(_throw_flare_c(s))
                    _which_c = jnp.clip(branch_idx_c, 0, 6).astype(jnp.int32)
                # --- V4 HOOK lighting end ---
                # --- V4 HOOK doors begin ---
                if params.enable_core_doors:
                    from jaxcom.mechanics.core_doors import core_door_toggle_action_offset, resolve_core_door_toggle_action
                    _door_br = len(_outs_c)
                    _outs_c.append((resolve_core_door_toggle_action(s, uid, team, self.height, self.width, params=params), jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)))
                    branch_idx_c = jnp.where(local_a == core_door_toggle_action_offset(n), jnp.int32(_door_br), branch_idx_c)
                    _which_c = jnp.clip(branch_idx_c, 0, len(_outs_c) - 1).astype(jnp.int32)
                # --- V4 HOOK doors end ---
                if self.enable_cpp_actions:  # STAY: no-op (0 TU, no turn, no reaction fire); not the reload branch
                    _stay_br = len(_outs_c)
                    _outs_c.append((s, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)))
                    branch_idx_c = jnp.where(local_a == jnp.int32(self.cpp_stay_slot), jnp.int32(_stay_br), branch_idx_c)
                    _which_c = jnp.clip(branch_idx_c, 0, len(_outs_c) - 1).astype(jnp.int32)

                def _pick_c(*cases):
                    if all(c is cases[0] for c in cases):
                        return cases[0]
                    cases = [jnp.asarray(c) for c in cases]
                    dt = cases[0].dtype
                    cases = [jnp.broadcast_to(c.astype(dt), cases[0].shape) for c in cases]
                    return jax.lax.select_n(_which_c, *cases)

                s_mid, dmg_dealt, kills_dealt, self_dmg, self_kills = jax.tree_util.tree_map(_pick_c, *_outs_c)
                # --- V4 HOOK terrain begin ---
                if params.core_destruct:
                    from jaxcom.mechanics.core_terrain import step_terrain as _v4_terrain_step
                    s_mid = _v4_terrain_step(s, s_mid, params, enemy_ids, local_a, n, do_act,
                                             **({} if _tt_on is None else dict(tile_on=_tt_on, tile_pos=_tt_pos)))
                # --- V4 HOOK terrain end ---
                # --- V4 HOOK melee begin ---
                if params.core_melee:
                    from jaxcom.mechanics.core_melee import step_melee as _v4_melee_step
                    s_mid, dmg_dealt, kills_dealt = _v4_melee_step(s, s_mid, dmg_dealt, kills_dealt, params, uid, enemy_ids, local_a, n, do_act)
                # --- V4 HOOK melee end ---
                # --- V4 HOOK stamina begin ---
                if params.core_stamina:
                    from jaxcom.mechanics.core_stamina import apply_move_energy as _v4_stamina_move
                    s_mid = _v4_stamina_move(s, s_mid, uid, local_a, do_act, params=params)
                # --- V4 HOOK stamina end ---
                # --- V4 HOOK medikit begin ---
                if params.core_medikit:
                    from jaxcom.mechanics.core_medikit import step_medikit as _v4_medikit_step
                    s_mid = _v4_medikit_step(s, s_mid, params, uid, ally_ids, local_a, n, do_act)
                # --- V4 HOOK medikit end ---
                # --- V4 HOOK prox begin ---
                if params.core_prox:
                    from jaxcom.mechanics.core_prox import step_prox as _v4_prox_step
                    s_mid, dmg_dealt, kills_dealt, self_dmg, self_kills = _v4_prox_step(
                        s, s_mid, dmg_dealt, kills_dealt, self_dmg, self_kills, params, uid, local_a, n, do_act
                    )
                # --- V4 HOOK prox end ---
                # --- V4 HOOK morale begin ---
                if params.core_exact_morale:
                    s_mid, dmg_dealt, kills_dealt, self_dmg, self_kills = _v4_mor.finish_step(
                        s, s_mid, dmg_dealt, kills_dealt, self_dmg, self_kills, uid, params.core_ballistics_v4)
                # --- V4 HOOK morale end ---

                def _rf_branch_mask(spotted_new):
                    if params.core_cpp_rules:
                        shot_fired = (
                            s_mid.stats.snap_shots[team] + s_mid.stats.aimed_shots[team] + s_mid.stats.auto_shots[team]
                        ) > (
                            s.stats.snap_shots[team] + s.stats.aimed_shots[team] + s.stats.auto_shots[team]
                        )
                        he_thrown = s_mid.stats.he_grenades_thrown[team] > s.stats.he_grenades_thrown[team]
                        kneeled_chg = s_mid.unit_kneeling[uid] != s.unit_kneeling[uid]
                        return (
                            ((branch_idx_c == 0) & (~spotted_new))
                            | ((branch_idx_c == 2) & kneeled_chg)
                            | ((branch_idx_c == 3) & shot_fired)
                            | ((branch_idx_c == 4) & he_thrown)
                        )
                    return ((branch_idx_c == 0) & (~spotted_new)) | (branch_idx_c == 2) | (branch_idx_c == 3) | (branch_idx_c == 4)

                h_c, w_c = self.height, self.width
                use_bits_s = (s_mid.core_los_bits is not None) and (s_mid.core_unit_vis_bits is not None)
                if use_bits_s:
                    # O(1) bitset FoW update for acting unit: 1 gather + 1 bitwise AND! ZERO ray marching!
                    # --- V4 HOOK lighting begin ---
                    if params.core_lighting_v4:
                        from jaxcom.mechanics.core_lighting import refresh_core_lighting_bits
                        lit_mid, dusk_mid, uvis_bits_mid = refresh_core_lighting_bits(s_mid, params, h_c, w_c)
                        u_bits_mid = uvis_bits_mid[uid]
                        s_mid = s_mid.replace(core_lit_bits=lit_mid, core_dusk_bits=dusk_mid, core_unit_vis_bits=uvis_bits_mid)
                    else:
                        uid_flat = s_mid.unit_pos[uid, 0] * jnp.int32(w_c) + s_mid.unit_pos[uid, 1]
                        u_bits_mid = unit_fov_bits(
                            s_mid.core_los_bits, uid_flat, s_mid.unit_facing[uid], s_mid.unit_alive[uid],
                            h_c, w_c, core_lit_bits=s_mid.core_lit_bits, is_night=bool(params.core_night),
                        )
                        uvis_bits_mid = set_at(s_mid.core_unit_vis_bits, uid, u_bits_mid)
                        uvis_bits_mid = jnp.where(s_mid.unit_alive[:, None], uvis_bits_mid, jnp.uint32(0))
                        s_mid = s_mid.replace(core_unit_vis_bits=uvis_bits_mid)
                    # --- V4 HOOK lighting end ---
                    # --- V4 HOOK doors begin ---
                    _door_toggled = jnp.bool_(False)
                    if params.enable_core_doors and s_mid.core_door_pos is not None:
                        from jaxcom.mechanics.core_doors import mask_fov_bits_by_doors, unit_fov_bits_core_doors
                        _door_toggled = do_act & jnp.any(s_mid.core_door_closed != s.core_door_closed)
                        _dw_mid = getattr(s_mid, "core_door_west", None)
                        _dn_mid = getattr(s_mid, "core_door_north", None)
                        if _dw_mid is not None and _dn_mid is not None:
                            _door_toggled = _door_toggled | (do_act & (jnp.any(_dw_mid != s.core_door_west) | jnp.any(_dn_mid != s.core_door_north)))
                        uid_flat_d = s_mid.unit_pos[uid, 0] * jnp.int32(w_c) + s_mid.unit_pos[uid, 1]
                        u_bits_mid = mask_fov_bits_by_doors(
                            u_bits_mid, s_mid.core_door_pos, s_mid.core_door_closed, uid_flat_d, h_c, w_c,
                            door_w=_dw_mid, door_n=_dn_mid, terrain=s_mid.terrain,
                        )
                        uvis_bits_mid = set_at(s_mid.core_unit_vis_bits, uid, u_bits_mid)
                        s_mid = s_mid.replace(core_unit_vis_bits=uvis_bits_mid)
                    # --- V4 HOOK doors end ---
                    if params.core_cpp_rules:
                        from jaxcom.mechanics import core_sight as _v4_sight_3d
                        uvis_bits_mid = _v4_sight_3d.refine_unit_vis_bits_3d(s_mid, params, s_mid.core_unit_vis_bits, active=do_act)
                        u_bits_mid = uvis_bits_mid[uid]
                        s_mid = s_mid.replace(core_unit_vis_bits=uvis_bits_mid)

                    if params.enable_spot_stop_before_rf:
                        is_real_walk = do_act & (branch_idx_c == 0) & s_mid.unit_alive[uid]
                        e_hostile_sp = s_mid.unit_alive & (s_mid.unit_team != team)
                        e_flats_all = s_mid.unit_pos[:, 0] * jnp.int32(w_c) + s_mid.unit_pos[:, 1]
                        now_vis_e = jax.vmap(lambda ef: test_bit(u_bits_mid, ef))(e_flats_all)
                        was_vis_e = s.unit_spotted_ever[team]
                        spotted_new_walk = is_real_walk & jnp.any(e_hostile_sp & (~was_vis_e) & now_vis_e)
                    else:
                        spotted_new_walk = jnp.bool_(False)
                    # --- V4 HOOK rf_sight begin ---
                    if params.core_exact_sight:
                        from jaxcom.mechanics import core_sight as _v4_sight
                        if params.core_cpp_rules:
                            spotted_new_walk = _v4_sight.new_sighting_cpp(s, s_mid, uid, do_act & (branch_idx_c == 0))
                        else:
                            spotted_new_walk = _v4_sight.new_sighting(s, s_mid, uid, do_act & (branch_idx_c == 0))
                    # --- V4 HOOK rf_sight end ---

                    if params.enable_exact_rf_triggers:
                        rf_act = do_act & _rf_branch_mask(spotted_new_walk)
                    else:
                        rf_act = do_act & (~spotted_new_walk)
                    # --- V4 HOOK doors begin ---
                    if params.enable_core_doors:
                        if params.core_cpp_rules:
                            # UnitWalkBState.cpp:253,353: walking through a door still checks RF; right-click toggle does not.
                            rf_act = rf_act & (~(_door_toggled & (branch_idx_c != jnp.int32(0))))
                        else:
                            rf_act = rf_act & (~_door_toggled)
                    # --- V4 HOOK doors end ---
                    # --- V4 HOOK morale begin ---
                    if params.core_exact_morale:
                        rf_act = _v4_mor.rf_allowed(s, do_act, rf_act)
                    # --- V4 HOOK morale end ---

                    s_after, react_dmg, react_killed = check_reaction_fire(s_mid, params, uid, geom=self.geom, act=rf_act)

                    # Branchless O(1) bitset FoW refresh for any reactor(s) that turned during RF (ZERO compact_map!)
                    rf_turned = s_after.unit_alive & (s_after.unit_facing != s_mid.unit_facing)
                    _rf_vis_chg = (
                        jnp.any(rf_turned)
                        | jnp.any(s_after.unit_alive != s_mid.unit_alive)
                        | jnp.any(s_after.unit_kneeling != s_mid.unit_kneeling)
                        | jnp.any(s_after.unit_pos != s_mid.unit_pos)
                        | _door_toggled
                    )
                    _rf_uncon_chg = (
                        jnp.any(s_after.unit_unconscious != s_mid.unit_unconscious)
                        if (s_after.unit_unconscious is not None and s_mid.unit_unconscious is not None)
                        else jnp.bool_(False)
                    )
                    # --- V4 HOOK lighting begin ---
                    if params.core_lighting_v4:
                        if params.core_cpp_rules:
                            _need_lit_fin = _rf_vis_chg | _rf_uncon_chg
                            lit_fin, dusk_fin, uvis_bits_fin = gcond(
                                _need_lit_fin,
                                lambda _: refresh_core_lighting_bits(s_after, params, h_c, w_c),
                                lambda _: (s_mid.core_lit_bits, s_mid.core_dusk_bits, s_mid.core_unit_vis_bits),
                                None,
                            )
                        else:
                            lit_fin, dusk_fin, uvis_bits_fin = refresh_core_lighting_bits(s_after, params, h_c, w_c)
                        s_after = s_after.replace(core_lit_bits=lit_fin, core_dusk_bits=dusk_fin)
                    else:
                        all_u_flats = s_after.unit_pos[:, 0] * jnp.int32(w_c) + s_after.unit_pos[:, 1]
                        refreshed_bits = unit_fov_bits(
                            s_after.core_los_bits, all_u_flats, s_after.unit_facing, s_after.unit_alive,
                            h_c, w_c, core_lit_bits=s_after.core_lit_bits, is_night=bool(params.core_night),
                        )
                        uvis_bits_fin = jnp.where(rf_turned[:, None], refreshed_bits, s_after.core_unit_vis_bits)
                        uvis_bits_fin = jnp.where(s_after.unit_alive[:, None], uvis_bits_fin, jnp.uint32(0))
                    # --- V4 HOOK lighting end ---
                    # --- V4 HOOK doors begin ---
                    if params.enable_core_doors and s_after.core_door_pos is not None:
                        from jaxcom.mechanics.core_doors import refresh_step_doors_fov_bits
                        if params.core_cpp_rules:
                            uvis_bits_fin = gwhen(
                                _rf_vis_chg,
                                lambda uv: refresh_step_doors_fov_bits(
                                    s_after, uv, rf_turned, _door_toggled, h_c, w_c,
                                    bool(params.core_night), bool(params.core_lighting_v4), active=_rf_vis_chg,
                                ),
                                uvis_bits_fin,
                            )
                        else:
                            uvis_bits_fin = refresh_step_doors_fov_bits(
                                s_after, uvis_bits_fin, rf_turned, _door_toggled, h_c, w_c,
                                bool(params.core_night), bool(params.core_lighting_v4),
                            )
                    # --- V4 HOOK doors end ---
                    if params.core_cpp_rules:
                        from jaxcom.mechanics import core_sight as _v4_sight_3d
                        uvis_bits_fin = gcond(
                            _rf_vis_chg,
                            lambda _: _v4_sight_3d.refine_unit_vis_bits_3d(s_after, params, uvis_bits_fin, active=_rf_vis_chg),
                            lambda _: s_mid.core_unit_vis_bits,
                            None,
                        )
                        uvis_bits_fin = _v4_sight_3d.apply_rf_hit_reveal_3d(
                            s_after, params, uvis_bits_fin, uid, rf_act & (branch_idx_c != jnp.int32(4))
                        )
                    tvis_bits_fin = team_vis_bits_from_units(uvis_bits_fin, s_after.unit_team, s_after.unit_alive)
                    exp_bits_fin = s_after.core_explored_bits | tvis_bits_fin

                    old_exp_cnt = jnp.sum(jax.lax.population_count(s_after.core_explored_bits[team])).astype(jnp.int32)
                    new_exp_cnt = jnp.sum(jax.lax.population_count(exp_bits_fin[team])).astype(jnp.int32)

                    # Keep bool vis/explored/unit_visible synced (unpack only acting unit + up to 2 turned reactors!)
                    # --- V4 HOOK lighting begin ---
                    if params.core_lighting_v4 or params.core_cpp_rules:
                        uvis = unpack_bits_hw(uvis_bits_fin, h_c, w_c) & s_after.unit_alive[:, None, None]
                    else:
                        uvis = set_at(s_after.unit_visible, uid, unpack_bits_hw(uvis_bits_fin[uid], h_c, w_c))
                        r0 = jnp.argmax(rf_turned)
                        has_r0 = rf_turned[r0]
                        uvis = jnp.where(has_r0, set_at(uvis, r0, unpack_bits_hw(uvis_bits_fin[r0], h_c, w_c)), uvis)
                        rf_turned2 = rf_turned & (jnp.arange(self.max_units, dtype=jnp.int32) != r0)
                        r1 = jnp.argmax(rf_turned2)
                        has_r1 = rf_turned2[r1]
                        uvis = jnp.where(has_r1, set_at(uvis, r1, unpack_bits_hw(uvis_bits_fin[r1], h_c, w_c)), uvis)
                        uvis = uvis & s_after.unit_alive[:, None, None]
                    # --- V4 HOOK lighting end ---
                    # --- V4 HOOK rf begin ---
                    if params.core_exact_rf and not (params.core_lighting_v4 or params.core_cpp_rules):
                        from jaxcom.mechanics.core_rf import refresh_core_rf_unit_visible
                        uvis = refresh_core_rf_unit_visible(s_after, uvis_bits_fin, rf_turned, uid, h_c, w_c)
                    # --- V4 HOOK rf end ---
                    # --- V4 HOOK doors begin ---
                    if params.enable_core_doors and not (params.core_lighting_v4 or params.core_cpp_rules):
                        from jaxcom.mechanics.core_doors import refresh_step_doors_uvis
                        uvis = refresh_step_doors_uvis(uvis, uvis_bits_fin, s_after.unit_alive, _door_toggled, h_c, w_c)
                    # --- V4 HOOK doors end ---

                    vis = (
                        unpack_bits_hw(tvis_bits_fin, h_c, w_c)
                        if (self.static_fow is True or params.enable_fow)
                        else jnp.ones((2, h_c, w_c), dtype=jnp.bool_)
                    )
                    new_exp = unpack_bits_hw(exp_bits_fin, h_c, w_c) if (self.static_fow is True or params.enable_fow) else vis
                    old_spot_cnt = jnp.sum(s_after.unit_spotted_ever[team])
                    new_lse, new_spotted = self._update_enemy_sightings(
                        s_after.last_seen_enemy, s_after.unit_spotted_ever, vis,
                        s_after.unit_pos, s_after.unit_team, s_after.unit_alive,
                    )
                    newly_spotted = jnp.sum(new_spotted[team]) - old_spot_cnt

                    s_after = s_after.replace(
                        visible=vis,
                        unit_visible=uvis,
                        explored=new_exp,
                        core_unit_vis_bits=uvis_bits_fin,
                        core_vis_bits=tvis_bits_fin,
                        core_explored_bits=exp_bits_fin,
                        last_seen_enemy=new_lse,
                        unit_spotted_ever=new_spotted,
                        team_step_count=s_after.team_step_count + 1,
                        total_steps=s_after.total_steps + 1,
                        stats=s_after.stats.replace(
                            tiles_explored=add_at(
                                s_after.stats.tiles_explored,
                                team,
                                (new_exp_cnt - old_exp_cnt).astype(jnp.int32),
                            )
                        ),
                    )
                    # --- V4 HOOK rf_sight begin ---
                    if params.core_exact_sight:
                        s_after = _v4_sight.remember(s, s_mid, s_after)
                    # --- V4 HOOK rf_sight end ---
                else:
                    uvis_mid, vis_mid = self._update_single_unit_vis(
                        s_mid.unit_visible, s_mid.terrain, s_mid.smoke, s_mid.light_map,
                        s_mid.unit_pos, s_mid.unit_facing, s_mid.unit_team, s_mid.unit_alive, uid, params,
                    )
                    if params.enable_spot_stop_before_rf:
                        is_real_walk = do_act & (branch_idx_c == 0) & s_mid.unit_alive[uid]
                        e_hostile_sp = s_mid.unit_alive & (s_mid.unit_team != team)
                        now_vis_e = uvis_mid[uid, s_mid.unit_pos[:, 0], s_mid.unit_pos[:, 1]]
                        was_vis_e = s.unit_spotted_ever[team]
                        spotted_new_walk = is_real_walk & jnp.any(e_hostile_sp & (~was_vis_e) & now_vis_e)
                    else:
                        spotted_new_walk = jnp.bool_(False)

                    if params.enable_exact_rf_triggers:
                        rf_act = do_act & _rf_branch_mask(spotted_new_walk)
                    else:
                        rf_act = do_act & (~spotted_new_walk)
                    s_after, react_dmg, react_killed = check_reaction_fire(s_mid, params, uid, geom=self.geom, act=rf_act)
                    uvis = uvis_mid & s_after.unit_alive[:, None, None]
                    t0 = jnp.any(uvis & (s_after.unit_team == 0)[:, None, None], axis=0)
                    t1 = jnp.any(uvis & (s_after.unit_team == 1)[:, None, None], axis=0)
                    vis = jnp.stack([t0, t1], axis=0) if (self.static_fow is True or params.enable_fow) else jnp.ones((2, h_c, w_c), dtype=jnp.bool_)
                    old_exp_cnt = jnp.sum(s_after.explored[team])
                    new_exp = s_after.explored | vis
                    new_exp_cnt = jnp.sum(new_exp[team])
                    old_spot_cnt = jnp.sum(s_after.unit_spotted_ever[team])
                    new_lse, new_spotted = self._update_enemy_sightings(
                        s_after.last_seen_enemy, s_after.unit_spotted_ever, vis,
                        s_after.unit_pos, s_after.unit_team, s_after.unit_alive,
                    )
                    newly_spotted = jnp.sum(new_spotted[team]) - old_spot_cnt
                    s_after = s_after.replace(
                        visible=vis,
                        unit_visible=uvis,
                        explored=new_exp,
                        last_seen_enemy=new_lse,
                        unit_spotted_ever=new_spotted,
                        team_step_count=s_after.team_step_count + 1,
                        total_steps=s_after.total_steps + 1,
                        stats=s_after.stats.replace(
                            tiles_explored=add_at(
                                s_after.stats.tiles_explored,
                                team,
                                (new_exp_cnt - old_exp_cnt).astype(jnp.int32),
                            )
                        ),
                    )

                is_pure_turn = (local_a == 8) | (local_a == 9)
                spin_pen = jnp.where(is_pure_turn & (newly_spotted == 0), jnp.float32(0.035), jnp.float32(0.0))
                any_vis_enemy = jnp.any(s.unit_alive & (s.unit_team != team) & s.visible[team][s.unit_pos[:, 0], s.unit_pos[:, 1]])
                wasted_kneel_pen = jnp.where(
                    (branch_idx_c == 2) & ((~any_vis_enemy) | s.unit_kneeling[uid]),
                    jnp.float32(0.04),
                    jnp.float32(0.0),
                )
                exp_gain = jnp.where(branch_idx_c == 0, jnp.maximum(0, new_exp_cnt - old_exp_cnt).astype(jnp.float32), jnp.float32(0.0))
                exp_per_tile = jnp.float32(0.12 / float(self.height * self.width))
                r_actor = (
                    params.alpha_shaping * (
                        params.dmg_weight * dmg_dealt.astype(jnp.float32)
                        + params.kill_weight * kills_dealt.astype(jnp.float32)
                        + params.spot_weight * newly_spotted.astype(jnp.float32)
                        + exp_per_tile * exp_gain
                        - params.dmg_weight * (react_dmg + self_dmg).astype(jnp.float32)
                        - params.death_weight * (react_killed + self_kills).astype(jnp.float32)
                    )
                    - spin_pen
                    - wasted_kneel_pen
                )
                r_opp = (
                    params.alpha_shaping * (
                        params.dmg_weight * (react_dmg + self_dmg).astype(jnp.float32)
                        + params.kill_weight * (react_killed + self_kills).astype(jnp.float32)
                        - params.dmg_weight * dmg_dealt.astype(jnp.float32)
                        - params.death_weight * kills_dealt.astype(jnp.float32)
                    )
                )
                rewards = jnp.where(
                    team == 0,
                    jnp.array([r_actor, r_opp], dtype=jnp.float32),
                    jnp.array([r_opp, r_actor], dtype=jnp.float32),
                )
                return s_after, rewards, _z_light_step, _z_light_step, _z_light_step, _z_light_step

            # Branch 1: Move (0..7) OR Open Adjacent Closed Door (Stage 3)!
            def _move(s_in: EnvState):
                d = local_a
                old_pos = s_in.unit_pos[uid]
                new_pos = old_pos + jnp.array([DIR_DY[d], DIR_DX[d]], dtype=jnp.int32)
                is_door = params.enable_doors & (s_in.terrain[new_pos[0], new_pos[1]] == TILE_DOOR_CLOSED)
                climb_tu = jnp.where(
                    jnp.asarray(params.enable_elevation, dtype=jnp.bool_) & (~is_door) & (~s_in.unit_is_flying[uid])
                    & (s_in.terrain_elev[new_pos[0], new_pos[1]] > s_in.terrain_elev[old_pos[0], old_pos[1]]),
                    jnp.int32(2),
                    jnp.int32(0),
                )
                if params.enable_terrain_tu_costs and s_in.terrain_tu_cost is not None:
                    tile_orth_m = jnp.where(
                        s_in.unit_is_flying[uid],
                        jnp.int32(4),
                        jnp.maximum(jnp.int32(4), s_in.terrain_tu_cost[new_pos[0], new_pos[1]].astype(jnp.int32)),
                    )
                    step_tu_m = jnp.where((d % 2) == 1, (tile_orth_m * 3) // 2, tile_orth_m)
                    move_tu = jnp.where(is_door, jnp.int32(4), step_tu_m + climb_tu)
                else:
                    move_tu = jnp.where(is_door, jnp.int32(4), jnp.where((d % 2) == 1, jnp.int32(6), jnp.int32(4)) + climb_tu)
                if params.enable_free_walk_turn:
                    # OpenXcom UnitWalkBState.cpp:340-348: turning during walking costs 0 TU.
                    cost = move_tu
                else:
                    cost = turn_steps(s_in.unit_facing[uid], d) + move_tu
                if params.enable_kneel_standup:
                    # OpenXcom UnitWalkBState.cpp:85-101 & BattlescapeGame.cpp:331:
                    # Walking while kneeling forces an 8-TU stand-up (0 EU) and clears unit_kneeling.
                    cost = cost + jnp.where(s_in.unit_kneeling[uid] & (~is_door), jnp.int32(8), jnp.int32(0))
                eu_cost = jnp.where(params.enable_stamina & (~is_door), move_tu // 2, jnp.int32(0))
                if params.enable_edge_walls and s_in.edge_w is not None:
                    _, e_wallc_s, e_ufo_s, e_ufo_tu_s, e_found_s, e_slot_s, e_fy_s, e_fx_s = self._edge_move_info(
                        s_in, params, None, uid, old_pos, d, need_blocked=False
                    )
                    e_ufo_s = e_ufo_s & (~is_door)
                    # UFO edge door: TileEngine::unitOpensDoor charges the door TU, the unit turns and waits in place
                    ufo_cost_s = e_ufo_tu_s if params.enable_free_walk_turn else (turn_steps(s_in.unit_facing[uid], d) + e_ufo_tu_s)
                    cost = jnp.where(e_ufo_s, ufo_cost_s, cost + jnp.where(is_door, jnp.int32(0), e_wallc_s))
                    eu_cost = jnp.where(
                        params.enable_stamina & (~is_door) & (~e_ufo_s), (move_tu + e_wallc_s) // 2, jnp.int32(0)
                    )
                    # hinged doors open (Tile::openDoor -> altMCD) and the unit walks through; UFO doors open in place
                    new_ew_s, new_en_s = EW.open_door_at(
                        s_in.edge_w, s_in.edge_n, e_found_s & (~is_door), e_ufo_s, e_slot_s, e_fy_s, e_fx_s
                    )
                    is_door = is_door | e_ufo_s
                else:
                    e_ufo_s = jnp.bool_(False)

                # If closed door: open it in-place (unit stays at old_pos to peek/shoot/react!)
                # Linked double sliding doors (OpenXcom UFO power doors): also open adjacent paired door panel!
                final_pos = jnp.where(is_door, old_pos, new_pos)
                # Only center + 4 orthogonal neighbors can ever match door_open_mask (no 40x40 meshgrid!)
                _dy5 = jnp.array([0, -1, 1, 0, 0], dtype=jnp.int32)
                _dx5 = jnp.array([0, 0, 0, -1, 1], dtype=jnp.int32)
                ny5 = new_pos[0] + _dy5
                nx5 = new_pos[1] + _dx5
                inb5 = (ny5 >= 0) & (ny5 < self.height) & (nx5 >= 0) & (nx5 < self.width)
                cy5 = jnp.clip(ny5, 0, self.height - 1)
                cx5 = jnp.clip(nx5, 0, self.width - 1)
                t5 = s_in.terrain[cy5, cx5]
                if params.enable_door_types:
                    # OpenXcom TileEngine.cpp:2104-2107: only UFO sliding doors (door_orig_mask=True) open paired adjacent panels;
                    # hinged doors (door_orig_mask=False) open only the single targeted tile.
                    is_ufo_d = s_in.door_orig_mask[new_pos[0], new_pos[1]]
                    same5 = jnp.array([True, False, False, False, False], dtype=jnp.bool_)
                    adj_ufo5 = s_in.door_orig_mask[cy5, cx5]
                    open5 = is_door & inb5 & (t5 == TILE_DOOR_CLOSED) & jnp.where(is_ufo_d, adj_ufo5, same5)
                else:
                    open5 = is_door & inb5 & (t5 == TILE_DOOR_CLOSED)
                ys_m = jnp.arange(self.height, dtype=jnp.int32)[:, None]
                xs_m = jnp.arange(self.width, dtype=jnp.int32)[None, :]
                cy0, cx0 = new_pos[0], new_pos[1]
                same_y = ys_m == cy0
                same_x = xs_m == cx0
                open_mask_2d = (
                    (open5[0] & same_y & same_x)
                    | (open5[1] & (ys_m == cy0 - 1) & same_x)
                    | (open5[2] & (ys_m == cy0 + 1) & same_x)
                    | (open5[3] & same_y & (xs_m == cx0 - 1))
                    | (open5[4] & same_y & (xs_m == cx0 + 1))
                )
                new_terrain = jnp.where(open_mask_2d, jnp.uint8(TILE_OPEN), s_in.terrain)
                new_thp = jnp.where(open_mask_2d, jnp.int16(0), s_in.terrain_hp)
                if params.enable_large_unit_footprint:
                    is_lrg_m = s_in.unit_is_large[uid]
                    cleared_grid = stamp_grid_unit(s_in.unit_grid, old_pos, is_lrg_m, jnp.int8(-1))
                    walked_grid = stamp_grid_unit(cleared_grid, new_pos, is_lrg_m, uid.astype(jnp.int8))
                else:
                    walked_grid = set_at(
                        set_at(s_in.unit_grid, (old_pos[0], old_pos[1]), jnp.int8(-1)),
                        (new_pos[0], new_pos[1]), uid.astype(jnp.int8),
                    )
                new_grid = jnp.where(is_door, s_in.unit_grid, walked_grid)
                new_stats = s_in.stats.replace(
                    tiles_moved=add_at(s_in.stats.tiles_moved, team, (~is_door).astype(jnp.int32)),
                    doors_opened=add_at(s_in.stats.doors_opened, team, is_door.astype(jnp.int32)),
                )
                if params.enable_edge_walls and s_in.edge_w is not None:
                    new_terrain = jnp.where(e_ufo_s, s_in.terrain, new_terrain)
                    new_thp = jnp.where(e_ufo_s, s_in.terrain_hp, new_thp)
                    # hinged edge doors opened while walking through also count as opened doors
                    new_stats = new_stats.replace(
                        doors_opened=add_at(new_stats.doors_opened, team, (e_found_s & (~is_door)).astype(jnp.int32))
                    )
                m_upd = {
                    "terrain": new_terrain,
                    "terrain_hp": new_thp,
                    "unit_pos": set_at(s_in.unit_pos, uid, final_pos),
                    "unit_facing": set_at(s_in.unit_facing, uid, d),
                    "unit_tu": set_at(s_in.unit_tu, uid, jnp.maximum(0, s_in.unit_tu[uid] - cost)),
                    "unit_energy": set_at(s_in.unit_energy, uid, jnp.maximum(0, s_in.unit_energy[uid] - eu_cost)),
                    "unit_grid": new_grid,
                    "stats": new_stats,
                }
                if params.enable_edge_walls and s_in.edge_w is not None:
                    m_upd["edge_w"] = new_ew_s
                    m_upd["edge_n"] = new_en_s
                if params.enable_exact_xcom1_rules_and_cqc and params.enable_hwp_turret and s_in.unit_turret_facing is not None:
                    # OpenXcom BattleUnit.cpp:829-855: turning hull while walking carries the turret along by the same delta!
                    hull_delta = (d - s_in.unit_facing[uid]) % 8
                    new_tur_w = (s_in.unit_turret_facing[uid].astype(jnp.int32) + hull_delta) % 8
                    m_upd["unit_turret_facing"] = set_at(s_in.unit_turret_facing, uid, new_tur_w.astype(jnp.int8))
                if params.enable_kneel_standup:
                    m_upd["unit_kneeling"] = set_at(
                        s_in.unit_kneeling,
                        uid,
                        jnp.where(is_door, s_in.unit_kneeling[uid], jnp.bool_(False)),
                    )
                if params.enable_motion_scanner and s_in.unit_motion_points is not None:
                    # OpenXcom BattleUnit.cpp:710-723: moving adds +3 (Sectoid), +4 (human/tall), +30 (2x2 large) motion points
                    mp_add = jnp.where(
                        is_door,
                        jnp.int16(0),
                        motion_points_for_step(s_in.unit_is_large[uid], s_in.unit_species[uid]),
                    )
                    m_upd["unit_motion_points"] = set_at(s_in.unit_motion_points, uid, s_in.unit_motion_points[uid] + mp_add)
                s_out = s_in.replace(**m_upd)
                if params.enable_multi_storey and s_out.terrain_3d is not None:
                    uz_m = s_out.unit_z[uid]
                    # Update 3D door opening & 3D unit_grid_3d on floor uz_m
                    is_door_3 = params.enable_doors & (s_in.terrain_3d[uz_m, new_pos[0], new_pos[1]] == TILE_DOOR_CLOSED)
                    t3_m = jnp.where(
                        is_door_3,
                        s_in.terrain_3d.at[uz_m, new_pos[0], new_pos[1]].set(jnp.uint8(TILE_OPEN)),
                        s_in.terrain_3d,
                    )
                    thp3_m = jnp.where(
                        is_door_3,
                        s_in.terrain_hp_3d.at[uz_m, new_pos[0], new_pos[1]].set(jnp.int16(0)),
                        s_in.terrain_hp_3d,
                    )
                    g3_w = s_in.unit_grid_3d.at[uz_m, old_pos[0], old_pos[1]].set(jnp.int8(-1)).at[uz_m, new_pos[0], new_pos[1]].set(uid.astype(jnp.int8))
                    g3_m = jnp.where(is_door_3, s_in.unit_grid_3d, g3_w)
                    s_out = s_out.replace(
                        terrain_3d=t3_m,
                        terrain_hp_3d=thp3_m,
                        terrain=t3_m[0],
                        terrain_hp=thp3_m[0],
                        unit_grid_3d=g3_m,
                        unit_grid=jnp.max(g3_m, axis=0),
                    )
                    s_out = apply_gravity_3d(s_out, params)
                # Stage 3.5: Check Proximity Mines (3x3 movement trigger) & Fire step-in burn!
                s_out, mine_self_dmg, mine_self_kills = check_proximity_mine_trigger(s_out, params, uid, act=br_act(0))
                if isinstance(params.enable_exact_zombify_psi_and_blast, bool) and params.enable_exact_zombify_psi_and_blast:
                    # SupSuper UnitWalkBState.cpp: walking onto fire deals NO instant step fire damage (fire ticks on prepareNewTurn)!
                    # Statically skip dead stamp_grid_unit / hatch_dead_zombies / apply_casualty_morale / 4 dead replaces;
                    # preserve exact Silacoid burn-floor & RNG split(4)[0] advance in 1 coalesced replace.
                    post_m_upd = {}
                    if params.enable_exact_species_abilities:
                        is_silacoid_m = s_out.unit_species[uid] == SPECIES_SILACOID
                        burn_tile = params.enable_fire & (~is_door) & s_out.unit_alive[uid] & is_silacoid_m
                        if params.enable_oxce_vision_and_flammability and s_out.tile_flammability is not None and s_out.tile_fuel is not None:
                            burn_tile = burn_tile & (s_out.tile_flammability[final_pos[0], final_pos[1]] != 255) & (s_out.tile_fuel[final_pos[0], final_pos[1]] > 0)
                        post_m_upd["fire"] = jnp.where(
                            burn_tile,
                            set_at(s_out.fire, (final_pos[0], final_pos[1]), jnp.maximum(s_out.fire[final_pos[0], final_pos[1]], jnp.uint8(3))),
                            s_out.fire,
                        )
                    if params.enable_exact_fire_smoke:
                        post_m_upd["rng"] = jax.random.split(s_out.rng, 4)[0]
                    if post_m_upd:
                        s_out = s_out.replace(**post_m_upd)
                    return s_out, jnp.int32(0), jnp.int32(0), mine_self_dmg, mine_self_kills
                on_fire = params.enable_fire & (~is_door) & s_out.unit_alive[uid] & (s_out.fire[final_pos[0], final_pos[1]] > 0)
                if params.enable_exact_zombify_psi_and_blast:
                    on_fire = jnp.bool_(False)
                post_m_upd = {}
                if params.enable_exact_species_abilities:
                    # UnitWalkBState.cpp:181-186 (SPECAB_BURNFLOOR): Silacoid is fire-immune and ignites walkable flammable tiles!
                    is_silacoid_m = s_out.unit_species[uid] == SPECIES_SILACOID
                    on_fire = on_fire & (~is_silacoid_m)
                    burn_tile = params.enable_fire & (~is_door) & s_out.unit_alive[uid] & is_silacoid_m
                    if params.enable_oxce_vision_and_flammability and s_out.tile_flammability is not None and s_out.tile_fuel is not None:
                        burn_tile = burn_tile & (s_out.tile_flammability[final_pos[0], final_pos[1]] != 255) & (s_out.tile_fuel[final_pos[0], final_pos[1]] > 0)
                    post_m_upd["fire"] = jnp.where(
                        burn_tile,
                        set_at(s_out.fire, (final_pos[0], final_pos[1]), jnp.maximum(s_out.fire[final_pos[0], final_pos[1]], jnp.uint8(3))),
                        s_out.fire,
                    )
                if params.enable_exact_fire_smoke:
                    # OpenXcom UnitWalkBState.cpp:253 & BattleUnit.cpp:1106-1116:
                    # Stepping into fire ignores armor (uses DT_IN modifier only: Power/Flying Suit = 0.0 -> 0 dmg & 0 ignition!)
                    rng_fm, k_fb_m, k_fi_p, k_fi_t = jax.random.split(s_out.rng, 4)
                    f_dmod_m = params.rules.armor_dmg_mod_exact[s_out.unit_armor_id[uid], 2]
                    f_roll_m = jax.random.randint(k_fb_m, (), 5, 11)
                    fire_dmg = jnp.where(on_fire, jnp.floor(f_roll_m.astype(jnp.float32) * f_dmod_m).astype(jnp.int32), jnp.int32(0))
                    max_b_m = jnp.floor(5.0 * f_dmod_m).astype(jnp.int32)
                    ign_m = jnp.asarray(params.enable_unit_ignition, dtype=jnp.bool_) & on_fire & (max_b_m > 0) & (jax.random.uniform(k_fi_p) < (0.40 * f_dmod_m))
                    ign_dur_m = jax.random.randint(k_fi_t, (), 1, jnp.maximum(2, max_b_m + 1)).astype(jnp.int8)
                    new_uf_m = jnp.where(ign_m, jnp.maximum(s_out.unit_fire_turns[uid], ign_dur_m), s_out.unit_fire_turns[uid])
                    post_m_upd["rng"] = rng_fm
                    post_m_upd["unit_fire_turns"] = set_at(s_out.unit_fire_turns, uid, new_uf_m)
                else:
                    fire_dmg = jnp.where(on_fire, jnp.maximum(1, jnp.int32(6) - s_out.unit_armor[uid, 0] // 4), jnp.int32(0))
                new_hp_f = jnp.maximum(0, s_out.unit_hp[uid] - fire_dmg)
                fire_kill = on_fire & (new_hp_f <= 0)
                if params.enable_large_unit_footprint:
                    fire_clr_grid = stamp_grid_unit(s_out.unit_grid, final_pos, s_out.unit_is_large[uid], jnp.int8(-1))
                else:
                    fire_clr_grid = set_at(s_out.unit_grid, (final_pos[0], final_pos[1]), jnp.int8(-1))
                prev_alive_f = s_out.unit_alive
                post_m_upd.update(
                    unit_hp=set_at(s_out.unit_hp, uid, new_hp_f),
                    unit_alive=set_at(s_out.unit_alive, uid, s_out.unit_alive[uid] & (~fire_kill)),
                    unit_grid=jnp.where(fire_kill, fire_clr_grid, s_out.unit_grid),
                    stats=s_out.stats.replace(fire_damage_dealt=add_at(s_out.stats.fire_damage_dealt, opp, fire_dmg)),
                )
                s_out = s_out.replace(**post_m_upd)
                if params.enable_exact_zombification:
                    fk_vec = (jnp.arange(self.max_units, dtype=jnp.int32) == uid) & fire_kill
                    s_out = hatch_dead_zombies(s_out, params, fk_vec)
                if params.enable_exact_morale_panic or params.enable_officer_morale_and_full_panic:
                    fk_vec_m = (jnp.arange(self.max_units, dtype=jnp.int32) == uid) & fire_kill
                    s_out = s_out.replace(
                        unit_morale=apply_casualty_morale(
                            s_out.unit_morale, prev_alive_f, s_out.unit_orig_team, s_out.unit_team,
                            s_out.unit_bravery, s_out.unit_is_large, params, fk_vec_m, killer_idx=None,
                            unit_rank=s_out.unit_rank,
                        )
                    )
                return s_out, jnp.int32(0), jnp.int32(0), mine_self_dmg + fire_dmg, mine_self_kills + fire_kill.astype(jnp.int32)

            # Branch 2: Turn L/R (8, 9)
            def _turn(s_in: EnvState):
                delta = jnp.where(local_a == 8, jnp.int32(-1), jnp.int32(1))
                if params.enable_hwp_turret and s_in.unit_turret_facing is not None:
                    is_hwp_t = (s_in.unit_species[uid] == SPECIES_HWP) | (s_in.unit_species[uid] == SPECIES_HOVERTANK)
                    if params.enable_exact_xcom1_rules_and_cqc:
                        # OpenXcom UnitTurnBState.cpp:68 & BattleUnit.cpp:829-855: standalone Turn rotates BOTH hull and turret together!
                        new_hull = (s_in.unit_facing[uid] + delta) % 8
                        new_tur = (s_in.unit_turret_facing[uid].astype(jnp.int32) + delta) % 8
                        s_out = s_in.replace(
                            unit_facing=set_at(s_in.unit_facing, uid, new_hull),
                            unit_turret_facing=set_at(s_in.unit_turret_facing, uid, new_tur.astype(jnp.int8)),
                            unit_tu=set_at(s_in.unit_tu, uid, jnp.maximum(0, s_in.unit_tu[uid] - 1)),
                        )
                    else:
                        # Legacy HWP standalone Turn rotates turret independently of chassis hull
                        cur_dir = jnp.where(is_hwp_t, s_in.unit_turret_facing[uid].astype(jnp.int32), s_in.unit_facing[uid])
                        new_dir = (cur_dir + delta) % 8
                        new_hull = jnp.where(is_hwp_t, s_in.unit_facing[uid], new_dir)
                        s_out = s_in.replace(
                            unit_facing=set_at(s_in.unit_facing, uid, new_hull),
                            unit_turret_facing=set_at(s_in.unit_turret_facing, uid, new_dir.astype(jnp.int8)),
                            unit_tu=set_at(s_in.unit_tu, uid, jnp.maximum(0, s_in.unit_tu[uid] - 1)),
                        )
                else:
                    new_f = (s_in.unit_facing[uid] + delta) % 8
                    s_out = s_in.replace(
                        unit_facing=set_at(s_in.unit_facing, uid, new_f),
                        unit_tu=set_at(s_in.unit_tu, uid, jnp.maximum(0, s_in.unit_tu[uid] - 1)),
                    )
                return s_out, jnp.int32(0), jnp.int32(0)

            # Branch 3: Toggle Kneel (10)
            def _kneel(s_in: EnvState):
                kn = s_in.unit_kneeling[uid]
                cost = jnp.where(kn, jnp.int32(8), jnp.int32(4))
                s_out = s_in.replace(
                    unit_kneeling=set_at(s_in.unit_kneeling, uid, ~kn),
                    unit_tu=set_at(s_in.unit_tu, uid, jnp.maximum(0, s_in.unit_tu[uid] - cost)),
                )
                return s_out, jnp.int32(0), jnp.int32(0)

            # Branch 4: Shoot Snap / Aimed / Auto (11..11+3N-1)
            def _shoot(s_in: EnvState):
                fire_idx = local_a - 11
                mode = fire_idx // n  # 0=SNAP, 1=AIMED, 2=AUTO
                local_e = fire_idx % n
                eid = enemy_ids[local_e]
                is_shoot_br = br_act(3)
                is_blaster_shot = (
                    ((s_in.unit_weapon_id[uid] == WEAPON_BLASTER_LAUNCHER) | (s_in.unit_weapon_id[uid] == WEAPON_HWP_FUSION)) & (mode == 1)
                    if params.enable_blaster_waypoints
                    else jnp.bool_(False)
                )
                do_blaster = is_shoot_br & is_blaster_shot
                epos_e = s_in.unit_pos[eid]
                is_blind = (
                    ~s_in.visible[team, epos_e[0], epos_e[1]]
                    if params.enable_free_fire
                    else jnp.bool_(False)
                )
                do_blind = is_shoot_br & (~is_blaster_shot) & is_blind
                do_vis = is_shoot_br & (~is_blaster_shot) & (~is_blind)

                # Visible fire: ~100% taken at B=512-1024; traced once (was 4x via nested gcond).
                ally_mask = s_in.unit_team == team
                hp_before = jnp.sum(jnp.where(ally_mask, s_in.unit_hp, 0))
                alive_before = jnp.sum(ally_mask & s_in.unit_alive)
                s_o, dd, kd = resolve_fire_action(s_in, params, uid, eid, mode, jnp.bool_(False), act=do_vis)
                hp_after = jnp.sum(jnp.where(ally_mask, s_o.unit_hp, 0))
                alive_after = jnp.sum(ally_mask & s_o.unit_alive)
                ff_dmg = jnp.maximum(0, hp_before - hp_after).astype(jnp.int32)
                ff_kills = jnp.maximum(0, alive_before - alive_after).astype(jnp.int32)
                out = (s_o, dd, kd, ff_dmg, ff_kills)

                # Blind fire into smoke/darkness: ~100% taken at B=512-1024 -> branchless _select_tree
                # (0 host D2H sync, traced once instead of 2x).
                if params.enable_free_fire:
                    mode_blind = jnp.where(do_blind, mode, jnp.int32(0))
                    out = _select_tree(do_blind, resolve_free_fire_tile(s_in, params, uid, epos_e, mode_blind, act=do_blind), out)

                # Blaster Launcher aimed shot: 0% taken in standard games -> keep gwhen, now loop-free so
                # XLA lowers it inside kCommandBuffer (GPU-side set_case_condition, 0 host D2H sync).
                if params.enable_blaster_waypoints:
                    out = gwhen(do_blaster, lambda _: resolve_blaster_launch(s_in, params, uid, epos_e), out)

                return out

            # Branch 5: Throw HE / Alien Grenade at enemy slot (11+3N..11+4N-1)
            def _throw_he(s_in: EnvState):
                local_e = local_a - (11 + 3 * n)
                eid = enemy_ids[local_e]
                if params.enable_multi_storey and s_in.terrain_3d is not None:
                    tu_c = get_grenade_tu_cost(s_in.unit_max_tu[uid], params)
                    he_p = jnp.where(params.asymmetric_mode & (team == 1), jnp.int32(params.rules.alien_grenade_power), jnp.int32(params.rules.he_grenade_power))
                    s_spent = s_in.replace(
                        unit_tu=set_at(s_in.unit_tu, uid, jnp.maximum(0, s_in.unit_tu[uid] - tu_c)),
                        unit_he_grenades=set_at(s_in.unit_he_grenades, uid, jnp.maximum(0, s_in.unit_he_grenades[uid] - 1)),
                        stats=s_in.stats.replace(he_grenades_thrown=add_at(s_in.stats.he_grenades_thrown, team, 1)),
                    )
                    ep_t = s_in.unit_pos[eid]
                    return explode_3d(s_spent, params, team, s_in.unit_z[eid], ep_t[0], ep_t[1], he_p)
                return resolve_he_grenade(s_in, params, uid, s_in.unit_pos[eid], act=br_act(4))

            # (fuse2) the inventory draw (after_use) of this branch is applied once after the branch pick.

            # Branch 6: Throw Smoke Grenade on self (11+4N)
            def _throw_smoke(s_in: EnvState):
                s_o = resolve_smoke_grenade(s_in, params, uid, s_in.unit_pos[uid])
                return s_o, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)

            # (fuse2) the inventory draw (after_use) of this branch is applied once after the branch pick.

            # Branch 7: Throw Electro-Flare 5 tiles forward along facing (12+4N, Stage 3 night missions)
            def _throw_flare(s_in: EnvState):
                f = s_in.unit_facing[uid]
                p = s_in.unit_pos[uid]
                fy = jnp.clip(p[0] + DIR_DY[f] * 5, 0, self.height - 1)
                fx = jnp.clip(p[1] + DIR_DX[f] * 5, 0, self.width - 1)
                f_tgt = jnp.array([fy, fx], dtype=jnp.int32)
                if params.enable_throw_arc_block:
                    f_tgt = clamp_throw_to_wall(s_in.terrain, p, f_tgt)
                s_o = resolve_electro_flare(s_in, params, uid, f_tgt)
                return s_o, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)

            # (fuse2) the inventory draw (after_use) of this branch is applied once after the branch pick.

            # Branch 8: Reload Weapon (13+4N, Stage 3.5: 15 TU) OR Motion Scanner (25% TU when enable_motion_scanner=True)
            def _reload(s_in: EnvState):
                wid_r = s_in.unit_weapon_id[uid]
                clip_sz = params.rules.weapon_clip_size[jnp.maximum(jnp.int32(0), wid_r)]
                _inv_on_r = params.enable_full_inventory and (s_in.unit_inv_slot is not None)
                rel_ex_r = reload_extra_tu(s_in, uid) if _inv_on_r else jnp.int32(0)
                do_std_reload = (
                    (wid_r >= 0)
                    & jnp.asarray(params.enable_reload, dtype=jnp.bool_)
                    & (clip_sz > 0)
                    & (s_in.unit_ammo[uid] < clip_sz)
                    & (s_in.unit_spare_clips[uid] > 0)
                    & (s_in.unit_tu[uid] >= params.rules.reload_tu + rel_ex_r)
                )
                inv_ex_r = jnp.where(do_std_reload, rel_ex_r, jnp.int32(0)) if _inv_on_r else jnp.int32(0)
                s_rel = s_in.replace(
                    unit_ammo=set_at(s_in.unit_ammo, uid, clip_sz),
                    unit_spare_clips=set_at(s_in.unit_spare_clips, uid, jnp.maximum(0, s_in.unit_spare_clips[uid] - 1)),
                    unit_tu=set_at(s_in.unit_tu, uid, jnp.maximum(0, s_in.unit_tu[uid] - params.rules.reload_tu)),
                    stats=s_in.stats.replace(reloads=add_at(s_in.stats.reloads, team, 1)),
                )
                if _inv_on_r:
                    # load the chosen clip's own rounds; the unloaded partial clip stays in the inventory
                    s_rel = reload_apply(s_in, s_rel, uid, do_std_reload)
                if params.enable_motion_scanner:
                    s_scan = use_motion_scanner(s_in, params, uid)
                    s_o = jax.tree_util.tree_map(
                        lambda a, b: a if a is b else jnp.where(do_std_reload, a, b),
                        s_rel, s_scan,
                    )
                else:
                    s_o = s_rel
                if params.enable_secondary_inventory and s_in.unit_sec_weapon_id is not None:
                    # Prefer weapon swap (4 TU) when not doing standard reload & (no scanner OR primary empty OR enemies visible)
                    pri_empty = (clip_sz > 0) & (s_in.unit_ammo[uid] <= 0)
                    any_vis_sw = jnp.any(s_in.unit_alive & (s_in.unit_team != team) & s_in.visible[team][s_in.unit_pos[:, 0], s_in.unit_pos[:, 1]])
                    scan_pref = (
                        jnp.asarray(params.enable_motion_scanner, dtype=jnp.bool_)
                        & (team == 0)
                        & (~pri_empty)
                        & (~any_vis_sw)
                        & (jnp.max(s_in.scanner_ping_map[team]) == 0 if s_in.scanner_ping_map is not None else jnp.bool_(False))
                    )
                    swap_ex_r = swap_extra_tu(s_in, uid, SWAP_WEAPON_TU_COST, params.inventory_ai_teams) if _inv_on_r else jnp.int32(0)
                    do_swap = (
                        (~do_std_reload)
                        & (~scan_pref)
                        & (~s_in.unit_is_large[uid])
                        & (s_in.unit_sec_weapon_id[uid] >= 0)
                        & (s_in.unit_tu[uid] >= SWAP_WEAPON_TU_COST + swap_ex_r)
                    )
                    if _inv_on_r:
                        inv_ex_r = jnp.where(do_swap, swap_ex_r, inv_ex_r)
                    s_swap = swap_secondary_weapon(s_in, params, uid)
                    s_o = jax.tree_util.tree_map(
                        lambda a, b: a if a is b else jnp.where(do_swap, a, b),
                        s_swap, s_o,
                    )
                if params.enable_ground_loot and s_in.ground_weapon_id is not None:
                    up_p = s_in.unit_pos[uid]
                    pick_ex_r = pickup_extra_tu(s_in, uid) if _inv_on_r else jnp.int32(0)
                    do_pick = (
                        (~s_in.unit_is_large[uid])
                        & (s_in.ground_weapon_id[up_p[0], up_p[1]] >= 0)
                        & (s_in.unit_tu[uid] >= PICKUP_TU_COST + pick_ex_r)
                    )
                    s_pick = pickup_ground_weapon(s_in, params, uid)
                    s_o = jax.tree_util.tree_map(
                        lambda a, b: a if a is b else jnp.where(do_pick, a, b),
                        s_pick, s_o,
                    )
                    if _inv_on_r:
                        inv_ex_r = jnp.where(do_pick, pick_ex_r, inv_ex_r)
                if _inv_on_r:
                    # Inventory.cpp:833 (unload 8 before re-loading), inventories.rul weapon switch / pickup+drop costs
                    s_o = charge_extra(s_in, s_o, uid, inv_ex_r)
                return s_o, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)

            # Branch 9: Melee / Stun Rod nearest adjacent enemy (14+4N, Stage 3.5)
            def _melee(s_in: EnvState):
                e_ids = enemy_ids
                ep = s_in.unit_pos[e_ids]
                up = s_in.unit_pos[uid]
                e_hostile = (s_in.unit_team[e_ids] != team) if dyn_slots else jnp.ones((n,), dtype=jnp.bool_)
                if params.enable_large_unit_footprint:
                    offs = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32)
                    ep4 = ep[:, None, :] + offs[None, :, :]
                    ep4_y = jnp.minimum(self.height - 1, ep4[:, :, 0])
                    ep4_x = jnp.minimum(self.width - 1, ep4[:, :, 1])
                    t_act = jnp.array([True, False, False, False], dtype=jnp.bool_)[None, :] | s_in.unit_is_large[e_ids][:, None]
                    if params.enable_exact_melee:
                        ep4_cl = jnp.stack([ep4_y, ep4_x], axis=-1)
                        adj4 = is_valid_melee_pair(s_in.terrain, up, ep4_cl) & t_act
                    else:
                        adj4 = (jnp.maximum(jnp.abs(ep4_y - up[0]), jnp.abs(ep4_x - up[1])) == 1) & t_act
                    vis4 = s_in.visible[team, ep4_y, ep4_x] & t_act
                    elig = s_in.unit_alive[e_ids] & e_hostile & jnp.any(vis4, axis=-1) & jnp.any(adj4, axis=-1)
                    if params.enable_full_xcom1_roster:
                        is_reap_ex = s_in.unit_species[uid] == SPECIES_REAPER
                        r_tiles_ex = jnp.minimum(jnp.array([self.height - 1, self.width - 1], dtype=jnp.int32), up[None, :] + offs)
                        ep4_ex = jnp.stack([ep4_y, ep4_x], axis=-1)
                        if params.enable_exact_melee:
                            r_adj44_ex = jax.vmap(lambda rt: is_valid_melee_pair(s_in.terrain, rt, ep4_ex) & t_act)(r_tiles_ex)
                        else:
                            r_adj44_ex = jax.vmap(lambda rt: (jnp.maximum(jnp.abs(ep4_y - rt[0]), jnp.abs(ep4_x - rt[1])) == 1) & t_act)(r_tiles_ex)
                        elig = elig | (is_reap_ex & s_in.unit_alive[e_ids] & e_hostile & jnp.any(vis4, axis=-1) & jnp.any(r_adj44_ex, axis=(0, 2)))
                else:
                    if params.enable_exact_melee:
                        adj_ok = is_valid_melee_pair(s_in.terrain, up, ep)
                    else:
                        adj_ok = jnp.maximum(jnp.abs(ep[:, 0] - up[0]), jnp.abs(ep[:, 1] - up[1])) == 1
                    elig = s_in.unit_alive[e_ids] & e_hostile & s_in.visible[team, ep[:, 0], ep[:, 1]] & adj_ok
                best_local = jnp.argmin(jnp.where(elig, s_in.unit_hp[e_ids], jnp.int32(9999)))
                eid = e_ids[best_local]
                s_o, dd, kd = resolve_melee_attack(s_in, params, uid, eid, jnp.bool_(False))
                return s_o, dd, kd, jnp.int32(0), jnp.int32(0)

            # Branch 10: Medikit (15+4N, Stage 3.5)
            def _medikit(s_in: EnvState):
                a_ids = ally_ids
                ap = s_in.unit_pos[a_ids]
                up = s_in.unit_pos[uid]
                cheb = jnp.maximum(jnp.abs(ap[:, 0] - up[0]), jnp.abs(ap[:, 1] - up[1]))
                a_friendly = (s_in.unit_team[a_ids] == team) if dyn_slots else jnp.ones((n,), dtype=jnp.bool_)
                if params.enable_exact_medikit:
                    ch_m = get_medikit_charges(s_in, uid)
                    mr_all = get_morale_restored(s_in)
                    is_unc = jnp.asarray(params.enable_unconscious_wakeup, dtype=jnp.bool_) & s_in.unit_unconscious[a_ids] & (~get_carried_body_mask(s_in, params)[a_ids])
                    unc_reach_m = (cheb == 0) if params.enable_exact_zombify_psi_and_blast else (cheb <= 1)
                    in_reach = a_friendly & ((s_in.unit_alive[a_ids] & (cheb == 1)) | (is_unc & unc_reach_m)) & (a_ids != uid) & (~s_in.unit_is_large[a_ids])
                    n_heal = (ch_m[0] > 0) & (s_in.unit_wounds[a_ids] > 0)
                    n_stim_u = (ch_m[1] > 0) & (is_unc | (s_in.unit_stun[a_ids] > 0))
                    n_stim_e = (ch_m[1] > 0) & (s_in.unit_energy[a_ids] < s_in.unit_max_energy[a_ids])
                    lost_hp = jnp.maximum(0, s_in.unit_max_hp[a_ids] - s_in.unit_hp[a_ids])
                    n_pk = (ch_m[2] > 0) & (s_in.unit_morale[a_ids] < 100) & (lost_hp > mr_all[a_ids])
                    needs = in_reach & (n_heal | n_stim_u | n_pk | n_stim_e)
                    prio = jnp.where(
                        needs,
                        is_unc.astype(jnp.int32) * 400
                        + n_heal.astype(jnp.int32) * (200 + s_in.unit_wounds[a_ids] * 20)
                        + n_stim_u.astype(jnp.int32) * (100 + s_in.unit_stun[a_ids])
                        + n_pk.astype(jnp.int32) * (50 + (100 - s_in.unit_morale[a_ids]))
                        + n_stim_e.astype(jnp.int32) * 10,
                        jnp.int32(-1),
                    )
                    best_l = jnp.argmax(prio)
                    tgt_id = a_ids[best_l]
                    # Pick strictly ONE mode for the target (no merged Heal+Stimulant!)
                    mode = jnp.where(
                        n_stim_u[best_l] & is_unc[best_l],
                        jnp.int32(MEDIKIT_MODE_STIMULANT),
                        jnp.where(
                            n_heal[best_l],
                            jnp.int32(MEDIKIT_MODE_HEAL),
                            jnp.where(
                                n_stim_u[best_l],
                                jnp.int32(MEDIKIT_MODE_STIMULANT),
                                jnp.where(
                                    n_pk[best_l],
                                    jnp.int32(MEDIKIT_MODE_PAINKILLER),
                                    jnp.int32(MEDIKIT_MODE_STIMULANT),
                                ),
                            ),
                        ),
                    )
                    s_o = apply_medikit_mode(s_in, params, uid, tgt_id, mode)
                    return s_o, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)
                needs = (s_in.unit_alive[a_ids] | (jnp.asarray(params.enable_unconscious_wakeup, dtype=jnp.bool_) & s_in.unit_unconscious[a_ids])) & (cheb <= 1) & (
                    (s_in.unit_wounds[a_ids] > 0) | (s_in.unit_stun[a_ids] > 0) | (s_in.unit_hp[a_ids] < s_in.unit_max_hp[a_ids]) | s_in.unit_unconscious[a_ids]
                )
                # Prioritize unconscious allies & bleeding fatal wounds first, then lowest HP!
                prio = jnp.where(
                    needs,
                    s_in.unit_unconscious[a_ids].astype(jnp.int32) * 200
                    + s_in.unit_wounds[a_ids] * 100
                    + (s_in.unit_max_hp[a_ids] - s_in.unit_hp[a_ids])
                    + s_in.unit_stun[a_ids],
                    jnp.int32(-1),
                )
                tgt_id = a_ids[jnp.argmax(prio)]
                new_t_hp = jnp.minimum(s_in.unit_max_hp[tgt_id], s_in.unit_hp[tgt_id] + params.rules.medikit_hp_rec)
                new_t_stun = jnp.maximum(0, s_in.unit_stun[tgt_id] - params.rules.medikit_stun_rec * 2)
                tp = s_in.unit_pos[tgt_id]
                can_wake = (
                    jnp.asarray(params.enable_unconscious_wakeup, dtype=jnp.bool_)
                    & s_in.unit_unconscious[tgt_id]
                    & (new_t_stun < new_t_hp)
                    & (s_in.unit_grid[tp[0], tp[1]] < 0)
                )
                s_o = s_in.replace(
                    unit_wounds=set_at(s_in.unit_wounds, tgt_id, jnp.maximum(0, s_in.unit_wounds[tgt_id] - 1)),
                    unit_hp=set_at(s_in.unit_hp, tgt_id, new_t_hp),
                    unit_stun=set_at(s_in.unit_stun, tgt_id, new_t_stun),
                    unit_alive=set_at(s_in.unit_alive, tgt_id, s_in.unit_alive[tgt_id] | can_wake),
                    unit_unconscious=set_at(s_in.unit_unconscious, tgt_id, jnp.where(can_wake, jnp.bool_(False), s_in.unit_unconscious[tgt_id])),
                    unit_grid=jnp.where(can_wake, set_at(s_in.unit_grid, (tp[0], tp[1]), tgt_id.astype(jnp.int8)), s_in.unit_grid),
                    unit_energy=set_at(s_in.unit_energy, tgt_id, jnp.minimum(s_in.unit_max_energy[tgt_id], s_in.unit_energy[tgt_id] + params.rules.medikit_energy_rec)),
                    unit_medikit=set_at(s_in.unit_medikit, uid, jnp.maximum(0, s_in.unit_medikit[uid] - 1)),
                    unit_tu=set_at(s_in.unit_tu, uid, jnp.maximum(0, s_in.unit_tu[uid] - params.rules.medikit_tu)),
                    stats=s_in.stats.replace(
                        medikit_heals=add_at(s_in.stats.medikit_heals, team, 1),
                        unconscious_wakeups=add_at(s_in.stats.unconscious_wakeups, team, can_wake.astype(jnp.int32)),
                    ),
                )
                if (params.enable_exact_accuracy or params.enable_body_part_wounds) and s_in.unit_body_wounds is not None:
                    bw_t = s_in.unit_body_wounds[tgt_id]
                    # MedikitState.cpp:226 / BattleUnit.cpp:2350-2368: heal ONE chosen part by woundRecovery (1);
                    # under enable_body_part_wounds the medic picks the worst-bleeding part.
                    first_bp = jnp.argmax(bw_t) if params.enable_body_part_wounds else jnp.argmax(bw_t > 0)
                    has_bp_w = jnp.any(bw_t > 0)
                    new_bw_t = jnp.where(has_bp_w, set_at(bw_t, first_bp, jnp.maximum(0, bw_t[first_bp] - 1)), bw_t)
                    s_o = s_o.replace(unit_body_wounds=set_at(s_in.unit_body_wounds, tgt_id, new_bw_t))
                return s_o, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)

            # (fuse2) the inventory draw (after_use) of this branch is applied once after the branch pick.

            # Branch 11: Throw Proximity Mine 2 tiles forward (16+4N, Stage 3.5)
            def _throw_prox(s_in: EnvState):
                f = s_in.unit_facing[uid]
                p = s_in.unit_pos[uid]
                py = jnp.clip(p[0] + DIR_DY[f] * 2, 0, self.height - 1)
                px = jnp.clip(p[1] + DIR_DX[f] * 2, 0, self.width - 1)
                s_o = resolve_proximity_mine_throw(s_in, params, uid, jnp.array([py, px], dtype=jnp.int32))
                return s_o, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)

            # (fuse2) the inventory draw (after_use) of this branch is applied once after the branch pick.

            # Branch 12: Stage 4 Psionics Panic / Mind Control (17+4N, 25 TU, PsiAttackBState.cpp!)
            def _psi_attack(s_in: EnvState):
                e_ids = enemy_ids
                ep = s_in.unit_pos[e_ids]
                e_hostile = (s_in.unit_team[e_ids] != team) if dyn_slots else jnp.ones((n,), dtype=jnp.bool_)
                if params.enable_exact_zombify_psi_and_blast:
                    al_round_ps = s_in.turn_count // 2
                    al_live_ps = jnp.sum(s_in.unit_alive & (s_in.unit_orig_team == 1))
                    al_omni_ps = jnp.bool_(params.enable_exact_alien_ai_rules) & ((al_round_ps >= 20) | ((al_round_ps > 10) & (al_live_ps <= 2)))
                    alien_sp_ps = jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (team == 1) & (s_in.unit_spotted_ever[1, e_ids] | al_omni_ps)
                    psi_vis_ok = s_in.visible[team, ep[:, 0], ep[:, 1]] | alien_sp_ps
                    elig = s_in.unit_alive[e_ids] & e_hostile & (~s_in.unit_is_large[e_ids]) & psi_vis_ok
                elif params.enable_exact_mind_control:
                    alien_nols = jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (team == 1)
                    psi_vis_ok = alien_nols | s_in.visible[team, ep[:, 0], ep[:, 1]]
                    elig = (
                        s_in.unit_alive[e_ids]
                        & e_hostile
                        & (~s_in.unit_is_large[e_ids])
                        & (~s_in.unit_mind_controlled[e_ids])
                        & psi_vis_ok
                    )
                else:
                    elig = (
                        s_in.unit_alive[e_ids]
                        & e_hostile
                        & (~s_in.unit_is_large[e_ids])
                        & (~s_in.unit_mind_controlled[e_ids])
                        & (~s_in.unit_panicked[e_ids])
                        & s_in.visible[team, ep[:, 0], ep[:, 1]]
                    )
                if params.enable_psi_modes_and_grenade_fuse:
                    # OpenXcom PsiAttackBState.cpp:140-179 & Xilmi AIModule.cpp:5016-5045:
                    # Score separate BA_MINDCONTROL vs BA_PANIC over eligible targets; pick best (target, mode)!
                    att_p_e = s_in.unit_pos[uid]
                    e_d = jnp.sqrt(jnp.maximum(jnp.sum((ep - att_p_e[None, :]) ** 2, axis=-1).astype(jnp.float32), 1.0))
                    att_b = s_in.unit_psi_strength[uid].astype(jnp.float32) * s_in.unit_psi_skill[uid].astype(jnp.float32) / 50.0 - e_d
                    t_psk = s_in.unit_psi_skill[e_ids].astype(jnp.float32)
                    def_p = s_in.unit_psi_strength[e_ids].astype(jnp.float32) + 10.0 + jnp.where(t_psk > 0.0, t_psk / 5.0, 0.0)
                    p_mc = jnp.clip((att_b + 55.0 - (def_p + 20.0)) / 56.0, 0.0, 1.0)
                    p_pan = jnp.clip((att_b + 55.0 - def_p) / 56.0, 0.0, 1.0)
                    e_wid_raw_p = s_in.unit_weapon_id[e_ids]
                    e_wpow = jnp.where(
                        e_wid_raw_p >= 0,
                        params.rules.weapon_power[jnp.maximum(jnp.int32(0), e_wid_raw_p)].astype(jnp.float32),
                        jnp.float32(0.0),
                    )
                    mc_sc = jnp.where(elig, p_mc * (1.0 + e_wpow / 120.0), jnp.float32(-1.0))
                    m_loss = jnp.minimum(s_in.unit_morale[e_ids], jnp.maximum(0, 110 - s_in.unit_bravery[e_ids])).astype(jnp.float32) / 100.0
                    pan_sc = jnp.where(elig & (~s_in.unit_panicked[e_ids]), p_pan * m_loss, jnp.float32(-1.0))
                    best_mc_i = jnp.argmax(mc_sc)
                    best_pan_i = jnp.argmax(pan_sc)
                    use_mc = mc_sc[best_mc_i] >= pan_sc[best_pan_i]
                    eid = jnp.where(use_mc, e_ids[best_mc_i], e_ids[best_pan_i])
                    chosen_mode = jnp.where(use_mc, jnp.int32(PSI_MODE_MC), jnp.int32(PSI_MODE_PANIC))
                    s_o, panic_ok, mc_ok = resolve_psi_attack(s_in, params, uid, eid, psi_mode=chosen_mode)
                else:
                    # Target weakest psiStrength enemy (exact AIModule::psiAction priority!)
                    best_local = jnp.argmin(jnp.where(elig, s_in.unit_psi_strength[e_ids], jnp.int32(9999)))
                    eid = e_ids[best_local]
                    s_o, panic_ok, mc_ok = resolve_psi_attack(s_in, params, uid, eid)
                # Reward successful Panic / Mind Control cleanly!
                psi_val = panic_ok * jnp.int32(15) + mc_ok * jnp.int32(30)
                return s_o, psi_val, jnp.int32(0), jnp.int32(0), jnp.int32(0)

            def _turn_w(s_in):
                s_o, dd, kd = _turn(s_in)
                return s_o, dd, kd, jnp.int32(0), jnp.int32(0)

            def _kneel_w(s_in):
                s_o, dd, kd = _kneel(s_in)
                return s_o, dd, kd, jnp.int32(0), jnp.int32(0)

            def _move_vert_branch(dz_val: int):
                def _mv(s_in: EnvState):
                    if not (params.enable_multi_storey and s_in.terrain_3d is not None):
                        return s_in, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)
                    _, v_tu, v_eu = can_move_vertical_3d(s_in, params, uid, jnp.int32(dz_val))
                    old_z = s_in.unit_z[uid]
                    n_z_v = s_in.terrain_3d.shape[0]
                    new_z = jnp.clip(old_z + jnp.int32(dz_val), 0, n_z_v - 1)
                    up_v = s_in.unit_pos[uid]
                    g3_v = s_in.unit_grid_3d.at[old_z, up_v[0], up_v[1]].set(jnp.int8(-1)).at[new_z, up_v[0], up_v[1]].set(uid.astype(jnp.int8))
                    s_v = s_in.replace(
                        unit_z=set_at(s_in.unit_z, uid, new_z),
                        unit_grid_3d=g3_v,
                        unit_grid=jnp.max(g3_v, axis=0),
                        unit_tu=set_at(s_in.unit_tu, uid, jnp.maximum(0, s_in.unit_tu[uid] - v_tu)),
                        unit_energy=set_at(s_in.unit_energy, uid, jnp.maximum(0, s_in.unit_energy[uid] - v_eu)),
                        stats=s_in.stats.replace(tiles_moved=add_at(s_in.stats.tiles_moved, team, 1)),
                    )
                    if params.enable_kneel_standup:
                        s_v = s_v.replace(unit_kneeling=set_at(s_v.unit_kneeling, uid, jnp.bool_(False)))
                    s_v = apply_gravity_3d(s_v, params)
                    return s_v, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)
                return _mv

            base_branch_idx = jnp.where(
                local_a < 8, 0,
                jnp.where(
                    local_a < 10, 1,
                    jnp.where(
                        local_a == 10, 2,
                        jnp.where(
                            local_a < 11 + 3 * n, 3,
                            jnp.where(
                                local_a < 11 + 4 * n, 4,
                                jnp.where(
                                    local_a == 11 + 4 * n, 5,
                                    jnp.where(
                                        local_a == 12 + 4 * n, 6,
                                        jnp.where(
                                            local_a == 13 + 4 * n, 7,
                                            jnp.where(
                                                local_a == 14 + 4 * n, 8,
                                                jnp.where(
                                                    local_a == 15 + 4 * n, 9,
                                                    jnp.where(local_a == 16 + 4 * n, 10, 11),
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            )
            if self.enable_multi_storey_actions:
                branch_idx = jnp.where(
                    local_a == 18 + 4 * n, 12,
                    jnp.where(local_a == 19 + 4 * n, 13, base_branch_idx),
                )
            else:
                branch_idx = base_branch_idx
            inv_branch = 14 if self.enable_multi_storey_actions else 12
            is_inv = jnp.bool_(False)
            if self.enable_inventory_actions:
                is_inv = local_a >= self.inv_action_base
                branch_idx = jnp.where(is_inv, inv_branch, branch_idx)
            def br_act(k):
                return do_act & (branch_idx == k)

            # lax.switch semantics without a conditional: every branch is evaluated on the pre-action state `s`
            # (loop-free, cheap) and each output leaf is picked with one select_n on branch_idx. Leaves a branch
            # leaves untouched are `s`'s own leaf, so leaves no branch touches are passed through as-is.
            _branches = [_move, _turn_w, _kneel_w, _shoot, _throw_he, _throw_smoke, _throw_flare, _reload, _melee, _medikit, _throw_prox, _psi_attack]
            if self.enable_multi_storey_actions:
                _branches = _branches + [_move_vert_branch(1), _move_vert_branch(-1)]
            if self.enable_inventory_actions:
                def _inv_move(s_in: EnvState):
                    # Inventory.cpp moveItem: free move / drop / pick up of one item record (inventories.rul cost)
                    if not (params.enable_full_inventory and s_in.unit_inv_slot is not None):
                        return s_in, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)
                    a_i = jnp.clip(local_a - self.inv_action_base, 0, N_INV_ACTIONS - 1)
                    return inv_move_apply(s_in, uid, a_i), jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)
                _branches = _branches + [_inv_move]
            # R6.11 (DEEP_ANALYSIS_1H §2.6 #5): At B>=1024, 6 of 7 rare-branch gconds fire on 98.6-100% of steps,
            # paying 7 host D2H syncs + 7 full-state _select_tree copies while still running full B (and also causing
            # the 1-ULP CPU reward fusion diff noted in INTEG_LOG). Default OFF; opt-in via JAXCOM_GATE_RARE_BRANCHES=1.
            _gate_rare = os.environ.get("JAXCOM_GATE_RARE_BRANCHES", "0") == "1"
            _gated = {4, 5, 6, 8, 9, 10, 11} if _gate_rare else ()
            def _run_branch(k, fn):
                if k not in _gated:
                    return fn(s)
                z = jnp.int32(0)
                return gcond(br_act(k), fn, lambda st: (st, z, z, z, z), s)
            _outs = [_run_branch(k, fn) for k, fn in enumerate(_branches)]
            _which = jnp.clip(branch_idx, 0, len(_branches) - 1).astype(jnp.int32)

            def _pick(*cases):
                if all(c is cases[0] for c in cases):
                    return cases[0]
                cases = [jnp.asarray(c) for c in cases]
                dt = cases[0].dtype
                cases = [jnp.broadcast_to(c.astype(dt), cases[0].shape) for c in cases]
                return jax.lax.select_n(_which, *cases)

            s_mid, dmg_dealt, kills_dealt, self_dmg, self_kills = jax.tree_util.tree_map(_pick, *_outs)
            if params.enable_full_inventory:
                # fuse2: one draw_extra_tu + after_use for HE(4) / SMOKE(5) / FLARE(6) / MEDIKIT(9) / PROX(10),
                # with the item kind selected by the branch (was one full copy per branch).
                _is_draw = (_which == 4) | (_which == 5) | (_which == 6) | (_which == 9) | (_which == 10)
                _dk = jnp.where(_which == 4, K_HE, jnp.where(_which == 5, K_SMOKE, jnp.where(_which == 6, K_FLARE, jnp.where(_which == 9, K_MEDIKIT, K_PROX)))).astype(jnp.int32)
                _belt = jnp.bool_(bool(params.enable_oxce_rf_threshold_and_killer_reveal)) & ((_which == 4) | (_which == 5) | (_which == 10))
                _zero = ((_which == 4) & (s.unit_primed_grenade[uid] >= 0)) if s.unit_primed_grenade is not None else jnp.bool_(False)
                _s_d = after_use_fused(s, s_mid, uid, _dk, _belt, _zero, _which == 9, params.inventory_ai_teams)
                s_mid = jax.tree_util.tree_map(lambda a, b: b if a is b else jnp.where(_is_draw, a, b), _s_d, s_mid)
            if params.enable_full_inventory and s_mid.unit_inv_slot is not None:
                # keep individual item records equal to the count fields (consumed / looted / unloaded items)
                s_mid = sync_inventory(s_mid, params, uid)

            # R3: the effective shade map / edge code of s_mid, computed once and shared by the spot-stop check
            # and reaction fire (both used to recompute them from the same s_mid). JAXCOM_R3_RFCARRY=0: old path.
            r3_share = os.environ.get("JAXCOM_R3_RFCARRY", "1") != "0"
            # R3.3 (w_R3.3): lamp / fire JFA fields of s_mid (reused from the input-state cache when unchanged),
            # shared by the s_mid shade map, reaction fire and the post-RF shade map below.
            if has_dyn_light_step:
                if _use_lamp_step:
                    if _cache_ll_in is not None:
                        _ll_mid_chg = jnp.any(s_mid.static_light_map != s.static_light_map)
                        ll_mid_rec = compact_map(
                            do_act & _ll_mid_chg,
                            lambda slm: compute_lamp_light(slm, params),
                            s_mid.static_light_map,
                        )
                        ll_mid = jnp.where(_ll_mid_chg, ll_mid_rec, _cache_ll_in)
                    else:
                        ll_mid = compute_lamp_light(s_mid.static_light_map, params)
                else:
                    ll_mid = None
                if _use_fire_step:
                    if _cache_fl_in is not None:
                        _fl_mid_chg = jnp.any(s_mid.fire != s.fire)
                        fl_mid_rec = compact_map(
                            do_act & _fl_mid_chg,
                            lambda fr: compute_fire_light(fr, params),
                            s_mid.fire,
                        )
                        fl_mid = jnp.where(_fl_mid_chg, fl_mid_rec, _cache_fl_in)
                    else:
                        fl_mid = compute_fire_light(s_mid.fire, params)
                else:
                    fl_mid = None
                eff_sh_mid_full = compute_effective_shade_from_state(
                    s_mid, params, lamp_light_override=ll_mid, fire_light_override=fl_mid
                )
            else:
                ll_mid = fl_mid = eff_sh_mid_full = None
            if r3_share:
                eff_sh_mid = eff_sh_mid_full
                ec_mid = self._ecode(s_mid, params)
            else:
                eff_sh_mid = ec_mid = None
            eff_shade_mid = eff_sh_mid if r3_share else eff_sh_mid_full
            ecode_mid = ec_mid if r3_share else self._ecode(s_mid, params)
            # R6.11 (DEEP_ANALYSIS_1H §2.6 #2): Eliminate double actor FOV & 64-ray spot-stop duplication!
            # Compute actor single-unit FOV ONCE on s_mid (using already-computed eff_shade_mid & ecode_mid),
            # read uvis_mid[uid] in O(1) for _check_newly_spotted, and reuse (uvis_mid, vis_mid) on s_after
            # on the ~99.1% of steps where RF did not alter any FOV input (recomputing only misses via compact_map).
            vis_f_mid = (
                jnp.where((s_mid.unit_species == SPECIES_HWP) | (s_mid.unit_species == SPECIES_HOVERTANK), s_mid.unit_turret_facing.astype(jnp.int32), s_mid.unit_facing)
                if (params.enable_hwp_turret and s_mid.unit_turret_facing is not None)
                else s_mid.unit_facing
            )
            if params.enable_spot_stop_before_rf:
                uvis_mid, vis_mid = self._update_single_unit_vis(
                    s_mid.unit_visible, s_mid.terrain, s_mid.smoke, s_mid.light_map,
                    s_mid.unit_pos, vis_f_mid, s_mid.unit_team, s_mid.unit_alive, uid, params,
                    eff_shade_override=eff_shade_mid,
                    edge_code=ecode_mid,
                )
                # OpenXcom UnitWalkBState.cpp:209-229: spotting a NEW unseen enemy on a walk step aborts the walk
                # and returns BEFORE checkReactionFire (so first-contact scouting around a corner avoids instant RF!).
                did_open_door_sp = jnp.sum(s_mid.stats.doors_opened) != jnp.sum(s.stats.doors_opened)
                is_real_walk = do_act & (branch_idx == 0) & (~did_open_door_sp) & s_mid.unit_alive[uid]
                e_hostile_sp = s_mid.unit_alive & (s_mid.unit_team != team)
                if params.enable_large_unit_footprint:
                    now_vis_e = any_footprint_tile(uvis_mid[uid], s_mid.unit_pos, s_mid.unit_is_large)
                else:
                    now_vis_e = uvis_mid[uid, s_mid.unit_pos[:, 0], s_mid.unit_pos[:, 1]]
                if params.enable_exact_throw_facing_and_blast_cleanup:
                    # SupSuper UnitWalkBState.cpp:202-229: use unit_spotted_ever so peeking back & forth
                    # behind cover cannot farm infinite zero-RF pauses on the same enemy!
                    was_vis_e = s.unit_spotted_ever[team]
                elif params.enable_large_unit_footprint:
                    was_vis_e = any_footprint_tile(s.visible[team], s_mid.unit_pos, s_mid.unit_is_large)
                else:
                    was_vis_e = s.visible[team, s_mid.unit_pos[:, 0], s_mid.unit_pos[:, 1]]
                spotted_new_walk = is_real_walk & jnp.any(e_hostile_sp & (~was_vis_e) & now_vis_e)
            else:
                uvis_mid = vis_mid = None
                spotted_new_walk = jnp.bool_(False)

            if params.enable_exact_xcom1_rules_and_cqc and params.enable_oxce_rf_threshold_and_killer_reveal:
                # OpenXcom BattlescapeGame.cpp:717-720: attribute action kills to `uid` BEFORE reaction fire
                # (RF kills are attributed to the actual reactor inside check_reaction_fire!).
                s_mid = apply_killer_reveal(s_mid, params, s.unit_alive, uid)
            if params.enable_exact_rf_triggers:
                # OpenXcom TileEngine.cpp:828-1094, UnitWalkBState.cpp:209-229, UnitTurnBState.cpp,
                # MeleeAttackBState.cpp:171-175, BattlescapeGame.cpp:341:
                # ONLY Walk (non-door), Kneel, Shoot, Throw (HE/Smoke/Flare/Prox), and Ascend/Descend trigger RF!
                # Turn (1), Open Door, Reload (7), Melee (8), Medikit (9), Psi (11) NEVER trigger RF!
                did_open_door = jnp.sum(s_mid.stats.doors_opened) != jnp.sum(s.stats.doors_opened)
                is_rf_branch = (
                    ((branch_idx == 0) & (~did_open_door) & (~spotted_new_walk))
                    | (branch_idx == 2)
                    | (branch_idx == 3)
                    | (branch_idx == 4)
                    | (branch_idx == 5)
                    | (branch_idx == 6)
                    | (branch_idx == 10)
                    | (branch_idx == 12)
                    | (branch_idx == 13)
                )
                rf_act = do_act & is_rf_branch & (~is_inv)
                s_after, react_dmg, react_killed = check_reaction_fire(s_mid, params, uid, geom=self.geom, act=rf_act, eff_shade_override=eff_sh_mid, edge_code_override=ec_mid, lamp_light_override=ll_mid, fire_light_override=fl_mid)
            elif params.enable_door_types:
                # OpenXcom TileEngine.cpp:2130-2150: opening a door does NOT trigger reaction fire.
                did_open_door = jnp.sum(s_mid.stats.doors_opened) != jnp.sum(s.stats.doors_opened)
                rf_act = do_act & (~did_open_door) & (~spotted_new_walk) & (~is_inv)
                s_after, react_dmg, react_killed = check_reaction_fire(s_mid, params, uid, geom=self.geom, act=rf_act, eff_shade_override=eff_sh_mid, edge_code_override=ec_mid, lamp_light_override=ll_mid, fire_light_override=fl_mid)
            else:
                s_after, react_dmg, react_killed = check_reaction_fire(s_mid, params, uid, geom=self.geom, act=do_act & (~spotted_new_walk) & (~is_inv), eff_shade_override=eff_sh_mid, edge_code_override=ec_mid, lamp_light_override=ll_mid, fire_light_override=fl_mid)

            if params.enable_ground_loot:
                # UnitDieBState.cpp:256-334: drop weapons of any units killed/KO'd during action or reaction fire!
                s_after = drop_dead_unit_weapons(s_after, s.unit_alive, params)
            if params.enable_carry_and_unload or params.enable_grenade_throwback or params.enable_static_lamps_and_oxce_hand_detonation:
                # Inventory.cpp:323-336 & UnitDieBState.cpp:278-295: sync carried body positions & drop dead-man's-switch grenades!
                if params.enable_carry_and_unload:
                    s_after = sync_carried_body_positions(s_after, params)
                s_after = drop_dead_man_primed_grenades(s_after, s.unit_alive, params)

            # Incremental FoW update: full recompute ONLY if terrain/smoke/doors/flares/mines/MC/zombify changed!
            map_changed = (
                (branch_idx == 4)
                | (branch_idx == 5)
                | (branch_idx == 6)
                | (jnp.sum(s_after.stats.cover_destroyed) != jnp.sum(s.stats.cover_destroyed))
                | (jnp.sum(s_after.stats.doors_opened) != jnp.sum(s.stats.doors_opened))
            )
            if params.enable_edge_walls and s_after.edge_w is not None:
                # hinged doors opened while walking / edge walls destroyed by shots or blasts change the LoS map
                map_changed = map_changed | jnp.any(s_after.edge_w != s.edge_w) | jnp.any(s_after.edge_n != s.edge_n)
            if dyn_slots:
                # PsiAttackBState.cpp:189: MC / zombification changes team ownership -> recompute team visibility!
                map_changed = (
                    map_changed
                    | (jnp.sum(s_after.stats.psi_mind_controls) != jnp.sum(s.stats.psi_mind_controls))
                    | (jnp.sum(s_after.stats.zombifications) != jnp.sum(s.stats.zombifications))
                )
            # Full recompute only for the (few) games whose map/lighting changed: compacted sub-batch under vmap.
            has_dyn_light = has_dyn_light_step
            if has_dyn_light:
                # R3.3: reuse s_mid's lamp / fire fields and shade map unless reaction fire changed a lighting input
                # (terrain_elev / roof_mask / unit_is_large are fixed after reset).
                ll_rf_chg = jnp.any(s_after.static_light_map != s_mid.static_light_map) if _use_lamp_step else jnp.bool_(False)
                fl_rf_chg = jnp.any(s_after.fire != s_mid.fire) if _use_fire_step else jnp.bool_(False)
                eff_rf_chg = (
                    ll_rf_chg
                    | fl_rf_chg
                    | jnp.any(s_after.light_map != s_mid.light_map)
                    | jnp.any(s_after.unit_pos != s_mid.unit_pos)
                    | jnp.any(s_after.unit_alive != s_mid.unit_alive)
                    | jnp.any(s_after.unit_team != s_mid.unit_team)
                    | jnp.any(s_after.unit_fire_turns != s_mid.unit_fire_turns)
                    | (
                        jnp.any(s_after.unit_unconscious != s_mid.unit_unconscious)
                        if (s_after.unit_unconscious is not None and s_mid.unit_unconscious is not None)
                        else jnp.bool_(False)
                    )
                )
                # R6.11: Use compact_map instead of gcond so ~1% RF lighting misses only recompute on those ~1% of games!
                if _use_lamp_step:
                    ll_rec = compact_map(
                        do_act & ll_rf_chg,
                        lambda slm: compute_lamp_light(slm, params),
                        s_after.static_light_map,
                    )
                    ll_after = jnp.where(ll_rf_chg, ll_rec, ll_mid)
                else:
                    ll_after = _z_light_step
                if _use_fire_step:
                    fl_rec = compact_map(
                        do_act & fl_rf_chg,
                        lambda fr: compute_fire_light(fr, params),
                        s_after.fire,
                    )
                    fl_after = jnp.where(fl_rf_chg, fl_rec, fl_mid)
                else:
                    fl_after = _z_light_step
                eff_after_rec = compact_map(
                    do_act & eff_rf_chg,
                    lambda st_a, l_a, f_a: compute_effective_shade_from_state(
                        st_a, params,
                        lamp_light_override=(l_a if _use_lamp_step else None),
                        fire_light_override=(f_a if _use_fire_step else None),
                    ),
                    s_after, ll_after, fl_after,
                )
                eff_shade_after = jnp.where(eff_rf_chg, eff_after_rec, eff_sh_mid_full)
                # Moving a light-emitting unit (Team 0 personal light or burning unit) or fire change updates squad visibility at night!
                light_moved = (
                    (jnp.int32(params.world_shade) > 9)
                    & (
                        ((branch_idx == 0) & ((params.enable_personal_light & (s_after.unit_team[uid] == 0)) | (params.enable_fire_light & (s_after.unit_fire_turns[uid] > 0))))
                        | (params.enable_fire_light & (jnp.any(s_after.fire != s.fire) | jnp.any(s_after.unit_fire_turns != s.unit_fire_turns)))
                        | (params.enable_personal_light & jnp.any((s_after.unit_alive != s.unit_alive) & (s_after.unit_team == 0)))
                    )
                )
                map_changed = map_changed | light_moved
            else:
                eff_rf_chg = jnp.bool_(False)
                eff_shade_after = None
                ll_after = _z_light_step
                fl_after = _z_light_step
            if params.enable_edge_walls and s_after.edge_w is not None:
                ec_rf_chg = (
                    jnp.any(s_after.terrain != s_mid.terrain)
                    | jnp.any(s_after.edge_w != s_mid.edge_w)
                    | jnp.any(s_after.edge_n != s_mid.edge_n)
                )
                ec_after_rec = compact_map(
                    do_act & ec_rf_chg,
                    lambda t, ew, en: EW.build_code(t, ew, en).reshape(-1),
                    s_after.terrain, s_after.edge_w, s_after.edge_n,
                )
                ec_after = jnp.where(ec_rf_chg, ec_after_rec, ecode_mid)
            else:
                ec_rf_chg = jnp.bool_(False)
                ec_after = None
            vis_facing_after = (
                jnp.where((s_after.unit_species == SPECIES_HWP) | (s_after.unit_species == SPECIES_HOVERTANK), s_after.unit_turret_facing.astype(jnp.int32), s_after.unit_facing)
                if (params.enable_hwp_turret and s_after.unit_turret_facing is not None)
                else s_after.unit_facing
            )
            if uvis_mid is not None:
                # Reuse actor FOV computed on s_mid whenever RF did not alter any single-unit FOV input (~99.1% of steps)
                vis_rf_chg = (
                    ec_rf_chg
                    | (eff_rf_chg if has_dyn_light else jnp.any(s_after.light_map != s_mid.light_map))
                    | jnp.any(s_after.terrain != s_mid.terrain)
                    | jnp.any(s_after.smoke != s_mid.smoke)
                    | (s_after.unit_pos[uid, 0] != s_mid.unit_pos[uid, 0])
                    | (s_after.unit_pos[uid, 1] != s_mid.unit_pos[uid, 1])
                    | (vis_facing_after[uid] != vis_f_mid[uid])
                    | jnp.any(s_after.unit_team != s_mid.unit_team)
                    | jnp.any(s_after.unit_alive != s_mid.unit_alive)
                )
                need_uvis_after = do_act & (~map_changed) & vis_rf_chg
                uvis_1_rec, vis_1_rec = compact_map(
                    need_uvis_after,
                    lambda uv, tr, sm, lm, up, vf, ut, ua, u_i, es, ec: self._update_single_unit_vis(
                        uv, tr, sm, lm, up, vf, ut, ua, u_i, params,
                        eff_shade_override=(es if has_dyn_light else None),
                        edge_code=(ec if ec_after is not None else None),
                    ),
                    s_after.unit_visible, s_after.terrain, s_after.smoke, s_after.light_map,
                    s_after.unit_pos, vis_facing_after, s_after.unit_team, s_after.unit_alive, uid,
                    (eff_shade_after if has_dyn_light else _z_light_step),
                    (ec_after if ec_after is not None else _z_light_step),
                )
                uvis_1 = jnp.where(vis_rf_chg, uvis_1_rec, uvis_mid)
                vis_1 = jnp.where(vis_rf_chg, vis_1_rec, vis_mid)
            else:
                uvis_1, vis_1 = self._update_single_unit_vis(
                    s_after.unit_visible, s_after.terrain, s_after.smoke, s_after.light_map,
                    s_after.unit_pos, vis_facing_after, s_after.unit_team, s_after.unit_alive, uid, params,
                    eff_shade_override=eff_shade_after,
                    edge_code=ec_after,
                )
            if has_dyn_light:
                uvis_f, vis_f = compact_map(
                    do_act & map_changed, self._compute_full_vis,
                    s_after.terrain, s_after.smoke, s_after.light_map, s_after.unit_pos, vis_facing_after,
                    s_after.unit_team, s_after.unit_alive, params, eff_shade_after,
                    *(() if ec_after is None else (ec_after,)),
                )
            else:
                uvis_f, vis_f = compact_map(
                    do_act & map_changed, self._compute_full_vis,
                    s_after.terrain, s_after.smoke, s_after.light_map, s_after.unit_pos, vis_facing_after,
                    s_after.unit_team, s_after.unit_alive, params,
                    *(() if ec_after is None else (None, ec_after)),
                )
            uvis = jnp.where(map_changed, uvis_f, uvis_1)
            vis = jnp.where(map_changed, vis_f, vis_1)
            if params.enable_multi_storey and s_after.terrain_3d is not None:
                eff_sh_3 = (
                    eff_shade_after
                    if eff_shade_after is not None
                    else jnp.clip(jnp.int32(params.world_shade) - s_after.light_map.astype(jnp.int32), 0, 15)
                )
                if self.static_fow is False:
                    uvis_3d_n = s_after.unit_visible_3d
                    vis_3d_n = s_after.visible_3d
                else:
                    dv_u = jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (s_after.unit_team[uid] == 1)
                    u_new_3d = unit_vis_3d(
                        s_after.terrain_3d, s_after.floor_mask_3d, s_after.edge_walls_3d, s_after.smoke_3d,
                        eff_sh_3, s_after.unit_z[uid], s_after.unit_pos[uid], s_after.unit_facing[uid],
                        s_after.unit_alive[uid], dv_u,
                    )
                    uvis_3d_1 = s_after.unit_visible_3d.at[uid].set(u_new_3d) & s_after.unit_alive[:, None, None, None]
                    dv_all_3 = jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (s_after.unit_team == 1)
                    uvis_3d_full = jax.vmap(
                        lambda uz_i, p_i, f_i, a_i, dv_i: unit_vis_3d(
                            s_after.terrain_3d, s_after.floor_mask_3d, s_after.edge_walls_3d, s_after.smoke_3d,
                            eff_sh_3, uz_i, p_i, f_i, a_i, dv_i,
                        )
                    )(s_after.unit_z, s_after.unit_pos, s_after.unit_facing, s_after.unit_alive, dv_all_3)
                    uvis_3d_n = jnp.where(map_changed, uvis_3d_full, uvis_3d_1)
                    t0_3 = jnp.any(uvis_3d_n & (s_after.unit_team == 0)[:, None, None, None], axis=0)
                    t1_3 = jnp.any(uvis_3d_n & (s_after.unit_team == 1)[:, None, None, None], axis=0)
                    vis_3d_n = jnp.stack([t0_3, t1_3], axis=0)
                s_after = s_after.replace(
                    unit_visible_3d=uvis_3d_n,
                    visible_3d=vis_3d_n,
                    explored_3d=s_after.explored_3d | vis_3d_n,
                )
                uvis = jnp.any(uvis_3d_n, axis=1)
                vis = jnp.any(vis_3d_n, axis=1)
            old_exp_cnt = jnp.sum(s_after.explored[team])
            new_exp = s_after.explored | vis
            new_exp_cnt = jnp.sum(new_exp[team])
            old_spot_cnt = jnp.sum(s_after.unit_spotted_ever[team])
            new_lse, new_spotted = self._update_enemy_sightings(
                s_after.last_seen_enemy, s_after.unit_spotted_ever, vis,
                s_after.unit_pos, s_after.unit_team, s_after.unit_alive,
                unit_is_large=s_after.unit_is_large if params.enable_large_unit_footprint else None,
            )
            # Stage 5: Off-screen gunfire/grenade/door acoustic sound cues (+-2 tile noisy ping into opp belief map!)
            noisy_act = (branch_idx == 3) | (branch_idx == 4) | (jnp.sum(s_after.stats.doors_opened) != jnp.sum(s.stats.doors_opened))
            rng_snd, k_sy, k_sx = jax.random.split(s_after.rng, 3)
            ap_u = s_after.unit_pos[uid]
            sy_n = jnp.clip(ap_u[0] + jax.random.randint(k_sy, (), -2, 3), 0, self.height - 1)
            sx_n = jnp.clip(ap_u[1] + jax.random.randint(k_sx, (), -2, 3), 0, self.width - 1)
            emit_snd = (
                jnp.bool_(False)
                if params.enable_exact_spotting_memory
                else (jnp.asarray(params.enable_sound_cues, dtype=jnp.bool_) & noisy_act & (~vis[opp, ap_u[0], ap_u[1]]))
            )
            new_lse = jnp.where(
                emit_snd,
                set_at(new_lse, (opp, sy_n, sx_n), jnp.maximum(new_lse[opp, sy_n, sx_n], jnp.float32(0.35))),
                new_lse,
            )
            newly_spotted = jnp.sum(new_spotted[team]) - old_spot_cnt

            after_upd = {
                "rng": rng_snd,
                "visible": vis,
                "unit_visible": uvis,
                "explored": new_exp,
                "last_seen_enemy": new_lse,
                "unit_spotted_ever": new_spotted,
                "team_step_count": s_after.team_step_count + 1,
                "total_steps": s_after.total_steps + 1,
                "stats": s_after.stats.replace(
                    tiles_explored=add_at(
                        s_after.stats.tiles_explored,
                        team,
                        (new_exp_cnt - old_exp_cnt).astype(jnp.int32),
                    )
                ),
            }
            if params.enable_exact_spotting_memory and s_after.unit_known_enemy_pos is not None and s_after.unit_known_enemy_turns is not None:
                kp_n, kt_n = update_unit_spotting_memory(
                    uvis, s_after.unit_pos, s_after.unit_team, s_after.unit_alive,
                    s_after.unit_species, s_after.unit_is_large,
                    s_after.unit_known_enemy_pos, s_after.unit_known_enemy_turns, params,
                )
                after_upd["unit_known_enemy_pos"] = kp_n
                after_upd["unit_known_enemy_turns"] = kt_n
            if params.enable_oxce_rf_threshold_and_killer_reveal and (not params.enable_exact_xcom1_rules_and_cqc):
                s_after = s_after.replace(**after_upd)
                # OpenXcom BattlescapeGame.cpp:717-720: alien death immediately reveals killer tile to Team 1!
                s_after = apply_killer_reveal(s_after, params, s.unit_alive, uid)
                if params.enable_mind_probe_and_c4 and s_after.ai_danger_map is not None:
                    # Node::TYPE_DANGEROUS: mark 3x3 kill-zone whenever a unit dies!
                    s_after = s_after.replace(
                        ai_danger_map=update_ai_danger_map(
                            s_after.ai_danger_map, s.unit_alive, s_after.unit_alive,
                            s_after.unit_pos, s_after.unit_team, decay=1.0,
                        )
                    )
            else:
                if params.enable_mind_probe_and_c4 and s_after.ai_danger_map is not None:
                    # Node::TYPE_DANGEROUS: mark 3x3 kill-zone whenever a unit dies!
                    after_upd["ai_danger_map"] = update_ai_danger_map(
                        s_after.ai_danger_map, s.unit_alive, s_after.unit_alive,
                        s_after.unit_pos, s_after.unit_team, decay=1.0,
                    )
                s_after = s_after.replace(**after_upd)

            # Shaped rewards for both teams:
            # 1. Exploration reward ONLY on real movement (branch_idx==0) -> stops Turn-0 lit-flare & spin farming!
            # 2. Anti-spin-stall penalty (-0.035) on redundant Turn L/R without spotting!
            # 3. Anti-wasted-item & anti-kneel-spam penalty (-0.04):
            #    - Flare on already-lit tile (eff_shade <= 9), Smoke with 0 visible enemies,
            #    - Redundant Kneel/Stand toggling when no enemy is visible or standing back up!
            is_pure_turn = (local_a == 8) | (local_a == 9)
            spin_pen = jnp.where(is_pure_turn & (newly_spotted == 0), jnp.float32(0.035), jnp.float32(0.0))
            eff_sh_u = jnp.clip(jnp.int32(params.world_shade) - s.light_map[s.unit_pos[uid, 0], s.unit_pos[uid, 1]].astype(jnp.int32), 0, 15)
            any_vis_enemy = jnp.any(s.unit_alive & (s.unit_team != team) & s.visible[team][s.unit_pos[:, 0], s.unit_pos[:, 1]])
            wasted_item_pen = jnp.where(
                ((branch_idx == 6) & (eff_sh_u <= 9))
                | ((branch_idx == 5) & (~any_vis_enemy))
                | ((branch_idx == 2) & ((~any_vis_enemy) | s.unit_kneeling[uid])),
                jnp.float32(0.04),
                jnp.float32(0.0),
            )
            exp_gain = jnp.where(branch_idx == 0, jnp.maximum(0, new_exp_cnt - old_exp_cnt).astype(jnp.float32), jnp.float32(0.0))
            exp_per_tile = jnp.float32(0.12 / float(self.height * self.width))
            r_actor = (
                params.alpha_shaping * (
                    params.dmg_weight * dmg_dealt.astype(jnp.float32)
                    + params.kill_weight * kills_dealt.astype(jnp.float32)
                    + params.spot_weight * newly_spotted.astype(jnp.float32)
                    + exp_per_tile * exp_gain
                    - params.dmg_weight * (react_dmg + self_dmg).astype(jnp.float32)
                    - params.death_weight * (react_killed + self_kills).astype(jnp.float32)
                )
                - spin_pen
                - wasted_item_pen
            )
            r_opp = (
                params.alpha_shaping * (
                    params.dmg_weight * (react_dmg + self_dmg).astype(jnp.float32)
                    + params.kill_weight * (react_killed + self_kills).astype(jnp.float32)
                    - params.dmg_weight * dmg_dealt.astype(jnp.float32)
                    - params.death_weight * kills_dealt.astype(jnp.float32)
                )
            )
            rewards = jnp.where(
                team == 0,
                jnp.array([r_actor, r_opp], dtype=jnp.float32),
                jnp.array([r_opp, r_actor], dtype=jnp.float32),
            )
            return (
                s_after,
                rewards,
                (eff_shade_after if eff_shade_after is not None else _z_light_step),
                ll_after,
                fl_after,
                (ec_after if ec_after is not None else _z_light_step),
            )

        zero_r = jnp.zeros((2,), dtype=jnp.float32)
        # Internally the state is carried packed (few leaves -> cheap gated conds); unpacked before returning.
        state = pack_state(state)
        _skip_mode = bool(skip_forced) and max_skips > 0
        if not _skip_mode:
            # Each path runs only if some game in the (vmapped) batch takes it; per game the result is selected.
            # do_et / do_act are mutually exclusive per game, so composing them in either order is exact. End turn
            # goes first: its (host-side) conditional then only waits for the cheap mask prefix on the GPU.
            # Compacted: only the games ending their turn this step run the end-turn logic. The one float reduction
            # whose summation order could depend on the batch shape is evaluated on the full batch and passed in.
            tu_res_pre = self._end_turn_tu_res_sum(state)
            # agyspeed_b w6a (ported): both paths are taken by ~all batches at B>=512, so run them branchless
            # (no host-side conditional waits) and select per game. do_et / do_act are mutually exclusive per game,
            # and for do_act games the end-turn select leaves `state` unchanged, so _exec_valid(state) is exact.
            s_et_new, r_et_new, eff_et, ll_et, fl_et = self._apply_end_turn(
                state, params, act=do_et, tu_res_sum=tu_res_pre,
                lamp_light_in=_cache_ll_in, fire_light_in=_cache_fl_in, return_lighting=True,
            )
            s_act_new, r_act_new, eff_act, ll_act, fl_act, ec_act = _exec_valid(state)
            next_state = _select_tree(do_act, s_act_new, _select_tree(do_et, s_et_new, state))
            rewards = jnp.where(do_act, r_act_new, jnp.where(do_et, r_et_new, zero_r))
            # --- V4 HOOK morale begin ---
            if params.core_exact_morale:
                next_state = _v4_mor.advance(state, next_state, params, n, not_done)
            # --- V4 HOOK morale end ---

            next_packed, rewards = self._apply_victory(state.done, state.winner, next_state, rewards, params)
            skips_done = None
        else:
            # Fused forced-action skipping (R3.7): run the action branch first, then execute explicit end-turns
            # AND any immediately following forced end-turns (no legal unit actions or max_steps_per_turn reached)
            # inside a single lax.while_loop (one static copy of _apply_end_turn, zero intermediate unpack/get_obs).
            # R3.7 x merged: _exec_valid now returns (state, rewards, eff_shade, lamp, fire); the lighting outputs
            # are not reused in skip mode (obs shade map recomputed, TurnCache light/BFS invalidated below).
            s_act, r_act = gcond(do_act, lambda s: _exec_valid(s)[:2], lambda s: (s, zero_r), state)
            # --- V4 HOOK morale begin ---
            if params.core_exact_morale:
                s_act = _v4_mor.advance(state, s_act, params, n, do_act)
            # --- V4 HOOK morale end ---
            s_act_v, r_act_v = self._apply_victory(state.done, state.winner, s_act, r_act, params)
            cur_p = _select_tree(do_act, s_act_v, state)
            tot_r = jnp.where(do_act, r_act_v, zero_r)

            need_et0 = do_et | (do_act & self.is_forced_end_turn(cur_p, params))
            is_skip0 = ~do_et
            skips0 = jnp.zeros_like(state.total_steps)
            max_sk = jnp.int32(max_skips)

            def _skip_body(carry):
                active, is_sk, sk_cnt, s_c, r_c = carry
                if skip_keys is not None:
                    k_sk = skip_keys[jnp.minimum(sk_cnt, jnp.int32(max_skips - 1))]
                else:
                    k_sk = jax.random.fold_in(key, jnp.int32(1) + sk_cnt)
                s_in = s_c.replace(rng=jnp.where(active & is_sk, k_sk, s_c.rng))
                s_et, r_et = self._apply_end_turn(s_in, params, act=active, tu_res_sum=self._end_turn_tu_res_sum(s_in))
                # --- V4 HOOK morale begin ---
                if params.core_exact_morale:
                    s_et = _v4_mor.advance(s_in, s_et, params, n, active)
                # --- V4 HOOK morale end ---
                s_et_v, r_et_v = self._apply_victory(s_c.done, s_c.winner, s_et, r_et, params)
                s_next = _select_tree(active, s_et_v, s_c)
                r_next = r_c + jnp.where(active, r_et_v, zero_r)
                sk_next = sk_cnt + (active & is_sk).astype(jnp.int32)
                next_need = active & self.is_forced_end_turn(s_next, params) & (sk_next < max_sk)
                return (next_need, jnp.ones_like(is_sk), sk_next, s_next, r_next)

            _, _, skips_done, next_packed, rewards = jax.lax.while_loop(
                lambda c: c[0],
                _skip_body,
                (need_et0, is_skip0, skips0, cur_p, tot_r),
            )

        next_state = next_packed.unpack()
        # --- V4 HOOK brutal_full begin ---
        _next_brutal_cache = brutal_cache
        if _bf_mem is not None:
            if skip_brutal_post_step:
                next_state = next_state.replace(core_ai_mem=_bf_mem)
            else:
                from jaxcom import core_brutal_full as _v4_bf
                if brutal_cache is not None:
                    _bf_mem_out, _next_brutal_cache = _v4_bf.post_step(
                        self, params, prev_state, _bf_mem, action, next_state,
                        enemy_cache=brutal_cache, active_lane=brutal_active_lane,
                    )
                else:
                    _bf_mem_out = _v4_bf.post_step(
                        self, params, prev_state, _bf_mem, action, next_state,
                        active_lane=brutal_active_lane,
                    )
                next_state = next_state.replace(core_ai_mem=_bf_mem_out)
        # --- V4 HOOK brutal_full end ---
        # Same values from a second extraction (separate buffers for the aliased info/done outputs;
        # R9.5 / R5.44b: unpack_info skips ~140 unused __U row extractions/casts).
        aux_state = next_packed.unpack_info(salt=1)

        # R6.11: Compute carried eff_shade_final & ec_final ONCE (compacted for rare state.done / do_et misses)
        # and thread into BOTH incremental obs (update_obs_spatial_incremental) AND full get_obs / get_action_mask!
        _need_inc_buf = (self.incremental_obs or params.incremental_obs) and (prev_state.obs_buf_spatial is not None)
        _need_obs_maps = return_obs or _need_inc_buf
        if _need_obs_maps and has_dyn_light_step and not _skip_mode:
            eff_shade_final = jnp.where(do_act, eff_act, eff_et)
            eff_done_rec = compact_map(
                state.done,
                lambda st_d, l_i, f_i: compute_effective_shade_from_state(
                    st_d, params,
                    lamp_light_override=(l_i if _cache_ll_in is not None else None),
                    fire_light_override=(f_i if _cache_fl_in is not None else None),
                ),
                next_state,
                (_cache_ll_in if _cache_ll_in is not None else _z_light_step),
                (_cache_fl_in if _cache_fl_in is not None else _z_light_step),
            )
            eff_shade_final = jnp.where(state.done, eff_done_rec, eff_shade_final)
        else:
            eff_shade_final = None
        if return_obs and params.enable_edge_walls and next_state.edge_w is not None and not _skip_mode:
            ec_need_rec = do_et | state.done
            ec_et_rec = compact_map(
                ec_need_rec,
                EW.build_code,
                next_state.terrain, next_state.edge_w, next_state.edge_n,
            )
            ec_final = jnp.where(do_act, ec_act.reshape(self.height, self.width), ec_et_rec)
        else:
            ec_final = None

        if (self.incremental_obs or params.incremental_obs) and (prev_state.obs_buf_spatial is not None):
            sp_inc, psp_inc = self.update_obs_spatial_incremental(
                prev_state, next_state,
                prev_state.obs_buf_spatial, prev_state.obs_buf_priv_spatial, prev_state.obs_buf_team,
                params,
                eff_shade_override=eff_shade_final,
            )
            next_state = next_state.replace(
                obs_buf_spatial=sp_inc,
                obs_buf_priv_spatial=psp_inc,
                obs_buf_team=next_state.active_team,
            )
            # R3.2 obs buffers are EnvState leaves: always updated; R3.4 return_obs=False only skips the obs dict.
            obs = (
                self._build_obs_from_spatial(
                    next_state, params, next_state.active_team, sp_inc, psp_inc,
                    _reuse_slots=True, edge_code_override=ec_final,
                )
                if return_obs
                else None
            )
        elif prev_obs is not None and return_obs:
            sp_inc, psp_inc = self.update_obs_spatial_incremental(
                prev_state, next_state,
                prev_obs["spatial"], prev_obs["priv_spatial"], prev_state.active_team,
                params,
                eff_shade_override=eff_shade_final,
            )
            obs = self._build_obs_from_spatial(
                next_state, params, next_state.active_team, sp_inc, psp_inc,
                _reuse_slots=True, edge_code_override=ec_final,
            )
        else:
            if not return_obs:
                obs = None  # R3.4 step_no_obs: skip the obs dict (and its shade map)
            else:
                obs = self.get_obs(
                    next_state, params,
                    eff_shade_override=eff_shade_final,
                    edge_code_override=ec_final,
                )
        info = {
            "winner": aux_state.winner,
            "turn_count": aux_state.turn_count,
            "total_steps": aux_state.total_steps,
            "stats": aux_state.stats,
        }
        if skips_done is not None:
            info["skipped_steps"] = skips_done
        next_cache = None
        if turn_cache is not None and _skip_mode:
            # R3.7 skip mode: lighting / BFS fields of the skipped end turns are not tracked -> force recompute.
            next_cache = turn_cache.replace(light_valid=jnp.bool_(False), ai_bfs_valid=jnp.bool_(False))
        elif turn_cache is not None:
            ll_out = jnp.where(do_act, ll_act, jnp.where(do_et, ll_et, turn_cache.lamp_light)) if _use_lamp_step else turn_cache.lamp_light
            fl_out = jnp.where(do_act, fl_act, jnp.where(do_et, fl_et, turn_cache.fire_light)) if _use_fire_step else turn_cache.fire_light
            ew_now = next_state.edge_w if next_state.edge_w is not None else turn_cache.ai_prev_edge_w
            en_now = next_state.edge_n if next_state.edge_n is not None else turn_cache.ai_prev_edge_n
            bfs_still_ok = (
                turn_cache.ai_bfs_valid
                & (next_state.active_team == turn_cache.ai_team)
                & (~jnp.any(next_state.terrain != turn_cache.ai_prev_terrain))
                & (~jnp.any(ew_now != turn_cache.ai_prev_edge_w))
                & (~jnp.any(en_now != turn_cache.ai_prev_edge_n))
            )
            next_cache = turn_cache.replace(
                lamp_light=ll_out,
                fire_light=fl_out,
                prev_static_light=next_state.static_light_map if next_state.static_light_map is not None else turn_cache.prev_static_light,
                prev_fire=next_state.fire,
                light_valid=jnp.bool_(True),
                ai_bfs_valid=bfs_still_ok,
                ai_prev_terrain=next_state.terrain,
                ai_prev_edge_w=ew_now,
                ai_prev_edge_n=en_now,
            )
        if brutal_cache is not None:
            return obs, next_state, rewards, aux_state.done, info, next_cache, _next_brutal_cache
        return obs, next_state, rewards, aux_state.done, info, next_cache

    def step_with_brutal_cache(
        self,
        key: jnp.ndarray,
        state: EnvState,
        action: jnp.ndarray,
        params: EnvParams,
        brutal_cache,
        *,
        return_obs: bool = True,
        brutal_think=None,
        throw_tile=None,
        active_lane=True,
    ):
        """Bit-exact step() threading a per-team-turn `BrutalEnemyCache` across Brutal units/steps."""
        obs, next_state, rewards, done, info, _, next_bc = self._step_impl(
            key, state, action, params,
            return_obs=return_obs,
            brutal_think=brutal_think,
            throw_tile=throw_tile,
            brutal_cache=brutal_cache,
            brutal_active_lane=active_lane,
        )
        return obs, next_state, rewards, done, info, next_bc

    def step_with_obs(
        self,
        key: jnp.ndarray,
        state: EnvState,
        prev_obs: Dict[str, jnp.ndarray],
        action: jnp.ndarray,
        params: EnvParams,
    ) -> Tuple[Dict[str, jnp.ndarray], EnvState, jnp.ndarray, jnp.ndarray, Dict[str, Any]]:
        """Execute one step reusing ``prev_obs`` spatial buffers incrementally (zero extra EnvState leaves)."""
        return self.step(key, state, action, params, prev_obs=prev_obs)

    def step_no_obs(
        self,
        key: jnp.ndarray,
        state: EnvState,
        action: jnp.ndarray,
        params: EnvParams,
        *,
        brutal_think=None,
        throw_tile=None,
        skip_brutal_post_step: bool = False,
    ) -> Tuple[EnvState, jnp.ndarray, jnp.ndarray, Dict[str, Any]]:
        """Bit-exact step() without building observations (for scripted bots / fused opponent turns / eval)."""
        _, next_state, rewards, done, info = self.step(
            key, state, action, params,
            return_obs=False,
            brutal_think=brutal_think,
            throw_tile=throw_tile,
            skip_brutal_post_step=skip_brutal_post_step,
        )
        return next_state, rewards, done, info

    def step_skip_forced(
        self,
        key: jnp.ndarray,
        state: EnvState,
        action: jnp.ndarray,
        params: EnvParams,
        max_skips: int = 2,
        skip_keys: Optional[jnp.ndarray] = None,
    ) -> Tuple[Dict[str, jnp.ndarray], EnvState, jnp.ndarray, jnp.ndarray, Dict[str, Any]]:
        """Execute one step and auto-advance any immediately following forced end-turn steps
        (no legal unit actions or team_step_count >= max_steps_per_turn) in-place on the packed state."""
        obs, next_state, rewards, done, info = self.step(
            key, state, action, params,
            skip_forced=(max_skips > 0), max_skips=max_skips, skip_keys=skip_keys,
        )
        if "skipped_steps" not in info:
            info["skipped_steps"] = jnp.zeros_like(next_state.total_steps)
        return obs, next_state, rewards, done, info
    def step_free_fire(
        self,
        key: jnp.ndarray,
        state: EnvState,
        uid: jnp.ndarray,
        target_pos: jnp.ndarray,
        mode: jnp.ndarray,
        params: EnvParams,
    ) -> Tuple[Dict[str, jnp.ndarray], EnvState, jnp.ndarray, jnp.ndarray, Dict[str, Any]]:
        """Execute an OpenXcom Free-Fire tile shot (walls, doors, ground HE, blind fire) as an atomic env step."""
        team = state.active_team
        uid_i = jnp.asarray(uid, dtype=jnp.int32)
        mode_i = jnp.asarray(mode, dtype=jnp.int32)
        wid_ff_raw = state.unit_weapon_id[uid_i]
        wid_ff = jnp.maximum(jnp.int32(0), wid_ff_raw)
        _, mode_tu_pct_ff, _ = get_weapon_mode_stats(params, wid_ff, mode_i)
        tu_cost_ff = get_action_tu_cost(state.unit_max_tu[uid_i], mode_tu_pct_ff)
        clip_ff = params.rules.weapon_clip_size[wid_ff]
        has_ammo_ff = (wid_ff_raw >= 0) & ((clip_ff < 0) | (state.unit_ammo[uid_i] > 0))
        is_blaster_ff = (
            jnp.bool_(params.enable_blaster_waypoints)
            & ((wid_ff_raw == WEAPON_BLASTER_LAUNCHER) | (wid_ff_raw == WEAPON_HWP_FUSION))
            & (mode_i == MODE_AIMED)
        )
        tpos_ff_i = jnp.asarray(target_pos, dtype=jnp.int32)
        if params.enable_blaster_waypoints:
            b_dist_ff = gcond(
                is_blaster_ff,
                lambda _: blaster_missile_distance_field(state.terrain, state.unit_pos[uid_i], iters=BLASTER_WAYPOINT_MAX_STEPS),
                lambda _: jnp.zeros_like(state.terrain, dtype=jnp.float32),
                jnp.int32(0),
            )
            blaster_reach_ff = b_dist_ff[tpos_ff_i[0], tpos_ff_i[1]] <= jnp.float32(BLASTER_WAYPOINT_MAX_STEPS)
        else:
            blaster_reach_ff = jnp.bool_(False)
        legal_ff = (
            (~state.done)
            & state.unit_alive[uid_i]
            & (state.unit_team[uid_i] == team)
            & (~state.unit_panicked[uid_i])
            & (mode_tu_pct_ff > 0)
            & (state.unit_tu[uid_i] >= tu_cost_ff)
            & has_ammo_ff
            & ((~is_blaster_ff) | blaster_reach_ff)
        )
        s_in = state.replace(rng=key)

        def _exec_ff(st):
            if params.enable_blaster_waypoints:
                return gcond(
                    is_blaster_ff,
                    lambda s0: resolve_blaster_launch(s0, params, uid_i, tpos_ff_i),
                    lambda s0: resolve_free_fire_tile(s0, params, uid_i, tpos_ff_i, mode_i),
                    st,
                )
            return resolve_free_fire_tile(st, params, uid_i, tpos_ff_i, mode_i)

        s_mid, ed, ek, sd, sk = jax.lax.cond(
            legal_ff,
            _exec_ff,
            lambda st: (st, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)),
            s_in,
        )
        if params.enable_exact_xcom1_rules_and_cqc and params.enable_oxce_rf_threshold_and_killer_reveal:
            s_mid = apply_killer_reveal(s_mid, params, state.unit_alive, uid_i)
        s_after, react_dmg, react_killed = check_reaction_fire(s_mid, params, uid_i, geom=self.geom, act=legal_ff)
        eff_sh = compute_effective_shade_from_state(s_after, params) if (params.enable_personal_light or params.enable_fire_light or params.enable_roof_shade or params.enable_oxce_vision_and_flammability or params.enable_static_lamps_and_oxce_hand_detonation) else None
        uvis, vis = self._compute_full_vis(
            s_after.terrain, s_after.smoke, s_after.light_map, s_after.unit_pos, self._vis_facing(s_after, params),
            s_after.unit_team, s_after.unit_alive, params, eff_shade_override=eff_sh,
            edge_code=self._ecode(s_after, params),
        )
        new_lse, new_spotted = self._update_enemy_sightings(
            s_after.last_seen_enemy, s_after.unit_spotted_ever, vis,
            s_after.unit_pos, s_after.unit_team, s_after.unit_alive,
            unit_is_large=s_after.unit_is_large if params.enable_large_unit_footprint else None,
        )
        s_fin = s_after.replace(
            visible=vis,
            unit_visible=uvis,
            explored=s_after.explored | vis,
            last_seen_enemy=new_lse,
            unit_spotted_ever=new_spotted,
            team_step_count=s_after.team_step_count + 1,
            total_steps=s_after.total_steps + 1,
        )
        if params.enable_ground_loot:
            s_fin = drop_dead_unit_weapons(s_fin, state.unit_alive, params)
        if params.enable_carry_and_unload or params.enable_grenade_throwback or params.enable_static_lamps_and_oxce_hand_detonation:
            if params.enable_carry_and_unload:
                s_fin = sync_carried_body_positions(s_fin, params)
            s_fin = drop_dead_man_primed_grenades(s_fin, state.unit_alive, params)
        if params.enable_mind_probe_and_c4 and s_fin.ai_danger_map is not None:
            s_fin = s_fin.replace(
                ai_danger_map=update_ai_danger_map(
                    s_fin.ai_danger_map, state.unit_alive, s_fin.unit_alive,
                    s_fin.unit_pos, s_fin.unit_team, decay=1.0,
                )
            )
        if params.enable_exact_spotting_memory and s_fin.unit_known_enemy_pos is not None and s_fin.unit_known_enemy_turns is not None:
            kp_ff, kt_ff = update_unit_spotting_memory(
                s_fin.unit_visible, s_fin.unit_pos, s_fin.unit_team, s_fin.unit_alive,
                s_fin.unit_species, s_fin.unit_is_large,
                s_fin.unit_known_enemy_pos, s_fin.unit_known_enemy_turns, params,
            )
            s_fin = s_fin.replace(unit_known_enemy_pos=kp_ff, unit_known_enemy_turns=kt_ff)
        if params.enable_oxce_rf_threshold_and_killer_reveal and (not params.enable_exact_xcom1_rules_and_cqc):
            s_fin = apply_killer_reveal(s_fin, params, state.unit_alive, uid)
        n = self.units_per_team
        if params.enable_exact_zombify_psi_and_blast:
            t0_alive = jnp.any(s_fin.unit_alive & (s_fin.unit_orig_team == 0))
            t1_alive = jnp.any(s_fin.unit_alive & (s_fin.unit_orig_team == 1))
        elif params.enable_exact_mind_control or params.enable_exact_zombification:
            t0_alive = jnp.any(s_fin.unit_alive & (s_fin.unit_team == 0))
            t1_alive = jnp.any(s_fin.unit_alive & (s_fin.unit_team == 1))
        else:
            t0_alive = jnp.any(s_fin.unit_alive[:n])
            t1_alive = jnp.any(s_fin.unit_alive[n:])
        obj_victory_ff = (
            (jnp.any(s_fin.objective_mask) & (~jnp.any(s_fin.objective_mask & (s_fin.terrain != TILE_OPEN))))
            if (params.enable_mission_objectives and s_fin.objective_mask is not None)
            else jnp.bool_(False)
        )
        newly_done = (~state.done) & ((~t0_alive) | (~t1_alive) | obj_victory_ff)
        winner = jnp.where(
            (obj_victory_ff & t0_alive) | (t0_alive & (~t1_alive)),
            jnp.int32(0),
            jnp.where(t1_alive & (~t0_alive), jnp.int32(1), jnp.int32(2)),
        )
        s_fin = s_fin.replace(
            done=state.done | newly_done,
            winner=jnp.where(state.done, state.winner, jnp.where(newly_done, winner, jnp.int32(-1))),
        )
        r_act = params.alpha_shaping * (
            params.dmg_weight * (ed - sd - react_dmg).astype(jnp.float32)
            + params.kill_weight * ek.astype(jnp.float32)
            - params.death_weight * (sk + react_killed).astype(jnp.float32)
        )
        rewards = jnp.where(team == 0, jnp.array([r_act, -r_act], dtype=jnp.float32), jnp.array([-r_act, r_act], dtype=jnp.float32))
        obs = self.get_obs(s_fin, params)
        info = {"winner": s_fin.winner, "turn_count": s_fin.turn_count, "total_steps": s_fin.total_steps, "stats": s_fin.stats}
        return obs, s_fin, rewards, s_fin.done, info

    def step_move_ex(
        self,
        key: jnp.ndarray,
        state: EnvState,
        uid: jnp.ndarray,
        direction: jnp.ndarray,
        run: jnp.ndarray,
        strafe: jnp.ndarray,
        params: EnvParams,
        sneak: jnp.ndarray | bool = False,
        ignore_spotted: jnp.ndarray | bool = False,
    ) -> Tuple[Dict[str, jnp.ndarray], EnvState, jnp.ndarray, jnp.ndarray, Dict[str, Any]]:
        """Execute an OpenXcom/OXCE Strafe, Run, Sneak (BAM_SNEAK), or Ignore-Spotted (Shift+Click) step.

        - `run=True`: 0.75x TU cost, 1.5x EU cost (requires enough energy when enable_stamina=True).
        - `strafe=True`: +1 TU (for non-forward +-90 deg moves on 1x1 units), keeps `unit_facing` intact!
        - `sneak=True` (OXCE Pathfinding.cpp:741,807, enable_oxce_sneak_and_rf_threshold): forces MT_WALK ground
          movement for flying units (pays ground terrain_tu_cost/rubble/climb TU & triggers ground proximity mines).
        - `ignore_spotted=True` (OXCE BattlescapeGame.cpp:1956, enable_oxce_sneak_and_rf_threshold): suppresses
          enable_spot_stop_before_rf pause when intentionally pushing through first contact.
        """
        team = state.active_team
        s_in = state.replace(rng=key)
        old_pos = s_in.unit_pos[uid]
        d = jnp.asarray(direction, dtype=jnp.int32)
        new_pos = old_pos + jnp.array([DIR_DY[d], DIR_DX[d]], dtype=jnp.int32)
        in_b = (new_pos[0] >= 0) & (new_pos[0] < self.height) & (new_pos[1] >= 0) & (new_pos[1] < self.width)
        cy = jnp.clip(new_pos[0], 0, self.height - 1)
        cx = jnp.clip(new_pos[1], 0, self.width - 1)
        if params.enable_large_unit_footprint:
            cy1 = jnp.clip(cy + 1, 0, self.height - 1)
            cx1 = jnp.clip(cx + 1, 0, self.width - 1)
            uid_i8_ex = uid.astype(jnp.int8)
            g00, g01, g10, g11 = s_in.unit_grid[cy, cx], s_in.unit_grid[cy, cx1], s_in.unit_grid[cy1, cx], s_in.unit_grid[cy1, cx1]
            occ2 = ((g00 == -1) | (g00 == uid_i8_ex)) & ((g01 == -1) | (g01 == uid_i8_ex)) & ((g10 == -1) | (g10 == uid_i8_ex)) & ((g11 == -1) | (g11 == uid_i8_ex))
            t2 = (cy + 1 < self.height) & (cx + 1 < self.width) & (s_in.terrain[cy, cx] == TILE_OPEN) & (s_in.terrain[cy, cx1] == TILE_OPEN) & (s_in.terrain[cy1, cx] == TILE_OPEN) & (s_in.terrain[cy1, cx1] == TILE_OPEN)
            dst_open = in_b & jnp.where(s_in.unit_is_large[uid], t2 & occ2, (s_in.terrain[cy, cx] == TILE_OPEN) & (g00 == -1))
        else:
            dst_open = in_b & (s_in.terrain[cy, cx] == TILE_OPEN) & (s_in.unit_grid[cy, cx] == -1)
        if params.enable_diag_clip:
            c1_b = (s_in.terrain[old_pos[0], cx] == TILE_FULL_WALL) | (s_in.terrain[old_pos[0], cx] == TILE_DOOR_CLOSED)
            c2_b = (s_in.terrain[cy, old_pos[1]] == TILE_FULL_WALL) | (s_in.terrain[cy, old_pos[1]] == TILE_DOOR_CLOSED)
            dst_open = dst_open & (((d % 2) == 0) | (~(c1_b | c2_b)))
        use_sneak = jnp.asarray(sneak, dtype=jnp.bool_) & jnp.bool_(params.enable_oxce_sneak_and_rf_threshold)
        eff_flying_ex = s_in.unit_is_flying[uid] & (~use_sneak)
        climb_tu = jnp.where(
            jnp.asarray(params.enable_elevation, dtype=jnp.bool_) & (~eff_flying_ex)
            & (s_in.terrain_elev[cy, cx] > s_in.terrain_elev[old_pos[0], old_pos[1]]),
            jnp.int32(2),
            jnp.int32(0),
        )
        if params.enable_terrain_tu_costs and s_in.terrain_tu_cost is not None:
            t_orth = jnp.where(eff_flying_ex, jnp.int32(4), jnp.maximum(jnp.int32(4), s_in.terrain_tu_cost[cy, cx].astype(jnp.int32)))
            base_tu = jnp.where((d % 2) == 1, (t_orth * 3) // 2, t_orth) + climb_tu
        else:
            base_tu = jnp.where((d % 2) == 1, jnp.int32(6), jnp.int32(4)) + climb_tu
        if params.enable_edge_walls and s_in.edge_w is not None:
            # Pathfinding::isBlocked / getTUCost wall cost; a closed UFO door must be opened first (main move action),
            # a closed hinged door is opened and walked through (TileEngine::unitOpensDoor).
            e_blk_ex, e_wallc_ex, e_ufo_ex, _, e_found_ex, e_slot_ex, e_fy_ex, e_fx_ex = self._edge_move_info(
                s_in, params, None, uid, old_pos, d
            )
            dst_open = dst_open & (~e_blk_ex) & (~e_ufo_ex)
            base_tu = base_tu + e_wallc_ex
        use_run = jnp.asarray(run, dtype=jnp.bool_) & jnp.bool_(params.enable_strafe_and_run)
        use_strafe = jnp.asarray(strafe, dtype=jnp.bool_) & jnp.bool_(params.enable_strafe_and_run)
        move_tu, eu_cost, new_facing = compute_strafe_run_costs(
            base_tu, s_in.unit_facing[uid], d, s_in.unit_is_large[uid], use_run, use_strafe,
            params.enable_stamina, free_walk_turn=params.enable_free_walk_turn,
        )
        stand_tu = jnp.where(s_in.unit_kneeling[uid], jnp.int32(8), jnp.int32(0)) if params.enable_kneel_standup else jnp.int32(0)
        tot_tu = move_tu + stand_tu
        legal = (
            s_in.unit_alive[uid]
            & (s_in.unit_team[uid] == team)
            & (~s_in.unit_panicked[uid])
            & (~s_in.done)
            & dst_open
            & (s_in.unit_tu[uid] >= tot_tu)
            & ((~jnp.asarray(params.enable_stamina, dtype=jnp.bool_)) | (s_in.unit_energy[uid] >= eu_cost))
        )
        final_pos = jnp.where(legal, jnp.array([cy, cx], dtype=jnp.int32), old_pos)
        final_facing = jnp.where(legal, new_facing, s_in.unit_facing[uid])
        if params.enable_large_unit_footprint:
            cleared = stamp_grid_unit(s_in.unit_grid, old_pos, s_in.unit_is_large[uid], jnp.int8(-1))
            moved_g = stamp_grid_unit(cleared, final_pos, s_in.unit_is_large[uid], uid.astype(jnp.int8))
        else:
            moved_g = set_at(set_at(s_in.unit_grid, (old_pos[0], old_pos[1]), jnp.int8(-1)), (cy, cx), uid.astype(jnp.int8))
        new_grid = jnp.where(legal, moved_g, s_in.unit_grid)
        s_mid = s_in.replace(
            unit_pos=set_at(s_in.unit_pos, uid, final_pos),
            unit_facing=set_at(s_in.unit_facing, uid, final_facing),
            unit_tu=set_at(s_in.unit_tu, uid, jnp.where(legal, jnp.maximum(0, s_in.unit_tu[uid] - tot_tu), s_in.unit_tu[uid])),
            unit_energy=set_at(s_in.unit_energy, uid, jnp.where(legal, jnp.maximum(0, s_in.unit_energy[uid] - eu_cost), s_in.unit_energy[uid])),
            unit_kneeling=set_at(s_in.unit_kneeling, uid, jnp.where(legal & jnp.bool_(params.enable_kneel_standup), jnp.bool_(False), s_in.unit_kneeling[uid])),
            unit_grid=new_grid,
            stats=s_in.stats.replace(tiles_moved=add_at(s_in.stats.tiles_moved, team, legal.astype(jnp.int32))),
        )
        if params.enable_edge_walls and s_in.edge_w is not None:
            ew_ex, en_ex = EW.open_door_at(s_in.edge_w, s_in.edge_n, legal & e_found_ex, jnp.bool_(False), e_slot_ex, e_fy_ex, e_fx_ex)
            s_mid = s_mid.replace(edge_w=ew_ex, edge_n=en_ex)
        if params.enable_exact_xcom1_rules_and_cqc and params.enable_hwp_turret and s_in.unit_turret_facing is not None:
            hull_delta_ex = (final_facing - s_in.unit_facing[uid]) % 8
            new_tur_ex = (s_in.unit_turret_facing[uid].astype(jnp.int32) + hull_delta_ex) % 8
            s_mid = s_mid.replace(unit_turret_facing=set_at(s_in.unit_turret_facing, uid, new_tur_ex.astype(jnp.int8)))
        if params.enable_motion_scanner and s_mid.unit_motion_points is not None:
            mp_ex = jnp.where(legal, motion_points_for_step(s_mid.unit_is_large[uid], s_mid.unit_species[uid]), jnp.int16(0))
            s_mid = s_mid.replace(unit_motion_points=set_at(s_mid.unit_motion_points, uid, s_mid.unit_motion_points[uid] + mp_ex))
        s_mid, mine_sd, mine_sk = check_proximity_mine_trigger(s_mid, params, uid, act=legal, force_ground=use_sneak)
        on_fire_ex = legal & params.enable_fire & s_mid.unit_alive[uid] & (s_mid.fire[final_pos[0], final_pos[1]] > 0)
        if params.enable_exact_zombify_psi_and_blast:
            on_fire_ex = jnp.bool_(False)
        if params.enable_exact_species_abilities:
            is_sil_ex = s_mid.unit_species[uid] == SPECIES_SILACOID
            on_fire_ex = on_fire_ex & (~is_sil_ex)
            burn_ex = legal & params.enable_fire & s_mid.unit_alive[uid] & is_sil_ex
            if params.enable_oxce_vision_and_flammability and s_mid.tile_flammability is not None and s_mid.tile_fuel is not None:
                burn_ex = burn_ex & (s_mid.tile_flammability[final_pos[0], final_pos[1]] != 255) & (s_mid.tile_fuel[final_pos[0], final_pos[1]] > 0)
            s_mid = s_mid.replace(
                fire=jnp.where(burn_ex, set_at(s_mid.fire, (final_pos[0], final_pos[1]), jnp.maximum(s_mid.fire[final_pos[0], final_pos[1]], jnp.uint8(3))), s_mid.fire)
            )
        if params.enable_exact_fire_smoke:
            rng_fex, k_fex, k_ign_ex1, k_ign_ex2 = jax.random.split(s_mid.rng, 4)
            fdm_ex = params.rules.armor_dmg_mod_exact[s_mid.unit_armor_id[uid], 2]
            f_dmg_ex = jnp.where(on_fire_ex, jnp.floor(jax.random.randint(k_fex, (), 5, 11).astype(jnp.float32) * fdm_ex).astype(jnp.int32), jnp.int32(0))
            s_mid = s_mid.replace(rng=rng_fex)
            ign_roll_ex = jax.random.uniform(k_ign_ex1) < (jnp.float32(0.40) * fdm_ex)
            ign_hi_ex = jnp.maximum(jnp.int32(2), jnp.floor(jnp.float32(5.0) * fdm_ex).astype(jnp.int32) + jnp.int32(1))
            ign_dur_ex = jax.random.randint(k_ign_ex2, (), 1, ign_hi_ex).astype(jnp.int8)
        else:
            f_dmg_ex = jnp.where(on_fire_ex, jnp.maximum(1, jnp.int32(6) - s_mid.unit_armor[uid, 0] // 4), jnp.int32(0))
            ign_roll_ex = jnp.bool_(True)
            ign_dur_ex = jnp.int8(3)
        nhp_ex = jnp.maximum(0, s_mid.unit_hp[uid] - f_dmg_ex)
        fk_ex = on_fire_ex & (nhp_ex <= 0)
        f_clr_ex = stamp_grid_unit(s_mid.unit_grid, final_pos, s_mid.unit_is_large[uid], jnp.int8(-1)) if params.enable_large_unit_footprint else set_at(s_mid.unit_grid, (final_pos[0], final_pos[1]), jnp.int8(-1))
        ign_ex = jnp.where(
            jnp.asarray(params.enable_unit_ignition, dtype=jnp.bool_) & on_fire_ex & (f_dmg_ex > 0) & (~fk_ex) & ign_roll_ex,
            jnp.maximum(s_mid.unit_fire_turns[uid], ign_dur_ex),
            s_mid.unit_fire_turns[uid],
        )
        s_mid = s_mid.replace(
            unit_hp=set_at(s_mid.unit_hp, uid, nhp_ex),
            unit_alive=set_at(s_mid.unit_alive, uid, s_mid.unit_alive[uid] & (~fk_ex)),
            unit_fire_turns=set_at(s_mid.unit_fire_turns, uid, ign_ex),
            unit_grid=jnp.where(fk_ex, f_clr_ex, s_mid.unit_grid),
            stats=s_mid.stats.replace(fire_damage_dealt=add_at(s_mid.stats.fire_damage_dealt, 1 - team, f_dmg_ex)),
        )
        if params.enable_exact_zombification:
            km_fex = (jnp.arange(self.max_units, dtype=jnp.int32) == uid) & fk_ex
            s_mid = hatch_dead_zombies(s_mid, params, km_fex)
        if params.enable_exact_morale_panic or params.enable_officer_morale_and_full_panic:
            km_fex = (jnp.arange(self.max_units, dtype=jnp.int32) == uid) & fk_ex
            s_mid = s_mid.replace(
                unit_morale=apply_casualty_morale(
                    s_mid.unit_morale, s_in.unit_alive, s_in.unit_orig_team, s_in.unit_team,
                    s_in.unit_bravery, s_in.unit_is_large, params, km_fex, killer_idx=None, unit_rank=s_in.unit_rank,
                )
            )
        if params.enable_spot_stop_before_rf:
            eff_sh_ex_sp = (
                compute_effective_shade_from_state(s_mid, params)
                if (params.enable_personal_light or params.enable_fire_light or params.enable_roof_shade or params.enable_oxce_vision_and_flammability or params.enable_static_lamps_and_oxce_hand_detonation)
                else None
            )
            uvis_ex_sp, _ = self._update_single_unit_vis(
                s_mid.unit_visible, s_mid.terrain, s_mid.smoke, s_mid.light_map,
                s_mid.unit_pos, self._vis_facing(s_mid, params), s_mid.unit_team, s_mid.unit_alive, uid, params,
                eff_shade_override=eff_sh_ex_sp,
                edge_code=self._ecode(s_mid, params),
            )
            e_h_ex = s_mid.unit_alive & (s_mid.unit_team != team)
            if params.enable_exact_throw_facing_and_blast_cleanup:
                was_v_ex = state.unit_spotted_ever[team]
                if params.enable_large_unit_footprint:
                    now_v_ex = jax.vmap(lambda ep, lrg: any_footprint_tile(uvis_ex_sp[uid], ep, lrg))(s_mid.unit_pos, s_mid.unit_is_large)
                else:
                    now_v_ex = uvis_ex_sp[uid, s_mid.unit_pos[:, 0], s_mid.unit_pos[:, 1]]
            elif params.enable_large_unit_footprint:
                was_v_ex = jax.vmap(lambda ep, lrg: any_footprint_tile(state.visible[team], ep, lrg))(s_mid.unit_pos, s_mid.unit_is_large)
                now_v_ex = jax.vmap(lambda ep, lrg: any_footprint_tile(uvis_ex_sp[uid], ep, lrg))(s_mid.unit_pos, s_mid.unit_is_large)
            else:
                was_v_ex = state.visible[team, s_mid.unit_pos[:, 0], s_mid.unit_pos[:, 1]]
                now_v_ex = uvis_ex_sp[uid, s_mid.unit_pos[:, 0], s_mid.unit_pos[:, 1]]
            spotted_new_ex = legal & s_mid.unit_alive[uid] & jnp.any(e_h_ex & (~was_v_ex) & now_v_ex)
            if params.enable_oxce_sneak_and_rf_threshold:
                # OXCE BattlescapeGame.cpp:1956-1996 (Shift+Click ignore-spotted): do not pause on newly spotted enemy!
                spotted_new_ex = spotted_new_ex & (~jnp.asarray(ignore_spotted, dtype=jnp.bool_))
        else:
            spotted_new_ex = jnp.bool_(False)
        if params.enable_exact_xcom1_rules_and_cqc and params.enable_oxce_rf_threshold_and_killer_reveal:
            s_mid = apply_killer_reveal(s_mid, params, state.unit_alive, uid)
        s_after, react_dmg, react_killed = check_reaction_fire(s_mid, params, uid, geom=self.geom, act=legal & s_mid.unit_alive[uid] & (~spotted_new_ex))
        eff_sh = compute_effective_shade_from_state(s_after, params) if (params.enable_personal_light or params.enable_fire_light or params.enable_roof_shade or params.enable_oxce_vision_and_flammability or params.enable_static_lamps_and_oxce_hand_detonation) else None
        uvis, vis = self._compute_full_vis(
            s_after.terrain, s_after.smoke, s_after.light_map, s_after.unit_pos, self._vis_facing(s_after, params),
            s_after.unit_team, s_after.unit_alive, params, eff_shade_override=eff_sh,
            edge_code=self._ecode(s_after, params),
        )
        new_lse, new_spotted = self._update_enemy_sightings(
            s_after.last_seen_enemy, s_after.unit_spotted_ever, vis,
            s_after.unit_pos, s_after.unit_team, s_after.unit_alive,
            unit_is_large=s_after.unit_is_large if params.enable_large_unit_footprint else None,
        )
        s_fin = s_after.replace(
            visible=vis,
            unit_visible=uvis,
            explored=s_after.explored | vis,
            last_seen_enemy=new_lse,
            unit_spotted_ever=new_spotted,
            team_step_count=s_after.team_step_count + 1,
            total_steps=s_after.total_steps + 1,
        )
        if params.enable_ground_loot:
            s_fin = drop_dead_unit_weapons(s_fin, state.unit_alive, params)
        if params.enable_carry_and_unload or params.enable_grenade_throwback or params.enable_static_lamps_and_oxce_hand_detonation:
            if params.enable_carry_and_unload:
                s_fin = sync_carried_body_positions(s_fin, params)
            s_fin = drop_dead_man_primed_grenades(s_fin, state.unit_alive, params)
        if params.enable_mind_probe_and_c4 and s_fin.ai_danger_map is not None:
            s_fin = s_fin.replace(
                ai_danger_map=update_ai_danger_map(
                    s_fin.ai_danger_map, state.unit_alive, s_fin.unit_alive,
                    s_fin.unit_pos, s_fin.unit_team, decay=1.0,
                )
            )
        if params.enable_exact_spotting_memory and s_fin.unit_known_enemy_pos is not None and s_fin.unit_known_enemy_turns is not None:
            kp_ff, kt_ff = update_unit_spotting_memory(
                s_fin.unit_visible, s_fin.unit_pos, s_fin.unit_team, s_fin.unit_alive,
                s_fin.unit_species, s_fin.unit_is_large,
                s_fin.unit_known_enemy_pos, s_fin.unit_known_enemy_turns, params,
            )
            s_fin = s_fin.replace(unit_known_enemy_pos=kp_ff, unit_known_enemy_turns=kt_ff)
        if params.enable_oxce_rf_threshold_and_killer_reveal and (not params.enable_exact_xcom1_rules_and_cqc):
            s_fin = apply_killer_reveal(s_fin, params, state.unit_alive, uid)
        n_ex = self.units_per_team
        if params.enable_exact_zombify_psi_and_blast:
            t0_alive_ex = jnp.any(s_fin.unit_alive & (s_fin.unit_orig_team == 0))
            t1_alive_ex = jnp.any(s_fin.unit_alive & (s_fin.unit_orig_team == 1))
        elif params.enable_exact_mind_control or params.enable_exact_zombification:
            t0_alive_ex = jnp.any(s_fin.unit_alive & (s_fin.unit_team == 0))
            t1_alive_ex = jnp.any(s_fin.unit_alive & (s_fin.unit_team == 1))
        else:
            t0_alive_ex = jnp.any(s_fin.unit_alive[:n_ex])
            t1_alive_ex = jnp.any(s_fin.unit_alive[n_ex:])
        newly_done_ex = (~state.done) & ((~t0_alive_ex) | (~t1_alive_ex))
        winner_ex = jnp.where(t0_alive_ex & (~t1_alive_ex), jnp.int32(0), jnp.where(t1_alive_ex & (~t0_alive_ex), jnp.int32(1), jnp.int32(2)))
        s_fin = s_fin.replace(
            done=state.done | newly_done_ex,
            winner=jnp.where(state.done, state.winner, jnp.where(newly_done_ex, winner_ex, jnp.int32(-1))),
        )
        r_act = params.alpha_shaping * (
            -params.dmg_weight * (mine_sd + f_dmg_ex + react_dmg).astype(jnp.float32)
            - params.death_weight * (mine_sk + fk_ex.astype(jnp.int32) + react_killed).astype(jnp.float32)
        )
        rewards = jnp.where(team == 0, jnp.array([r_act, -r_act], dtype=jnp.float32), jnp.array([-r_act, r_act], dtype=jnp.float32))
        obs = self.get_obs(s_fin, params)
        info = {"winner": s_fin.winner, "turn_count": s_fin.turn_count, "total_steps": s_fin.total_steps, "stats": s_fin.stats, "legal": legal}
        return obs, s_fin, rewards, s_fin.done, info

    def abort_mission(
        self,
        state: EnvState,
        params: EnvParams,
    ) -> Tuple[EnvState, jnp.ndarray, jnp.ndarray]:
        """OpenXcom AbortMissionState.cpp:74-135: tactical mission abort via Skyranger evac_zone_mask.

        Alive Team 0 units standing inside `evac_zone_mask` are safely extracted; Team 0 units outside
        `evac_zone_mask` are lost MIA (`unit_alive=False`). Returns `(new_state, extracted_count, mia_count)`.
        """
        is_t0_alive = state.unit_alive & (state.unit_team == 0)
        if params.enable_mission_objectives and state.evac_zone_mask is not None:
            in_evac = state.evac_zone_mask[state.unit_pos[:, 0], state.unit_pos[:, 1]]
        else:
            in_evac = jnp.zeros_like(is_t0_alive)
        # AbortMissionState.cpp:104-127: any non-dead Team 0 soldier (incl. unconscious lying inside Skyranger ramp) extracts safely!
        is_t0_unc_in_evac = state.unit_unconscious & (~state.unit_alive) & (state.unit_orig_team == 0) & in_evac
        extracted = (is_t0_alive & in_evac) | is_t0_unc_in_evac
        if params.enable_carry_and_unload and state.unit_carrying_body is not None:
            # OpenXcom AbortMissionState.cpp + Inventory.cpp: unconscious Team 0 teammates carried inside evac_zone_mask extract safely!
            n_u_ab = state.unit_alive.shape[0]
            carried_safe = jnp.any(
                (extracted[:, None]) & (state.unit_carrying_body[:, None] == jnp.arange(n_u_ab, dtype=jnp.int8)[None, :]),
                axis=0,
            ) & state.unit_unconscious & (state.unit_orig_team == 0)
            extracted = extracted | carried_safe
        mia = is_t0_alive & (~in_evac)
        new_alive = state.unit_alive & (~mia)
        if params.enable_large_unit_footprint:
            new_grid = clear_grid_footprint(state.unit_grid, state.unit_pos, state.unit_is_large, mia)
        else:
            new_grid = clear_grid_at(state.unit_grid, state.unit_pos, mia)
        t1_alive = jnp.any(new_alive & (state.unit_team == 1))
        new_winner = jnp.where(t1_alive, jnp.int32(1), jnp.int32(2))
        s_out = state.replace(
            unit_alive=new_alive,
            unit_grid=new_grid,
            done=jnp.bool_(True),
            winner=jnp.where(state.done, state.winner, new_winner),
        )
        return s_out, jnp.sum(extracted).astype(jnp.int32), jnp.sum(mia).astype(jnp.int32)

    def step_mind_probe(
        self,
        key: jnp.ndarray,
        state: EnvState,
        uid: jnp.ndarray,
        target_uid: jnp.ndarray,
        params: EnvParams,
    ) -> Tuple[Dict[str, jnp.ndarray], EnvState, jnp.ndarray, jnp.ndarray, Dict[str, Any]]:
        """OpenXcom xcom1/items.rul:594-605 (STR_MIND_PROBE, BT_MINDPROBE):
        Spend floor(max_tu * 50 / 100) TU (no LOS required) to inspect `target_uid`'s internal stats,
        permanently marking `unit_probed[target_uid] = True` so `entities` obs reveals all stats!
        """
        team = state.active_team
        tu_cost = get_action_tu_cost(state.unit_max_tu[uid], jnp.int32(MIND_PROBE_TU_PCT))
        tpos_mp = state.unit_pos[target_uid]
        mp_vis = (
            any_footprint_tile(state.visible[team], tpos_mp, state.unit_is_large[target_uid])
            if params.enable_large_unit_footprint
            else state.visible[team, tpos_mp[0], tpos_mp[1]]
        )
        # SupSuper BattlescapeGame.cpp:1453: Mind Probe requires target to be visible to the active team!
        legal = (
            jnp.bool_(params.enable_mind_probe_and_c4)
            & (state.unit_probed is not None)
            & state.unit_alive[uid]
            & (state.unit_team[uid] == team)
            & (~state.unit_panicked[uid])
            & (~state.unit_is_large[uid])
            & state.unit_alive[target_uid]
            & (state.unit_team[target_uid] != team)
            & mp_vis
            & (state.unit_tu[uid] >= tu_cost)
            & (~state.done)
        )
        new_tu = jnp.where(legal, jnp.maximum(0, state.unit_tu[uid] - tu_cost), state.unit_tu[uid])
        s_fin = state.replace(
            rng=key,
            unit_tu=set_at(state.unit_tu, uid, new_tu),
            team_step_count=state.team_step_count + 1,
            total_steps=state.total_steps + 1,
        )
        if state.unit_probed is not None:
            s_fin = s_fin.replace(unit_probed=set_at(state.unit_probed, target_uid, state.unit_probed[target_uid] | legal))
        obs = self.get_obs(s_fin, params)
        info = {"winner": s_fin.winner, "turn_count": s_fin.turn_count, "total_steps": s_fin.total_steps, "stats": s_fin.stats, "legal": legal}
        return obs, s_fin, jnp.zeros((2,), dtype=jnp.float32), s_fin.done, info

    def step_c4_throw(
        self,
        key: jnp.ndarray,
        state: EnvState,
        uid: jnp.ndarray,
        target_pos: jnp.ndarray,
        fuse_turns: jnp.ndarray,
        params: EnvParams,
    ) -> Tuple[Dict[str, jnp.ndarray], EnvState, jnp.ndarray, jnp.ndarray, Dict[str, Any]]:
        """OpenXcom xcom1/items.rul:469-489 (STR_HIGH_EXPLOSIVE / C4):
        Prime + throw/place a 110-power High Explosive C4 charge with variable fuse (0 = immediate, >0 = delayed).
        """
        team = state.active_team
        uid_i = jnp.asarray(uid, dtype=jnp.int32)
        tpos_c4 = jnp.asarray(target_pos, dtype=jnp.int32)
        tu_c4 = get_grenade_tu_cost(state.unit_max_tu[uid_i], params)
        has_c4 = (state.unit_c4_count[uid_i] > 0) if state.unit_c4_count is not None else jnp.bool_(False)
        u_str_c4 = (
            get_effective_alien_strength(state.unit_species[uid_i], state.unit_orig_team[uid_i], params)
            if params.enable_exact_xcom1_rules_and_cqc
            else params.rules.species_strength[state.unit_species[uid_i]]
        )
        arc_c4 = (
            validate_throw_arc(state.terrain, state.unit_pos[uid_i], tpos_c4, u_str_c4, weight=C4_WEIGHT)
            if params.enable_throw_arc_block
            else (jnp.sum((tpos_c4 - state.unit_pos[uid_i]) ** 2) <= 64)
        )
        legal_c4 = (
            (~state.done)
            & state.unit_alive[uid_i]
            & (state.unit_team[uid_i] == team)
            & (~state.unit_is_large[uid_i])
            & (~state.unit_panicked[uid_i])
            & has_c4
            & (state.unit_tu[uid_i] >= tu_c4)
            & arc_c4
        )
        s_in = state.replace(rng=key)
        s_mid, ed, ek, sd, sk = jax.lax.cond(
            legal_c4,
            lambda st: resolve_c4_throw(st, params, uid_i, tpos_c4, fuse_turns),
            lambda st: (st, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)),
            s_in,
        )
        if params.enable_exact_xcom1_rules_and_cqc and params.enable_oxce_rf_threshold_and_killer_reveal:
            s_mid = apply_killer_reveal(s_mid, params, state.unit_alive, uid_i)
        s_after, react_dmg, react_killed = check_reaction_fire(s_mid, params, uid_i, geom=self.geom, act=legal_c4)
        eff_sh = compute_effective_shade_from_state(s_after, params) if (params.enable_personal_light or params.enable_fire_light or params.enable_roof_shade or params.enable_oxce_vision_and_flammability or params.enable_static_lamps_and_oxce_hand_detonation) else None
        uvis, vis = self._compute_full_vis(
            s_after.terrain, s_after.smoke, s_after.light_map, s_after.unit_pos, self._vis_facing(s_after, params),
            s_after.unit_team, s_after.unit_alive, params, eff_shade_override=eff_sh,
            edge_code=self._ecode(s_after, params),
        )
        new_lse_c4, new_sp_c4 = self._update_enemy_sightings(
            s_after.last_seen_enemy, s_after.unit_spotted_ever, vis,
            s_after.unit_pos, s_after.unit_team, s_after.unit_alive,
            unit_is_large=s_after.unit_is_large if params.enable_large_unit_footprint else None,
        )
        s_fin = s_after.replace(
            visible=vis,
            unit_visible=uvis,
            explored=s_after.explored | vis,
            last_seen_enemy=new_lse_c4,
            unit_spotted_ever=new_sp_c4,
            team_step_count=s_after.team_step_count + 1,
            total_steps=s_after.total_steps + 1,
        )
        if params.enable_ground_loot:
            s_fin = drop_dead_unit_weapons(s_fin, state.unit_alive, params)
        if params.enable_carry_and_unload or params.enable_grenade_throwback or params.enable_static_lamps_and_oxce_hand_detonation:
            if params.enable_carry_and_unload:
                s_fin = sync_carried_body_positions(s_fin, params)
            s_fin = drop_dead_man_primed_grenades(s_fin, state.unit_alive, params)
        if params.enable_mind_probe_and_c4 and s_fin.ai_danger_map is not None:
            s_fin = s_fin.replace(
                ai_danger_map=update_ai_danger_map(
                    s_fin.ai_danger_map, state.unit_alive, s_fin.unit_alive,
                    s_fin.unit_pos, s_fin.unit_team, decay=1.0,
                )
            )
        if params.enable_exact_spotting_memory and s_fin.unit_known_enemy_pos is not None and s_fin.unit_known_enemy_turns is not None:
            kp_c4, kt_c4 = update_unit_spotting_memory(
                s_fin.unit_visible, s_fin.unit_pos, s_fin.unit_team, s_fin.unit_alive,
                s_fin.unit_species, s_fin.unit_is_large,
                s_fin.unit_known_enemy_pos, s_fin.unit_known_enemy_turns, params,
            )
            s_fin = s_fin.replace(unit_known_enemy_pos=kp_c4, unit_known_enemy_turns=kt_c4)
        if params.enable_oxce_rf_threshold_and_killer_reveal and (not params.enable_exact_xcom1_rules_and_cqc):
            s_fin = apply_killer_reveal(s_fin, params, state.unit_alive, uid)
        n = self.units_per_team
        if params.enable_exact_zombify_psi_and_blast:
            t0_alive = jnp.any(s_fin.unit_alive & (s_fin.unit_orig_team == 0))
            t1_alive = jnp.any(s_fin.unit_alive & (s_fin.unit_orig_team == 1))
        elif params.enable_exact_mind_control or params.enable_exact_zombification:
            t0_alive = jnp.any(s_fin.unit_alive & (s_fin.unit_team == 0))
            t1_alive = jnp.any(s_fin.unit_alive & (s_fin.unit_team == 1))
        else:
            t0_alive = jnp.any(s_fin.unit_alive[:n])
            t1_alive = jnp.any(s_fin.unit_alive[n:])
        obj_victory_c4 = (
            (jnp.any(s_fin.objective_mask) & (~jnp.any(s_fin.objective_mask & (s_fin.terrain != TILE_OPEN))))
            if (params.enable_mission_objectives and s_fin.objective_mask is not None)
            else jnp.bool_(False)
        )
        newly_done = (~state.done) & ((~t0_alive) | (~t1_alive) | obj_victory_c4)
        winner = jnp.where(
            (obj_victory_c4 & t0_alive) | (t0_alive & (~t1_alive)),
            jnp.int32(0),
            jnp.where(t1_alive & (~t0_alive), jnp.int32(1), jnp.int32(2)),
        )
        s_fin = s_fin.replace(
            done=state.done | newly_done,
            winner=jnp.where(state.done, state.winner, jnp.where(newly_done, winner, jnp.int32(-1))),
        )
        r_act = params.alpha_shaping * (
            params.dmg_weight * (ed - sd - react_dmg).astype(jnp.float32)
            + params.kill_weight * ek.astype(jnp.float32)
            - params.death_weight * (sk + react_killed).astype(jnp.float32)
        )
        rewards = jnp.where(team == 0, jnp.array([r_act, -r_act], dtype=jnp.float32), jnp.array([-r_act, r_act], dtype=jnp.float32))
        obs = self.get_obs(s_fin, params)
        info = {"winner": s_fin.winner, "turn_count": s_fin.turn_count, "total_steps": s_fin.total_steps, "stats": s_fin.stats}
        return obs, s_fin, rewards, s_fin.done, info

    def step_carry_body(
        self,
        key: jnp.ndarray,
        state: EnvState,
        uid: jnp.ndarray,
        params: EnvParams,
    ) -> Tuple[Dict[str, jnp.ndarray], EnvState, jnp.ndarray, jnp.ndarray, Dict[str, Any]]:
        """OpenXcom Inventory.cpp:323-336: pick up or drop an unconscious body (8 TU, +25 carried weight)."""
        uid_i = jnp.asarray(uid, dtype=jnp.int32)
        own_ok = (~state.done) & (state.unit_team[uid_i] == state.active_team)
        s_in = state.replace(rng=key)
        s_fin, legal = jax.lax.cond(
            own_ok,
            lambda st: toggle_carry_unconscious_body(st, params, uid_i),
            lambda st: (st, jnp.bool_(False)),
            s_in,
        )
        s_fin = s_fin.replace(team_step_count=s_fin.team_step_count + 1, total_steps=s_fin.total_steps + 1)
        obs = self.get_obs(s_fin, params)
        info = {"winner": s_fin.winner, "turn_count": s_fin.turn_count, "total_steps": s_fin.total_steps, "stats": s_fin.stats, "legal": legal}
        return obs, s_fin, jnp.zeros((2,), dtype=jnp.float32), s_fin.done, info

    def step_unload_weapon(
        self,
        key: jnp.ndarray,
        state: EnvState,
        uid: jnp.ndarray,
        params: EnvParams,
    ) -> Tuple[Dict[str, jnp.ndarray], EnvState, jnp.ndarray, jnp.ndarray, Dict[str, Any]]:
        """OpenXcom Inventory.cpp:805-849: unload held weapon clip for 8 TU (+1 spare clip, ammo -> 0)."""
        uid_i = jnp.asarray(uid, dtype=jnp.int32)
        own_ok = (~state.done) & (state.unit_team[uid_i] == state.active_team)
        s_in = state.replace(rng=key)
        s_fin, legal = jax.lax.cond(
            own_ok,
            lambda st: unload_held_weapon(st, params, uid_i),
            lambda st: (st, jnp.bool_(False)),
            s_in,
        )
        s_fin = s_fin.replace(team_step_count=s_fin.team_step_count + 1, total_steps=s_fin.total_steps + 1)
        obs = self.get_obs(s_fin, params)
        info = {"winner": s_fin.winner, "turn_count": s_fin.turn_count, "total_steps": s_fin.total_steps, "stats": s_fin.stats, "legal": legal}
        return obs, s_fin, jnp.zeros((2,), dtype=jnp.float32), s_fin.done, info

    def step_prime_grenade(
        self,
        key: jnp.ndarray,
        state: EnvState,
        uid: jnp.ndarray,
        fuse_turns: jnp.ndarray,
        params: EnvParams,
    ) -> Tuple[Dict[str, jnp.ndarray], EnvState, jnp.ndarray, jnp.ndarray, Dict[str, Any]]:
        """OpenXcom PrimeGrenadeState.cpp:54-169 & Inventory.cpp:766-774: prime (50% TU) or unprime (0 TU) a held grenade."""
        uid_i = jnp.asarray(uid, dtype=jnp.int32)
        own_ok = (~state.done) & (state.unit_team[uid_i] == state.active_team)
        s_in = state.replace(rng=key)
        s_fin, legal = jax.lax.cond(
            own_ok,
            lambda st: prime_held_grenade(st, params, uid_i, jnp.asarray(fuse_turns, dtype=jnp.int32)),
            lambda st: (st, jnp.bool_(False)),
            s_in,
        )
        s_fin = s_fin.replace(team_step_count=s_fin.team_step_count + 1, total_steps=s_fin.total_steps + 1)
        obs = self.get_obs(s_fin, params)
        info = {"winner": s_fin.winner, "turn_count": s_fin.turn_count, "total_steps": s_fin.total_steps, "stats": s_fin.stats, "legal": legal}
        return obs, s_fin, jnp.zeros((2,), dtype=jnp.float32), s_fin.done, info

    def step_pickup_grenade(
        self,
        key: jnp.ndarray,
        state: EnvState,
        uid: jnp.ndarray,
        params: EnvParams,
    ) -> Tuple[Dict[str, jnp.ndarray], EnvState, jnp.ndarray, jnp.ndarray, Dict[str, Any]]:
        """OpenXcom Inventory.cpp & Xilmi AIModule.cpp:6330-6343 (tryToPickUpGrenade):
        Scoop a live primed ground grenade within Chebyshev <= 1 for 8 TU so it can be thrown back for 25% TU!
        """
        uid_i = jnp.asarray(uid, dtype=jnp.int32)
        own_ok = (~state.done) & (state.unit_team[uid_i] == state.active_team)
        s_in = state.replace(rng=key)
        s_fin, legal = jax.lax.cond(
            own_ok,
            lambda st: pickup_live_grenade(st, params, uid_i),
            lambda st: (st, jnp.bool_(False)),
            s_in,
        )
        s_fin = s_fin.replace(team_step_count=s_fin.team_step_count + 1, total_steps=s_fin.total_steps + 1)
        obs = self.get_obs(s_fin, params)
        info = {"winner": s_fin.winner, "turn_count": s_fin.turn_count, "total_steps": s_fin.total_steps, "stats": s_fin.stats, "legal": legal}
        return obs, s_fin, jnp.zeros((2,), dtype=jnp.float32), s_fin.done, info

    def step_drop_weapon(
        self,
        key: jnp.ndarray,
        state: EnvState,
        uid: jnp.ndarray,
        params: EnvParams,
    ) -> Tuple[Dict[str, jnp.ndarray], EnvState, jnp.ndarray, jnp.ndarray, Dict[str, Any]]:
        """OpenXcom xcom1/inventories.rul:22 & Inventory.cpp:323 (STR_RIGHT_HAND -> STR_GROUND = 2 TU):
        Drop held weapon onto ground_weapon_id/ammo at unit's feet for 2 TU (shedding encumbrance or passing weapon to ally).
        """
        uid_i = jnp.asarray(uid, dtype=jnp.int32)
        own_ok = (~state.done) & (state.unit_team[uid_i] == state.active_team)
        s_in = state.replace(rng=key)
        s_fin, legal = jax.lax.cond(
            own_ok,
            lambda st: drop_held_weapon(st, params, uid_i),
            lambda st: (st, jnp.bool_(False)),
            s_in,
        )
        s_fin = s_fin.replace(team_step_count=s_fin.team_step_count + 1, total_steps=s_fin.total_steps + 1)
        obs = self.get_obs(s_fin, params)
        info = {"winner": s_fin.winner, "turn_count": s_fin.turn_count, "total_steps": s_fin.total_steps, "stats": s_fin.stats, "legal": legal}
        return obs, s_fin, jnp.zeros((2,), dtype=jnp.float32), s_fin.done, info

    def step_psi_action(
        self,
        key: jnp.ndarray,
        state: EnvState,
        uid: jnp.ndarray,
        target_uid: jnp.ndarray,
        psi_mode: jnp.ndarray,
        params: EnvParams,
    ) -> Tuple[Dict[str, jnp.ndarray], EnvState, jnp.ndarray, jnp.ndarray, Dict[str, Any]]:
        """OpenXcom PsiAttackBState.cpp:131-218: explicit BA_PANIC (0) or BA_MINDCONTROL (1) psi action.

        Pure-JAX, vmap-friendly. Enforces 25 TU, psi_skill > 0, non-large target, Team 0 LOS / Team 1 no-LOS,
        updates team FoW & lighting on Mind Control, and checks victory (no RF on Psi under exact RF triggers).
        """
        team = state.active_team
        uid_i = jnp.asarray(uid, dtype=jnp.int32)
        tid_i = jnp.asarray(target_uid, dtype=jnp.int32)
        mode_i = jnp.asarray(psi_mode, dtype=jnp.int32)
        tpos = state.unit_pos[tid_i]
        if params.enable_exact_zombify_psi_and_blast:
            al_r_sp = state.turn_count // 2
            al_l_sp = jnp.sum(state.unit_alive & (state.unit_orig_team == 1))
            al_o_sp = jnp.bool_(params.enable_exact_alien_ai_rules) & ((al_r_sp >= 20) | ((al_r_sp > 10) & (al_l_sp <= 2)))
            alien_sp_vis = jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (team == 1) & (state.unit_spotted_ever[1, tid_i] | al_o_sp)
            vis_ok = state.visible[team, tpos[0], tpos[1]] | alien_sp_vis
            not_did_psi = (~state.unit_did_psi[uid_i]) if (state.unit_did_psi is not None) else jnp.bool_(True)
            psi_lim_ok = (~(jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (team == 1))) | not_did_psi
            mc_c_ok = (team == 0) | (~state.unit_mind_controlled[uid_i])
        else:
            alien_nols = jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (team == 1)
            vis_ok = alien_nols | state.visible[team, tpos[0], tpos[1]]
            psi_lim_ok = jnp.bool_(True)
            mc_c_ok = ~state.unit_mind_controlled[uid_i]
        legal = (
            (~state.done)
            & jnp.asarray(params.enable_psionics, dtype=jnp.bool_)
            & state.unit_alive[uid_i]
            & (state.unit_team[uid_i] == team)
            & (~state.unit_panicked[uid_i])
            & mc_c_ok
            & psi_lim_ok
            & (state.unit_psi_skill[uid_i] > 0)
            & (state.unit_tu[uid_i] >= jnp.int32(PSI_TU_COST))
            & state.unit_alive[tid_i]
            & (state.unit_team[tid_i] != team)
            & (~state.unit_is_large[tid_i])
            & vis_ok
        )
        s_in = state.replace(rng=key)

        def _do_psi(st):
            s_o, pan_ok, mc_ok = resolve_psi_attack(st, params, uid_i, tid_i, psi_mode=mode_i)
            eff_sh = compute_effective_shade_from_state(s_o, params) if (params.enable_personal_light or params.enable_fire_light or params.enable_roof_shade or params.enable_oxce_vision_and_flammability or params.enable_static_lamps_and_oxce_hand_detonation) else None
            uvis, vis = self._compute_full_vis(
                s_o.terrain, s_o.smoke, s_o.light_map, s_o.unit_pos, self._vis_facing(s_o, params),
                s_o.unit_team, s_o.unit_alive, params, eff_shade_override=eff_sh,
                edge_code=self._ecode(s_o, params),
            )
            new_lse_p, new_sp_p = self._update_enemy_sightings(
                s_o.last_seen_enemy, s_o.unit_spotted_ever, vis,
                s_o.unit_pos, s_o.unit_team, s_o.unit_alive,
                unit_is_large=s_o.unit_is_large if params.enable_large_unit_footprint else None,
            )
            s_o = s_o.replace(visible=vis, unit_visible=uvis, explored=s_o.explored | vis, last_seen_enemy=new_lse_p, unit_spotted_ever=new_sp_p)
            if params.enable_exact_spotting_memory and s_o.unit_known_enemy_pos is not None and s_o.unit_known_enemy_turns is not None:
                kp_p, kt_p = update_unit_spotting_memory(
                    s_o.unit_visible, s_o.unit_pos, s_o.unit_team, s_o.unit_alive,
                    s_o.unit_species, s_o.unit_is_large,
                    s_o.unit_known_enemy_pos, s_o.unit_known_enemy_turns, params,
                )
                s_o = s_o.replace(unit_known_enemy_pos=kp_p, unit_known_enemy_turns=kt_p)
            return s_o, pan_ok, mc_ok

        s_fin, pan_ok, mc_ok = jax.lax.cond(
            legal,
            _do_psi,
            lambda st: (st, jnp.int32(0), jnp.int32(0)),
            s_in,
        )
        s_fin = s_fin.replace(team_step_count=s_fin.team_step_count + 1, total_steps=s_fin.total_steps + 1)
        if params.enable_exact_zombify_psi_and_blast:
            t0_alive = jnp.any(s_fin.unit_alive & (s_fin.unit_orig_team == 0))
            t1_alive = jnp.any(s_fin.unit_alive & (s_fin.unit_orig_team == 1))
        elif params.enable_exact_mind_control or params.enable_exact_zombification:
            t0_alive = jnp.any(s_fin.unit_alive & (s_fin.unit_team == 0))
            t1_alive = jnp.any(s_fin.unit_alive & (s_fin.unit_team == 1))
        else:
            n = self.units_per_team
            t0_alive = jnp.any(s_fin.unit_alive[:n])
            t1_alive = jnp.any(s_fin.unit_alive[n:])
        newly_done = (~state.done) & ((~t0_alive) | (~t1_alive))
        winner = jnp.where(t0_alive & (~t1_alive), jnp.int32(0), jnp.where(t1_alive & (~t0_alive), jnp.int32(1), jnp.int32(2)))
        s_fin = s_fin.replace(
            done=state.done | newly_done,
            winner=jnp.where(state.done, state.winner, jnp.where(newly_done, winner, jnp.int32(-1))),
        )
        r_val = params.alpha_shaping * params.dmg_weight * (pan_ok * 15 + mc_ok * 30).astype(jnp.float32)
        rewards = jnp.where(team == 0, jnp.array([r_val, -r_val], dtype=jnp.float32), jnp.array([-r_val, r_val], dtype=jnp.float32))
        obs = self.get_obs(s_fin, params)
        info = {
            "winner": s_fin.winner,
            "turn_count": s_fin.turn_count,
            "total_steps": s_fin.total_steps,
            "stats": s_fin.stats,
            "legal": legal,
            "panic_ok": pan_ok,
            "mc_ok": mc_ok,
        }
        return obs, s_fin, rewards, s_fin.done, info

    def step_throw_tile(
        self,
        key: jnp.ndarray,
        state: EnvState,
        uid: jnp.ndarray,
        target_pos: jnp.ndarray,
        item_type: jnp.ndarray,
        fuse_turns: jnp.ndarray,
        params: EnvParams,
    ) -> Tuple[Dict[str, jnp.ndarray], EnvState, jnp.ndarray, jnp.ndarray, Dict[str, Any]]:
        """OpenXcom TileEngine.cpp:2989-3067 & PrimeGrenadeState.cpp:54-169:
        Unrestricted ground-tile throw for HE (0, variable fuse 0..23), Smoke (1), Electro-Flare (2), or Prox Mine (3).
        Pure-JAX, vmap-friendly; validates throw arc, enforces exact prime+throw vs throw-only TU, runs RF & updates FoW/lighting.
        """
        team = state.active_team
        uid_i = jnp.asarray(uid, dtype=jnp.int32)
        tpos = jnp.asarray(target_pos, dtype=jnp.int32)
        itype = jnp.asarray(item_type, dtype=jnp.int32)
        fuse_i = jnp.asarray(fuse_turns, dtype=jnp.int32)
        upos = state.unit_pos[uid_i]
        max_tu = state.unit_max_tu[uid_i]
        tu = state.unit_tu[uid_i]

        throw_tu = get_action_tu_cost(max_tu, jnp.int32(GRENADE_THROW_TU_PCT))
        gren_tu = get_grenade_tu_cost(max_tu, params)
        pre_primed = (
            (state.unit_primed_grenade[uid_i] >= 0)
            if ((params.enable_carry_and_unload or params.enable_grenade_throwback or params.enable_static_lamps_and_oxce_hand_detonation) and state.unit_primed_grenade is not None)
            else jnp.bool_(False)
        )
        he_tu = jnp.where(pre_primed, throw_tu, gren_tu)
        req_tu = jnp.where(itype == THROW_ITEM_FLARE, throw_tu, jnp.where(itype == THROW_ITEM_HE, he_tu, gren_tu))
        has_item = jnp.where(
            itype == THROW_ITEM_HE,
            jnp.asarray(params.enable_grenades, dtype=jnp.bool_) & (state.unit_he_grenades[uid_i] > 0),
            jnp.where(
                itype == THROW_ITEM_SMOKE,
                jnp.asarray(params.enable_grenades, dtype=jnp.bool_) & (state.unit_smoke_grenades[uid_i] > 0),
                jnp.where(
                    itype == THROW_ITEM_FLARE,
                    state.unit_flares[uid_i] > 0,
                    jnp.asarray(params.enable_proximity_mines, dtype=jnp.bool_) & (state.unit_prox_mines[uid_i] > 0),
                ),
            ),
        )
        in_b = (tpos[0] >= 0) & (tpos[0] < self.height) & (tpos[1] >= 0) & (tpos[1] < self.width)
        cy = jnp.clip(tpos[0], 0, self.height - 1)
        cx = jnp.clip(tpos[1], 0, self.width - 1)
        tpos_c = jnp.array([cy, cx], dtype=jnp.int32)
        if params.enable_throw_arc_block:
            u_str = (
                get_effective_alien_strength(state.unit_species[uid_i], state.unit_orig_team[uid_i], params)
                if params.enable_exact_xcom1_rules_and_cqc
                else params.rules.species_strength[state.unit_species[uid_i]]
            )
            arc_ok = validate_throw_arc(state.terrain, upos, tpos_c, u_str, weight=3)
            # Flares can bounce off walls via clamp_throw_to_wall
            arc_ok = jnp.where(itype == THROW_ITEM_FLARE, jnp.sum((tpos_c - upos) ** 2) <= 100, arc_ok)
        else:
            arc_ok = (jnp.sum((tpos_c - upos) ** 2) <= (GRENADE_MAX_RANGE ** 2)) & (state.terrain[cy, cx] != TILE_FULL_WALL)
        prox_ok = (itype != THROW_ITEM_PROX) | ((state.terrain[cy, cx] == TILE_OPEN) & (state.prox_mine[cy, cx] < 0) & (state.unit_grid[cy, cx] < 0))
        legal = (
            (~state.done)
            & state.unit_alive[uid_i]
            & (state.unit_team[uid_i] == team)
            & (~state.unit_is_large[uid_i])
            & (~state.unit_panicked[uid_i])
            & has_item
            & (tu >= req_tu)
            & in_b
            & arc_ok
            & prox_ok
        )
        s_in = state.replace(rng=key)

        def _do_throw(st):
            def _t_he(s0):
                return resolve_he_grenade(s0, params, uid_i, tpos_c, fuse_turns=fuse_i)
            def _t_smoke(s0):
                return resolve_smoke_grenade(s0, params, uid_i, tpos_c), jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)
            def _t_flare(s0):
                ft = clamp_throw_to_wall(s0.terrain, upos, tpos_c) if params.enable_throw_arc_block else tpos_c
                return resolve_electro_flare(s0, params, uid_i, ft), jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)
            def _t_prox(s0):
                return resolve_proximity_mine_throw(s0, params, uid_i, tpos_c), jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)
            s_mid, ed, ek, sd, sk = jax.lax.switch(jnp.clip(itype, 0, 3), (_t_he, _t_smoke, _t_flare, _t_prox), st)
            if params.enable_exact_xcom1_rules_and_cqc and params.enable_oxce_rf_threshold_and_killer_reveal:
                s_mid = apply_killer_reveal(s_mid, params, st.unit_alive, uid_i)
            s_after, rd, rk = check_reaction_fire(s_mid, params, uid_i, geom=self.geom)
            eff_sh = compute_effective_shade_from_state(s_after, params) if (params.enable_personal_light or params.enable_fire_light or params.enable_roof_shade or params.enable_oxce_vision_and_flammability or params.enable_static_lamps_and_oxce_hand_detonation) else None
            uvis, vis = self._compute_full_vis(
                s_after.terrain, s_after.smoke, s_after.light_map, s_after.unit_pos, self._vis_facing(s_after, params),
                s_after.unit_team, s_after.unit_alive, params, eff_shade_override=eff_sh,
                edge_code=self._ecode(s_after, params),
            )
            new_lse_t, new_sp_t = self._update_enemy_sightings(
                s_after.last_seen_enemy, s_after.unit_spotted_ever, vis,
                s_after.unit_pos, s_after.unit_team, s_after.unit_alive,
                unit_is_large=s_after.unit_is_large if params.enable_large_unit_footprint else None,
            )
            s_o = s_after.replace(visible=vis, unit_visible=uvis, explored=s_after.explored | vis, last_seen_enemy=new_lse_t, unit_spotted_ever=new_sp_t)
            return s_o, ed, ek, sd, sk, rd, rk

        s_fin, ed, ek, sd, sk, rd, rk = jax.lax.cond(
            legal,
            _do_throw,
            lambda st: (st, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)),
            s_in,
        )
        s_fin = s_fin.replace(team_step_count=s_fin.team_step_count + 1, total_steps=s_fin.total_steps + 1)
        if params.enable_ground_loot:
            s_fin = drop_dead_unit_weapons(s_fin, state.unit_alive, params)
        if params.enable_carry_and_unload or params.enable_grenade_throwback or params.enable_static_lamps_and_oxce_hand_detonation:
            if params.enable_carry_and_unload:
                s_fin = sync_carried_body_positions(s_fin, params)
            s_fin = drop_dead_man_primed_grenades(s_fin, state.unit_alive, params)
        if params.enable_mind_probe_and_c4 and s_fin.ai_danger_map is not None:
            s_fin = s_fin.replace(
                ai_danger_map=update_ai_danger_map(
                    s_fin.ai_danger_map, state.unit_alive, s_fin.unit_alive,
                    s_fin.unit_pos, s_fin.unit_team, decay=1.0,
                )
            )
        if params.enable_exact_spotting_memory and s_fin.unit_known_enemy_pos is not None and s_fin.unit_known_enemy_turns is not None:
            kp_t, kt_t = update_unit_spotting_memory(
                s_fin.unit_visible, s_fin.unit_pos, s_fin.unit_team, s_fin.unit_alive,
                s_fin.unit_species, s_fin.unit_is_large,
                s_fin.unit_known_enemy_pos, s_fin.unit_known_enemy_turns, params,
            )
            s_fin = s_fin.replace(unit_known_enemy_pos=kp_t, unit_known_enemy_turns=kt_t)
        if params.enable_oxce_rf_threshold_and_killer_reveal and (not params.enable_exact_xcom1_rules_and_cqc):
            s_fin = apply_killer_reveal(s_fin, params, state.unit_alive, uid_i)
        if params.enable_exact_zombify_psi_and_blast:
            t0_alive = jnp.any(s_fin.unit_alive & (s_fin.unit_orig_team == 0))
            t1_alive = jnp.any(s_fin.unit_alive & (s_fin.unit_orig_team == 1))
        elif params.enable_exact_mind_control or params.enable_exact_zombification:
            t0_alive = jnp.any(s_fin.unit_alive & (s_fin.unit_team == 0))
            t1_alive = jnp.any(s_fin.unit_alive & (s_fin.unit_team == 1))
        else:
            n = self.units_per_team
            t0_alive = jnp.any(s_fin.unit_alive[:n])
            t1_alive = jnp.any(s_fin.unit_alive[n:])
        obj_v = (
            (jnp.any(s_fin.objective_mask) & (~jnp.any(s_fin.objective_mask & (s_fin.terrain != TILE_OPEN))))
            if (params.enable_mission_objectives and s_fin.objective_mask is not None)
            else jnp.bool_(False)
        )
        newly_done = (~state.done) & ((~t0_alive) | (~t1_alive) | obj_v)
        winner = jnp.where((obj_v & t0_alive) | (t0_alive & (~t1_alive)), jnp.int32(0), jnp.where(t1_alive & (~t0_alive), jnp.int32(1), jnp.int32(2)))
        s_fin = s_fin.replace(
            done=state.done | newly_done,
            winner=jnp.where(state.done, state.winner, jnp.where(newly_done, winner, jnp.int32(-1))),
        )
        r_act = params.alpha_shaping * (
            params.dmg_weight * (ed - sd - rd).astype(jnp.float32)
            + params.kill_weight * ek.astype(jnp.float32)
            - params.death_weight * (sk + rk).astype(jnp.float32)
        )
        rewards = jnp.where(team == 0, jnp.array([r_act, -r_act], dtype=jnp.float32), jnp.array([-r_act, r_act], dtype=jnp.float32))
        obs = self.get_obs(s_fin, params)
        info = {"winner": s_fin.winner, "turn_count": s_fin.turn_count, "total_steps": s_fin.total_steps, "stats": s_fin.stats, "legal": legal}
        return obs, s_fin, rewards, s_fin.done, info

    def _end_turn_tu_res_sum(self, state: EnvState) -> jnp.ndarray:
        """Float sum of the finishing team's alive TU fractions (end-turn telemetry), as in _apply_end_turn."""
        n = self.units_per_team
        fin_ids = state.active_team * n + jnp.arange(n, dtype=jnp.int32)
        fin_alive = state.unit_alive[fin_ids]
        fin_tu_frac = state.unit_tu[fin_ids].astype(jnp.float32) / jnp.maximum(
            state.unit_max_tu[fin_ids].astype(jnp.float32), 1.0
        )
        return jnp.sum(jnp.where(fin_alive, fin_tu_frac, 0.0))

    def _apply_end_turn(
        self,
        state: EnvState,
        params: EnvParams,
        act=True,
        tu_res_sum=None,
        lamp_light_in: jnp.ndarray | None = None,
        fire_light_in: jnp.ndarray | None = None,
        return_lighting: bool = False,
    ):
        """End current team's turn, log overwatch/cover telemetry, and prepare next team's turn.

        act: per-game mask of games whose result is used (only a skip hint for batch-wide gates)."""
        act = jnp.asarray(act, dtype=jnp.bool_)
        finishing = state.active_team
        next_team = 1 - finishing
        edges_et0 = (state.edge_w, state.edge_n) if (params.enable_edge_walls and state.edge_w is not None) else None
        slm_et0 = state.static_light_map
        fire_et0 = state.fire
        n = self.units_per_team
        fin_offset = finishing * n
        nxt_offset = next_team * n

        # Record end-of-turn cover usage & intentional TU reservation for finishing team
        fin_ids = fin_offset + jnp.arange(n, dtype=jnp.int32)
        fin_alive = state.unit_alive[fin_ids]
        fin_in_cover = jax.vmap(lambda u: is_adjacent_to_cover(state.terrain, state.unit_pos[u]))(fin_ids)
        fin_tu_frac = state.unit_tu[fin_ids].astype(jnp.float32) / jnp.maximum(
            state.unit_max_tu[fin_ids].astype(jnp.float32), 1.0
        )

        cover_ends = jnp.sum(fin_alive & fin_in_cover).astype(jnp.int32)
        alive_ends = jnp.sum(fin_alive).astype(jnp.int32)
        if tu_res_sum is None:
            tu_res_sum = jnp.sum(jnp.where(fin_alive, fin_tu_frac, 0.0))

        stats = state.stats.replace(
            cover_turn_ends=add_at(state.stats.cover_turn_ends, finishing, cover_ends),
            total_unit_turn_ends=add_at(state.stats.total_unit_turn_ends, finishing, alive_ends),
            tu_reserved_sum=add_at(state.stats.tu_reserved_sum, finishing, tu_res_sum),
            turns_taken=add_at(state.stats.turns_taken, finishing, 1),
        )

        if params.core_mode:
            # Static JaxCom-Core end-turn: restore next_team TUs, simple morale recovery + low-morale freeze
            # (NO berserk/flee/psi), clear hitState, decay last_seen_enemy, switch active_team, turn/camp penalty.
            from jaxcom.core_config import (
                CORE_MORALE_TURN_RECOVERY,
                CORE_MORALE_FREEZE_THRESH,
                CORE_MORALE_FREEZE_MAX_PROB,
            )

            r_gren = jnp.zeros((2,), dtype=jnp.float32)
            if params.core_cpp_rules and state.core_gren_fuse is not None:
                # --- HOOK fuse0 begin ---
                # BattlescapeGame.cpp:585-641: fuse-0 grenades on the ground explode first in endTurn, before
                # fuseEndTurnUpdate and SavedBattleGame::endTurn (prepareNewTurn: bleed / morale / panic / stun).
                from jaxcom.mechanics.core_he import detonate_core_ground_grenades as _f0_det
                _stats_pre_gren = state.stats
                state, r_gren = _f0_det(state, params, act=act)
                # keep the blast's kill / damage telemetry (the end-turn `stats` above was taken before the blast)
                stats = jax.tree_util.tree_map(lambda a, b, c: a + (c - b), stats, _stats_pre_gren, state.stats)
                # --- HOOK fuse0 end ---
            is_nxt = (state.unit_team == next_team) & state.unit_alive
            new_tu = jnp.where(is_nxt, state.unit_max_tu, state.unit_tu)
            new_morale = state.unit_morale
            new_panicked = jnp.where(state.unit_team == next_team, jnp.bool_(False), state.unit_panicked)
            rng_et = state.rng
            if params.enable_morale and not params.core_exact_morale:  # V4 HOOK morale
                rng_et, k_frz = jax.random.split(rng_et, 2)
                rec_m = jnp.minimum(
                    jnp.int32(100),
                    state.unit_morale.astype(jnp.int32) + jnp.int32(CORE_MORALE_TURN_RECOVERY),
                )
                new_morale = jnp.where(is_nxt, rec_m.astype(state.unit_morale.dtype), state.unit_morale)
                # Low morale (< 40): chance to freeze (lose remaining TU this turn). No berserk/flee!
                freeze_p = jnp.clip(
                    (jnp.float32(CORE_MORALE_FREEZE_THRESH) - new_morale.astype(jnp.float32)) / jnp.float32(50.0),
                    jnp.float32(0.0),
                    jnp.float32(CORE_MORALE_FREEZE_MAX_PROB),
                )
                u_roll = jax.random.uniform(k_frz, (self.max_units,))
                frozen = is_nxt & (new_morale < jnp.int32(CORE_MORALE_FREEZE_THRESH)) & (u_roll < freeze_p)
                new_tu = jnp.where(frozen, jnp.int32(0), new_tu)
                new_panicked = jnp.where(state.unit_team == next_team, frozen, state.unit_panicked)

            new_got_hit = jnp.where(state.unit_team == next_team, jnp.bool_(False), state.unit_got_hit)
            new_dmg_turn = jnp.zeros_like(state.unit_damaged_this_turn)
            decayed_lse = state.last_seen_enemy * jnp.float32(0.75)
            new_lse, new_spotted = self._update_enemy_sightings(
                decayed_lse, state.unit_spotted_ever, state.visible,
                state.unit_pos, state.unit_team, state.unit_alive,
            )
            next_state = state.replace(
                rng=rng_et,
                unit_tu=new_tu,
                unit_morale=new_morale,
                unit_panicked=new_panicked,
                unit_got_hit=new_got_hit,
                unit_damaged_this_turn=new_dmg_turn,
                last_seen_enemy=new_lse,
                unit_spotted_ever=new_spotted,
                active_team=next_team,
                turn_count=state.turn_count + 1,
                team_step_count=jnp.int32(0),
                total_steps=state.total_steps + 1,
                stats=stats,
            )
            # --- V4 HOOK stamina begin ---
            if params.core_stamina:
                from jaxcom.mechanics.core_stamina import recover_turn_energy as _v4_stamina_recover
                next_state = _v4_stamina_recover(next_state, next_team)
            # --- V4 HOOK stamina end ---
            _bled_out_turn = None
            # --- V4 HOOK wounds begin ---
            if params.core_wounds:
                from jaxcom.mechanics.core_wounds import (
                    apply_bleed_casualty_morale as _v4_bleed_morale,
                    apply_turn_wounds as _v4_wounds_turn,
                    apply_turn_wounds_with_bleed as _v4_wounds_bleed,
                )
                if params.core_cpp_rules:
                    next_state, _bled_out_turn = _v4_wounds_bleed(next_state, params, next_team)
                else:
                    next_state = _v4_wounds_turn(next_state, params, next_team)
            # --- V4 HOOK wounds end ---
            if params.core_cpp_rules:
                # BattleUnit.cpp:3203-3204 -> SavedBattleGame.cpp:1283 -> BattlescapeGame.cpp:699:
                # prepareMorale runs before prepareStun, reviveUnconsciousUnits, and checkForCasualties.
                # --- V4 HOOK morale begin ---
                if params.core_exact_morale:
                    from jaxcom.mechanics import core_morale as _v4_mor
                    next_state = _v4_mor.begin_turn(next_state, params, next_team)
                # --- V4 HOOK morale end ---
                # --- V4 HOOK stun begin ---
                if params.core_stun:
                    from jaxcom.mechanics.core_stun import apply_turn_stun as _v4_stun_turn
                    next_state = _v4_stun_turn(next_state, params, next_team)
                # --- V4 HOOK stun end ---
            else:
                # --- V4 HOOK stun begin ---
                if params.core_stun:
                    from jaxcom.mechanics.core_stun import apply_turn_stun as _v4_stun_turn
                    next_state = _v4_stun_turn(next_state, params, next_team)
                # --- V4 HOOK stun end ---
                # --- V4 HOOK morale begin ---
                if params.core_exact_morale:
                    from jaxcom.mechanics import core_morale as _v4_mor
                    next_state = _v4_mor.begin_turn(next_state, params, next_team)
                # --- V4 HOOK morale end ---
            if params.core_cpp_rules and _bled_out_turn is not None:
                # BattlescapeGame.cpp:699 runs checkForCasualties after BattleUnit::prepareMorale (BattleUnit.cpp:3060,3203).
                next_state = _v4_bleed_morale(next_state, params, _bled_out_turn)
            if params.core_cpp_rules and params.core_exact_morale:
                # UnitPanicBState.cpp:142-143, BattlescapeGame.cpp:1577: freeze tu=0/+15 morale runs after checkForCasualties.
                next_state = _v4_mor.finish_frozen_panic(next_state, params)
            # --- V4 HOOK rf_sight begin ---
            if params.core_cpp_rules and (next_state.core_unit_vis_bits is not None):
                from jaxcom.mechanics import core_sight as _v4_sight_3d
                next_state = _v4_sight_3d.refresh_state_vis_3d(next_state, params, active=act)
            if params.core_exact_sight:
                from jaxcom.mechanics import core_sight as _v4_sight
                next_state = _v4_sight.begin_turn(next_state, next_team)
            # --- V4 HOOK rf_sight end ---
            avg_tu_rem = tu_res_sum / jnp.maximum(alive_ends.astype(jnp.float32), 1.0)
            camp_pen = jnp.where(avg_tu_rem > 0.78, jnp.float32(0.045), jnp.float32(0.0))
            tot_pen = params.turn_penalty + camp_pen
            r_pen = jnp.where(
                finishing == 0,
                jnp.array([-tot_pen, 0.0], dtype=jnp.float32),
                jnp.array([0.0, -tot_pen], dtype=jnp.float32),
            )
            if params.core_cpp_rules and state.core_gren_fuse is not None:
                r_pen = r_pen + r_gren  # HOOK fuse0
            if return_lighting:
                _z_et = jnp.zeros((self.height, self.width), dtype=jnp.int32)
                return next_state, r_pen, _z_et, _z_et, _z_et
            return next_state, r_pen

        # Save pre-end-turn alive mask so fuse-grenade kills ALSO drop weapons & mark danger map!
        orig_alive_et = state.unit_alive
        # Stage 5: Detonate fuse==0 primed HE grenades / delayed C4 / dead-man drops at end of turn (BattlescapeGame.cpp#L381)!
        fuse_any_flag = (
            jnp.asarray(params.enable_fuse_delay, dtype=jnp.bool_)
            | jnp.bool_(params.enable_mind_probe_and_c4)
            | jnp.bool_(params.enable_carry_and_unload)
            | jnp.bool_(params.enable_psi_modes_and_grenade_fuse)
            | jnp.bool_(params.enable_grenade_throwback)
            | jnp.bool_(params.enable_static_lamps_and_oxce_hand_detonation)
        )
        has_held_pg = (
            (jnp.any(state.unit_primed_grenade >= 0) if params.enable_static_lamps_and_oxce_hand_detonation else jnp.any(state.unit_primed_grenade > 0))
            if ((params.enable_carry_and_unload or params.enable_grenade_throwback or params.enable_static_lamps_and_oxce_hand_detonation) and state.unit_primed_grenade is not None)
            else jnp.bool_(False)
        )
        # At B=512-1024 fuse_gate is ~100% batch-taken and inner detonate_primed_grenades already gates
        # detonation on has_hot0; branchless _select_tree removes a redundant host D2H sync/step.
        fuse_gate = act & fuse_any_flag & (jnp.any(state.ground_grenade_timer >= 0) | has_held_pg)
        state, fuse_rew = _select_tree(
            fuse_gate,
            detonate_primed_grenades(state, params, act=fuse_gate),
            (state, jnp.zeros((2,), dtype=jnp.float32)),
        )

        # Stage 5: Auto-close unoccupied opened UFO sliding doors (exact BattlescapeGame.cpp#L367 closeUfoDoors)!
        # CRITICAL: Never close a door onto ANY alive unit, unconscious body, OR any of the 4 footprint tiles of a 2x2 large unit!
        h_c, w_c = self.height, self.width
        lrg_2x2_on = jnp.asarray(params.enable_true_2x2_footprint, dtype=jnp.bool_) | jnp.bool_(params.enable_large_unit_footprint)
        is_pres = state.unit_alive | state.unit_unconscious
        any_body_occ = footprint_any_inb_2d(
            h_c, w_c, state.unit_pos, lrg_2x2_on & state.unit_is_large, is_pres
        )
        reclose_doors = (
            jnp.asarray(params.enable_auto_close_doors, dtype=jnp.bool_)
            & state.door_orig_mask
            & (state.terrain == TILE_OPEN)
            & (state.unit_grid < 0)
            & (~any_body_occ)
        )
        closed_terrain = jnp.where(reclose_doors, jnp.uint8(TILE_DOOR_CLOSED), state.terrain)
        closed_thp = jnp.where(reclose_doors, jnp.int16(25), state.terrain_hp)
        doors_reclosed_any = jnp.any(reclose_doors)
        state = state.replace(terrain=closed_terrain, terrain_hp=closed_thp)
        if params.enable_edge_walls and state.edge_w is not None:
            # TileEngine::closeUfoDoors (TileEngine.cpp:2188-2210, BattlescapeGame.cpp:367): every open UFO edge door
            # closes, except a door edge inside the footprint of a 2x2 unit standing across it.
            cw, cn = EW.close_ufo_doors(state.edge_w, state.edge_n)
            lg_on = state.unit_alive & state.unit_is_large & lrg_2x2_on
            if self.max_units <= 32:
                _py_k = state.unit_pos[:, 0].astype(jnp.int32)
                _px_k = state.unit_pos[:, 1].astype(jnp.int32)
                _bits_k = jnp.where(lg_on, jnp.uint32(1) << jnp.arange(self.max_units, dtype=jnp.uint32), jnp.uint32(0))
                _ys_k = jnp.arange(h_c, dtype=jnp.int32)[None, :]
                _xs_k = jnp.arange(w_c, dtype=jnp.int32)[None, :]
                _yw_m = (_ys_k == _py_k[:, None]) | (_ys_k == (_py_k + 1)[:, None])
                _xw_m = _xs_k == (_px_k + 1)[:, None]
                _rw_m = jax.lax.reduce(jnp.where(_yw_m, _bits_k[:, None], jnp.uint32(0)), jnp.uint32(0), jax.lax.bitwise_or, (0,))
                _cw_m = jax.lax.reduce(jnp.where(_xw_m, _bits_k[:, None], jnp.uint32(0)), jnp.uint32(0), jax.lax.bitwise_or, (0,))
                keep_w = (_rw_m[:, None] & _cw_m[None, :]) != jnp.uint32(0)
                _yn_m = _ys_k == (_py_k + 1)[:, None]
                _xn_m = (_xs_k == _px_k[:, None]) | (_xs_k == (_px_k + 1)[:, None])
                _rn_m = jax.lax.reduce(jnp.where(_yn_m, _bits_k[:, None], jnp.uint32(0)), jnp.uint32(0), jax.lax.bitwise_or, (0,))
                _cn_m = jax.lax.reduce(jnp.where(_xn_m, _bits_k[:, None], jnp.uint32(0)), jnp.uint32(0), jax.lax.bitwise_or, (0,))
                keep_n = (_rn_m[:, None] & _cn_m[None, :]) != jnp.uint32(0)
            else:
                _o01 = jnp.array([0, 1], dtype=jnp.int32)[None, :]
                kw_y = state.unit_pos[:, 0:1] + _o01
                kw_x = jnp.broadcast_to(state.unit_pos[:, 1:2] + jnp.int32(1), kw_y.shape)
                kw_ok = lg_on[:, None] & (kw_y >= 0) & (kw_y < h_c) & (kw_x >= 0) & (kw_x < w_c)
                keep_w = (
                    jnp.zeros((h_c, w_c), dtype=jnp.int8)
                    .at[jnp.where(kw_ok, kw_y, h_c).reshape(-1), jnp.where(kw_ok, kw_x, w_c).reshape(-1)]
                    .set(jnp.int8(1), mode="drop")
                    > 0
                )
                kn_y = jnp.broadcast_to(state.unit_pos[:, 0:1] + jnp.int32(1), kw_y.shape)
                kn_x = state.unit_pos[:, 1:2] + _o01
                kn_ok = lg_on[:, None] & (kn_y >= 0) & (kn_y < h_c) & (kn_x >= 0) & (kn_x < w_c)
                keep_n = (
                    jnp.zeros((h_c, w_c), dtype=jnp.int8)
                    .at[jnp.where(kn_ok, kn_y, h_c).reshape(-1), jnp.where(kn_ok, kn_x, w_c).reshape(-1)]
                    .set(jnp.int8(1), mode="drop")
                    > 0
                )
            auto_c = jnp.asarray(params.enable_auto_close_doors, dtype=jnp.bool_)
            cw = jnp.where(keep_w | (~auto_c), state.edge_w, cw)
            cn = jnp.where(keep_n | (~auto_c), state.edge_n, cn)
            doors_reclosed_any = doors_reclosed_any | jnp.any(cw != state.edge_w) | jnp.any(cn != state.edge_n)
            state = state.replace(edge_w=cw, edge_n=cn)

        # Prepare next_team units (exact OpenXcom BattleUnit::prepareNewTurn)
        rng, k_panic, k_fburn, k_smk_st, k_ign_u = jax.random.split(state.rng, 5)
        panic_rolls = jax.random.randint(k_panic, (self.max_units,), 1, 101)
        is_nxt = (state.unit_team == next_team) & state.unit_alive

        # Bleed from fatal wounds + burning tile & ignited unit fire damage (Stage 3.5/5 DT_IN) + smoke inhalation stun!
        is_nxt_or_unc_f = (state.unit_team == next_team) & (state.unit_alive | state.unit_unconscious)
        fire_elig = is_nxt_or_unc_f if (params.enable_exact_fire_smoke and params.enable_exact_unconscious) else is_nxt
        if params.enable_exact_fire_smoke and params.enable_large_unit_footprint:
            # OpenXcom Tile.cpp:830-856: 2x2 large units take fire damage if ANY of their 4 footprint tiles is burning!
            on_fire_any = jax.vmap(lambda p, lg: any_footprint_tile(state.fire > 0, p, lg))(state.unit_pos, state.unit_is_large)
            on_fire_tile = params.enable_fire & fire_elig & on_fire_any
        else:
            on_fire_tile = params.enable_fire & fire_elig & (state.fire[state.unit_pos[:, 0], state.unit_pos[:, 1]] > 0)
        unit_burning = jnp.asarray(params.enable_unit_ignition, dtype=jnp.bool_) & fire_elig & (state.unit_fire_turns > 0)
        in_fire = on_fire_tile | unit_burning
        burn_rolls = jax.random.randint(k_fburn, (self.max_units,), 5, 11)
        if params.enable_exact_fire_smoke:
            # OpenXcom Tile.cpp:834-856 & BattleUnit.cpp:1106-1116:
            # Fire ignores armor (uses DT_IN modifier only; Power/Flying Suit = 0.0 -> 0 dmg & 0 ignition!).
            fire_dmod = params.rules.armor_dmg_mod_exact[state.unit_armor_id, 2]
            fire_dmg_u = jnp.where(
                in_fire,
                jnp.floor(burn_rolls.astype(jnp.float32) * fire_dmod).astype(jnp.int32),
                jnp.int32(0),
            )
            k_ign_p, k_ign_t = jax.random.split(k_ign_u)
            ign_chance = 0.40 * fire_dmod
            ign_hits = jax.random.uniform(k_ign_p, (self.max_units,)) < ign_chance
            max_burn = jnp.floor(5.0 * fire_dmod).astype(jnp.int32)
            ign_dur = jnp.where(
                max_burn > 0,
                jax.random.randint(k_ign_t, (self.max_units,), 1, jnp.maximum(2, max_burn + 1)),
                jnp.int32(0),
            ).astype(jnp.int8)
            new_u_fire_turns = jnp.where(
                jnp.asarray(params.enable_unit_ignition, dtype=jnp.bool_) & on_fire_tile & ign_hits & (max_burn > 0),
                jnp.maximum(state.unit_fire_turns, ign_dur),
                jnp.where(fire_elig & (state.unit_fire_turns > 0), state.unit_fire_turns - jnp.int8(1), state.unit_fire_turns),
            )
            # Smoke inhalation stun (Tile.cpp:852-854): ONLY units with DT_SMOKE > 0.0 & size==1; exact (smoke // 4) + 1!
            smk_at_u = state.smoke[state.unit_pos[:, 0], state.unit_pos[:, 1]].astype(jnp.int32)
            smk_dmod = params.rules.armor_dmg_mod_exact[state.unit_armor_id, 9]  # DT_SMOKE = 9
            smk_raw = ((smk_at_u // 4) + 1).astype(jnp.float32) * smk_dmod
            smk_stun = jnp.where(
                jnp.asarray(params.enable_unit_ignition, dtype=jnp.bool_)
                & is_nxt
                & (~on_fire_tile)
                & (~state.unit_is_large)
                & (smk_at_u > 0)
                & (smk_dmod > 0.0),
                jnp.floor(smk_raw).astype(jnp.int32),
                jnp.int32(0),
            )
        else:
            fire_dmod = (
                params.rules.armor_dmg_mod_exact[state.unit_armor_id, 2]
                if params.enable_exact_damage_types
                else jnp.where(params.enable_alien_roster, params.rules.armor_dmg_mod[jnp.minimum(state.unit_armor_id, jnp.int8(10)), 2], jnp.float32(1.0))
            )
            fire_dmg_u = jnp.where(
                in_fire,
                jnp.maximum(1, jnp.round(burn_rolls.astype(jnp.float32) * fire_dmod).astype(jnp.int32) - state.unit_armor[:, 0] // 4),
                jnp.int32(0),
            )
            # Stepping on fire ignites unit for RNG(1, 5) turns; decrement existing unit_fire_turns
            ign_add = jax.random.randint(k_ign_u, (self.max_units,), 1, 6).astype(jnp.int8)
            new_u_fire_turns = jnp.where(
                jnp.asarray(params.enable_unit_ignition, dtype=jnp.bool_) & on_fire_tile,
                jnp.maximum(state.unit_fire_turns, ign_add),
                jnp.where(is_nxt & (state.unit_fire_turns > 0), state.unit_fire_turns - jnp.int8(1), state.unit_fire_turns),
            )
            # Smoke inhalation stun: TileEngine.cpp -> standing in dense smoke adds RNG(0, smoke // 3) stun!
            smk_at_u = state.smoke[state.unit_pos[:, 0], state.unit_pos[:, 1]].astype(jnp.int32)
            smk_stun = jnp.where(
                jnp.asarray(params.enable_unit_ignition, dtype=jnp.bool_) & is_nxt & (~state.unit_is_large) & (smk_at_u >= 3),
                jax.random.randint(k_smk_st, (self.max_units,), 0, jnp.maximum(1, (smk_at_u // 3) + 1)),
                jnp.int32(0),
            )
        # Recover 1 stun for BOTH active AND unconscious units of next_team!
        is_nxt_or_unc = (state.unit_team == next_team) & (state.unit_alive | state.unit_unconscious)
        if params.enable_exact_accuracy or params.enable_body_part_wounds or (params.enable_exact_fire_smoke and params.enable_exact_unconscious):
            # OpenXcom BattleUnit.cpp:1686-1693: fatal wounds & fire burn unconscious units too!
            bleed_mask = is_nxt_or_unc
        else:
            bleed_mask = is_nxt
        wounds_for_hp = state.unit_wounds if (params.enable_exact_accuracy or params.enable_body_part_wounds) else jnp.where(is_nxt, state.unit_wounds, jnp.int32(0))
        new_hp = jnp.where(bleed_mask, jnp.maximum(0, state.unit_hp - wounds_for_hp - fire_dmg_u), state.unit_hp)
        stats = stats.replace(
            fire_damage_dealt=add_at(stats.fire_damage_dealt, finishing, jnp.sum(fire_dmg_u).astype(jnp.int32))
        )
        new_stun = jnp.where(is_nxt_or_unc, jnp.maximum(0, state.unit_stun - 1) + smk_stun, state.unit_stun)
        stun_ko_turn = is_nxt & (new_hp > 0) & (new_stun >= new_hp)
        bled_out = is_nxt & ((new_hp <= 0) | stun_ko_turn)
        unc_died = (
            (state.unit_unconscious & (state.unit_team == next_team) & (new_hp <= 0))
            if (params.enable_exact_accuracy or params.enable_exact_unconscious)
            else jnp.zeros((self.max_units,), dtype=jnp.bool_)
        )
        new_alive = state.unit_alive & (~bled_out)
        if params.enable_exact_unconscious:
            # UnitDieBState.cpp:220-223: non-capturable units (2x2 large / Zombie) die immediately on stun KO
            non_cap_t = state.unit_is_large | (state.unit_species == SPECIES_ZOMBIE)
            new_hp = jnp.where(stun_ko_turn & non_cap_t, jnp.int32(0), new_hp)
            stun_ko_turn = stun_ko_turn & (~non_cap_t)
        new_unconc = jnp.where(
            jnp.asarray(params.enable_unconscious_wakeup, dtype=jnp.bool_) & stun_ko_turn,
            jnp.bool_(True),
            jnp.where(new_hp <= 0, jnp.bool_(False), state.unit_unconscious),
        )

        # Remove any units that bled out / passed out from unit_grid
        if params.enable_large_unit_footprint:
            new_grid = clear_grid_footprint(state.unit_grid, state.unit_pos, state.unit_is_large, bled_out)
        else:
            new_grid = clear_grid_at(state.unit_grid, state.unit_pos, bled_out)

        # Stage 5: Unconscious Wake-Up (exact BattleUnit.cpp#L1680 & SavedBattleGame.cpp:1524-1558)!
        new_pos_wake = state.unit_pos
        new_kneel_wake = state.unit_kneeling
        if params.enable_exact_unconscious:
            # SavedBattleGame.cpp:1541-1556 (reviveUnconsciousUnits / placeUnitNearPosition):
            # If unit's tile is occupied, search the 8 adjacent open unoccupied tiles and wake standing up!
            can_wake_base = (
                jnp.asarray(params.enable_unconscious_wakeup, dtype=jnp.bool_)
                & (state.unit_team == next_team)
                & new_unconc
                & (~state.unit_is_large)
                & (new_hp > 0)
                & (new_stun < new_hp)
            )
            wake_origin = state.unit_pos
            being_carried = jnp.zeros((self.max_units,), dtype=jnp.bool_)
            carrier_match = None
            if params.enable_carry_and_unload and state.unit_carrying_body is not None:
                carrier_match = state.unit_carrying_body[:, None] == jnp.arange(self.max_units, dtype=jnp.int8)[None, :]
                being_carried = jnp.any(carrier_match, axis=0)
                if params.enable_exact_xcom1_rules_and_cqc:
                    # OpenXcom SavedBattleGame.cpp:1531-1555: carried bodies CAN wake up onto an adjacent tile of their carrier!
                    carrier_idx = jnp.argmax(carrier_match, axis=0)
                    wake_origin = jnp.where(being_carried[:, None], state.unit_pos[carrier_idx], state.unit_pos)
            orig_free = (state.terrain[wake_origin[:, 0], wake_origin[:, 1]] == TILE_OPEN) & (
                new_grid[wake_origin[:, 0], wake_origin[:, 1]] < 0
            ) & (~being_carried)
            # Check all 8 adjacent tiles for each unit: (2N, 8)
            adj_y = jnp.clip(wake_origin[:, 0:1] + DIR_DY[None, :], 0, self.height - 1)
            adj_x = jnp.clip(wake_origin[:, 1:2] + DIR_DX[None, :], 0, self.width - 1)
            adj_ok = (state.terrain[adj_y, adj_x] == TILE_OPEN) & (new_grid[adj_y, adj_x] < 0)
            has_adj = jnp.any(adj_ok, axis=-1)
            first_d = jnp.argmax(adj_ok, axis=-1)
            adj_pos = jnp.stack([adj_y[jnp.arange(state.unit_pos.shape[0]), first_d], adj_x[jnp.arange(state.unit_pos.shape[0]), first_d]], axis=-1)
            woke_mask = can_wake_base & (orig_free | has_adj)
            if params.enable_carry_and_unload and state.unit_carrying_body is not None and (not params.enable_exact_xcom1_rules_and_cqc):
                woke_mask = woke_mask & (~being_carried)
            new_pos_wake = jnp.where((woke_mask & (~orig_free))[:, None], adj_pos, state.unit_pos)
            new_kneel_wake = jnp.where(woke_mask, jnp.bool_(False), state.unit_kneeling)
        else:
            woke_mask = (
                jnp.asarray(params.enable_unconscious_wakeup, dtype=jnp.bool_)
                & (state.unit_team == next_team)
                & new_unconc
                & (new_hp > 0)
                & (new_stun < new_hp)
                & (new_grid[state.unit_pos[:, 0], state.unit_pos[:, 1]] < 0)
            )
        new_alive = new_alive | woke_mask
        new_unconc = new_unconc & (~woke_mask)
        # Sequential placement (later unit index wins a shared tile) == highest-index writer per tile.
        if params.enable_large_unit_footprint:
            woke_win = last_writer_footprint_map(new_grid.shape, new_pos_wake, state.unit_is_large, woke_mask)
        else:
            woke_win = last_writer_map(new_grid.shape, new_pos_wake, woke_mask)
        new_grid = jnp.where(woke_win >= 0, woke_win.astype(jnp.int8), new_grid)
        stats = stats.replace(
            unconscious_wakeups=add_at(stats.unconscious_wakeups, next_team, jnp.sum(woke_mask).astype(jnp.int32))
        )

        # TU & Energy/Stamina recovery minus wound penalty (exact BattleUnit::recoverTimeUnits)
        # BattleUnit.cpp:1657-1669: MC'd units reverting to original faction do NOT recover TUs on revert turn!
        # BattleUnit.cpp:1680-1695: naturally woken units recover TUs & energy on wakeup turn!
        rec_base = (is_nxt & new_alive) | woke_mask if params.enable_exact_unconscious else (is_nxt & new_alive)
        if params.enable_exact_mind_control:
            is_mc_revert = (state.unit_team == next_team) & (state.unit_team != state.unit_orig_team)
            rec_mask = rec_base & (~is_mc_revert)
        else:
            rec_mask = rec_base
        base_tu_rec = state.unit_max_tu
        if params.enable_encumbrance:
            # OpenXcom BattleUnit.cpp:3125-3130: overweight units recover int(strength / carriedWeight * max_tu)
            u_str_rec = get_effective_alien_strength(state.unit_species, state.unit_orig_team, params)
            u_wt_rec = compute_carried_weight(state, params)
            base_tu_rec = apply_encumbrance_tu(base_tu_rec, u_str_rec, u_wt_rec)
        if (params.enable_exact_accuracy or params.enable_body_part_wounds) and state.unit_body_wounds is not None:
            # OpenXcom BattleUnit.cpp:3132 (leg wounds -> TU) & 3148 (torso wounds -> energy)
            leg_wounds = state.unit_body_wounds[:, 4] + state.unit_body_wounds[:, 5]
            torso_wounds = state.unit_body_wounds[:, 1]
            rec_tu = base_tu_rec - (base_tu_rec * (leg_wounds * 10)) // 100
            new_tu = jnp.where(rec_mask, jnp.maximum(0, rec_tu), state.unit_tu)
        else:
            wound_pen = jnp.minimum(50, state.unit_wounds * 10)
            rec_tu = (base_tu_rec * (100 - wound_pen)) // 100
            new_tu = jnp.where(rec_mask, jnp.maximum(4, rec_tu), state.unit_tu)
        if params.enable_static_lamps_and_oxce_hand_detonation and (not params.enable_exact_zombify_psi_and_blast):
            # OXCE MeridianOXC BattlescapeGame.cpp:311 (getTurnsSinceStunned() == 0):
            # Legacy mode zeroes TU on wakeup; under enable_exact_zombify_psi_and_blast woken units KEEP full TU
            # (so Team 0 acts normally and Team 1 keeps RF TU) while unit_just_woke pauses AI active actions!
            new_tu = jnp.where(woke_mask, jnp.int32(0), new_tu)

        if params.enable_species_energy_rec:
            # OpenXcom BattleUnit.cpp:3138-3149 & xcom1/units.rul:
            # Soldiers recover max_tu // 3; aliens/HWPs/zombies recover per-species energyRecovery (20/30/40/50).
            sp_er = params.rules.species_energy_rec[state.unit_species]
            base_en_rec = jnp.where(state.unit_species == SPECIES_SOLDIER, state.unit_max_tu // 3, sp_er)
        else:
            base_en_rec = jnp.where(
                params.asymmetric_mode & (state.unit_team == 1),
                jnp.full_like(state.unit_max_tu, params.rules.sectoid_stats[6]),
                state.unit_max_tu // 3,
            )
        if (params.enable_exact_accuracy or params.enable_body_part_wounds) and state.unit_body_wounds is not None:
            en_rec = base_en_rec - (state.unit_energy * torso_wounds * 10) // 100
        else:
            en_rec = base_en_rec - (state.unit_energy * state.unit_wounds * 10) // 100
        rec_energy = jnp.clip(state.unit_energy + en_rec, 0, state.unit_max_energy)
        new_energy = jnp.where(rec_mask, rec_energy, state.unit_energy)

        # Panic roll: chance = 100 - 2 * morale (Large 2x2 Tanks/Cyberdiscs are immune to panic!)
        panic_chance = 100 - 2 * state.unit_morale
        panicked = jnp.where(
            rec_mask & params.enable_morale & (~state.unit_is_large),
            panic_rolls <= panic_chance,
            jnp.where(state.unit_team == next_team, False, state.unit_panicked),
        )
        # Exact BattleUnit::prepareNewTurn#L1657 & SavedBattleGame.cpp:906-909:
        # When enable_exact_mind_control=True, MC reverts at the start of the CONTROLLER'S NEXT turn
        # (unit_team == next_team & unit_team != unit_orig_team), NOT at end of caster's own turn!
        if params.enable_exact_mind_control:
            reverted_team = jnp.where(is_mc_revert, state.unit_orig_team, state.unit_team)
            reverted_mc = jnp.where(is_mc_revert, jnp.bool_(False), state.unit_mind_controlled)
            mc_reverted_any = jnp.any(is_mc_revert)
        else:
            reverted_team = jnp.where(state.unit_team == finishing, state.unit_orig_team, state.unit_team)
            reverted_mc = jnp.where(state.unit_team == finishing, jnp.bool_(False), state.unit_mind_controlled)
            mc_reverted_any = jnp.bool_(False)

        # Stage 4: Roaming Terror-Site civilians (or exact AIModule.cpp:1358 escape AI + fire/alien vulnerability!)
        rng, k_civ_m = jax.random.split(rng)
        civ_dirs = jax.random.randint(k_civ_m, (3,), 0, 8)
        new_civ_alive_et = state.civ_alive
        if params.enable_exact_civilians:
            # Vulnerability to fire tiles & adjacent Team 1 aliens (MeleeAttackBState.cpp:240, BattlescapeGame.cpp:689-699)
            civ_on_fire = params.enable_fire & (state.fire[state.civ_pos[:, 0], state.civ_pos[:, 1]] > 0)
            al_mask_c = new_alive & (reverted_team == 1)
            civ_d_al = jnp.maximum(
                jnp.abs(state.civ_pos[:, None, 0] - new_pos_wake[None, :, 0]),
                jnp.abs(state.civ_pos[:, None, 1] - new_pos_wake[None, :, 1]),
            )
            civ_killed_by_al = (finishing == 1) & jnp.any(al_mask_c[None, :] & (civ_d_al <= 1), axis=-1)
            chry_mask_c = al_mask_c & (state.unit_species == SPECIES_CHRYSSALID)
            civ_killed_by_chry = (finishing == 1) & jnp.any(chry_mask_c[None, :] & (civ_d_al <= 1), axis=-1)
            civ_died_et = jnp.asarray(params.enable_civilians, dtype=jnp.bool_) & state.civ_alive & (civ_on_fire | civ_killed_by_al)
            new_civ_alive_et = state.civ_alive & (~civ_died_et)
            n_al_civ_k = jnp.sum(jnp.asarray(params.enable_civilians, dtype=jnp.bool_) & state.civ_alive & civ_killed_by_al).astype(jnp.int32)
            n_chry_civ_k = jnp.sum(jnp.asarray(params.enable_civilians, dtype=jnp.bool_) & state.civ_alive & civ_killed_by_chry).astype(jnp.int32)
            stats = stats.replace(
                civilians_killed=add_at(stats.civilians_killed, 1, n_al_civ_k),
                zombifications=add_at(stats.zombifications, 1, n_chry_civ_k),
            )
            # OpenXcom BattlescapeGame.cpp:689-699 & BattleUnit.cpp:1736 (isFearable): alien killing civilian boosts fearable alien morale (+10)!
            al_civ_m_ok = (
                jnp.asarray(params.enable_morale, dtype=jnp.bool_)
                & (n_al_civ_k > 0)
                & new_alive
                & (~state.unit_is_large)
                & (state.unit_bravery < jnp.int32(110))
                & (reverted_team == 1)
            )
            new_morale_et = jnp.where(al_civ_m_ok, jnp.clip(state.unit_morale + jnp.int32(10) * n_al_civ_k, 0, 100), state.unit_morale)
            # AIModule.cpp:1358-1362: surviving civilians flee AWAY from nearest live Team 1 alien (avoiding fire & diagonal corner clip)!
            def _flee_civ(c_pos, c_alive):
                dys = jnp.concatenate([DIR_DY, jnp.array([0], dtype=jnp.int32)])
                dxs = jnp.concatenate([DIR_DX, jnp.array([0], dtype=jnp.int32)])
                cys = jnp.clip(c_pos[0] + dys, 0, self.height - 1)
                cxs = jnp.clip(c_pos[1] + dxs, 0, self.width - 1)
                c_open = (state.terrain[cys, cxs] == TILE_OPEN) & ((new_grid[cys, cxs] < 0) | ((cys == c_pos[0]) & (cxs == c_pos[1])))
                if params.enable_edge_walls and state.edge_w is not None:
                    e_ok_c = jax.vmap(lambda dd: (~EW.move_blocked_direct(state.edge_w, state.edge_n, c_pos[0], c_pos[1], dd))
                                      & (~EW.find_closed_door(state.edge_w, state.edge_n, c_pos[0], c_pos[1], dd)[0]))(jnp.arange(8, dtype=jnp.int32))
                    c_open = c_open & jnp.concatenate([e_ok_c, jnp.array([True])])
                if params.enable_diag_clip:
                    # Pathfinding.cpp:766-807: civilians cannot clip diagonally between touching wall/door corners!
                    is_diag_c = (dys != 0) & (dxs != 0)
                    t_cy = state.terrain[cys, c_pos[1]]
                    t_cx = state.terrain[c_pos[0], cxs]
                    diag_blk_c = is_diag_c & (
                        (t_cy == TILE_FULL_WALL) | (t_cy == TILE_DOOR_CLOSED)
                        | (t_cx == TILE_FULL_WALL) | (t_cx == TILE_DOOR_CLOSED)
                    )
                    c_open = c_open & (~diag_blk_c)
                c_fire_p = jnp.where(params.enable_fire & (state.fire[cys, cxs] > 0), jnp.float32(-100.0), jnp.float32(0.0))
                # Distance from each candidate tile to nearest live Team 1 alien
                d2_al = (cys[:, None] - new_pos_wake[None, :, 0]) ** 2 + (cxs[:, None] - new_pos_wake[None, :, 1]) ** 2
                min_al_d = jnp.min(jnp.where(al_mask_c[None, :], d2_al.astype(jnp.float32), jnp.float32(1e6)), axis=-1)
                cand_sc = jnp.where(c_open, min_al_d + c_fire_p, jnp.float32(-1e5))
                best_k = jnp.argmax(cand_sc)
                fled_pos = jnp.array([cys[best_k], cxs[best_k]], dtype=jnp.int32)
                return jnp.where(jnp.asarray(params.enable_civilians, dtype=jnp.bool_) & c_alive, fled_pos, c_pos)
            new_civ_pos = jax.vmap(_flee_civ)(state.civ_pos, new_civ_alive_et)
        else:
            def _move_civ(c_pos, c_alive, d):
                ny = jnp.clip(c_pos[0] + DIR_DY[d], 0, self.height - 1)
                nx = jnp.clip(c_pos[1] + DIR_DX[d], 0, self.width - 1)
                ok = jnp.asarray(params.enable_civilians, dtype=jnp.bool_) & c_alive & (state.terrain[ny, nx] == TILE_OPEN) & (new_grid[ny, nx] < 0)
                if params.enable_edge_walls and state.edge_w is not None:
                    ok = ok & (~EW.move_blocked_direct(state.edge_w, state.edge_n, c_pos[0], c_pos[1], d)) & (
                        ~EW.find_closed_door(state.edge_w, state.edge_n, c_pos[0], c_pos[1], d)[0])
                return jnp.where(ok, jnp.array([ny, nx], dtype=jnp.int32), c_pos)
            new_civ_pos = jax.vmap(_move_civ)(state.civ_pos, state.civ_alive, civ_dirs)

        # Clear hitState for the squad starting its new turn (exact TileEngine.cpp#L917 & AIModule.cpp#L154)
        new_got_hit = jnp.where(state.unit_team == next_team, False, state.unit_got_hit)
        new_dmg_turn = jnp.zeros_like(state.unit_damaged_this_turn)

        # Decay smoke clouds, burn/spread fire (Stage 3.5), & decay last_seen_enemy memory each turn
        is_new_round = next_team == 0
        if params.enable_exact_fire_smoke:
            rng, new_fire, new_smoke = update_fire_and_smoke(state.replace(rng=rng), params, is_new_round=is_new_round)
            # SavedBattleGame.cpp:1411-1434: burning out fire on flammable TILE_HALF_COVER burns it down to TILE_OPEN
            # (respecting tile_flammability != 255 under enable_oxce_vision_and_flammability!).
            flam_burn_ok = (
                (state.tile_flammability != jnp.uint8(255))
                if (params.enable_oxce_vision_and_flammability and state.tile_flammability is not None)
                else jnp.ones(state.terrain.shape, dtype=jnp.bool_)
            )
            burned_out = params.enable_fire & is_new_round & (state.fire == 1) & (new_fire == 0) & (state.terrain == TILE_HALF_COVER) & flam_burn_ok
            new_terr_after_fire = jnp.where(burned_out, jnp.uint8(TILE_OPEN), state.terrain)
            new_thp_after_fire = jnp.where(burned_out, jnp.int16(0), state.terrain_hp)
            fire_terr_changed = jnp.any(burned_out)
        else:
            rng, new_fire, new_smoke = update_fire_and_smoke(state.replace(rng=rng), params)
            burned_out = jnp.zeros(state.terrain.shape, dtype=jnp.bool_)
            new_terr_after_fire = state.terrain
            new_thp_after_fire = state.terrain_hp
            fire_terr_changed = jnp.bool_(False)
        decayed_lse = state.last_seen_enemy * jnp.float32(0.75)
        has_dyn_light_et = params.enable_personal_light or params.enable_fire_light or params.enable_roof_shade or params.enable_oxce_vision_and_flammability or params.enable_static_lamps_and_oxce_hand_detonation
        lamp_ext_et = (
            jnp.any(burned_out & (state.static_light_map > 0))
            if (params.enable_static_lamps_and_oxce_hand_detonation and state.static_light_map is not None)
            else jnp.bool_(False)
        )
        light_changed_et = (
            (
                (params.enable_fire_light & (jnp.any(new_fire != state.fire) | jnp.any(new_u_fire_turns != state.unit_fire_turns)))
                | lamp_ext_et
            )
            if has_dyn_light_et
            else jnp.bool_(False)
        )
        smoke_changed = jnp.any(new_smoke != state.smoke) | jnp.any(bled_out) | jnp.any(woke_mask) | doors_reclosed_any | fire_terr_changed | mc_reverted_any | light_changed_et
        if edges_et0 is not None:
            # fuse/mine blasts may have destroyed edge walls this end turn (UFO door closing is in doors_reclosed_any)
            smoke_changed = smoke_changed | jnp.any(state.edge_w != edges_et0[0]) | jnp.any(state.edge_n != edges_et0[1])
        pos_et = new_pos_wake if params.enable_exact_unconscious else state.unit_pos
        vis_facing_et = self._vis_facing(state, params)
        _use_lamp_et = bool(params.enable_static_lamps_and_oxce_hand_detonation and state.static_light_map is not None)
        _use_fire_et = bool(params.enable_fire_light)
        _z_light_et = jnp.zeros((self.height, self.width), dtype=jnp.int32)
        if has_dyn_light_et:
            # R3.3: lamp / fire JFA fields reused from the caller's cache when their inputs did not change
            if _use_lamp_et:
                if lamp_light_in is not None:
                    ll_et = gcond(
                        jnp.any(state.static_light_map != slm_et0),
                        lambda _: compute_lamp_light(state.static_light_map, params),
                        lambda _: lamp_light_in,
                        None,
                    )
                else:
                    ll_et = compute_lamp_light(state.static_light_map, params)
            else:
                ll_et = _z_light_et
            if _use_fire_et:
                if fire_light_in is not None:
                    fl_et = gcond(
                        jnp.any(new_fire != fire_et0),
                        lambda _: compute_fire_light(new_fire, params),
                        lambda _: fire_light_in,
                        None,
                    )
                else:
                    fl_et = compute_fire_light(new_fire, params)
            else:
                fl_et = _z_light_et
            # lighting inputs of eff_shade_et (checked again before it is returned)
            _lm_in_et = state.light_map
            _slm_in_et = state.static_light_map
            eff_shade_et = compute_effective_shade(
                state.light_map, new_fire, state.terrain_elev, pos_et, reverted_team, new_alive, new_u_fire_turns, params,
                roof_mask=state.roof_mask,
                unit_unconscious=new_unconc,
                static_light_map=state.static_light_map,
                unit_is_large=state.unit_is_large,
                lamp_light_override=(ll_et if _use_lamp_et else None),
                fire_light_override=(fl_et if _use_fire_et else None),
            )
            uvis_f, vis_f = compact_map(
                act & smoke_changed, self._compute_full_vis,
                new_terr_after_fire, new_smoke, state.light_map, pos_et, vis_facing_et,
                reverted_team, new_alive, params, eff_shade_et,
                *(() if not params.enable_edge_walls else (EW.build_code(new_terr_after_fire, state.edge_w, state.edge_n).reshape(-1),)),
            )
        else:
            uvis_f, vis_f = compact_map(
                act & smoke_changed, self._compute_full_vis,
                new_terr_after_fire, new_smoke, state.light_map, pos_et, vis_facing_et,
                reverted_team, new_alive, params,
                *(() if not params.enable_edge_walls else (None, EW.build_code(new_terr_after_fire, state.edge_w, state.edge_n).reshape(-1))),
            )
        uvis = jnp.where(smoke_changed, uvis_f, state.unit_visible)
        vis = jnp.where(smoke_changed, vis_f, state.visible)
        new_lse, new_spotted = self._update_enemy_sightings(
            decayed_lse, state.unit_spotted_ever, vis, pos_et, reverted_team, new_alive,
            unit_is_large=state.unit_is_large if params.enable_large_unit_footprint else None,
        )

        next_state = state.replace(
            rng=rng,
            terrain=new_terr_after_fire,
            terrain_hp=new_thp_after_fire,
            smoke=new_smoke,
            fire=new_fire,
            unit_grid=new_grid,
            unit_pos=pos_et,
            unit_kneeling=new_kneel_wake if params.enable_exact_unconscious else state.unit_kneeling,
            unit_team=reverted_team,
            unit_mind_controlled=reverted_mc,
            unit_alive=new_alive,
            unit_unconscious=new_unconc,
            unit_fire_turns=new_u_fire_turns,
            unit_hp=new_hp,
            unit_stun=new_stun,
            unit_tu=new_tu,
            unit_energy=new_energy,
            unit_morale=new_morale_et if params.enable_exact_civilians else state.unit_morale,
            unit_panicked=panicked,
            civ_pos=new_civ_pos,
            civ_alive=new_civ_alive_et if params.enable_exact_civilians else state.civ_alive,
            unit_got_hit=new_got_hit,
            unit_damaged_this_turn=new_dmg_turn,
            visible=vis,
            unit_visible=uvis,
            explored=state.explored | vis,
            last_seen_enemy=new_lse,
            unit_spotted_ever=new_spotted,
            active_team=next_team,
            turn_count=state.turn_count + 1,
            team_step_count=jnp.int32(0),
            total_steps=state.total_steps + 1,
            stats=stats,
        )
        if params.enable_exact_fire_smoke:
            # SavedBattleGame.cpp:1415-1434: burning out cover destroys objectives, extinguishes lamps, and leaves 6-TU rubble!
            if params.enable_mission_objectives and next_state.objective_mask is not None:
                next_state = next_state.replace(objective_mask=next_state.objective_mask & (~burned_out))
            if params.enable_static_lamps_and_oxce_hand_detonation and next_state.static_light_map is not None:
                next_state = next_state.replace(static_light_map=jnp.where(burned_out, jnp.uint8(0), next_state.static_light_map))
            if params.enable_terrain_tu_costs and next_state.terrain_tu_cost is not None:
                next_state = next_state.replace(terrain_tu_cost=jnp.where(burned_out, jnp.uint8(6), next_state.terrain_tu_cost))
        if params.enable_exact_fire_smoke and params.enable_exact_terrain_armor and next_state.explosive_terrain is not None:
            # OpenXcom BattlescapeGame.cpp:421 (checkForTerrainExplosions after _save->endTurn):
            # Fire burning down an explosive prop (UFO Power Source / fuel tank) triggers a chained burn-down blast!
            burned_expl = params.enable_fire & is_new_round & (state.fire == 1) & (new_fire == 0) & (next_state.explosive_terrain > 0)
            next_state = trigger_chained_terrain_explosions(next_state, params, burned_expl, act=act)
        if params.enable_exact_zombification:
            # UnitDieBState.cpp:228-236: Zombies dying lethally from fire/bleeding (incl. while unconscious) hatch Chryssalids!
            next_state = hatch_dead_zombies(next_state, params, (bled_out & (~stun_ko_turn)) | unc_died)
        if params.enable_exact_morale_panic or params.enable_officer_morale_and_full_panic:
            # BattlescapeGame.cpp:666-729: lethal fire/bleeding deaths (excluding non-lethal stun KOs under exact flag) trigger squad casualty morale!
            et_cas_m = ((bled_out & (~stun_ko_turn)) | unc_died) if params.enable_exact_throw_facing_and_blast_cleanup else (bled_out | unc_died)
            next_state = next_state.replace(
                unit_morale=apply_casualty_morale(
                    next_state.unit_morale, state.unit_alive, state.unit_orig_team, state.unit_team,
                    state.unit_bravery, state.unit_is_large, params, et_cas_m, killer_idx=None,
                    unit_rank=state.unit_rank,
                )
            )
        if params.enable_exact_hit_memory_and_berserk and next_state.unit_was_hit_by is not None:
            # OpenXcom TileEngine.cpp:917 & AIModule.cpp:154: reset aggressor hit memory for squad starting its turn!
            next_state = next_state.replace(
                unit_was_hit_by=jnp.where((state.unit_team == next_team)[:, None], jnp.bool_(False), next_state.unit_was_hit_by)
            )
        if params.enable_exact_zombify_psi_and_blast:
            if next_state.unit_did_psi is not None:
                # SupSuper AIModule.cpp:1901: reset per-turn _didPsi for squad starting its turn!
                next_state = next_state.replace(
                    unit_did_psi=jnp.where(reverted_team == next_team, jnp.bool_(False), next_state.unit_did_psi)
                )
            if next_state.unit_just_woke is not None:
                # OXCE BattlescapeGame.cpp:311: mark naturally woken units for current turn (clears previous turn's flags)!
                next_state = next_state.replace(unit_just_woke=woke_mask)
        if params.enable_motion_scanner and next_state.unit_motion_points is not None:
            # OpenXcom BattleUnit::prepareNewTurn: reset motionPoints for units starting their new turn!
            next_state = next_state.replace(
                unit_motion_points=jnp.where(reverted_team == next_team, jnp.int16(0), next_state.unit_motion_points),
                scanner_ping_map=set_at(next_state.scanner_ping_map, next_team, jnp.uint8(0)) if next_state.scanner_ping_map is not None else None,
            )
        if params.enable_ground_loot:
            next_state = drop_dead_unit_weapons(next_state, orig_alive_et, params)
        if params.enable_exact_xcom1_rules_and_cqc and params.enable_exact_unconscious and params.enable_carry_and_unload and next_state.unit_carrying_body is not None:
            # SavedBattleGame.cpp:1553: removeUnconsciousBodyItem clears carrier slot & offhand when carried body wakes up!
            cb_w = next_state.unit_carrying_body
            woke_carried = (cb_w >= 0) & woke_mask[jnp.maximum(0, cb_w.astype(jnp.int32))]
            next_state = next_state.replace(
                unit_carrying_body=jnp.where(woke_carried, jnp.int8(-1), cb_w),
            )
            if next_state.unit_offhand_occupied is not None:
                has_pg_c = (next_state.unit_primed_grenade >= 0) if next_state.unit_primed_grenade is not None else jnp.zeros_like(woke_carried)
                next_state = next_state.replace(
                    unit_offhand_occupied=jnp.where(woke_carried & (~has_pg_c), jnp.bool_(False), next_state.unit_offhand_occupied),
                )
        if params.enable_carry_and_unload or params.enable_grenade_throwback or params.enable_static_lamps_and_oxce_hand_detonation:
            if params.enable_carry_and_unload:
                next_state = sync_carried_body_positions(next_state, params)
            next_state = drop_dead_man_primed_grenades(next_state, orig_alive_et, params)
        if params.enable_exact_spotting_memory and next_state.unit_known_enemy_pos is not None and next_state.unit_known_enemy_turns is not None:
            # OpenXcom AIModule.cpp:273-579: decrement per-unit intelligence memory at start of unit's turn, then refresh visible sightings!
            kp_et, kt_et = update_unit_spotting_memory(
                next_state.unit_visible, next_state.unit_pos, next_state.unit_team, next_state.unit_alive,
                next_state.unit_species, next_state.unit_is_large,
                next_state.unit_known_enemy_pos, next_state.unit_known_enemy_turns, params,
                decay_team=next_team,
            )
            next_state = next_state.replace(unit_known_enemy_pos=kp_et, unit_known_enemy_turns=kt_et)
        if params.enable_mind_probe_and_c4 and next_state.ai_danger_map is not None:
            next_state = next_state.replace(
                ai_danger_map=update_ai_danger_map(
                    next_state.ai_danger_map, orig_alive_et, next_state.unit_alive,
                    next_state.unit_pos, next_state.unit_team, decay=0.85,
                )
            )

        # Stage 5: Stochastic Berserk & Flee Panic Actions (exact BattleUnit.cpp#L1715 & UnitPanicBState.cpp#L99)!
        # Units act in index order on the shared state. A unit acts iff alive & on next_team & panicked; panic
        # actions never add a new acting unit, so the loop is skipped when no game in the batch has one.
        def _run_panic_actions(st_p: EnvState):
            def _one_panic_u(i, s_cur, live=True):
                is_p = live & act & s_cur.unit_alive[i] & (s_cur.unit_team[i] == next_team) & s_cur.unit_panicked[i]

                def _act_panic(sc):
                    r_p, k_type, k_dir, k_tgt = jax.random.split(sc.rng, 4)
                    if params.enable_exact_morale_panic or params.enable_officer_morale_and_full_panic:
                        # OpenXcom BattleUnit.cpp:1710-1725: 34% Berserk (<34), 66% Panic (freeze or flee), +15 morale recovery!
                        is_berserk = jax.random.randint(k_type, (), 0, 101) <= 33
                        sc = sc.replace(
                            unit_morale=set_at(sc.unit_morale, i, jnp.minimum(100, sc.unit_morale[i] + 15))
                        )
                    else:
                        is_berserk = jax.random.randint(k_type, (), 0, 101) > 50
                    up = sc.unit_pos[i]
                    # Berserk: wild shot at nearest visible enemy (UnitPanicBState.cpp:84) or nearby unit!
                    dists = jnp.maximum(jnp.abs(sc.unit_pos[:, 0] - up[0]), jnp.abs(sc.unit_pos[:, 1] - up[1]))
                    in6 = sc.unit_alive & (jnp.arange(self.max_units) != i) & (dists <= 6)
                    wid_p_raw = sc.unit_weapon_id[i]
                    has_tgt = jnp.any(in6) & (wid_p_raw >= 0) & ((params.rules.weapon_clip_size[jnp.maximum(jnp.int32(0), wid_p_raw)] < 0) | (sc.unit_ammo[i] > 0))
                    if params.enable_officer_morale_and_full_panic:
                        # UnitPanicBState.cpp:84-100: if berserker sees living enemies, shoot closest visible enemy;
                        # under enable_exact_hit_memory_and_berserk, when no enemy visible shoot random tile +-6 (not forced team lock)!
                        vis_e_b = sc.unit_alive & (sc.unit_team != sc.unit_team[i]) & sc.unit_visible[i, sc.unit_pos[:, 0], sc.unit_pos[:, 1]]
                        any_vis_e_b = jnp.any(vis_e_b)
                        closest_ve = jnp.argmin(jnp.where(vis_e_b, dists, jnp.int32(9999)))
                        r_scores = jnp.where(in6, jax.random.uniform(k_tgt, (self.max_units,)), jnp.float32(-1.0))
                        b_tgt = jnp.where(any_vis_e_b, closest_ve, jnp.argmax(r_scores))
                        w_id_bc = sc.unit_weapon_id[i]
                        has_wpn_bc = (w_id_bc >= 0) & ((params.rules.weapon_clip_size[jnp.maximum(jnp.int32(0), w_id_bc)] < 0) | (sc.unit_ammo[i] > 0))
                        if params.enable_exact_hit_memory_and_berserk:
                            has_tgt = has_wpn_bc
                        else:
                            has_tgt = (any_vis_e_b | jnp.any(in6)) & has_wpn_bc
                    else:
                        # Pick random eligible nearby unit (can shoot own teammates — classic X-COM Berserk friendly fire!)
                        any_vis_e_b = jnp.bool_(False)
                        r_scores = jnp.where(in6, jax.random.uniform(k_tgt, (self.max_units,)), jnp.float32(-1.0))
                        b_tgt = jnp.argmax(r_scores)
                    p_bers = is_p & is_berserk & has_tgt
                    p_flee = is_p & (~(is_berserk & has_tgt))

                    if params.enable_officer_morale_and_full_panic:
                        # R9.5: Fuse mutually-exclusive berserk (5 bursts) & flee (4 steps) inside _act_panic so
                        # BOTH share a SINGLE traced check_reaction_fire (~25k fewer recursive jaxpr eqns) and
                        # eliminate two nested compact_gwhen calls. 100% bit-exact per game.
                        wid_b_raw = sc.unit_weapon_id[i]
                        wid_b = jnp.maximum(jnp.int32(0), wid_b_raw)
                        tu_snap_b_tbl = params.rules.weapon_tu_snap_exact if params.enable_exact_xcom1_rules_and_cqc else params.rules.weapon_tu_snap
                        has_auto_b = params.rules.weapon_tu_auto[wid_b] > 0
                        b_mode = jnp.where(has_auto_b, jnp.int32(MODE_AUTO), jnp.int32(MODE_SNAP))
                        b_tu_pct = jnp.where(has_auto_b, params.rules.weapon_tu_auto[wid_b], tu_snap_b_tbl[wid_b])
                        b_tu_cost = get_action_tu_cost(sc.unit_max_tu[i], b_tu_pct)

                        # Flee pre-loop drop setup (BattlescapeGame.cpp:1290-1332): strictly no-op when p_bers (will_flee=False)
                        k_frz, k_steps = jax.random.split(k_dir)
                        will_flee = p_flee & (jax.random.randint(k_frz, (), 0, 101) <= 50)
                        s_d = sc.replace(rng=r_p)
                        if s_d.ground_weapon_id is not None and s_d.ground_weapon_ammo is not None:
                            drop_ok = will_flee & (~s_d.unit_is_large[i]) & (s_d.unit_weapon_id[i] >= 0)
                            s_d = s_d.replace(
                                ground_weapon_id=jnp.where(
                                    drop_ok,
                                    set_at(s_d.ground_weapon_id, (up[0], up[1]), s_d.unit_weapon_id[i].astype(jnp.int8)),
                                    s_d.ground_weapon_id,
                                ),
                                ground_weapon_ammo=jnp.where(
                                    drop_ok,
                                    set_at(s_d.ground_weapon_ammo, (up[0], up[1]), s_d.unit_ammo[i].astype(jnp.int16)),
                                    s_d.ground_weapon_ammo,
                                ),
                            )
                        s_d = s_d.replace(
                            unit_ammo=set_at(s_d.unit_ammo, i, jnp.where(will_flee & (~s_d.unit_is_large[i]), jnp.int32(0), s_d.unit_ammo[i])),
                            unit_weapon_id=(
                                set_at(s_d.unit_weapon_id, i, jnp.where(will_flee & (~s_d.unit_is_large[i]), jnp.int32(-1), s_d.unit_weapon_id[i]))
                                if params.enable_exact_throw_facing_and_blast_cleanup
                                else s_d.unit_weapon_id
                            ),
                        )
                        if (params.enable_carry_and_unload or params.enable_grenade_throwback or params.enable_static_lamps_and_oxce_hand_detonation) and s_d.unit_primed_grenade is not None:
                            drop_pg = will_flee & (~s_d.unit_is_large[i]) & (s_d.unit_primed_grenade[i] >= 0)
                            s_d = s_d.replace(
                                ground_grenade_timer=jnp.where(
                                    drop_pg,
                                    set_at(s_d.ground_grenade_timer, (up[0], up[1]), s_d.unit_primed_grenade[i]),
                                    s_d.ground_grenade_timer,
                                ),
                                ground_grenade_owner=jnp.where(
                                    drop_pg,
                                    set_at(s_d.ground_grenade_owner, (up[0], up[1]), s_d.unit_team[i].astype(jnp.int8)),
                                    s_d.ground_grenade_owner,
                                ),
                                unit_primed_grenade=set_at(s_d.unit_primed_grenade, i, jnp.where(drop_pg, jnp.int8(-1), s_d.unit_primed_grenade[i])),
                                unit_he_grenades=set_at(s_d.unit_he_grenades, i, jnp.where(drop_pg, jnp.maximum(0, s_d.unit_he_grenades[i] - 1), s_d.unit_he_grenades[i])),
                            )
                            if s_d.unit_offhand_occupied is not None:
                                carrying_f = (s_d.unit_carrying_body[i] >= 0) if s_d.unit_carrying_body is not None else jnp.bool_(False)
                                s_d = s_d.replace(
                                    unit_offhand_occupied=set_at(
                                        s_d.unit_offhand_occupied,
                                        i,
                                        jnp.where(drop_pg & (~carrying_f), jnp.bool_(False), s_d.unit_offhand_occupied[i]),
                                    )
                                )
                        if params.enable_carry_and_unload and s_d.unit_carrying_body is not None:
                            cb_fl = s_d.unit_carrying_body[i].astype(jnp.int32)
                            drop_cb = will_flee & (~s_d.unit_is_large[i]) & (cb_fl >= 0)
                            cb_fl_c = jnp.clip(cb_fl, 0, self.max_units - 1)
                            s_d = s_d.replace(
                                unit_pos=jnp.where(drop_cb, set_at(s_d.unit_pos, cb_fl_c, up), s_d.unit_pos),
                                unit_carrying_body=set_at(s_d.unit_carrying_body, i, jnp.where(drop_cb, jnp.int8(-1), s_d.unit_carrying_body[i])),
                            )
                            if s_d.unit_offhand_occupied is not None:
                                has_pg_fl = (s_d.unit_primed_grenade[i] >= 0) if s_d.unit_primed_grenade is not None else jnp.bool_(False)
                                s_d = s_d.replace(
                                    unit_offhand_occupied=set_at(
                                        s_d.unit_offhand_occupied, i,
                                        jnp.where(drop_cb & (~has_pg_fl), jnp.bool_(False), s_d.unit_offhand_occupied[i]),
                                    )
                                )
                        step_keys = jax.random.split(k_steps, 4)

                        def _panic_step(step_i, st_c):
                            # 1) Berserk shot sub-step (active only when p_bers & can_sh)
                            can_sh = (
                                p_bers
                                & st_c.unit_alive[i]
                                & (st_c.unit_weapon_id[i] >= 0)
                                & (b_tu_cost > 0)
                                & (st_c.unit_tu[i] >= b_tu_cost)
                                & ((params.rules.weapon_clip_size[jnp.maximum(jnp.int32(0), st_c.unit_weapon_id[i])] < 0) | (st_c.unit_ammo[i] > 0))
                            )
                            if params.enable_exact_hit_memory_and_berserk:
                                rng_b, k_ry, k_rx = jax.random.split(st_c.rng, 3)
                                sb_r = st_c.replace(rng=jnp.where(can_sh, rng_b, st_c.rng))
                                ry = jnp.clip(st_c.unit_pos[i, 0] + jax.random.randint(k_ry, (), -6, 7), 0, self.height - 1)
                                rx = jnp.clip(st_c.unit_pos[i, 1] + jax.random.randint(k_rx, (), -6, 7), 0, self.width - 1)
                                rand_tile = jnp.array([ry, rx], dtype=jnp.int32)
                                bers_vis = can_sh & any_vis_e_b
                                bers_rand = can_sh & (~any_vis_e_b)

                                def _shoot_vis_b(st_v):
                                    s_v, _, _ = resolve_fire_action(
                                        st_v, params, jnp.int32(i), b_tgt, b_mode, jnp.bool_(True),
                                        act=bers_vis, max_pellets=3, acc_scale_half=True,
                                    )
                                    return s_v

                                def _shoot_rand_b(st_f):
                                    s_f, _, _, _, _ = resolve_free_fire_tile(
                                        st_f, params, jnp.int32(i), rand_tile, b_mode, acc_scale_half=True,
                                        act=bers_rand,
                                    )
                                    return s_f

                                st_after_bers = gwhen(bers_vis, _shoot_vis_b, sb_r)
                                st_after_bers = gwhen(bers_rand, _shoot_rand_b, st_after_bers)
                                bers_rf = can_sh
                            else:
                                def _shoot_b_plain(st_v):
                                    s_v, _, _ = resolve_fire_action(
                                        st_v, params, jnp.int32(i), b_tgt, b_mode, jnp.bool_(True),
                                        act=can_sh, max_pellets=3, acc_scale_half=True,
                                    )
                                    return s_v

                                st_after_bers = gwhen(can_sh, _shoot_b_plain, st_c)
                                bers_rf = jnp.bool_(False)

                            # 2) Flee movement + proximity mine sub-step (active only when p_flee & step_i < 4)
                            cp = st_after_bers.unit_pos[i]
                            d_s = jax.random.randint(step_keys[jnp.minimum(step_i, jnp.int32(3))], (), 0, 8)
                            ny_s = jnp.clip(cp[0] + DIR_DY[d_s], 0, self.height - 1)
                            nx_s = jnp.clip(cp[1] + DIR_DX[d_s], 0, self.width - 1)
                            ok_s = (
                                (step_i < jnp.int32(4))
                                & will_flee
                                & st_after_bers.unit_alive[i]
                                & (st_after_bers.terrain[ny_s, nx_s] == TILE_OPEN)
                                & (st_after_bers.unit_grid[ny_s, nx_s] < 0)
                            )
                            if params.enable_edge_walls and st_after_bers.edge_w is not None:
                                ok_s = ok_s & (~EW.move_blocked_direct(st_after_bers.edge_w, st_after_bers.edge_n, cp[0], cp[1], d_s)) & (
                                    ~EW.find_closed_door(st_after_bers.edge_w, st_after_bers.edge_n, cp[0], cp[1], d_s)[0]
                                )
                            if params.enable_diag_clip:
                                c1_s = st_after_bers.terrain[cp[0], nx_s]
                                c2_s = st_after_bers.terrain[ny_s, cp[1]]
                                ok_s = ok_s & (((d_s % 2) == 0) | (~((c1_s == TILE_FULL_WALL) | (c1_s == TILE_DOOR_CLOSED) | (c2_s == TILE_FULL_WALL) | (c2_s == TILE_DOOR_CLOSED))))
                            ng_s = jnp.where(
                                ok_s,
                                set_at(set_at(st_after_bers.unit_grid, (cp[0], cp[1]), jnp.int8(-1)), (ny_s, nx_s), jnp.int8(i)),
                                st_after_bers.unit_grid,
                            )
                            np_s = jnp.where(ok_s, jnp.array([ny_s, nx_s], dtype=jnp.int32), cp)
                            sf_n = st_after_bers.replace(
                                unit_pos=set_at(st_after_bers.unit_pos, i, np_s),
                                unit_facing=set_at(st_after_bers.unit_facing, i, jnp.where(ok_s, d_s, st_after_bers.unit_facing[i])),
                                unit_grid=ng_s,
                                unit_kneeling=set_at(st_after_bers.unit_kneeling, i, jnp.where(ok_s, jnp.bool_(False), st_after_bers.unit_kneeling[i])),
                            )
                            if params.enable_motion_scanner and sf_n.unit_motion_points is not None:
                                mp_fs = jnp.where(ok_s, motion_points_for_step(sf_n.unit_is_large[i], sf_n.unit_species[i]), jnp.int16(0))
                                sf_n = sf_n.replace(unit_motion_points=set_at(sf_n.unit_motion_points, i, sf_n.unit_motion_points[i] + mp_fs))
                            sf_n, _, _ = check_proximity_mine_trigger(sf_n, params, jnp.int32(i), act=p_flee & ok_s & sf_n.unit_alive[i])

                            # 3) Shared Reaction Fire for BOTH berserk shot AND flee step (1 trace instead of 2!)
                            rf_pred = bers_rf | (p_flee & ok_s & sf_n.unit_alive[i])
                            sf_n, _, _ = check_reaction_fire(sf_n, params, jnp.int32(i), geom=self.geom, act=rf_pred)
                            keep_orig = p_bers & (~can_sh)
                            return jax.tree_util.tree_map(lambda a, b: a if a is b else jnp.where(keep_orig, a, b), st_c, sf_n)

                        s_fin = jax.lax.fori_loop(0, 5, _panic_step, s_d)
                        return s_fin.replace(
                            unit_tu=set_at(s_fin.unit_tu, i, jnp.int32(0)),
                            stats=s_fin.stats.replace(
                                berserk_shots=add_at(s_fin.stats.berserk_shots, next_team, p_bers.astype(jnp.int32))
                            ),
                        )

                    def _do_berserk(s_b):
                        if params.enable_exact_morale_panic:
                            # UnitPanicBState.cpp:58-131: Berserk fires up to 3 wild shots and zeroes TU afterward!
                            def _bers_shot(_, sb):
                                w_bs_r = sb.unit_weapon_id[i]
                                can_sh = sb.unit_alive[i] & sb.unit_alive[b_tgt] & (w_bs_r >= 0) & ((params.rules.weapon_clip_size[jnp.maximum(jnp.int32(0), w_bs_r)] < 0) | (sb.unit_ammo[i] > 0))
                                sb_n, _, _ = resolve_fire_action(
                                    sb, params, jnp.int32(i), b_tgt, jnp.int32(MODE_SNAP), jnp.bool_(True),
                                    act=p_bers & can_sh, max_pellets=1,
                                )
                                return jax.tree_util.tree_map(lambda a, b: a if a is b else jnp.where(can_sh, a, b), sb_n, sb)
                            s_o = jax.lax.fori_loop(0, 3, _bers_shot, s_b.replace(rng=r_p))
                            return s_o.replace(
                                unit_tu=set_at(s_o.unit_tu, i, jnp.int32(0)),
                                stats=s_o.stats.replace(berserk_shots=add_at(s_o.stats.berserk_shots, next_team, 1)),
                            )
                        s_o, _, _ = resolve_fire_action(
                            s_b.replace(rng=r_p), params, jnp.int32(i), b_tgt, jnp.int32(MODE_SNAP), jnp.bool_(True),
                            act=p_bers, max_pellets=1,
                        )
                        return s_o.replace(stats=s_o.stats.replace(berserk_shots=add_at(s_o.stats.berserk_shots, next_team, 1)))

                    # Flee: bolt open tiles (legacy non-full-panic mode)
                    def _do_flee(s_f):
                        d_f = jax.random.randint(k_dir, (), 0, 8)
                        ny = jnp.clip(up[0] + DIR_DY[d_f], 0, self.height - 1)
                        nx = jnp.clip(up[1] + DIR_DX[d_f], 0, self.width - 1)
                        ok_f = (s_f.terrain[ny, nx] == TILE_OPEN) & (s_f.unit_grid[ny, nx] < 0)
                        if params.enable_edge_walls and s_f.edge_w is not None:
                            ok_f = ok_f & (~EW.move_blocked_direct(s_f.edge_w, s_f.edge_n, up[0], up[1], d_f)) & (
                                ~EW.find_closed_door(s_f.edge_w, s_f.edge_n, up[0], up[1], d_f)[0])
                        if params.enable_diag_clip:
                            fc1 = s_f.terrain[up[0], nx]
                            fc2 = s_f.terrain[ny, up[1]]
                            f_diag_ok = ((d_f % 2) == 0) | (~(
                                (fc1 == TILE_FULL_WALL) | (fc1 == TILE_DOOR_CLOSED)
                                | (fc2 == TILE_FULL_WALL) | (fc2 == TILE_DOOR_CLOSED)
                            ))
                            ok_f = ok_f & f_diag_ok
                        ng = jnp.where(
                            ok_f,
                            set_at(set_at(s_f.unit_grid, (up[0], up[1]), jnp.int8(-1)), (ny, nx), jnp.int8(i)),
                            s_f.unit_grid,
                        )
                        np_f = jnp.where(ok_f, jnp.array([ny, nx], dtype=jnp.int32), up)
                        s_m = s_f.replace(
                            rng=r_p,
                            unit_pos=set_at(s_f.unit_pos, i, np_f),
                            unit_facing=set_at(s_f.unit_facing, i, d_f),
                            unit_grid=ng,
                            unit_tu=set_at(s_f.unit_tu, i, jnp.maximum(0, s_f.unit_tu[i] - 8)),
                        )
                        if params.enable_kneel_standup:
                            s_m = s_m.replace(
                                unit_kneeling=set_at(s_m.unit_kneeling, i, jnp.where(ok_f, jnp.bool_(False), s_m.unit_kneeling[i]))
                            )
                        s_m, _, _ = check_reaction_fire(s_m, params, jnp.int32(i), geom=self.geom, act=p_flee)
                        return s_m

                    # == lax.cond(is_berserk & has_tgt, _do_berserk, _do_flee, sc) per game (exclusive predicates)
                    sc = compact_gwhen(p_bers, _do_berserk, sc)
                    return compact_gwhen(p_flee, _do_flee, sc)

                return compact_gwhen(is_p, _act_panic, s_cur)

            # Visit only the candidate actors (alive & next_team & panicked at loop start), in index order. Panic
            # actions never add an acting unit (a zombified unit is un-panicked), so every other unit is a no-op in
            # the per-unit loop; candidates are re-checked by is_p on the current state. Trip count = most candidates
            # in any game of the batch (usually 1-3) instead of max_units conditionals.
            cand_p = act & st_p.unit_alive & (st_p.unit_team == next_team) & st_p.unit_panicked
            n_cand = jnp.sum(cand_p.astype(jnp.int32))
            order_p = jnp.nonzero(cand_p, size=self.max_units, fill_value=0)[0].astype(jnp.int32)

            def _pc_body(c):
                k, s_k = c
                return k + jnp.int32(1), _one_panic_u(order_p[k], s_k, live=k < n_cand)

            return jax.lax.while_loop(lambda c: c[0] < n_cand, _pc_body, (jnp.int32(0), st_p))[1]

        pre_panic_alive = next_state.unit_alive
        any_panic_actor = jnp.any(next_state.unit_alive & (next_state.unit_team == next_team) & next_state.unit_panicked)
        next_state = compact_gwhen(
            act & jnp.asarray(params.enable_panic_actions, dtype=jnp.bool_) & any_panic_actor,
            _run_panic_actions,
            next_state,
        )
        if params.enable_ground_loot:
            next_state = drop_dead_unit_weapons(next_state, pre_panic_alive, params)
        if params.enable_carry_and_unload or params.enable_grenade_throwback or params.enable_static_lamps_and_oxce_hand_detonation:
            if params.enable_carry_and_unload:
                next_state = sync_carried_body_positions(next_state, params)
            next_state = drop_dead_man_primed_grenades(next_state, pre_panic_alive, params)
        if params.enable_mind_probe_and_c4 and next_state.ai_danger_map is not None:
            next_state = next_state.replace(
                ai_danger_map=update_ai_danger_map(
                    next_state.ai_danger_map, pre_panic_alive, next_state.unit_alive,
                    next_state.unit_pos, next_state.unit_team, decay=1.0,
                )
            )
        if params.enable_officer_morale_and_full_panic or params.enable_exact_morale_panic:
            # Refresh FoW / spotting after panic flee or berserk kills so fled/dead units don't leave stale visibility!
            def _revis_panic(st_rp):
                eff_sh_rp = (
                    compute_effective_shade_from_state(st_rp, params)
                    if (params.enable_personal_light or params.enable_fire_light or params.enable_roof_shade or params.enable_oxce_vision_and_flammability or params.enable_static_lamps_and_oxce_hand_detonation)
                    else None
                )
                uvis_rp, vis_rp = self._compute_full_vis(
                    st_rp.terrain, st_rp.smoke, st_rp.light_map, st_rp.unit_pos, self._vis_facing(st_rp, params),
                    st_rp.unit_team, st_rp.unit_alive, params, eff_shade_override=eff_sh_rp,
                    edge_code=self._ecode(st_rp, params),
                )
                nlse_rp, nsp_rp = self._update_enemy_sightings(
                    st_rp.last_seen_enemy, st_rp.unit_spotted_ever, vis_rp,
                    st_rp.unit_pos, st_rp.unit_team, st_rp.unit_alive,
                    unit_is_large=st_rp.unit_is_large if params.enable_large_unit_footprint else None,
                )
                st_rp = st_rp.replace(visible=vis_rp, unit_visible=uvis_rp, explored=st_rp.explored | vis_rp, last_seen_enemy=nlse_rp, unit_spotted_ever=nsp_rp)
                if params.enable_exact_spotting_memory and st_rp.unit_known_enemy_pos is not None and st_rp.unit_known_enemy_turns is not None:
                    kp_rp, kt_rp = update_unit_spotting_memory(
                        st_rp.unit_visible, st_rp.unit_pos, st_rp.unit_team, st_rp.unit_alive,
                        st_rp.unit_species, st_rp.unit_is_large,
                        st_rp.unit_known_enemy_pos, st_rp.unit_known_enemy_turns, params,
                    )
                    st_rp = st_rp.replace(unit_known_enemy_pos=kp_rp, unit_known_enemy_turns=kt_rp)
                return st_rp
            next_state = compact_gwhen(act & jnp.asarray(params.enable_panic_actions, dtype=jnp.bool_) & any_panic_actor, _revis_panic, next_state)

        # Turn penalty + anti-spawn-camping penalty if finishing team passed turn with >78% TUs unspent!
        avg_tu_rem = tu_res_sum / jnp.maximum(alive_ends.astype(jnp.float32), 1.0)
        camp_pen = jnp.where(avg_tu_rem > 0.78, jnp.float32(0.045), jnp.float32(0.0))
        tot_pen = params.turn_penalty + camp_pen
        r_pen = jnp.where(
            finishing == 0,
            jnp.array([-tot_pen, 0.0], dtype=jnp.float32),
            jnp.array([0.0, -tot_pen], dtype=jnp.float32),
        )
        if return_lighting:
            if has_dyn_light_et:
                # R3.3: return next_state's shade map / lamp / fire fields; any later end-turn change of a lighting
                # input (panic moves/kills, burned-out lamps, chained explosions, zombie hatch...) recomputes them.
                ll_post_chg = jnp.any(next_state.static_light_map != _slm_in_et) if _use_lamp_et else jnp.bool_(False)
                fl_post_chg = jnp.any(next_state.fire != new_fire) if _use_fire_et else jnp.bool_(False)
                eff_post_chg = (
                    ll_post_chg
                    | fl_post_chg
                    | jnp.any(next_state.light_map != _lm_in_et)
                    | jnp.any(next_state.unit_pos != pos_et)
                    | jnp.any(next_state.unit_alive != new_alive)
                    | jnp.any(next_state.unit_team != reverted_team)
                    | jnp.any(next_state.unit_fire_turns != new_u_fire_turns)
                    | (
                        jnp.any(next_state.unit_unconscious != new_unconc)
                        if (next_state.unit_unconscious is not None and new_unconc is not None)
                        else jnp.bool_(False)
                    )
                )
                if _use_lamp_et:
                    ll_post_rec = compact_map(
                        act & ll_post_chg,
                        lambda slm: compute_lamp_light(slm, params),
                        next_state.static_light_map,
                    )
                    ll_et = jnp.where(ll_post_chg, ll_post_rec, ll_et)
                if _use_fire_et:
                    fl_post_rec = compact_map(
                        act & fl_post_chg,
                        lambda fr: compute_fire_light(fr, params),
                        next_state.fire,
                    )
                    fl_et = jnp.where(fl_post_chg, fl_post_rec, fl_et)
                eff_post_rec = compact_map(
                    act & eff_post_chg,
                    lambda st_e, l_e, f_e: compute_effective_shade_from_state(
                        st_e, params,
                        lamp_light_override=(l_e if _use_lamp_et else None),
                        fire_light_override=(f_e if _use_fire_et else None),
                    ),
                    next_state, ll_et, fl_et,
                )
                eff_shade_et = jnp.where(eff_post_chg, eff_post_rec, eff_shade_et)
                return next_state, r_pen + fuse_rew, eff_shade_et, ll_et, fl_et
            return next_state, r_pen + fuse_rew, _z_light_et, _z_light_et, _z_light_et
        return next_state, r_pen + fuse_rew
