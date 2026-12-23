"""Exact OpenXcom firing accuracy, directional armor, damage, wounds, stun, and morale.

Directly mirrors:
- BattleUnit::getFiringAccuracy & getAccuracyModifier (BattleUnit.cpp#L1506-L1571)
- Projectile::applyAccuracy (Projectile.cpp#L334-L415)
- TileEngine::hit (TileEngine.cpp#L1106-L1197)
- BattleUnit::damage (BattleUnit.cpp#L1096-L1221)
"""

from __future__ import annotations

import os
import jax
import jax.numpy as jnp

_GATE_RARE_POST = lambda: os.environ.get("JAXCOM_GATE_RARE_POST", "1") != "0"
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
    SIDE_FRONT,
    SIDE_RIGHT,
    SIDE_REAR,
    SIDE_LEFT,
    BODYPART_HEAD,
    BODYPART_TORSO,
    BODYPART_RIGHTARM,
    BODYPART_LEFTARM,
    BODYPART_RIGHTLEG,
    BODYPART_LEFTLEG,
)
from jaxcom.rules import (
    DT_AP,
    DT_HE,
    DT_IN,
    DT_LASER,
    DT_PLASMA,
    DT_STUN,
    DT_MELEE,
    DT_ACID,
    DT_SMOKE,
    ARMOR_CHRYSSALID,
    ARMOR_ZOMBIE,
    SPECIES_SOLDIER,
    SPECIES_CHRYSSALID,
    SPECIES_HWP,
    SPECIES_HOVERTANK,
    SPECIES_CYBERDISC,
    SPECIES_ZOMBIE,
    SPECIES_SILACOID,
    SPECIES_REAPER,
    WEAPON_PISTOL,
)
from jaxcom.mechanics import edge_walls as _EW
from jaxcom.mechanics.batching import gcond, gwhen, compact_gwhen, clear_grid_at, set_at, add_at, set_col_at, add_col_at, stamp_grid_unit, clear_grid_footprint, last_writer_map, place_window_2d
from jaxcom.mechanics.los import (
    direction_from_delta,
    has_cover_between,
    is_adjacent_to_cover,
    turn_towards_with_tu,
)


# Exact OpenXcom SavedBattleGame::getMoraleModifier (SavedBattleGame.cpp:1742-1783)
# Living highest X-COM officer rank 0..5 -> 100, 100, 110, 115, 125, 150
_OFFICER_LEADER_MOD = jnp.array([100, 100, 110, 115, 125, 150], dtype=jnp.int32)
# Dead X-COM victim rank 0..5 -> 100, 100, 120, 130, 150, 175
_OFFICER_VICTIM_MOD = jnp.array([100, 100, 120, 130, 150, 175], dtype=jnp.int32)


def get_xcom_leader_morale_mod(
    unit_alive: jnp.ndarray,
    unit_orig_team: jnp.ndarray,
    unit_rank: jnp.ndarray | None,
) -> jnp.ndarray:
    """OpenXcom SavedBattleGame.cpp:1746-1765 (getMoraleModifier(0)):
    Returns 100..150 based on the highest-ranked alive X-COM soldier (orig_team == 0).
    """
    if unit_rank is None:
        return jnp.int32(100)
    ranks_c = jnp.clip(unit_rank.astype(jnp.int32), 0, 5)
    max_r = jnp.max(jnp.where(unit_alive & (unit_orig_team == 0), ranks_c, jnp.int32(0)))
    return _OFFICER_LEADER_MOD[max_r]


def apply_casualty_morale(
    unit_morale: jnp.ndarray,
    unit_alive: jnp.ndarray,
    unit_orig_team: jnp.ndarray,
    unit_team: jnp.ndarray,
    unit_bravery: jnp.ndarray,
    unit_is_large: jnp.ndarray,
    params: EnvParams,
    killed_mask: jnp.ndarray,
    killer_idx: jnp.ndarray | None = None,
    unit_rank: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """OpenXcom BattlescapeGame.cpp:672-729 (checkForCasualties) & SavedBattleGame.cpp:1742-1783 (getMoraleModifier):
    For every newly killed unit in killed_mask (bool (N,)):
      - Losing squad (alive, size==1, orig_team == victim_orig_team): -(victimMod * 200 * bravery // loserMod // 100)
      - Winning squad (alive, size==1, orig_team != victim_orig_team): +(10 * winnerMod // 100)
      - Known killer (if killer_idx >= 0): +(20 * killerMod // 100) on enemy kill, -(2000 // killerMod) on friendly fire!
    When enable_officer_morale_and_full_panic=False (or unit_rank is None), leaderMod=victimMod=100 (exact base formula).
    """
    n_u = unit_morale.shape[0]
    if params.enable_officer_morale_and_full_panic and unit_rank is not None:
        surv_alive = unit_alive & (~killed_mask)
        xcom_leader_mod = get_xcom_leader_morale_mod(surv_alive, unit_orig_team, unit_rank)
        ranks_c = jnp.clip(unit_rank.astype(jnp.int32), 0, 5)
        v_mods = _OFFICER_VICTIM_MOD[ranks_c]
        k_t0_mod_sum = jnp.sum(jnp.where(killed_mask & (unit_orig_team == 0), v_mods, jnp.int32(0)))
        k_t1 = jnp.sum(killed_mask & (unit_orig_team == 1)).astype(jnp.int32)
        k_t0 = jnp.sum(killed_mask & (unit_orig_team == 0)).astype(jnp.int32)
        elig = surv_alive & (~unit_is_large) & (unit_bravery < jnp.int32(110))
        brav = (110 - unit_bravery) // 10
        # BattlescapeGame.cpp:715: -(victimMod * 200 * bravery / loserMod / 100)
        loss_t0 = (k_t0_mod_sum * 200 * brav) // xcom_leader_mod // 100
        loss_t1 = k_t1 * 2 * brav
        loss_u = jnp.where(unit_orig_team == 0, loss_t0, loss_t1)
        # BattlescapeGame.cpp:725: +(10 * winnerMod / 100)
        gain_u = jnp.where(unit_orig_team == 0, (k_t1 * 10 * xcom_leader_mod) // 100, k_t0 * 10)
        delta = jnp.where(elig, gain_u - loss_u, jnp.int32(0))
        if killer_idx is not None:
            k_i = jnp.maximum(0, killer_idx)
            k_valid = (killer_idx >= 0) & surv_alive[k_i] & (~unit_is_large[k_i]) & (unit_bravery[k_i] < jnp.int32(110))
            k_team = unit_team[k_i]
            k_orig = unit_orig_team[k_i]
            k_mod = jnp.where(k_team == 0, xcom_leader_mod, jnp.int32(100))
            e_kills = jnp.where(k_team == 0, k_t1, k_t0)
            ff_kills = jnp.where(k_orig == 0, k_t0, k_t1)
            k_bonus = jnp.where(k_valid, (e_kills * 20 * k_mod) // 100 - ff_kills * (2000 // k_mod), jnp.int32(0))
            delta = delta + jnp.where(jnp.arange(n_u, dtype=jnp.int32) == killer_idx, k_bonus, jnp.int32(0))
        updated = jnp.clip(unit_morale + delta, 0, 100)
        return jnp.where(jnp.asarray(params.enable_morale, dtype=jnp.bool_), updated, unit_morale)
    k_t0 = jnp.sum(killed_mask & (unit_orig_team == 0)).astype(jnp.int32)
    k_t1 = jnp.sum(killed_mask & (unit_orig_team == 1)).astype(jnp.int32)
    elig = unit_alive & (~unit_is_large) & (~killed_mask) & (unit_bravery < jnp.int32(110))
    brav_f = ((110 - unit_bravery) // 10) * 2
    loss_u = jnp.where(unit_orig_team == 0, k_t0 * brav_f, k_t1 * brav_f)
    gain_u = jnp.where(unit_orig_team == 0, k_t1 * 10, k_t0 * 10)
    delta = jnp.where(elig, gain_u - loss_u, jnp.int32(0))
    if killer_idx is not None:
        k_i = jnp.maximum(0, killer_idx)
        k_valid = (killer_idx >= 0) & unit_alive[k_i] & (~unit_is_large[k_i]) & (unit_bravery[k_i] < jnp.int32(110))
        k_team = unit_team[jnp.maximum(0, killer_idx)]
        k_orig = unit_orig_team[jnp.maximum(0, killer_idx)]
        e_kills = jnp.where(k_team == 0, k_t1, k_t0)
        ff_kills = jnp.where(k_orig == 0, k_t0, k_t1)
        k_bonus = jnp.where(k_valid, e_kills * 20 - ff_kills * 20, jnp.int32(0))
        delta = delta + jnp.where(jnp.arange(n_u, dtype=jnp.int32) == killer_idx, k_bonus, jnp.int32(0))
    updated = jnp.clip(unit_morale + delta, 0, 100)
    return jnp.where(jnp.asarray(params.enable_morale, dtype=jnp.bool_), updated, unit_morale)


def get_carried_body_mask(state: EnvState, params: EnvParams) -> jnp.ndarray:
    """Return bool (N,) mask of unconscious units currently carried inside a living carrier's inventory.
    OpenXcom TileEngine.cpp:1346-1356: ground-tile HE blasts only destroy items on the tile, NOT carried bodies!
    """
    n_u = state.unit_alive.shape[0]
    if not params.enable_carry_and_unload or state.unit_carrying_body is None:
        return jnp.zeros((n_u,), dtype=jnp.bool_)
    cb = state.unit_carrying_body
    return jnp.any(
        state.unit_alive[:, None] & (cb[:, None] == jnp.arange(n_u, dtype=jnp.int8)[None, :]),
        axis=0,
    )


def apply_blast_wounds_and_morale(
    key: jnp.ndarray,
    state: EnvState,
    params: EnvParams,
    net_dmg: jnp.ndarray,
    hit_mask: jnp.ndarray,
    alive_after: jnp.ndarray,
) -> EnvState:
    """OpenXcom BattleUnit.cpp:1203-1211 & 2535-2538:
    Apply fatal wounds (RNG(0,10) < net_dmg -> +RNG(1,3) to BODYPART_TORSO) and wound morale loss
    (-wound_add) to surviving woundable units damaged by DT_HE / explosion blasts!
    Active only when enable_exact_accuracy or enable_exact_unconscious is ON (0 base parity impact).
    """
    if not (params.enable_exact_accuracy or params.enable_exact_unconscious or params.enable_body_part_wounds):
        return state
    n_u = state.unit_alive.shape[0]
    k_roll, k_amt = jax.random.split(key, 2)
    if params.enable_exact_unconscious:
        is_w = (~state.unit_is_large) & (~(jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (state.unit_orig_team == 1)))
    else:
        is_w = ~state.unit_is_large
    if params.enable_body_part_wounds:
        is_w = is_woundable_exact(params, state.unit_is_large, state.unit_orig_team, state.unit_species)
    w_trig = hit_mask & alive_after & (net_dmg > 0) & is_w & (jax.random.randint(k_roll, (n_u,), 0, 11) < net_dmg)
    w_add = jnp.where(w_trig, jax.random.randint(k_amt, (n_u,), 1, 4), jnp.int32(0))
    new_wounds = state.unit_wounds + w_add
    # OpenXcom BattleUnit.cpp:1736 (isFearable): units with bravery >= 110 (Chryssalid/Zombie/Silacoid/Celatid/HWP) never lose morale!
    is_fearable = state.unit_bravery < jnp.int32(110)
    kw = dict(unit_wounds=new_wounds)
    w_morale_loss = w_add
    if state.unit_body_wounds is not None:
        # TileEngine.cpp:1337-1343: explosion hits default to BODYPART_TORSO (elementwise, zero scatter!)
        bp_mask = jnp.arange(state.unit_body_wounds.shape[1], dtype=jnp.int32) == jnp.int32(BODYPART_TORSO)
        new_bw = jnp.where(bp_mask[None, :], state.unit_body_wounds + w_add[:, None].astype(state.unit_body_wounds.dtype), state.unit_body_wounds)
        kw["unit_body_wounds"] = new_bw
        kw["unit_wounds"] = jnp.sum(new_bw, axis=-1)
        if params.enable_exact_hit_memory_and_berserk:
            # BattleUnit.cpp:1209-1210: if (_fatalWounds[bodypart]) moraleChange(-_fatalWounds[bodypart]);
            w_morale_loss = jnp.where(hit_mask & alive_after & (net_dmg > 0) & is_w, new_bw[:, BODYPART_TORSO], jnp.int32(0))
    kw["unit_morale"] = jnp.where(
        jnp.asarray(params.enable_morale, dtype=jnp.bool_) & (w_morale_loss > 0) & is_fearable,
        jnp.maximum(0, state.unit_morale - w_morale_loss),
        state.unit_morale,
    )
    return state.replace(**kw)


def hatch_dead_zombies(
    state: EnvState,
    params: EnvParams,
    lethal_dead_mask: jnp.ndarray,
) -> EnvState:
    """OpenXcom UnitDieBState.cpp:228-236 & xcom1/units.rul:595-618, 856:
    When a SPECIES_ZOMBIE dies lethally (any damage type — bullet, HE, fire, melee),
    unconditionally hatch a fresh live SPECIES_CHRYSSALID at the exact same position!
    """
    hatch = lethal_dead_mask & (state.unit_species == SPECIES_ZOMBIE)

    def _do_hatch(s: EnvState) -> EnvState:
        chry_arm = params.rules.armor_sides_exact[ARMOR_CHRYSSALID]
        chry_hp = params.rules.species_hp_exact[SPECIES_CHRYSSALID]

        new_alive = s.unit_alive | hatch
        new_unconc = jnp.where(hatch, jnp.bool_(False), s.unit_unconscious)
        new_panicked = jnp.where(hatch, jnp.bool_(False), s.unit_panicked)
        new_mc = jnp.where(hatch, jnp.bool_(False), s.unit_mind_controlled)
        new_species = jnp.where(hatch, jnp.int8(SPECIES_CHRYSSALID), s.unit_species)
        if params.enable_exact_zombify_psi_and_blast:
            # SupSuper SavedBattleGame.cpp:1143-1168 (convertUnit):
            # Hatched Chryssalid ALWAYS spawns as FACTION_HOSTILE (team=1, orig_team=1), TU=0 (no instant RF!),
            # and with difficulty.rul stat scaling (+4% TU/stamina, +6% reactions per level)!
            diff_h = max(0, min(4, int(params.difficulty_level))) if (params.enable_exact_alien_ai_rules or params.enable_difficulty_scaling) else 0
            c_max_tu = jnp.int32(110 + (110 * diff_h * 4) // 100)
            c_max_en = jnp.int32(140 + (140 * diff_h * 4) // 100)
            c_react = jnp.int32(70 + (70 * diff_h * 6) // 100)
            new_team = jnp.where(hatch, jnp.int32(1), s.unit_team)
            new_orig_team = jnp.where(hatch, jnp.int32(1), s.unit_orig_team)
            new_tu = jnp.where(hatch, jnp.int32(0), s.unit_tu)
            new_max_tu = jnp.where(hatch, c_max_tu, s.unit_max_tu)
            new_en = jnp.where(hatch, c_max_en, s.unit_energy)
            new_max_en = jnp.where(hatch, c_max_en, s.unit_max_energy)
            new_react = jnp.where(hatch, c_react, s.unit_reactions)
            new_wpn = jnp.where(hatch, jnp.int32(-1), s.unit_weapon_id)
        else:
            new_team = jnp.where(hatch, s.unit_orig_team, s.unit_team)
            new_orig_team = s.unit_orig_team
            new_tu = jnp.where(hatch, jnp.int32(110), s.unit_tu)
            new_max_tu = jnp.where(hatch, jnp.int32(110), s.unit_max_tu)
            new_en = jnp.where(hatch, jnp.int32(140), s.unit_energy)
            new_max_en = jnp.where(hatch, jnp.int32(140), s.unit_max_energy)
            new_react = jnp.where(hatch, jnp.int32(70), s.unit_reactions)
            new_wpn = jnp.where(hatch, jnp.int32(WEAPON_PISTOL), s.unit_weapon_id)
        new_armor_id = jnp.where(hatch, jnp.int8(ARMOR_CHRYSSALID), s.unit_armor_id)
        new_armor = jnp.where(hatch[:, None], chry_arm[None, :], s.unit_armor)
        new_hp = jnp.where(hatch, chry_hp, s.unit_hp)
        new_max_hp = jnp.where(hatch, chry_hp, s.unit_max_hp)
        new_firing = jnp.where(hatch, jnp.int32(0), s.unit_firing)
        new_brav = jnp.where(hatch, jnp.int32(100), s.unit_bravery)
        new_morale = jnp.where(hatch, jnp.int32(100), s.unit_morale)
        new_stun = jnp.where(hatch, jnp.int32(0), s.unit_stun)
        new_wounds = jnp.where(hatch, jnp.int32(0), s.unit_wounds)
        new_fire_t = jnp.where(hatch, jnp.int8(0), s.unit_fire_turns)
        new_ammo = jnp.where(hatch, jnp.int32(0), s.unit_ammo)

        win = last_writer_map(s.unit_grid.shape, s.unit_pos, hatch)
        new_grid = jnp.where(win >= 0, win.astype(jnp.int8), s.unit_grid)

        kw = dict(
            unit_alive=new_alive,
            unit_unconscious=new_unconc,
            unit_panicked=new_panicked,
            unit_mind_controlled=new_mc,
            unit_species=new_species,
            unit_team=new_team,
            unit_orig_team=new_orig_team,
            unit_armor_id=new_armor_id,
            unit_armor=new_armor,
            unit_hp=new_hp,
            unit_max_hp=new_max_hp,
            unit_tu=new_tu,
            unit_max_tu=new_max_tu,
            unit_energy=new_en,
            unit_max_energy=new_max_en,
            unit_reactions=new_react,
            unit_firing=new_firing,
            unit_bravery=new_brav,
            unit_morale=new_morale,
            unit_stun=new_stun,
            unit_wounds=new_wounds,
            unit_fire_turns=new_fire_t,
            unit_weapon_id=new_wpn,
            unit_ammo=new_ammo,
            unit_grid=new_grid,
        )
        if s.unit_under_armor is not None:
            chry_u = params.rules.armor_under[ARMOR_CHRYSSALID]
            kw["unit_under_armor"] = jnp.where(hatch, chry_u, s.unit_under_armor)
        if s.unit_body_wounds is not None:
            kw["unit_body_wounds"] = jnp.where(hatch[:, None], jnp.int32(0), s.unit_body_wounds)
        return s.replace(**kw)

    if _GATE_RARE_POST():
        return gwhen(jnp.any(hatch), _do_hatch, state)
    return _do_hatch(state)


def get_damage_modifier(params: EnvParams, armor_id: jnp.ndarray, dtype: jnp.ndarray) -> jnp.ndarray:
    """OpenXcom BattleUnit.cpp:1106-1108 & xcom1/armors.rul:
    Look up exact 10-column damageModifier when enable_exact_damage_types=True,
    else preserve legacy 7-column table gated by enable_alien_roster.
    """
    if params.enable_exact_damage_types:
        return params.rules.armor_dmg_mod_exact[armor_id, dtype]
    return jnp.where(
        params.enable_alien_roster,
        params.rules.armor_dmg_mod[jnp.minimum(armor_id, jnp.int8(10)), jnp.minimum(dtype, jnp.int32(6))],
        jnp.float32(1.0),
    )


def core_armor_wear(net_dmg, params):
    """Armour lost on the hit side: C++ (RuleDamageType.cpp:224-264) = round(dmg * 0.1); classic = dmg // 10 + 1."""
    if params.enable_core_armor or params.core_cpp_rules:
        return jnp.where(net_dmg > 0, (net_dmg + 5) // 10, jnp.int32(0))
    return jnp.where(net_dmg > 0, (net_dmg // 10) + 1, jnp.int32(0))


def get_action_tu_cost(max_tu: jnp.ndarray, action_pct: jnp.ndarray) -> jnp.ndarray:
    """Exact OpenXcom BattleUnit::getActionTUs (floor(base_tu * pct / 100))."""
    return (max_tu * action_pct) // 100


def get_effective_alien_strength(species: jnp.ndarray, unit_orig_team: jnp.ndarray, params: EnvParams) -> jnp.ndarray:
    """OpenXcom xcom1/difficulty.rul:11: alien strength grows +2% per difficulty level (0..4)."""
    base = params.rules.species_strength[species]
    if (params.enable_exact_xcom1_rules_and_cqc and params.enable_exact_alien_ai_rules) or params.enable_difficulty_scaling:
        diff_c = max(0, min(4, int(params.difficulty_level)))
        is_al = jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (unit_orig_team == 1)
        return jnp.where(is_al, base + (base * diff_c * 2) // 100, base)
    return base


def get_effective_alien_melee(species: jnp.ndarray, unit_orig_team: jnp.ndarray, params: EnvParams) -> jnp.ndarray:
    """OpenXcom xcom1/difficulty.rul:14: alien melee skill grows +4% per difficulty level (0..4)."""
    base = params.rules.species_melee[species]
    if (params.enable_exact_xcom1_rules_and_cqc and params.enable_exact_alien_ai_rules) or params.enable_difficulty_scaling:
        diff_c = max(0, min(4, int(params.difficulty_level)))
        is_al = jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (unit_orig_team == 1)
        return jnp.where(is_al, base + (base * diff_c * 4) // 100, base)
    return base


def get_weapon_mode_stats(params: EnvParams, weapon_id: jnp.ndarray, mode: jnp.ndarray):
    """Return (mode_acc, mode_tu_pct, num_pellets) for SNAP / AIMED / AUTO."""
    rules = params.rules
    acc_snap_t = rules.weapon_acc_snap_exact if params.enable_exact_xcom1_rules_and_cqc else rules.weapon_acc_snap
    acc_aim_t = rules.weapon_acc_aimed_exact if params.enable_exact_xcom1_rules_and_cqc else rules.weapon_acc_aimed
    tu_snap_t = rules.weapon_tu_snap_exact if params.enable_exact_xcom1_rules_and_cqc else rules.weapon_tu_snap
    tu_aim_t = rules.weapon_tu_aimed_exact if params.enable_exact_xcom1_rules_and_cqc else rules.weapon_tu_aimed
    acc = jnp.where(
        mode == MODE_AIMED,
        acc_aim_t[weapon_id],
        jnp.where(mode == MODE_AUTO, rules.weapon_acc_auto[weapon_id], acc_snap_t[weapon_id]),
    )
    tu_pct = jnp.where(
        mode == MODE_AIMED,
        tu_aim_t[weapon_id],
        jnp.where(mode == MODE_AUTO, rules.weapon_tu_auto[weapon_id], tu_snap_t[weapon_id]),
    )
    num_shots = jnp.where(
        mode == MODE_AUTO,
        rules.weapon_auto_shots[weapon_id],
        jnp.int32(1),
    )
    return acc, tu_pct, num_shots


def body_wounds_on(params: EnvParams) -> bool:
    """Static: per-body-part fatal wound state is tracked (enable_exact_accuracy or enable_body_part_wounds)."""
    return bool(params.enable_exact_accuracy or params.enable_body_part_wounds)


def is_woundable_exact(params: EnvParams, unit_is_large, unit_orig_team, unit_species):
    """OpenXcom BattleUnit.cpp:2535-2538 (isWoundable):
    _type == "SOLDIER" || (Options::alienBleeding && _originalFaction != FACTION_PLAYER && size == 1)."""
    is_soldier = (unit_species == SPECIES_SOLDIER) & (~unit_is_large)
    bleeder = jnp.asarray(params.alien_bleeding, dtype=jnp.bool_) & (unit_orig_team != 0) & (~unit_is_large)
    return is_soldier | bleeder


def wound_body_part(key, hit_side, tgt_height):
    """OpenXcom BattleUnit.cpp:1153-1176: body part from the impact height (relative.z vs unit height) and the armor side.
    relative.z >= height -> HEAD; > 4 -> LEFT/RIGHT ARM on the left/right side else TORSO; else LEFT/RIGHT LEG on the
    side, else a random leg. The impact height is drawn uniformly over the silhouette (0..height+1)."""
    k_z, k_leg = jax.random.split(key)
    rel_z = jax.random.randint(k_z, (), 0, tgt_height + 2)
    rand_leg = jnp.where(jax.random.randint(k_leg, (), 0, 2) == 0, jnp.int32(BODYPART_RIGHTLEG), jnp.int32(BODYPART_LEFTLEG))
    bp_mid = jnp.where(hit_side == SIDE_LEFT, jnp.int32(BODYPART_LEFTARM), jnp.where(hit_side == SIDE_RIGHT, jnp.int32(BODYPART_RIGHTARM), jnp.int32(BODYPART_TORSO)))
    bp_low = jnp.where(hit_side == SIDE_LEFT, jnp.int32(BODYPART_LEFTLEG), jnp.where(hit_side == SIDE_RIGHT, jnp.int32(BODYPART_RIGHTLEG), rand_leg))
    return jnp.where(rel_z >= tgt_height, jnp.int32(BODYPART_HEAD), jnp.where(rel_z > 4, bp_mid, bp_low))


def firing_wounds(params: EnvParams, body_wounds_row, wounds_scalar, two_handed):
    """Wound count used by getFiringAccuracy. Under enable_body_part_wounds (BattleUnit.cpp:1548-1571 getAccuracyModifier):
    HEAD + RIGHTARM (weapon in the right hand) + LEFTARM for twoHanded weapons; torso/leg wounds do not count.
    Otherwise the old scalar total (unchanged behaviour)."""
    if params.enable_body_part_wounds and body_wounds_row is not None:
        return (
            body_wounds_row[BODYPART_HEAD]
            + body_wounds_row[BODYPART_RIGHTARM]
            + jnp.where(two_handed, body_wounds_row[BODYPART_LEFTARM], jnp.int32(0))
        )
    return wounds_scalar


def get_firing_accuracy(
    firing_stat: jnp.ndarray,
    weapon_mode_acc: jnp.ndarray,
    kneeling: jnp.ndarray,
    hp: jnp.ndarray,
    max_hp: jnp.ndarray,
    wounds: jnp.ndarray,
) -> jnp.ndarray:
    """Exact OpenXcom BattleUnit::getFiringAccuracy (BattleUnit.cpp#L1506-L1571).

    Returns integer effective accuracy percentage (e.g. 0..140).
    """
    acc = (firing_stat * weapon_mode_acc) // 100
    # Exact OpenXcom kneeling bonus: +15%
    acc = jnp.where(kneeling, (acc * 115) // 100, acc)
    # Exact OpenXcom health & wound modifier: max(10, 25*hp/max_hp + 75 - 10*wounds)
    hp_mod = jnp.maximum(10, (25 * hp) // jnp.maximum(max_hp, 1) + 75 - 10 * wounds)
    return (acc * hp_mod) // 100


def get_firing_accuracy_exact(
    firing_stat: jnp.ndarray,
    weapon_mode_acc: jnp.ndarray,
    kneeling: jnp.ndarray,
    hp: jnp.ndarray,
    max_hp: jnp.ndarray,
    body_wounds: jnp.ndarray,
    is_two_handed: jnp.ndarray,
    offhand_occupied: jnp.ndarray,
) -> jnp.ndarray:
    """Exact OpenXcom BattleUnit::getFiringAccuracy + getAccuracyModifier (BattleUnit.cpp:1506-1571):
    - Two-handed penalty: * 80 // 100 when weapon is twoHanded and off-hand is occupied.
    - Accuracy wounds: HEAD + RIGHTARM + LEFTARM (two-handed) or HEAD + RIGHTARM (one-handed).
      Torso and leg wounds do NOT penalize firing accuracy!
    """
    acc = (firing_stat * weapon_mode_acc) // 100
    acc = jnp.where(kneeling, (acc * 115) // 100, acc)
    acc = jnp.where(is_two_handed & offhand_occupied, (acc * 80) // 100, acc)
    w_head = body_wounds[BODYPART_HEAD]
    w_rarm = body_wounds[BODYPART_RIGHTARM]
    w_larm = body_wounds[BODYPART_LEFTARM]
    acc_wounds = w_head + w_rarm + jnp.where(is_two_handed, w_larm, jnp.int32(0))
    hp_mod = jnp.maximum(10, (25 * hp) // jnp.maximum(max_hp, 1) + 75 - 10 * acc_wounds)
    return (acc * hp_mod) // 100


def apply_oxce_range_dropoff(
    eff_acc_pct: jnp.ndarray,
    shooter_pos: jnp.ndarray,
    target_pos: jnp.ndarray,
    mode: jnp.ndarray,
    dropoff: int = 2,
) -> jnp.ndarray:
    """OXCE Projectile.cpp:342-358 & RuleItem.cpp:179, 203-205, 2386-2410 (calculateLimits):
    Subtract `dropoff` (default 2%/tile) for every tile beyond mode upperLimit:
      - MODE_AUTO:  autoRange = 7 tiles
      - MODE_SNAP:  snapRange = 15 tiles
      - MODE_AIMED: aimRange  = 200 tiles
    """
    dist = jnp.sqrt(jnp.maximum(jnp.sum((target_pos - shooter_pos).astype(jnp.float32) ** 2), 0.0))
    upper_lim = jnp.where(
        mode == MODE_AUTO,
        jnp.float32(7.0),
        jnp.where(mode == MODE_SNAP, jnp.float32(15.0), jnp.float32(200.0)),
    )
    loss = jnp.floor(jnp.float32(dropoff) * jnp.maximum(jnp.float32(0.0), dist - upper_lim)).astype(jnp.int32)
    return jnp.maximum(jnp.int32(0), eff_acc_pct - loss)


def compute_hit_side(
    key: jnp.ndarray,
    shooter_pos: jnp.ndarray,
    target_pos: jnp.ndarray,
    target_facing: jnp.ndarray,
) -> jnp.ndarray:
    """Exact OpenXcom directional armor side selection (BattleUnit.cpp#L1118-L1153).

    Computes relative direction from target to shooter, compares with target facing,
    and applies exact 2/3 tie-breaks on 45-degree diagonals.
    """
    dy = shooter_pos[0] - target_pos[0]
    dx = shooter_pos[1] - target_pos[1]
    rel_dir = direction_from_delta(dy, dx)
    rel_idx = (rel_dir - target_facing) % 8
    tie_roll = jax.random.randint(key, (), 0, 3)  # 0, 1 -> primary (2/3); 2 -> secondary (1/3)

    sides = jnp.array([
        SIDE_FRONT,                                                  # 0
        jnp.where(tie_roll < 2, SIDE_FRONT, SIDE_RIGHT),            # 1
        SIDE_RIGHT,                                                  # 2
        jnp.where(tie_roll < 2, SIDE_REAR, SIDE_RIGHT),             # 3
        SIDE_REAR,                                                   # 4
        jnp.where(tie_roll < 2, SIDE_REAR, SIDE_LEFT),              # 5
        SIDE_LEFT,                                                   # 6
        jnp.where(tie_roll < 2, SIDE_FRONT, SIDE_LEFT),             # 7
    ], dtype=jnp.int32)
    return sides[rel_idx]


def compute_hit_side_voxel(
    key: jnp.ndarray,
    rel_y: jnp.ndarray,
    rel_x: jnp.ndarray,
    rel_z: jnp.ndarray,
    target_facing: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Exact OpenXcom 3D voxel directional armor side selection (TileEngine.cpp:3734-3738, BattleUnit.cpp:1833-1874).

    Returns (side_idx, is_under).
    """
    is_under = (rel_x == 0) & (rel_y == 0) & (rel_z <= 0)
    abs_x = jnp.abs(rel_x)
    abs_y = jnp.abs(rel_y)
    rel_dir = jnp.where(
        abs_y > abs_x * jnp.int32(2),
        jnp.int32(8) + jnp.int32(4) * (rel_y > 0).astype(jnp.int32),
        jnp.where(
            abs_x > abs_y * jnp.int32(2),
            jnp.int32(10) + jnp.int32(4) * (rel_x < 0).astype(jnp.int32),
            jnp.where(
                rel_x < 0,
                jnp.where(rel_y > 0, jnp.int32(13), jnp.int32(15)),
                jnp.where(rel_y > 0, jnp.int32(11), jnp.int32(9)),
            ),
        ),
    )
    rel_idx = (rel_dir - target_facing) % jnp.int32(8)
    tie_roll = jax.random.randint(key, (), 0, 3)
    sides = jnp.array([
        SIDE_FRONT,
        jnp.where(tie_roll < 2, SIDE_FRONT, SIDE_RIGHT),
        SIDE_RIGHT,
        jnp.where(tie_roll < 2, SIDE_REAR, SIDE_RIGHT),
        SIDE_REAR,
        jnp.where(tie_roll < 2, SIDE_REAR, SIDE_LEFT),
        SIDE_LEFT,
        jnp.where(tie_roll < 2, SIDE_FRONT, SIDE_LEFT),
    ], dtype=jnp.int32)
    return sides[rel_idx], is_under


def compute_hit_probability(
    eff_acc_pct: jnp.ndarray,
    shooter_pos: jnp.ndarray,
    target_pos: jnp.ndarray,
    target_kneeling: jnp.ndarray,
    in_cover: jnp.ndarray,
) -> jnp.ndarray:
    """FIDELITY1: OXCE Projectile::applyAccuracy success roll / Xilmi brutalScoreFiringMode.
    P(success roll) = accuracy% (range dropoff already applied by the caller). No invented range
    factor / kneel / cover multipliers: geometry (cover, walls, interceptors, stray hits) is resolved
    by the ballistic ray (trace_physical_ballistic_ray) or the LOF + stray-shot trace."""
    return jnp.clip(eff_acc_pct.astype(jnp.float32) / 100.0, 0.0, 1.0)

def trace_direct_lof_blocker(
    terrain: jnp.ndarray,
    unit_grid: jnp.ndarray,
    unit_alive: jnp.ndarray,
    shooter_idx: jnp.ndarray,
    target_idx: jnp.ndarray,
    shooter_pos: jnp.ndarray,
    target_pos: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """OpenXcom ProjectileFlyBState.cpp:191-275 & TileEngine.cpp:1106:
    Trace the direct 20-step ballistic line from shooter_pos to target_pos and return the FIRST
    intervening obstacle strictly between endpoints:
      (has_unit_blocker, blocker_uid, has_wall_blocker, wall_y, wall_x).
    """
    h, w = terrain.shape
    ts = jnp.linspace(0.05, 0.95, 20, dtype=jnp.float32)
    oy = shooter_pos[0].astype(jnp.float32) + 0.5
    ox = shooter_pos[1].astype(jnp.float32) + 0.5
    dy = (target_pos[0] - shooter_pos[0]).astype(jnp.float32)
    dx = (target_pos[1] - shooter_pos[1]).astype(jnp.float32)
    sy = jnp.clip(jnp.floor(oy + ts * dy).astype(jnp.int32), 0, h - 1)
    sx = jnp.clip(jnp.floor(ox + ts * dx).astype(jnp.int32), 0, w - 1)

    not_origin = ~((sy == shooter_pos[0]) & (sx == shooter_pos[1]))
    not_target = ~((sy == target_pos[0]) & (sx == target_pos[1]))
    interior = not_origin & not_target

    t_vals = terrain[sy, sx]
    u_vals = unit_grid[sy, sx].astype(jnp.int32)
    is_wall = interior & ((t_vals == TILE_FULL_WALL) | (t_vals == TILE_DOOR_CLOSED))
    is_unit = (
        interior
        & (u_vals >= 0)
        & (u_vals != shooter_idx)
        & (u_vals != target_idx)
        & unit_alive[jnp.maximum(0, u_vals)]
    )
    any_blk = is_wall | is_unit
    has_any = jnp.any(any_blk)
    first_i = jnp.argmax(any_blk)
    has_unit_blk = has_any & is_unit[first_i]
    blocker_uid = jnp.where(has_unit_blk, u_vals[first_i], target_idx)
    has_wall_blk = has_any & (~has_unit_blk) & is_wall[first_i]
    return has_unit_blk, blocker_uid, has_wall_blk, sy[first_i], sx[first_i]


def trace_direct_lof_with_shoulder(
    terrain: jnp.ndarray,
    unit_grid: jnp.ndarray,
    unit_alive: jnp.ndarray,
    shooter_idx: jnp.ndarray,
    target_idx: jnp.ndarray,
    shooter_pos: jnp.ndarray,
    target_pos: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """OXCE ProjectileFlyBState.cpp:328-341 (oxceEnableOffCentreShooting):
    If centre-to-centre LOF is blocked by a corner wall or bystander, try LEFT and RIGHT
    shoulder offsets (+-0.30 tiles perpendicular to firing vector); if either shoulder has
    unobstructed LOF to target_pos, the shot clears the corner!
    """
    c_u, c_uid, c_w, c_wy, c_wx = trace_direct_lof_blocker(
        terrain, unit_grid, unit_alive, shooter_idx, target_idx, shooter_pos, target_pos
    )
    h, w = terrain.shape
    dy = (target_pos[0] - shooter_pos[0]).astype(jnp.float32)
    dx = (target_pos[1] - shooter_pos[1]).astype(jnp.float32)
    norm = jnp.sqrt(jnp.maximum(dy * dy + dx * dx, 1e-4))
    py = -dx / norm
    px = dy / norm
    ts = jnp.linspace(0.05, 0.95, 20, dtype=jnp.float32)

    def _shoulder_clear(sign: float) -> jnp.ndarray:
        oy = shooter_pos[0].astype(jnp.float32) + 0.5 + sign * 0.30 * py
        ox = shooter_pos[1].astype(jnp.float32) + 0.5 + sign * 0.30 * px
        ty = target_pos[0].astype(jnp.float32) + 0.5
        tx = target_pos[1].astype(jnp.float32) + 0.5
        sy = jnp.clip(jnp.floor(oy + ts * (ty - oy)).astype(jnp.int32), 0, h - 1)
        sx = jnp.clip(jnp.floor(ox + ts * (tx - ox)).astype(jnp.int32), 0, w - 1)
        interior = (~((sy == shooter_pos[0]) & (sx == shooter_pos[1]))) & (~((sy == target_pos[0]) & (sx == target_pos[1])))
        tv = terrain[sy, sx]
        uv = unit_grid[sy, sx].astype(jnp.int32)
        is_w = interior & ((tv == TILE_FULL_WALL) | (tv == TILE_DOOR_CLOSED))
        is_u = interior & (uv >= 0) & (uv != shooter_idx) & (uv != target_idx) & unit_alive[jnp.maximum(0, uv)]
        return ~jnp.any(is_w | is_u)

    sh_ok = _shoulder_clear(-1.0) | _shoulder_clear(1.0)
    use_sh = (c_u | c_w) & sh_ok
    return (
        jnp.where(use_sh, jnp.bool_(False), c_u),
        jnp.where(use_sh, target_idx, c_uid),
        jnp.where(use_sh, jnp.bool_(False), c_w),
        jnp.where(use_sh, target_pos[0], c_wy),
        jnp.where(use_sh, target_pos[1], c_wx),
    )


def _trace_stray_shot(
    key: jnp.ndarray,
    terrain: jnp.ndarray,
    unit_grid: jnp.ndarray,
    unit_alive: jnp.ndarray,
    shooter_idx: jnp.ndarray,
    target_idx: jnp.ndarray,
    shooter_pos: jnp.ndarray,
    target_pos: jnp.ndarray,
    eff_acc_pct: jnp.ndarray,
    edge_code: jnp.ndarray | None = None,
    edge_wn: tuple[jnp.ndarray, jnp.ndarray] | None = None,
):
    """Exact OpenXcom Projectile::applyAccuracy (Projectile.cpp#L371-L398) voxel dispersion raycast.

    When a shot misses target_idx, perturbs the target voxel using OpenXcom's miss-cloud formula
    and traces the extended ray to find the first tile/unit struck (wall/door/cover OR stray enemy/ally!).
    Returns (hit_unit_flag, stray_uid, hit_terr_flag, terr_y, terr_x).
    """
    k_dev, k_jx, k_jy = jax.random.split(key, 3)
    h, w = terrain.shape

    # Voxel centers (OpenXcom tile = 16x16 XY voxels)
    oy = shooter_pos[0] * 16 + 8
    ox = shooter_pos[1] * 16 + 8
    ty = target_pos[0] * 16 + 8
    tx = target_pos[1] * 16 + 8

    x_dist = jnp.abs(ox - tx)
    y_dist = jnp.abs(oy - ty)
    xy_shift = jnp.where((x_dist // 2) <= y_dist, (x_dist // 4) + y_dist, (x_dist + y_dist) // 2)

    # Exact Projectile.cpp#L386-L393 miss-cloud deviation
    raw_dev = jax.random.randint(k_dev, (), 0, 101) - eff_acc_pct
    dev = jnp.where(raw_dev >= 0, raw_dev + 50, raw_dev + 50)  # already missed -> miss cloud (+50)
    dev = jnp.maximum(16, (xy_shift * jnp.maximum(15, dev)) // 200)

    jx = jax.random.randint(k_jx, (), 0, dev + 1) - (dev // 2)
    jy = jax.random.randint(k_jy, (), 0, dev + 1) - (dev // 2)
    # Ensure lateral deflection misses target tile center
    jx = jnp.where((jnp.abs(jx) < 8) & (jnp.abs(jy) < 8), jnp.where(jx >= 0, jnp.int32(12), jnp.int32(-12)), jx)

    p_ty = (ty + jy).astype(jnp.float32)
    p_tx = (tx + jx).astype(jnp.float32)
    dy_v = p_ty - oy.astype(jnp.float32)
    dx_v = p_tx - ox.astype(jnp.float32)

    # Trace 20 steps extending 1.6x past target to map bounds
    ts = jnp.linspace(0.08, 1.60, 20, dtype=jnp.float32)
    vy = oy.astype(jnp.float32) + ts * dy_v
    vx = ox.astype(jnp.float32) + ts * dx_v
    sy = jnp.floor(vy / 16.0).astype(jnp.int32)
    sx = jnp.floor(vx / 16.0).astype(jnp.int32)
    in_b = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
    csy = jnp.clip(sy, 0, h - 1)
    csx = jnp.clip(sx, 0, w - 1)

    not_origin = ~((csy == shooter_pos[0]) & (csx == shooter_pos[1]))
    not_orig_tgt = ~((csy == target_pos[0]) & (csx == target_pos[1]))

    t_vals = terrain[csy, csx]
    u_vals = unit_grid[csy, csx].astype(jnp.int32)
    is_solid_terr = in_b & not_origin & ((t_vals == TILE_FULL_WALL) | (t_vals == TILE_DOOR_CLOSED) | (t_vals == TILE_HALF_COVER))
    is_stray_unit = (
        in_b
        & not_origin
        & not_orig_tgt
        & (u_vals >= 0)
        & (u_vals != shooter_idx)
        & (u_vals != target_idx)
        & unit_alive[jnp.maximum(0, u_vals)]
    )
    any_event = is_solid_terr | is_stray_unit
    has_event = jnp.any(any_event)
    first_idx = jnp.argmax(any_event)

    hit_unit_flag = has_event & is_stray_unit[first_idx]
    stray_uid = jnp.where(hit_unit_flag, u_vals[first_idx], target_idx)
    hit_terr_flag = has_event & (~hit_unit_flag) & is_solid_terr[first_idx]
    terr_y = csy[first_idx]
    terr_x = csx[first_idx]
    if edge_wn is not None or edge_code is not None:
        # enable_edge_walls: the stray bullet stops at the first Stop_LOS edge wall it crosses before any unit/tile
        # event (TileEngine::calculateLine voxel test against the wall part, then TileEngine::hit on that part).
        if edge_wn is not None:
            e_hit, e_t, e_y, e_x, e_slot = _EW.stray_edge_crossing_direct(
                edge_wn[0], edge_wn[1], oy.astype(jnp.float32), ox.astype(jnp.float32), dy_v, dx_v
            )
        else:
            e_hit, e_t, e_y, e_x, e_slot = _EW.stray_edge_crossing(
                edge_code, oy.astype(jnp.float32), ox.astype(jnp.float32), dy_v, dx_v
            )
        t_ev = jnp.where(has_event, ts[first_idx], jnp.float32(1e9))
        e_first = e_hit & (e_t <= t_ev)
        return (hit_unit_flag & (~e_first), stray_uid, hit_terr_flag & (~e_first), terr_y, terr_x,
                e_first, e_y, e_x, e_slot)
    return hit_unit_flag, stray_uid, hit_terr_flag, terr_y, terr_x


def trace_physical_ballistic_ray(
    key: jnp.ndarray,
    terrain: jnp.ndarray,
    unit_grid: jnp.ndarray,
    unit_alive: jnp.ndarray,
    unit_kneeling: jnp.ndarray,
    unit_is_large: jnp.ndarray,
    shooter_idx: jnp.ndarray,
    target_idx: jnp.ndarray,
    shooter_pos: jnp.ndarray,
    target_pos: jnp.ndarray,
    eff_acc_pct: jnp.ndarray,
    is_arcing: jnp.ndarray,
    shooter_kneeling: jnp.ndarray,
    has_high_ground: jnp.ndarray,
    edge_wn=None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """OpenXcom Projectile.cpp:334-415 & OXCE Projectile.cpp:365-453 (applyAccuracy + oxceUniformShootingSpread):
    Cast a true perturbed 3D-voxel ballistic ray (16x16x24 voxels/tile) with circular dispersion:
      - xyShift = floor((min(xDist, yDist)//4 + max(xDist, yDist)) * 0.839)
      - deviation = RNG(0, 100) - eff_acc_pct; (+50 if >=0 else +10); max(1, zShift * dev // 200)
      - Uniform circular XY spread of radius deviation/2 + Z deviation [-dev/8, +dev/8]
      - Physical raycast intersects walls/doors, half-cover (vz <= 12), and unit silhouettes
        (standing h=22 / kneeling h=14, cylinder r=6.5 or full 8.0 for 2x2 large tiles).
    Returns (hit_unit_flag, hit_uid, hit_terr_flag, impact_y, impact_x).
    """
    k_dev, k_rad, k_ang, k_z = jax.random.split(key, 4)
    h, w = terrain.shape

    oy = shooter_pos[0].astype(jnp.float32) * 16.0 + 8.0
    ox = shooter_pos[1].astype(jnp.float32) * 16.0 + 8.0
    oz = jnp.where(shooter_kneeling, jnp.float32(10.0), jnp.float32(14.0)) + jnp.where(has_high_ground, jnp.float32(6.0), jnp.float32(0.0))

    ty = target_pos[0].astype(jnp.float32) * 16.0 + 8.0
    tx = target_pos[1].astype(jnp.float32) * 16.0 + 8.0
    tz = jnp.where(unit_kneeling[target_idx], jnp.float32(7.0), jnp.float32(11.0))

    x_dist = jnp.abs(ox - tx)
    y_dist = jnp.abs(oy - ty)
    z_dist = jnp.abs(oz - tz)
    # OXCE Projectile.cpp:365-373: uniform shooting spread xyShift
    xy_shift = (jnp.minimum(x_dist, y_dist) * 0.25 + jnp.maximum(x_dist, y_dist)) * 0.839
    z_shift = jnp.where(xy_shift <= z_dist, xy_shift * 0.5 + z_dist, xy_shift + z_dist * 0.5)

    # Projectile.cpp:414-421: hit cloud (+10) vs miss cloud (+50)
    raw_dev = jax.random.randint(k_dev, (), 0, 101).astype(jnp.float32) - eff_acc_pct.astype(jnp.float32)
    dev_adj = jnp.where(raw_dev >= 0.0, raw_dev + 50.0, raw_dev + 10.0)
    deviation = jnp.maximum(jnp.float32(1.0), (z_shift * dev_adj) / 200.0)

    # OXCE Projectile.cpp:423-453: uniform circular XY dispersion (polar disc sampling)
    r_disc = (deviation * 0.5) * jnp.sqrt(jax.random.uniform(k_rad, (), minval=0.0, maxval=1.0))
    theta = jax.random.uniform(k_ang, (), minval=0.0, maxval=2.0 * jnp.pi)
    jx = r_disc * jnp.cos(theta)
    jy = r_disc * jnp.sin(theta)
    jz = jax.random.uniform(k_z, (), minval=-0.125, maxval=0.125) * deviation

    dy_v = (ty + jy) - oy
    dx_v = (tx + jx) - ox
    dz_v = (tz + jz) - oz

    # Extend ray 1.5x past target (28 voxel steps)
    ts = jnp.linspace(0.05, 1.50, 28, dtype=jnp.float32)
    vy = oy + ts * dy_v
    vx = ox + ts * dx_v
    vz = oz + ts * dz_v

    sy = jnp.floor(vy / 16.0).astype(jnp.int32)
    sx = jnp.floor(vx / 16.0).astype(jnp.int32)
    in_b = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
    csy = jnp.clip(sy, 0, h - 1)
    csx = jnp.clip(sx, 0, w - 1)
    not_origin = ~((csy == shooter_pos[0]) & (csx == shooter_pos[1]))

    ly = vy - csy.astype(jnp.float32) * 16.0
    lx = vx - csx.astype(jnp.float32) * 16.0
    dist_center = jnp.sqrt((ly - 8.0) ** 2 + (lx - 8.0) ** 2)

    t_vals = terrain[csy, csx]
    u_vals = unit_grid[csy, csx].astype(jnp.int32)
    u_safe = jnp.maximum(0, u_vals)

    is_wall = in_b & not_origin & ((t_vals == TILE_FULL_WALL) | (t_vals == TILE_DOOR_CLOSED))
    is_cover_hit = in_b & not_origin & (t_vals == TILE_HALF_COVER) & (vz <= 12.0) & (~is_arcing) & (~has_high_ground)
    is_ground_hit = in_b & not_origin & (vz < 0.0)

    u_h = jnp.where(unit_kneeling[u_safe], jnp.float32(14.0), jnp.float32(22.0))
    u_r = jnp.where(unit_is_large[u_safe], jnp.float32(8.0), jnp.float32(6.5))
    is_unit_hit = (
        in_b
        & not_origin
        & (u_vals >= 0)
        & (u_vals != shooter_idx)
        & unit_alive[u_safe]
        & (~(is_arcing & (u_vals != target_idx)))
        & (vz >= 0.0)
        & (vz <= u_h)
        & (dist_center <= u_r)
    )
    is_terr_hit = is_wall | is_cover_hit
    any_ev = is_unit_hit | is_terr_hit | is_ground_hit
    has_ev = jnp.any(any_ev)
    first_i = jnp.argmax(any_ev)

    hit_u = has_ev & is_unit_hit[first_i]
    hit_uid = jnp.where(hit_u, u_vals[first_i], target_idx)
    hit_t = has_ev & (~hit_u) & is_terr_hit[first_i]
    imp_y = jnp.where(has_ev, csy[first_i], target_pos[0])
    imp_x = jnp.where(has_ev, csx[first_i], target_pos[1])
    if edge_wn is not None:
        # enable_edge_walls: LOFT-lite test of the crossed W/N wall parts at the bullet height (walls, doors, the
        # solid lower layers of windows and fences stop the bullet before any later unit/tile event).
        e_sy = jnp.concatenate([shooter_pos[0:1].astype(jnp.int32), sy])
        e_sx = jnp.concatenate([shooter_pos[1:2].astype(jnp.int32), sx])
        e_vz = jnp.concatenate([oz[None], vz])
        e_valid = (e_sy >= 0) & (e_sy < h) & (e_sx >= 0) & (e_sx < w)
        e_hit, e_k, e_y, e_x, e_slot = _EW.ballistic_edge_crossing(edge_wn[0], edge_wn[1], e_sy, e_sx, e_vz, e_valid)
        e_first = e_hit & ((~has_ev) | (e_k <= first_i))
        return (hit_u & (~e_first), hit_uid, hit_t & (~e_first), imp_y, imp_x, e_first, e_y, e_x, e_slot)
    return hit_u, hit_uid, hit_t, imp_y, imp_x


def validate_arcing_shot(terrain: jnp.ndarray, origin: jnp.ndarray, target: jnp.ndarray) -> jnp.ndarray:
    """OpenXcom TileEngine.cpp:2989-3067 (validateThrow) for an arcingShot weapon (action.type != BA_THROW):
    - curvature from a fixed strength 70 / weight 10 (TileEngine.cpp:2999-3001), and NO throw-range limit
      (ProjectileFlyBState.cpp:660-666 validThrowRange returns true for non-throws);
    - single-floor projection of calculateParabola: the arc clears units and low cover (TILE_HALF_COVER) but a full
      wall or closed door strictly between origin and target, or a solid target tile, leaves no valid curve
      (V_OUTOFBOUNDS -> STR_NO_LINE_OF_FIRE, ProjectileFlyBState.cpp:367-380). Same tile sampling as validate_throw_arc.
    """
    h, w = terrain.shape
    ty = jnp.clip(target[0], 0, h - 1)
    tx = jnp.clip(target[1], 0, w - 1)
    tgt_t = terrain[ty, tx]
    tgt_ok = (tgt_t != TILE_FULL_WALL) & (tgt_t != TILE_DOOR_CLOSED)
    from jaxcom.mechanics import ray_tables1d as _RT
    if _RT.ray_tables_enabled():
        sy = _RT.arc15_samples(h, origin[0], ty)
        sx = _RT.arc15_samples(w, origin[1], tx)
    else:
        ts = jnp.arange(1, 16, dtype=jnp.float32) / 16.0
        sy = jnp.clip(jnp.round(origin[0].astype(jnp.float32) + ts * (ty - origin[0]).astype(jnp.float32)).astype(jnp.int32), 0, h - 1)
        sx = jnp.clip(jnp.round(origin[1].astype(jnp.float32) + ts * (tx - origin[1]).astype(jnp.float32)).astype(jnp.int32), 0, w - 1)
    is_inter = ~(((sy == origin[0]) & (sx == origin[1])) | ((sy == ty) & (sx == tx)))
    t_samp = terrain[sy, sx]
    blocked = jnp.any(is_inter & ((t_samp == TILE_FULL_WALL) | (t_samp == TILE_DOOR_CLOSED)))
    return tgt_ok & (~blocked)


def resolve_arcing_shot(
    key: jnp.ndarray,
    terrain: jnp.ndarray,
    unit_grid: jnp.ndarray,
    unit_alive: jnp.ndarray,
    unit_kneeling: jnp.ndarray,
    unit_is_large: jnp.ndarray,
    shooter_idx: jnp.ndarray,
    target_idx: jnp.ndarray,
    shooter_pos: jnp.ndarray,
    target_pos: jnp.ndarray,
    eff_acc_pct: jnp.ndarray,
    shooter_kneeling: jnp.ndarray,
):
    """OpenXcom Projectile.cpp:216-322 (calculateThrow, non-BA_THROW branch) + Projectile.cpp:334-415 (applyAccuracy with
    keepRange=true, extendLine=false): the arcing spit is aimed at the target unit's centre voxel (z += height/2 + 1),
    the landing voxel is shifted by the vanilla deviation cloud but NOT extended past the target (keepRange), and the
    parabola (TileEngine::calculateParabola) passes over every intervening unit and low cover. It hits the unit whose
    silhouette contains the landing point (same r=6.5 / 8.0 cylinder as trace_physical_ballistic_ray), else the floor.
    Returns (arc_ok, hit_unit, hit_uid, land_y, land_x).
    """
    k_dev, k_x, k_y = jax.random.split(key, 3)
    h, w = terrain.shape
    arc_ok = validate_arcing_shot(terrain, shooter_pos, target_pos)
    ox = shooter_pos[1].astype(jnp.int32) * 16 + 8
    oy = shooter_pos[0].astype(jnp.int32) * 16 + 8
    oz = jnp.where(shooter_kneeling, jnp.int32(10), jnp.int32(14))
    tx = target_pos[1].astype(jnp.int32) * 16 + 8
    ty = target_pos[0].astype(jnp.int32) * 16 + 8
    t_h = jnp.where(unit_kneeling[target_idx], jnp.int32(14), jnp.int32(22))
    tz = t_h // 2 + 1 + 1  # Projectile.cpp:224,246: 1 - terrainLevel(0) + height/2 + 1
    x_dist = jnp.abs(ox - tx)
    y_dist = jnp.abs(oy - ty)
    z_dist = jnp.abs(oz - tz)
    # Projectile.cpp:372-381 ("it's The Commandment")
    xy_shift = jnp.where(x_dist // 2 <= y_dist, x_dist // 4 + y_dist, (x_dist + y_dist) // 2)
    z_shift = jnp.where(xy_shift <= z_dist, xy_shift // 2 + z_dist, xy_shift + z_dist // 2)
    dev = jax.random.randint(k_dev, (), 0, 101) - eff_acc_pct.astype(jnp.int32)
    dev = jnp.where(dev >= 0, dev + 50, dev + 10)
    dev = jnp.maximum(1, (z_shift * dev) // 200)
    lx = tx + jax.random.randint(k_x, (), 0, dev + 1) - dev // 2
    ly = ty + jax.random.randint(k_y, (), 0, dev + 1) - dev // 2
    in_map = (lx >= 0) & (ly >= 0) & (lx < w * 16) & (ly < h * 16)
    cx = jnp.clip(lx // 16, 0, w - 1)
    cy = jnp.clip(ly // 16, 0, h - 1)
    u = unit_grid[cy, cx].astype(jnp.int32)
    u_safe = jnp.maximum(0, u)
    fx = (lx - (cx * 16 + 8)).astype(jnp.float32)
    fy = (ly - (cy * 16 + 8)).astype(jnp.float32)
    r = jnp.where(unit_is_large[u_safe], jnp.float32(8.0), jnp.float32(6.5))
    hit_u = arc_ok & in_map & (u >= 0) & (u != shooter_idx) & unit_alive[u_safe] & (jnp.sqrt(fx * fx + fy * fy) <= r)
    hit_uid = jnp.where(hit_u, u_safe, target_idx)
    return arc_ok, hit_u, hit_uid, cy, cx


def clear_blasted_ground_items(
    state: EnvState,
    params: EnvParams,
    dest_item_mask: jnp.ndarray,
    eff_power_map: jnp.ndarray | None = None,
) -> EnvState:
    """OpenXcom TileEngine.cpp:1346-1356 (explode):
    HE blasts destroy ground items whose item armor < eff_power.
    Under enable_exact_zombify_psi_and_blast with eff_power_map:
      - Electro-Flare armor=8 (items.rul:585), Grenade/Prox armor=20, Weapon armor=30 (Blaster=40).
    Zero overhead when enable_exact_throw_facing_and_blast_cleanup=False.
    """
    if not (params.enable_exact_throw_facing_and_blast_cleanup or params.enable_exact_zombify_psi_and_blast):
        return state
    if params.enable_exact_zombify_psi_and_blast and eff_power_map is not None:
        dest_flare = eff_power_map > jnp.float32(8.0)

        def _do_clear_exact(s: EnvState) -> EnvState:
            dest_gren = eff_power_map > jnp.float32(20.0)
            kw = dict(
                prox_mine=jnp.where(dest_gren, jnp.int8(-1), s.prox_mine),
                ground_grenade_timer=jnp.where(dest_gren, jnp.int8(-1), s.ground_grenade_timer),
                ground_grenade_owner=jnp.where(dest_gren, jnp.int8(-1), s.ground_grenade_owner),
                light_map=jnp.where(dest_flare, jnp.int16(0), s.light_map),
            )
            if s.ground_weapon_id is not None and s.ground_weapon_ammo is not None:
                from jaxcom.rules import WEAPON_BLASTER_LAUNCHER
                wpn_arm = jnp.where(s.ground_weapon_id == jnp.int8(WEAPON_BLASTER_LAUNCHER), jnp.float32(40.0), jnp.float32(30.0))
                dest_wpn = (s.ground_weapon_id >= 0) & (eff_power_map > wpn_arm)
                kw["ground_weapon_id"] = jnp.where(dest_wpn, jnp.int8(-1), s.ground_weapon_id)
                kw["ground_weapon_ammo"] = jnp.where(dest_wpn, jnp.int16(0), s.ground_weapon_ammo)
            return s.replace(**kw)

        if _GATE_RARE_POST():
            has_item = (
                (state.light_map != 0)
                | (state.prox_mine != -1)
                | (state.ground_grenade_timer != -1)
                | (state.ground_grenade_owner != -1)
            )
            if state.ground_weapon_id is not None and state.ground_weapon_ammo is not None:
                has_item = has_item | (state.ground_weapon_id >= 0)
            return gwhen(jnp.any(dest_flare & has_item), _do_clear_exact, state)
        return _do_clear_exact(state)

    def _do_clear_mask(s: EnvState) -> EnvState:
        return s.replace(
            prox_mine=jnp.where(dest_item_mask, jnp.int8(-1), s.prox_mine),
            ground_grenade_timer=jnp.where(dest_item_mask, jnp.int8(-1), s.ground_grenade_timer),
            ground_grenade_owner=jnp.where(dest_item_mask, jnp.int8(-1), s.ground_grenade_owner),
            light_map=jnp.where(dest_item_mask, jnp.int16(0), s.light_map),
        )

    if _GATE_RARE_POST():
        has_item = (
            (state.light_map != 0)
            | (state.prox_mine != -1)
            | (state.ground_grenade_timer != -1)
            | (state.ground_grenade_owner != -1)
        )
        return gwhen(jnp.any(dest_item_mask & has_item), _do_clear_mask, state)
    return _do_clear_mask(state)


def apply_civilian_kill_morale(
    unit_morale: jnp.ndarray,
    unit_alive: jnp.ndarray,
    unit_orig_team: jnp.ndarray,
    unit_team: jnp.ndarray,
    unit_bravery: jnp.ndarray,
    unit_is_large: jnp.ndarray,
    params: EnvParams,
    killer_team: jnp.ndarray,
    n_civ_killed: jnp.ndarray,
    killer_idx: jnp.ndarray | None = None,
    unit_rank: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """OpenXcom BattlescapeGame.cpp:689-699 (checkForCasualties):
    When enable_exact_throw_facing_and_blast_cleanup=True and killer_idx is known:
      - Only the murderer's morale changes: Team 0 loses (1000 // leader_mod) per civilian,
        Team 1 alien gains +10 per civilian (honoring BattleUnit::isFearable: bravery < 110 & ~is_large).
    When False: preserves prior squad-wide -10 / +10 morale shift.
    """
    if not params.enable_exact_civilians:
        return unit_morale
    n_u = unit_alive.shape[0]
    fearable = (~unit_is_large) & (unit_bravery < 110)
    if params.enable_exact_throw_facing_and_blast_cleanup and killer_idx is not None:
        leader_mod = (
            get_xcom_leader_morale_mod(unit_alive, unit_orig_team, unit_rank)
            if (params.enable_officer_morale_and_full_panic and unit_rank is not None)
            else jnp.int32(100)
        )
        t0_pen = -(jnp.int32(1000) // jnp.maximum(jnp.int32(100), leader_mod)) * n_civ_killed
        delta = jnp.where(killer_team == 0, t0_pen, jnp.int32(10) * n_civ_killed)
        k_mask = (
            jnp.asarray(params.enable_morale, dtype=jnp.bool_)
            & (n_civ_killed > 0)
            & unit_alive
            & fearable
            & (jnp.arange(n_u, dtype=jnp.int32) == killer_idx)
        )
        return jnp.where(k_mask, jnp.clip(unit_morale + delta, 0, 100), unit_morale)
    delta = jnp.where(killer_team == 0, -jnp.int32(10) * n_civ_killed, jnp.int32(10) * n_civ_killed)
    sq_mask = (
        jnp.asarray(params.enable_morale, dtype=jnp.bool_)
        & (n_civ_killed > 0)
        & unit_alive
        & fearable
        & (unit_team == killer_team)
    )
    return jnp.where(sq_mask, jnp.clip(unit_morale + delta, 0, 100), unit_morale)


def trigger_chained_terrain_explosion_at(
    state: EnvState,
    params: EnvParams,
    cy: jnp.ndarray,
    cx: jnp.ndarray,
    any_trig: jnp.ndarray,
) -> EnvState:
    """OpenXcom TileEngine.cpp:1612-1622 (checkForTerrainExplosions) & ExplosionBState.cpp:253-312:
    Trigger a secondary HE explosion (radius 3.1, falloff 0.25 -> strictly 0 outside 7x7 window) at `(cy, cx)`
    when `any_trig` is True. Bit-exact 7x7 window evaluator (avoids full-map & 27x27+fallback gcond bloat)."""
    if (not params.enable_exact_terrain_armor) or (state.explosive_terrain is None):
        return state

    def _do_chain(st: EnvState) -> EnvState:
        h, w = st.terrain.shape
        chain_pow = st.explosive_terrain[cy, cx].astype(jnp.float32)
        new_exp_t = set_at(st.explosive_terrain, (cy, cx), jnp.uint8(0))
        rng, k_u, k_cs, k_bw = jax.random.split(st.rng, 4)
        center = jnp.array([cy, cx], dtype=jnp.int32)
        n_u = st.unit_alive.shape[0]
        ys = jnp.arange(h, dtype=jnp.int32)[:, None]
        xs = jnp.arange(w, dtype=jnp.int32)[None, :]
        d_grid = jnp.sqrt(((ys - cy) ** 2 + (xs - cx) ** 2).astype(jnp.float32))
        # falloff_rate=0.25 -> 1.0 - 0.25 * d <= 0.0 for all d >= 4.0, so p_map is identically 0 outside 7x7!
        off = jnp.arange(-3, 4, dtype=jnp.int32)
        wy = cy + off[:, None] + 0 * off[None, :]
        wx = cx + off[None, :] + 0 * off[:, None]
        ok7 = (wy >= 0) & (wy < h) & (wx >= 0) & (wx < w)
        cy7 = jnp.clip(wy, 0, h - 1)
        cx7 = jnp.clip(wx, 0, w - 1)
        d7 = jnp.sqrt(((cy7 - cy) ** 2 + (cx7 - cx) ** 2).astype(jnp.float32))
        base7 = chain_pow * jnp.maximum(jnp.float32(0.0), jnp.float32(1.0) - jnp.float32(0.25) * d7)
        if params.enable_wall_blast_block:
            ts = jnp.arange(1, 9, dtype=jnp.float32)[:, None, None] / 9.0
            cy_f = cy.astype(jnp.float32)
            cx_f = cx.astype(jnp.float32)
            sy7 = jnp.clip(jnp.round(cy_f + ts * (cy7[None, :, :].astype(jnp.float32) - cy_f)).astype(jnp.int32), 0, h - 1)
            sx7 = jnp.clip(jnp.round(cx_f + ts * (cx7[None, :, :].astype(jnp.float32) - cx_f)).astype(jnp.int32), 0, w - 1)
            is_inter7 = ~(((sy7 == cy) & (sx7 == cx)) | ((sy7 == cy7[None, :, :]) & (sx7 == cx7[None, :, :])))
            t_samp7 = st.terrain[sy7, sx7]
            hit_w7 = jnp.any(is_inter7 & ((t_samp7 == TILE_FULL_WALL) | (t_samp7 == TILE_DOOR_CLOSED)), axis=0)
            hit_c7 = jnp.any(is_inter7 & (t_samp7 == TILE_HALF_COVER), axis=0)
            pen_t7 = jnp.where(hit_w7, jnp.float32(90.0), jnp.where(hit_c7, jnp.float32(20.0), jnp.float32(0.0)))
            p7 = jnp.maximum(jnp.float32(0.0), base7 - pen_t7)
        else:
            p7 = base7
        if params.enable_edge_walls and st.edge_w is not None:
            # chained terrain explosion: edge parts shield & get detonated (exact 7x7 window, no fallback gcond!)
            pen_e7 = _EW._edge_pen_at(_EW.side_he(st.edge_w, st.edge_n), center, cy7, cx7)
            p7 = jnp.maximum(jnp.float32(0.0), p7 - pen_e7)
        p_map = place_window_2d(h, w, p7, cy, cx, 3)
        if params.enable_edge_walls and st.edge_w is not None:
            ew_ch, en_ch, _ = _EW.detonate_edges(st.edge_w, st.edge_n, jnp.where(d_grid <= 3.1, p_map, jnp.float32(0.0)))
            st = st.replace(edge_w=ew_ch, edge_n=en_ch)
        he_dm = get_damage_modifier(params, st.unit_armor_id, jnp.int32(DT_HE)) if params.enable_exact_damage_types else jnp.ones((n_u,), dtype=jnp.float32)
        under_arm_c = (
            st.unit_under_armor
            if (params.enable_under_armor and st.unit_under_armor is not None)
            else params.rules.armor_under[st.unit_armor_id]
        )
        if params.enable_large_unit_footprint:
            offs = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32)
            tp4 = jnp.clip(st.unit_pos[:, None, :] + offs[None, :, :], 0, jnp.array([h - 1, w - 1], dtype=jnp.int32))
            ud4 = jnp.sqrt(jnp.sum((tp4 - center[None, None, :]) ** 2, axis=-1).astype(jnp.float32))
            ta4 = jnp.array([True, False, False, False], dtype=jnp.bool_)[None, :] | st.unit_is_large[:, None]
            ep4 = p_map[tp4[:, :, 0], tp4[:, :, 1]]
            in4 = st.unit_alive[:, None] & ta4 & (ud4 <= 3.1) & (ep4 > 0.0)
            rd4 = jnp.floor(ep4 * jax.random.uniform(k_u, (n_u, 4), minval=0.5, maxval=1.5) * he_dm[:, None]).astype(jnp.int32)
            if params.enable_under_armor:
                gz4 = (jnp.abs(tp4[:, :, 0] - cy) < 2) & (jnp.abs(tp4[:, :, 1] - cx) < 2)
                arm4 = jnp.where(gz4, under_arm_c[:, None], st.unit_armor[:, 1:2])
            else:
                arm4 = st.unit_armor[:, 1:2]
            net_d = jnp.sum(jnp.where(in4, jnp.maximum(0, rd4 - arm4), jnp.int32(0)), axis=-1)
            in_b = jnp.any(in4, axis=-1)
            eff_pu = jnp.max(jnp.where(ta4, ep4, jnp.float32(0.0)), axis=-1)
        else:
            u_dist = jnp.sqrt(jnp.sum((st.unit_pos - center[None, :]) ** 2, axis=-1).astype(jnp.float32))
            eff_pu = p_map[st.unit_pos[:, 0], st.unit_pos[:, 1]]
            in_b = st.unit_alive & (u_dist <= 3.1) & (eff_pu > 0.0)
            raw_d = jnp.floor(eff_pu * jax.random.uniform(k_u, (n_u,), minval=0.5, maxval=1.5) * he_dm).astype(jnp.int32)
            if params.enable_under_armor:
                gz_c = (jnp.abs(st.unit_pos[:, 0] - cy) < 2) & (jnp.abs(st.unit_pos[:, 1] - cx) < 2)
                arm = jnp.where(gz_c, under_arm_c, st.unit_armor[:, 1])
            else:
                arm = st.unit_armor[:, 1]
            net_d = jnp.where(in_b, jnp.maximum(0, raw_d - arm), jnp.int32(0))
        new_hp = jnp.maximum(0, st.unit_hp - net_d)
        # BattleUnit.cpp:1198-1202 collateral stun & armor wear
        smod_c = get_damage_modifier(params, st.unit_armor_id, jnp.int32(DT_STUN)) if params.enable_exact_damage_types else (~st.unit_is_large).astype(jnp.float32)
        max_cs_c = jnp.maximum(jnp.int32(0), net_d // 4)
        st_add_c = jnp.where(
            in_b & (net_d > 0) & (smod_c > 0.0),
            jnp.floor(jax.random.uniform(k_cs, (n_u,)) * (max_cs_c + 1).astype(jnp.float32)).astype(jnp.int32),
            jnp.int32(0),
        )
        new_stun = st.unit_stun + st_add_c
        ko_c = in_b & (new_hp > 0) & (new_stun >= new_hp)
        if params.enable_exact_unconscious:
            nc_c = st.unit_is_large | (st.unit_species == SPECIES_ZOMBIE)
            new_hp = jnp.where(ko_c & nc_c, jnp.int32(0), new_hp)
            ko_c = ko_c & (~nc_c)
        lethal_c = in_b & (new_hp <= 0)
        killed = lethal_c | ko_c
        new_alive = st.unit_alive & (~killed)
        new_unconc = jnp.where(
            jnp.asarray(params.enable_unconscious_wakeup, dtype=jnp.bool_) & ko_c,
            jnp.bool_(True),
            jnp.where(lethal_c, jnp.bool_(False), st.unit_unconscious),
        )
        if params.enable_exact_unconscious:
            carried_c = get_carried_body_mask(st, params)
            unc_kc = st.unit_unconscious & (~st.unit_alive) & (~carried_c) & (eff_pu > 20.0)
            new_hp = jnp.where(unc_kc, jnp.int32(0), new_hp)
            new_unconc = new_unconc & (~unc_kc)
        new_uarm_c = st.unit_under_armor
        new_sarm_c = st.unit_armor
        if params.enable_under_armor:
            wear_c = jnp.where(in_b, core_armor_wear(net_d, params), jnp.int32(0))
            gz_cu = (jnp.abs(st.unit_pos[:, 0] - cy) < 2) & (jnp.abs(st.unit_pos[:, 1] - cx) < 2)
            if new_uarm_c is not None:
                new_uarm_c = jnp.maximum(0, new_uarm_c - jnp.where(gz_cu, wear_c, jnp.int32(0)))
            new_sarm_c = set_col_at(new_sarm_c, 1, jnp.maximum(0, new_sarm_c[:, 1] - jnp.where(~gz_cu, wear_c, jnp.int32(0))))
        if params.enable_large_unit_footprint:
            new_grid = clear_grid_footprint(st.unit_grid, st.unit_pos, st.unit_is_large, killed)
        else:
            new_grid = clear_grid_at(st.unit_grid, st.unit_pos, killed)
        t_eff = p_map
        t_dest = ((st.terrain == TILE_FULL_WALL) | (st.terrain == TILE_HALF_COVER) | (st.terrain == TILE_DOOR_CLOSED)) & (d_grid <= 3.1) & (t_eff >= 2.0 * st.terrain_hp.astype(jnp.float32))
        new_terr = jnp.where(t_dest, jnp.where(st.terrain == TILE_FULL_WALL, jnp.uint8(TILE_HALF_COVER), jnp.uint8(TILE_OPEN)), st.terrain)
        new_thp = jnp.where(t_dest, jnp.where(st.terrain == TILE_FULL_WALL, jnp.int16(25), jnp.int16(0)), st.terrain_hp)
        new_smoke = jnp.minimum(15, st.smoke.astype(jnp.int32) + jnp.where(d_grid <= 2.1, jnp.int32(6), jnp.int32(0))).astype(jnp.uint8)
        new_fire = jnp.where(params.enable_fire & (d_grid <= 1.5) & (new_terr != TILE_FULL_WALL), jnp.maximum(st.fire, jnp.uint8(3)), st.fire)
        civ_dc = jnp.sqrt(jnp.sum((st.civ_pos - center[None, :]) ** 2, axis=-1).astype(jnp.float32))
        civ_kc = jnp.asarray(params.enable_civilians, dtype=jnp.bool_) & st.civ_alive & (civ_dc <= 3.1) & (p_map[st.civ_pos[:, 0], st.civ_pos[:, 1]] > 0.0)
        new_civ_c = st.civ_alive & (~civ_kc)
        st_o = st.replace(
            rng=rng,
            terrain=new_terr,
            terrain_hp=new_thp,
            smoke=new_smoke,
            fire=new_fire,
            explosive_terrain=new_exp_t,
            unit_grid=new_grid,
            unit_alive=new_alive,
            unit_unconscious=new_unconc,
            unit_hp=new_hp,
            unit_stun=new_stun,
            unit_armor=new_sarm_c,
            unit_got_hit=st.unit_got_hit | (net_d > 0),
            unit_damaged_this_turn=st.unit_damaged_this_turn | (net_d > 0),
            civ_alive=new_civ_c,
        )
        if params.enable_under_armor and new_uarm_c is not None:
            st_o = st_o.replace(unit_under_armor=new_uarm_c)
        st_o = apply_blast_wounds_and_morale(k_bw, st_o, params, net_d, in_b, new_alive)
        if params.enable_exact_morale_panic or params.enable_officer_morale_and_full_panic:
            cas_ch = lethal_c if params.enable_exact_throw_facing_and_blast_cleanup else killed
            st_o = st_o.replace(
                unit_morale=apply_casualty_morale(
                    st_o.unit_morale, st.unit_alive, st.unit_orig_team, st.unit_team,
                    st.unit_bravery, st.unit_is_large, params, cas_ch, killer_idx=None, unit_rank=st.unit_rank,
                )
            )
        dest_it_c = (d_grid <= 3.1) & (p_map > 20.0)
        if params.enable_exact_unconscious and params.enable_ground_loot and st.ground_weapon_id is not None and st.ground_weapon_ammo is not None:
            st_o = st_o.replace(
                ground_weapon_id=jnp.where(dest_it_c, jnp.int8(-1), st.ground_weapon_id),
                ground_weapon_ammo=jnp.where(dest_it_c, jnp.int16(0), st.ground_weapon_ammo),
            )
        st_o = clear_blasted_ground_items(st_o, params, dest_it_c)
        if params.enable_terrain_tu_costs and st.terrain_tu_cost is not None:
            rub_c = t_dest & ((st.terrain == TILE_FULL_WALL) | (st.terrain == TILE_HALF_COVER))
            st_o = st_o.replace(terrain_tu_cost=jnp.where(rub_c, jnp.maximum(st.terrain_tu_cost, jnp.uint8(6)), st.terrain_tu_cost))
        if params.enable_static_lamps_and_oxce_hand_detonation and st_o.static_light_map is not None:
            st_o = st_o.replace(static_light_map=jnp.where(t_dest, jnp.uint8(0), st_o.static_light_map))
        if params.enable_exact_zombification:
            st_o = hatch_dead_zombies(st_o, params, lethal_c)
        return st_o

    return compact_gwhen(any_trig, _do_chain, state)


def trigger_chained_terrain_explosions(
    state: EnvState,
    params: EnvParams,
    destroyed_mask: jnp.ndarray,
    act=True,
) -> EnvState:
    """OpenXcom TileEngine.cpp:1612-1622 (checkForTerrainExplosions) & ExplosionBState.cpp:253-312:
    When an explosive terrain tile (e.g. UFO Power Source, explosive_terrain[y, x] > 0) is destroyed,
    trigger a secondary HE explosion (radius 3.1, power=explosive_terrain[y,x]) centered at that tile.
    Zero overhead when enable_exact_terrain_armor=False or state.explosive_terrain is None.
    """
    if (not params.enable_exact_terrain_armor) or (state.explosive_terrain is None):
        return state
    trig = destroyed_mask & (state.explosive_terrain > 0)
    any_trig = jnp.asarray(act, dtype=jnp.bool_) & jnp.any(trig)
    w = state.terrain.shape[1]
    flat_idx = jnp.argmax(trig.reshape(-1))
    cy = flat_idx // w
    cx = flat_idx % w
    return trigger_chained_terrain_explosion_at(state, params, cy, cx, any_trig)


def apply_core_casualty_morale(
    unit_morale: jnp.ndarray,
    unit_alive: jnp.ndarray,
    unit_team: jnp.ndarray,
    unit_pos: jnp.ndarray,
    core_unit_vis_bits: jnp.ndarray | None,
    killed_mask: jnp.ndarray,
    killer_team: jnp.ndarray,
    map_w: int,
) -> jnp.ndarray:
    """JaxCom-Core simple casualty morale update (vectorized, zero loops, NO berserk/flee/psi).

    For every newly killed unit k in killed_mask (bool (2N,)):
      - Surviving allies (same team) lose -10 morale, plus an extra -10 (-20 total) if
        within 8 tiles (d^2 <= 64) OR if they currently see the dead ally's tile.
      - Surviving enemies (killer_team != dead_team) gain +5 morale.
    """
    from jaxcom.core_config import (
        CORE_MORALE_ALLY_DEATH_BASE,
        CORE_MORALE_ALLY_DEATH_NEAR,
        CORE_MORALE_KILL_BOOST,
    )

    surv = unit_alive & (~killed_mask)
    same_team = unit_team[:, None] == unit_team[None, :]  # (U, U): [u, k]
    dy = unit_pos[:, None, 0] - unit_pos[None, :, 0]
    dx = unit_pos[:, None, 1] - unit_pos[None, :, 1]
    near = (dy * dy + dx * dx) <= jnp.int32(64)
    if core_unit_vis_bits is not None:
        k_flat = unit_pos[:, 0] * jnp.int32(map_w) + unit_pos[:, 1]
        k_word = k_flat >> jnp.int32(5)
        k_bit = (k_flat & jnp.int32(31)).astype(jnp.uint32)
        sees_k = ((core_unit_vis_bits[:, k_word] >> k_bit[None, :]) & jnp.uint32(1)) != jnp.uint32(0)
        near = near | sees_k
    ally_drop_uk = jnp.where(
        killed_mask[None, :] & same_team,
        jnp.int32(CORE_MORALE_ALLY_DEATH_BASE) + jnp.where(near, jnp.int32(CORE_MORALE_ALLY_DEATH_NEAR), jnp.int32(0)),
        jnp.int32(0),
    )
    enemy_boost_uk = jnp.where(
        killed_mask[None, :] & (~same_team) & (unit_team[:, None] == killer_team),
        jnp.int32(CORE_MORALE_KILL_BOOST),
        jnp.int32(0),
    )
    delta = jnp.sum(enemy_boost_uk - ally_drop_uk, axis=1)
    updated = jnp.clip(unit_morale.astype(jnp.int32) + delta, jnp.int32(0), jnp.int32(100))
    return jnp.where(surv, updated, unit_morale.astype(jnp.int32)).astype(unit_morale.dtype)


def resolve_single_bullet(
    state: EnvState,
    params: EnvParams,
    shooter_idx: jnp.ndarray,
    target_idx: jnp.ndarray,
    eff_acc_pct: jnp.ndarray,
    weapon_power: jnp.ndarray,
    is_reaction: jnp.ndarray,
    active_bullet: jnp.ndarray,
    aim_vox: jnp.ndarray | None = None,
    use_cpp_ray: jnp.ndarray | None = None,
) -> tuple[EnvState, jnp.ndarray, jnp.ndarray]:
    """Resolve one bullet fired from shooter_idx at target_idx (with optional Stage 3 stray-shot raycast).

    Returns (new_state, enemy_damage_dealt, enemy_killed).
    """
    if params.core_mode:
        # Static JaxCom-Core bullet resolution: stochastic hit + O(1) directional cover + class falloff +
        # 4-side directional armor/wear + simple morale.
        # Statically drops stray shots, destructible cover/terrain writes, splash/death blasts,
        # stun/wounds/unconscious, fire ignition, civilians, zombies, edge walls, elevation, and arcing.
        from jaxcom.core_config import (
            CORE_WPN_FALLOFF_START,
            CORE_WPN_FALLOFF_PER_TILE,
            CORE_WPN_MIN_POWER,
            CORE_MORALE_SHOT_AT_DROP,
            CORE_MORALE_HIT_DROP,
        )
        from jaxcom.mechanics.core_tables import has_cover_from_table, is_adj_cover_from_table

        rng, k_hit, k_side, k_dmg = jax.random.split(state.rng, 4)
        shooter_pos = state.unit_pos[shooter_idx]
        target_pos = state.unit_pos[target_idx]
        shooter_team = state.unit_team[shooter_idx]
        target_alive = state.unit_alive[target_idx]
        fire_active = active_bullet & target_alive & state.unit_alive[shooter_idx]

        if state.core_tile_info is not None:
            in_cover = has_cover_from_table(state.core_tile_info, shooter_pos, target_pos)
            in_shooter_cover = is_adj_cover_from_table(state.core_tile_info, shooter_pos)
        else:
            in_cover = has_cover_between(state.terrain, shooter_pos, target_pos)
            in_shooter_cover = is_adjacent_to_cover(state.terrain, shooter_pos)

        hit_prob = compute_hit_probability(
            eff_acc_pct, shooter_pos, target_pos, state.unit_kneeling[target_idx], in_cover
        )
        did_hit = fire_active & (jax.random.uniform(k_hit) < hit_prob)
        # --- V4 HOOK acc begin ---
        _v4_tgt0 = target_idx
        # --- V4 HOOK acc end ---
        # --- V4 HOOK brutal begin ---
        if params.core_ballistics_v4 and not params.core_acc_v4:
            from jaxcom.mechanics.core_fire_v4 import core_ballistic_hit
            did_hit, target_idx = core_ballistic_hit(
                k_hit, state, shooter_idx, target_idx, eff_acc_pct, fire_active, full_range=bool(params.core_cpp_rules),
            )
            target_pos, target_alive = state.unit_pos[target_idx], state.unit_alive[target_idx]
        # --- V4 HOOK brutal end ---
        # --- V4 HOOK acc begin ---
        _hit_vox_valid = jnp.bool_(False)
        _hit_vy = jnp.int32(-1)
        _hit_vx = jnp.int32(-1)
        _hit_vz = jnp.int32(-1)
        if params.core_acc_v4:  # exact integer applyAccuracy spread (the call above is dead code, removed by XLA)
            from jaxcom.mechanics.core_acc_v4 import core_ballistic_hit_exact
            if params.core_cpp_rules:
                did_hit, target_idx, _hit_vy, _hit_vx, _hit_vz = core_ballistic_hit_exact(
                    k_hit, state, shooter_idx, _v4_tgt0, eff_acc_pct, fire_active,
                    full_range=True, aim_vox=aim_vox, use_cpp_ray=use_cpp_ray, return_pos=True,
                )
                _hit_vox_valid = _hit_vz >= jnp.int32(0)
            else:
                did_hit, target_idx = core_ballistic_hit_exact(
                    k_hit, state, shooter_idx, _v4_tgt0, eff_acc_pct, fire_active,
                    full_range=False, aim_vox=aim_vox, use_cpp_ray=use_cpp_ray,
                )
            target_pos, target_alive = state.unit_pos[target_idx], state.unit_alive[target_idx]
        # --- V4 HOOK acc end ---

        _is_under_hit = jnp.bool_(False)
        if params.enable_directional_armor:
            if params.core_cpp_rules and params.core_acc_v4:
                _rel_y = _hit_vy - (target_pos[0].astype(jnp.int32) * jnp.int32(16) + jnp.int32(8))
                _rel_x = _hit_vx - (target_pos[1].astype(jnp.int32) * jnp.int32(16) + jnp.int32(8))
                _vox_side, _vox_under = compute_hit_side_voxel(k_side, _rel_y, _rel_x, _hit_vz, state.unit_facing[target_idx])
                _tile_side = compute_hit_side(k_side, shooter_pos, target_pos, state.unit_facing[target_idx])
                hit_side = jnp.where(_hit_vox_valid, _vox_side, _tile_side)
                _is_under_hit = _hit_vox_valid & _vox_under
            else:
                hit_side = compute_hit_side(k_side, shooter_pos, target_pos, state.unit_facing[target_idx])
        else:
            hit_side = jnp.int32(SIDE_FRONT)
        is_flank = hit_side != SIDE_FRONT
        is_rear = hit_side == SIDE_REAR

        # Class distance damage falloff (Shotgun strong up close, drops past 4 tiles; Rifle/Sniper 0 falloff)
        # --- V4 HOOK weapons begin ---
        if params.core_weapon_set != "classic":
            eff_wpn_power = weapon_power
        else:
            wid_c = jnp.clip(state.unit_weapon_id[shooter_idx], 0, 2)
            f_start = jnp.asarray(CORE_WPN_FALLOFF_START, dtype=jnp.float32)[wid_c]
            f_rate = jnp.asarray(CORE_WPN_FALLOFF_PER_TILE, dtype=jnp.float32)[wid_c]
            f_min = jnp.asarray(CORE_WPN_MIN_POWER, dtype=jnp.int32)[wid_c]
            d_shot = jnp.sqrt(jnp.sum((target_pos - shooter_pos).astype(jnp.float32) ** 2) + jnp.float32(1e-6))
            fall_pen = jnp.floor(jnp.maximum(jnp.float32(0.0), d_shot - f_start) * f_rate).astype(jnp.int32)
            eff_wpn_power = jnp.maximum(f_min, weapon_power - fall_pen)
        # --- V4 HOOK weapons end ---

        eff_drange = jnp.int32(params.rules.damage_range)
        max_roll = (eff_wpn_power * (100 + eff_drange)) // 100
        min_roll = (eff_wpn_power * (100 - eff_drange)) // 100
        raw_dmg = jax.random.randint(k_dmg, (), min_roll, max_roll + 1)
        # --- V4 HOOK armor begin ---
        if params.enable_core_armor:
            from jaxcom.mechanics.core_armor import apply_core_armor_dmg_mod as _v4_armor_dmg_mod
            raw_dmg = _v4_armor_dmg_mod(raw_dmg, state.unit_armor_id[target_idx], state.unit_weapon_id[shooter_idx], params.rules)
        # --- V4 HOOK armor end ---

        target_armor_val = state.unit_armor[target_idx, hit_side]
        if params.core_cpp_rules and state.unit_under_armor is not None:
            target_armor_val = jnp.where(_is_under_hit, state.unit_under_armor[target_idx].astype(target_armor_val.dtype), target_armor_val)
        net_dmg = jnp.where(did_hit, jnp.maximum(0, raw_dmg - target_armor_val), jnp.int32(0))

        n_u_b = state.unit_alive.shape[0]
        u_iota_b = jnp.arange(n_u_b, dtype=jnp.int32)
        m_tgt_b = u_iota_b == target_idx
        new_hp = jnp.maximum(0, state.unit_hp[target_idx] - net_dmg)
        # --- V4 HOOK armor begin ---
        armor_wear = core_armor_wear(net_dmg, params)
        # --- V4 HOOK armor end ---
        new_armor_val = jnp.maximum(0, target_armor_val - armor_wear)
        m_arm_b = m_tgt_b[:, None] & (jnp.arange(4, dtype=jnp.int32)[None, :] == hit_side)
        new_unit_armor = jnp.where(
            m_arm_b & did_hit & (~_is_under_hit),
            new_armor_val.astype(state.unit_armor.dtype),
            state.unit_armor,
        )
        new_unit_under_armor = state.unit_under_armor
        if params.core_cpp_rules and new_unit_under_armor is not None:
            new_unit_under_armor = jnp.where(
                m_tgt_b & did_hit & _is_under_hit,
                new_armor_val.astype(new_unit_under_armor.dtype),
                new_unit_under_armor,
            )
        killed = did_hit & target_alive & (new_hp <= 0)
        new_alive_u = jnp.where(killed, jnp.bool_(False), target_alive)
        new_alive_all = jnp.where(m_tgt_b, new_alive_u.astype(state.unit_alive.dtype), state.unit_alive)
        new_unit_grid = jnp.where(
            killed,
            set_at(state.unit_grid, (target_pos[0], target_pos[1]), jnp.int8(-1)),
            state.unit_grid,
        )
        was_already_damaged = state.unit_damaged_this_turn[target_idx]
        new_got_hit = jnp.where(
            m_tgt_b,
            state.unit_got_hit | (did_hit if params.core_cpp_rules else (did_hit & (net_dmg > 0))),
            state.unit_got_hit,
        )
        new_damaged_turn = jnp.where(m_tgt_b, state.unit_damaged_this_turn | fire_active, state.unit_damaged_this_turn)

        # Simple Core morale: drop on being shot at / hit, plus squad drop on ally death (more if nearby/visible)
        new_morale = state.unit_morale
        if params.enable_morale:
            shot_drop = jnp.where(fire_active, jnp.int32(CORE_MORALE_SHOT_AT_DROP), jnp.int32(0))
            hit_drop = jnp.where(did_hit & (net_dmg > 0), jnp.int32(CORE_MORALE_HIT_DROP), jnp.int32(0))
            tgt_m_after = jnp.maximum(jnp.int32(0), state.unit_morale[target_idx].astype(jnp.int32) - shot_drop - hit_drop)
            new_morale = jnp.where(m_tgt_b, tgt_m_after.astype(state.unit_morale.dtype), state.unit_morale)
            killed_mask_b = m_tgt_b & killed
            new_morale = apply_core_casualty_morale(
                new_morale, state.unit_alive, state.unit_team, state.unit_pos,
                state.core_unit_vis_bits, killed_mask_b, shooter_team, state.terrain.shape[1],
            )

        # --- V4 HOOK morale begin ---
        if params.core_exact_morale and params.enable_morale:
            from jaxcom.mechanics import core_morale as _v4_mor
            new_morale = _v4_mor.hit_morale(state.unit_morale, state, target_idx, net_dmg)
            new_morale = _v4_mor.casualty_morale(new_morale, state, m_tgt_b & killed, shooter_idx)
        # --- V4 HOOK morale end ---
        new_core_uvis = state.core_unit_vis_bits
        if new_core_uvis is not None:
            new_core_uvis = jnp.where((m_tgt_b & killed)[:, None], jnp.uint32(0), new_core_uvis)

        stats = state.stats
        m_t_b = jnp.arange(2, dtype=jnp.int32) == shooter_team
        _add_t = lambda arr, v: jnp.where(m_t_b, arr + v.astype(arr.dtype), arr)
        new_stats = stats.replace(
            shots_fired=_add_t(stats.shots_fired, fire_active.astype(jnp.int32)),
            shots_hit=_add_t(stats.shots_hit, did_hit.astype(jnp.int32)),
            flank_shots=_add_t(stats.flank_shots, (fire_active & is_flank).astype(jnp.int32)),
            rear_shots=_add_t(stats.rear_shots, (fire_active & is_rear).astype(jnp.int32)),
            kneel_shots=_add_t(stats.kneel_shots, (fire_active & state.unit_kneeling[shooter_idx]).astype(jnp.int32)),
            cover_shots_taken=_add_t(stats.cover_shots_taken, (fire_active & in_shooter_cover).astype(jnp.int32)),
            reaction_shots=_add_t(stats.reaction_shots, (fire_active & is_reaction).astype(jnp.int32)),
            reaction_kills=_add_t(stats.reaction_kills, (killed & is_reaction).astype(jnp.int32)),
            damage_dealt=_add_t(stats.damage_dealt, net_dmg),
            kills=_add_t(stats.kills, killed.astype(jnp.int32)),
            focus_fire_events=_add_t(stats.focus_fire_events, (fire_active & (~is_reaction) & was_already_damaged).astype(jnp.int32)),
        )
        new_state = state.replace(
            rng=rng,
            unit_grid=new_unit_grid,
            unit_alive=new_alive_all,
            unit_hp=jnp.where(m_tgt_b, new_hp.astype(state.unit_hp.dtype), state.unit_hp),
            unit_armor=new_unit_armor,
            unit_under_armor=new_unit_under_armor,
            unit_morale=new_morale,
            unit_got_hit=new_got_hit,
            unit_damaged_this_turn=new_damaged_turn,
            core_unit_vis_bits=new_core_uvis,
            stats=new_stats,
        )
        # --- V4 HOOK wounds begin ---
        if params.core_wounds:
            from jaxcom.mechanics.core_wounds import apply_bullet_wounds as _v4_wounds_bullet
            new_state = _v4_wounds_bullet(new_state, params, target_idx, hit_side, net_dmg, did_hit)
        # --- V4 HOOK wounds end ---
        # --- V4 HOOK stun begin ---
        if params.core_stun:
            from jaxcom.mechanics.core_stun import apply_bullet_stun as _v4_stun_bullet
            new_state = _v4_stun_bullet(new_state, params, target_idx, shooter_team, net_dmg, did_hit)
        # --- V4 HOOK stun end ---
        # --- V4 HOOK brutal begin ---
        if params.core_ballistics_v4:
            from jaxcom.mechanics.core_fire_v4 import core_friendly_fire_fixup
            return core_friendly_fire_fixup(new_state, net_dmg, killed, shooter_idx, target_idx)
        # --- V4 HOOK brutal end ---
        return new_state, net_dmg, killed

    rng, k_hit, k_stray, k_side, k_dmg, k_stun, k_w_roll, k_w_amt = jax.random.split(state.rng, 8)

    shooter_pos = state.unit_pos[shooter_idx]
    target_pos = state.unit_pos[target_idx]
    shooter_team = state.unit_team[shooter_idx]
    target_alive = state.unit_alive[target_idx]

    shooter_wid_raw = state.unit_weapon_id[shooter_idx]
    shooter_wid = jnp.maximum(jnp.int32(0), shooter_wid_raw)
    if params.enable_exact_aoe_weapons:
        # OpenXcom ProjectileFlyBState.cpp:191-275: auto-fire continues firing downrange even if primary target died on round 1!
        fire_active = active_bullet & state.unit_alive[shooter_idx] & (shooter_wid_raw >= 0)
        is_arcing = params.rules.weapon_arcing[shooter_wid]
    else:
        fire_active = active_bullet & target_alive & state.unit_alive[shooter_idx] & (shooter_wid_raw >= 0)
        is_arcing = jnp.bool_(False)
    if params.enable_arcing_shots:
        # items.rul:1286 arcingShot (CELATID_WEAPON): lobbed trajectory ignores cover between shooter and target.
        is_arcing = params.rules.weapon_arcing[shooter_wid]

    in_cover_raw = has_cover_between(state.terrain, shooter_pos, target_pos)
    use_edges = params.enable_edge_walls and state.edge_w is not None
    if use_edges:
        # 4-part edge walls: directional cover from a window / fence edge on the line of fire into the target tile
        # (O(1) direct 2-tile lookup replaces full-map build_code + duplicate last_cover_edge).
        e_cov_b, c_y_e, c_x_e, c_slot_e = _EW.cover_edge_direct(state.edge_w, state.edge_n, shooter_pos, target_pos)
        c_hit_e = e_cov_b
        in_cover_raw = in_cover_raw | e_cov_b
    # Stage 4/5: High-ground advantage (flying units count as elev+1!)
    s_elev = state.terrain_elev[shooter_pos[0], shooter_pos[1]] + state.unit_is_flying[shooter_idx].astype(jnp.int8)
    t_elev = state.terrain_elev[target_pos[0], target_pos[1]] + state.unit_is_flying[target_idx].astype(jnp.int8)
    has_high_ground = params.enable_elevation & (s_elev > t_elev)
    in_cover = in_cover_raw & (~has_high_ground) & (~is_arcing)
    if params.enable_exact_accuracy:
        # OpenXcom BattleUnit.cpp:1506-1571 has NO +10% high-ground firing accuracy bonus
        eff_acc_elev = eff_acc_pct
    else:
        eff_acc_elev = jnp.where(has_high_ground, (eff_acc_pct * 110) // 100, eff_acc_pct)
    if params.enable_physical_ballistics:
        # OpenXcom Projectile.cpp:334-415 & OXCE Projectile.cpp:365-453:
        # Replace analytic hit roll with true perturbed voxel raycast + uniform circular spread!
        phys_out = trace_physical_ballistic_ray(
            k_hit,
            state.terrain,
            state.unit_grid,
            state.unit_alive,
            state.unit_kneeling,
            state.unit_is_large,
            shooter_idx,
            target_idx,
            shooter_pos,
            target_pos,
            eff_acc_elev,
            is_arcing,
            state.unit_kneeling[shooter_idx],
            has_high_ground,
            edge_wn=((state.edge_w, state.edge_n) if use_edges else None),
        )
        phys_hit_u, phys_uid, phys_hit_t, phys_ty, phys_tx = phys_out[:5]
        if use_edges:
            e_str_hit, e_str_y, e_str_x, e_str_slot = phys_out[5:]
            e_bullet = fire_active & e_str_hit
        did_hit = fire_active & phys_hit_u
        actual_idx = jnp.where(did_hit, phys_uid, target_idx)
        unintended_u = did_hit & (actual_idx != target_idx)
        stray_hit_terr = fire_active & (~phys_hit_u) & phys_hit_t
        stray_ty = phys_ty
        stray_tx = phys_tx
    else:
        hit_prob = compute_hit_probability(
            eff_acc_elev, shooter_pos, target_pos, state.unit_kneeling[target_idx], in_cover
        )
        # Stage 4: 2x2 Large Units (HWP Tank / Cyberdisc) have larger hitbox (+15% easier to hit!)
        hit_prob = jnp.where(state.unit_is_large[target_idx], jnp.minimum(0.96, hit_prob * 1.15), hit_prob)
        direct_hit = fire_active & target_alive & (jax.random.uniform(k_hit) < hit_prob)

        # Stage 3: Exact Projectile::applyAccuracy stray-shot raycast on misses!
        if use_edges:
            (stray_u_raw, stray_uid_raw, stray_t_raw, stray_ty, stray_tx,
             e_str_hit, e_str_y, e_str_x, e_str_slot) = _trace_stray_shot(
                k_stray, state.terrain, state.unit_grid, state.unit_alive,
                shooter_idx, target_idx, shooter_pos, target_pos, eff_acc_pct,
                edge_wn=(state.edge_w, state.edge_n),
            )
        else:
            stray_u_raw, stray_uid_raw, stray_t_raw, stray_ty, stray_tx = _trace_stray_shot(
                k_stray, state.terrain, state.unit_grid, state.unit_alive,
                shooter_idx, target_idx, shooter_pos, target_pos, eff_acc_pct,
            )
        do_stray = params.enable_stray_shots & fire_active & (~direct_hit)
        if use_edges:
            e_bullet = do_stray & e_str_hit
        stray_hit_unit = do_stray & stray_u_raw
        stray_hit_terr = do_stray & stray_t_raw

        if params.enable_ballistic_lof:
            # OpenXcom ProjectileFlyBState.cpp:191-275 & OXCE:328-341 (off-centre shoulder LOF):
            # Direct bullets cannot pass through intervening units or walls; arcing shots arc over units.
            _lof_fn = trace_direct_lof_with_shoulder if params.enable_oxce_accuracy_dropoff else trace_direct_lof_blocker
            blk_u, blk_uid, blk_w, blk_wy, blk_wx = _lof_fn(
                state.terrain, state.unit_grid, state.unit_alive,
                shooter_idx, target_idx, shooter_pos, target_pos,
            )
            blk_u = blk_u & (~is_arcing)
            direct_intercept_u = direct_hit & blk_u
            direct_intercept_w = direct_hit & blk_w
            direct_hit_tgt = direct_hit & (~blk_u) & (~blk_w)
            did_hit = direct_hit_tgt | direct_intercept_u | stray_hit_unit
            actual_idx = jnp.where(direct_intercept_u, blk_uid, jnp.where(stray_hit_unit, stray_uid_raw, target_idx))
            unintended_u = direct_intercept_u | stray_hit_unit
            stray_hit_terr = stray_hit_terr | direct_intercept_w
            stray_ty = jnp.where(direct_intercept_w, blk_wy, stray_ty)
            stray_tx = jnp.where(direct_intercept_w, blk_wx, stray_tx)
        else:
            did_hit = direct_hit | stray_hit_unit
            actual_idx = jnp.where(stray_hit_unit, stray_uid_raw, target_idx)
            unintended_u = stray_hit_unit

    if params.enable_arcing_shots:
        # OpenXcom ProjectileFlyBState.cpp:343-380 ("special code for the spit trajectory"): calculateThrow replaces the
        # straight ray for arcingShot weapons; no valid arc -> no projectile (STR_NO_LINE_OF_FIRE).
        arc_ok, arc_hu, arc_uid, arc_ly, arc_lx = resolve_arcing_shot(
            jax.random.fold_in(k_hit, 97), state.terrain, state.unit_grid, state.unit_alive, state.unit_kneeling,
            state.unit_is_large, shooter_idx, target_idx, shooter_pos, target_pos, eff_acc_pct,
            state.unit_kneeling[shooter_idx],
        )
        # (plain compute, no gcond: a gcond nested in the vmapped per-bullet lax.cond measured 2x slower step)
        arc_fire = fire_active & is_arcing & arc_ok
        arc_hit = arc_fire & arc_hu
        did_hit = jnp.where(is_arcing, arc_hit, did_hit)
        actual_idx = jnp.where(is_arcing, jnp.where(arc_hit, arc_uid, target_idx), actual_idx)
        unintended_u = jnp.where(is_arcing, arc_hit & (arc_uid != target_idx), unintended_u)
        stray_hit_terr = jnp.where(is_arcing, jnp.bool_(False), stray_hit_terr)
        fire_active = jnp.where(is_arcing, arc_fire, fire_active)

    actual_pos = state.unit_pos[actual_idx]
    actual_alive = state.unit_alive[actual_idx]
    is_ff = unintended_u & (state.unit_team[actual_idx] == shooter_team)
    is_stray_enemy = unintended_u & (state.unit_team[actual_idx] != shooter_team)

    # Exact OpenXcom directional armor side (on actual hit unit!)
    raw_side = compute_hit_side(k_side, shooter_pos, actual_pos, state.unit_facing[actual_idx])
    hit_side = jnp.where(params.enable_directional_armor, raw_side, SIDE_FRONT)
    is_flank = (hit_side != SIDE_FRONT)
    is_rear = (hit_side == SIDE_REAR)

    # Exact OpenXcom damage roll: UniformInt(0, 2 * power) * armors.rul damageModifier!
    # SupSuper TileEngine.cpp:1134: DT_HE uses EXPLOSIVE_DAMAGE_RANGE = 50 (50..150%)!
    w_dtype = params.rules.weapon_damage_type[shooter_wid]
    dmod = get_damage_modifier(params, state.unit_armor_id[actual_idx], w_dtype)
    eff_drange = (
        jnp.where(w_dtype == DT_HE, jnp.int32(50), jnp.int32(params.rules.damage_range))
        if params.enable_exact_zombify_psi_and_blast
        else jnp.int32(params.rules.damage_range)
    )
    max_roll = (weapon_power * (100 + eff_drange)) // 100
    min_roll = (weapon_power * (100 - eff_drange)) // 100
    raw_dmg_base = jax.random.randint(k_dmg, (), min_roll, max_roll + 1)
    if params.enable_exact_damage_types:
        # OpenXcom BattleUnit.cpp:1108: floor(damage * getDamageModifier(type))
        raw_dmg = jnp.floor(raw_dmg_base.astype(jnp.float32) * dmod).astype(jnp.int32)
    else:
        raw_dmg = jnp.round(raw_dmg_base.astype(jnp.float32) * dmod).astype(jnp.int32)

    target_armor_val = state.unit_armor[actual_idx, hit_side]
    net_dmg = jnp.where(did_hit, jnp.maximum(0, raw_dmg - target_armor_val), jnp.int32(0))
    if params.enable_exact_aoe_weapons:
        # SupSuper ExplosionBState.cpp:231-240: AOE projectiles (DT_HE/DT_STUN/DT_IN with blast_radius > 0)
        # delegate all damage strictly to TileEngine::explode() (_apply_splash) so 2x2 units take up to 4x hits
        # on direct hits (instead of 1x direct bullet) and DT_IN deals exact 5..10 burn damage!
        is_direct_aoe_w = params.rules.weapon_blast_radius[shooter_wid] > jnp.float32(0.0)
        net_dmg = jnp.where(is_direct_aoe_w, jnp.int32(0), net_dmg)
    is_stun_wpn = (w_dtype == DT_STUN)
    hp_dmg = jnp.where(is_stun_wpn, jnp.int32(0), net_dmg)

    # Apply HP, armor degradation, stun, wounds, morale
    n_u_b = state.unit_alive.shape[0]
    u_iota_b = jnp.arange(n_u_b, dtype=jnp.int32)
    m_act_b = u_iota_b == actual_idx
    m_tgt_b = u_iota_b == target_idx
    old_hp = state.unit_hp[actual_idx]
    new_hp = jnp.maximum(0, old_hp - hp_dmg)

    # Exact OpenXcom armor wear: armor -= (net_dmg // 10) + 1 when net_dmg > 0
    # BattleUnit.cpp:1196-1215: DT_IN does NOT cause armor wear, collateral stun, or fatal wounds!
    not_inc = (w_dtype != DT_IN) if params.enable_exact_fire_smoke else jnp.bool_(True)
    armor_wear = jnp.where(not_inc, core_armor_wear(hp_dmg, params), jnp.int32(0))
    new_armor_val = jnp.maximum(0, target_armor_val - armor_wear)
    m_arm_b = m_act_b[:, None] & (jnp.arange(4, dtype=jnp.int32)[None, :] == hit_side)
    new_unit_armor = jnp.where(
        m_arm_b & did_hit,
        new_armor_val.astype(state.unit_armor.dtype),
        state.unit_armor,
    )

    # Exact OpenXcom collateral stun: RNG(0, net_dmg // 4) (or full net_dmg for Stun Bomb!)
    is_tgt_large = state.unit_is_large[actual_idx]
    can_stun = (
        (get_damage_modifier(params, state.unit_armor_id[actual_idx], jnp.int32(DT_STUN)) > 0.0)
        if params.enable_exact_damage_types
        else (~is_tgt_large)
    )
    stun_add = jnp.where(
        is_stun_wpn & did_hit & can_stun,
        net_dmg,
        jnp.where(
            (hp_dmg > 0) & can_stun & not_inc,
            jax.random.randint(k_stun, (), 0, jnp.maximum(1, (hp_dmg // 4) + 1)),
            jnp.int32(0),
        ),
    )
    new_stun = state.unit_stun[actual_idx] + stun_add

    # Exact OpenXcom fatal wounds: if RNG(0, 10) < hp_dmg -> add RNG(1, 3)
    if params.enable_exact_unconscious:
        # OpenXcom BattleUnit.cpp:2535-2538 (isWoundable): vanilla X-COM 1 alienBleeding=false -> only soldiers get fatal wounds!
        is_woundable = (~is_tgt_large) & (~(jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (state.unit_orig_team[actual_idx] == 1)))
    else:
        is_woundable = ~is_tgt_large
    if params.enable_body_part_wounds:
        is_woundable = is_woundable_exact(params, is_tgt_large, state.unit_orig_team[actual_idx], state.unit_species[actual_idx])
    wound_triggered = (hp_dmg > 0) & is_woundable & not_inc & (jax.random.randint(k_w_roll, (), 0, 11) < hp_dmg)
    wound_add = jnp.where(wound_triggered, jax.random.randint(k_w_amt, (), 1, 4), jnp.int32(0))
    new_wounds = state.unit_wounds[actual_idx] + wound_add
    new_body_wounds = state.unit_body_wounds
    if body_wounds_on(params) and state.unit_body_wounds is not None:
        # OpenXcom BattleUnit.cpp:1154-1176: assign fatal wound to HEAD / TORSO / RARM / LARM / RLEG / LLEG
        k_bp_z, k_bp_leg = jax.random.split(k_w_amt)
        tgt_h = jnp.where(state.unit_kneeling[actual_idx], jnp.int32(14), jnp.int32(22))
        rel_z = jax.random.randint(k_bp_z, (), 0, tgt_h + 2)
        rand_leg = jnp.where(jax.random.randint(k_bp_leg, (), 0, 2) == 0, jnp.int32(BODYPART_RIGHTLEG), jnp.int32(BODYPART_LEFTLEG))
        bp_mid = jnp.where(hit_side == SIDE_LEFT, jnp.int32(BODYPART_LEFTARM), jnp.where(hit_side == SIDE_RIGHT, jnp.int32(BODYPART_RIGHTARM), jnp.int32(BODYPART_TORSO)))
        bp_low = jnp.where(hit_side == SIDE_LEFT, jnp.int32(BODYPART_LEFTLEG), jnp.where(hit_side == SIDE_RIGHT, jnp.int32(BODYPART_RIGHTLEG), rand_leg))
        bp = jnp.where(rel_z >= tgt_h, jnp.int32(BODYPART_HEAD), jnp.where(rel_z > 4, bp_mid, bp_low))
        m_bp_b = m_act_b[:, None] & (jnp.arange(6, dtype=jnp.int32)[None, :] == bp)
        new_body_wounds = jnp.where(
            m_bp_b,
            state.unit_body_wounds + wound_add.astype(state.unit_body_wounds.dtype),
            state.unit_body_wounds,
        )
        new_wounds = jnp.sum(new_body_wounds[actual_idx])

    # Exact OpenXcom morale loss (TileEngine::hit#L1167-L1171 & BattleUnit::damage#L1209-L1210 & isFearable#L1736)
    bravery_factor = jnp.maximum(jnp.int32(0), (110 - state.unit_bravery[actual_idx]) // 10)
    fearable_tgt = (state.unit_bravery[actual_idx] < jnp.int32(110)) if (params.enable_exact_morale_panic or params.enable_officer_morale_and_full_panic) else jnp.bool_(True)
    if params.enable_exact_hit_memory_and_berserk:
        # TileEngine.cpp:1168-1170: morale_loss = 100 * (adjustedDamage * bravery / 10) / leader_mod
        l_mod_b = (
            jnp.where(
                state.unit_orig_team[actual_idx] == 0,
                get_xcom_leader_morale_mod(state.unit_alive, state.unit_orig_team, state.unit_rank),
                jnp.int32(100),
            )
            if (params.enable_officer_morale_and_full_panic and state.unit_rank is not None)
            else jnp.int32(100)
        )
        hit_mloss_b = (100 * ((net_dmg * bravery_factor) // 10)) // l_mod_b
        # BattleUnit.cpp:1209-1210: cumulative wounds on hit body part deduct morale on every woundable hit!
        if body_wounds_on(params) and new_body_wounds is not None:
            cum_w_mloss = jnp.where((hp_dmg > 0) & is_woundable & not_inc, new_body_wounds[actual_idx, bp], jnp.int32(0))
        else:
            cum_w_mloss = wound_add
        morale_loss = jnp.where(
            params.enable_morale & (net_dmg > 0) & (~is_tgt_large) & fearable_tgt,
            hit_mloss_b + cum_w_mloss,
            jnp.int32(0),
        )
    else:
        morale_loss = jnp.where(
            params.enable_morale & (net_dmg > 0) & (~is_tgt_large) & fearable_tgt,
            (net_dmg * bravery_factor) // 10 + wound_add,
            jnp.int32(0),
        )
    new_morale = jnp.maximum(0, state.unit_morale[actual_idx] - morale_loss)

    # Stage 5: Unconscious KO vs lethal death!
    stun_ko = did_hit & actual_alive & (new_hp > 0) & (new_stun >= new_hp)
    if params.enable_exact_unconscious:
        # OpenXcom UnitDieBState.cpp:220-223: non-capturable units (2x2 large / Zombie) insta-kill on stun KO!
        non_capturable = is_tgt_large | (state.unit_species[actual_idx] == SPECIES_ZOMBIE)
        instakill_ko = stun_ko & non_capturable
        new_hp = jnp.where(instakill_ko, jnp.int32(0), new_hp)
        stun_ko = stun_ko & (~non_capturable)
    lethal_kill = did_hit & actual_alive & (new_hp <= 0)
    killed = lethal_kill | stun_ko
    new_alive = jnp.where(killed, False, actual_alive)
    new_unconc = jnp.where(
        params.enable_unconscious_wakeup & stun_ko,
        jnp.bool_(True),
        jnp.where(lethal_kill, jnp.bool_(False), state.unit_unconscious[actual_idx]),
    )
    # Stage 5: Unit ignition from DT_IN weapons (TileEngine.cpp#L1384)
    rng, k_ign = jax.random.split(rng)
    ignited = params.enable_unit_ignition & did_hit & (w_dtype == DT_IN) & (net_dmg > 0)
    new_fire_turns = jnp.where(
        ignited,
        jnp.maximum(state.unit_fire_turns[actual_idx], jax.random.randint(k_ign, (), 1, 6).astype(jnp.int8)),
        state.unit_fire_turns[actual_idx],
    )

    # Clear unit_grid if killed
    if params.enable_large_unit_footprint:
        new_unit_grid = jnp.where(
            killed,
            stamp_grid_unit(state.unit_grid, actual_pos, state.unit_is_large[actual_idx], jnp.int8(-1)),
            state.unit_grid,
        )
    else:
        new_unit_grid = jnp.where(
            killed,
            set_at(state.unit_grid, (actual_pos[0], actual_pos[1]), jnp.int8(-1)),
            state.unit_grid,
        )

    # Mark hitState (for OpenXcom reaction turn-around!) & focus-fire tracking
    was_already_damaged = state.unit_damaged_this_turn[target_idx]
    new_got_hit = jnp.where(m_act_b, state.unit_got_hit | (did_hit & (net_dmg > 0)), state.unit_got_hit)
    new_damaged_turn = jnp.where(m_tgt_b, state.unit_damaged_this_turn | fire_active, state.unit_damaged_this_turn)

    # Team morale penalty on ally death (or exact BattlescapeGame.cpp:672-729 casualty morale!)
    actual_team = state.unit_team[actual_idx]
    base_m = jnp.where(m_act_b, new_morale.astype(state.unit_morale.dtype), state.unit_morale)
    if params.enable_exact_morale_panic or params.enable_officer_morale_and_full_panic:
        cas_b = lethal_kill if params.enable_exact_throw_facing_and_blast_cleanup else killed
        killed_vec = m_act_b & cas_b
        all_morale = apply_casualty_morale(
            base_m, state.unit_alive, state.unit_orig_team, state.unit_team,
            state.unit_bravery, state.unit_is_large, params, killed_vec, killer_idx=shooter_idx,
            unit_rank=state.unit_rank,
        )
    else:
        ally_death_mask = (state.unit_team == actual_team) & state.unit_alive & killed & params.enable_morale
        ally_morale_drop = jnp.where(ally_death_mask, ((110 - state.unit_bravery) // 10) * 2, jnp.int32(0))
        all_morale = jnp.maximum(0, base_m - ally_morale_drop)

    # Update behavioral telemetry
    stats = state.stats
    t = shooter_team
    m_t_b = jnp.arange(2, dtype=jnp.int32) == t
    in_shooter_cover = is_adjacent_to_cover(state.terrain, shooter_pos)

    # Missed shots chip cover/walls/doors (Stage 2 target cover OR Stage 3 exact stray-ray obstacle!)
    h_map, w_map = state.terrain.shape
    cov_dy = jnp.sign(shooter_pos[0] - target_pos[0])
    cov_dx = jnp.sign(shooter_pos[1] - target_pos[1])
    fallback_cy = jnp.clip(target_pos[0] + cov_dy, 0, h_map - 1)
    fallback_cx = jnp.clip(target_pos[1] + cov_dx, 0, w_map - 1)

    cov_y = jnp.where(stray_hit_terr, stray_ty, fallback_cy)
    cov_x = jnp.where(stray_hit_terr, stray_tx, fallback_cx)
    cov_tile_m = (
        (jnp.arange(h_map, dtype=jnp.int32)[:, None] == cov_y)
        & (jnp.arange(w_map, dtype=jnp.int32)[None, :] == cov_x)
    )
    missed_hit_cover = params.enable_destructible_cover & fire_active & (~did_hit) & (stray_hit_terr | in_cover)
    old_chp = state.terrain_hp[cov_y, cov_x].astype(jnp.int32)
    cur_t_tile = state.terrain[cov_y, cov_x]
    is_cov_tile = (cur_t_tile == TILE_HALF_COVER) | (cur_t_tile == TILE_FULL_WALL) | (cur_t_tile == TILE_DOOR_CLOSED)
    if params.enable_exact_terrain_armor:
        # OpenXcom TileEngine.cpp:1120-1130: bullet terrain hit rolls 25%..75% power against single-hit tile armor (NO chipping!)
        rng, k_tarm = jax.random.split(rng)
        t_lo = weapon_power // 4
        t_hi = jnp.maximum(t_lo + 1, (weapon_power * 3) // 4 + 1)
        t_roll = jax.random.randint(k_tarm, (), t_lo, t_hi)
        cov_broken = missed_hit_cover & is_cov_tile & (t_roll >= old_chp)
        new_chp = jnp.where(cov_broken, jnp.int32(0), old_chp)
    else:
        cov_dmg = jnp.where(missed_hit_cover, (weapon_power // 2), jnp.int32(0))
        new_chp = jnp.maximum(0, old_chp - jnp.where(is_cov_tile, cov_dmg, 0))
        cov_broken = missed_hit_cover & is_cov_tile & (new_chp <= 0)
    new_terrain = jnp.where(
        cov_tile_m & cov_broken,
        jnp.where(cur_t_tile == TILE_FULL_WALL, jnp.uint8(TILE_HALF_COVER), jnp.uint8(TILE_OPEN)),
        state.terrain,
    )
    upd_thp_b = cov_broken if params.enable_exact_terrain_armor else (missed_hit_cover & is_cov_tile)
    new_terrain_hp = jnp.where(
        cov_tile_m & upd_thp_b,
        jnp.where(cov_broken & (cur_t_tile == TILE_FULL_WALL), jnp.int16(25), new_chp.astype(jnp.int16)),
        state.terrain_hp,
    )

    enemy_dmg = jnp.where(is_ff, jnp.int32(0), net_dmg)
    enemy_killed = killed & (~is_ff)
    if use_edges:
        # TileEngine::hit (TileEngine.cpp:1118-1130): a bullet striking a wall part rolls RNG(power/4, 3*power/4)
        # against its armor (Tile::damage -> dieMCD). Struck parts: the first solid edge of a stray/ballistic path,
        # or the window/fence edge covering the target on a miss.
        cov_strike_e = fire_active & (~did_hit) & e_cov_b & c_hit_e & (~e_bullet)
        strike_e = e_bullet | cov_strike_e
        rng, k_edge = jax.random.split(rng)
        e_lo = weapon_power // 4
        e_roll = jax.random.randint(k_edge, (), e_lo, jnp.maximum(e_lo + 1, (weapon_power * 3) // 4 + 1))
        new_ew_b, new_en_b, edge_broken = _EW.damage_edge(
            state.edge_w, state.edge_n,
            jnp.where(e_bullet, e_str_y, c_y_e), jnp.where(e_bullet, e_str_x, c_x_e),
            jnp.where(e_bullet, e_str_slot, c_slot_e), e_roll, strike_e,
        )
        n_destroyed_b = (cov_broken | edge_broken).astype(jnp.int32)
    else:
        n_destroyed_b = cov_broken.astype(jnp.int32)

    _add_t = lambda arr, v: jnp.where(m_t_b, arr + v.astype(arr.dtype), arr)
    new_stats = stats.replace(
        shots_fired=_add_t(stats.shots_fired, fire_active.astype(jnp.int32)),
        shots_hit=_add_t(stats.shots_hit, (did_hit & (~is_ff)).astype(jnp.int32)),
        flank_shots=_add_t(stats.flank_shots, (fire_active & is_flank).astype(jnp.int32)),
        rear_shots=_add_t(stats.rear_shots, (fire_active & is_rear).astype(jnp.int32)),
        kneel_shots=_add_t(stats.kneel_shots, (fire_active & state.unit_kneeling[shooter_idx]).astype(jnp.int32)),
        cover_shots_taken=_add_t(stats.cover_shots_taken, (fire_active & in_shooter_cover).astype(jnp.int32)),
        reaction_shots=_add_t(stats.reaction_shots, (fire_active & is_reaction).astype(jnp.int32)),
        reaction_kills=_add_t(stats.reaction_kills, (enemy_killed & is_reaction).astype(jnp.int32)),
        damage_dealt=_add_t(stats.damage_dealt, enemy_dmg),
        kills=_add_t(stats.kills, enemy_killed.astype(jnp.int32)),
        focus_fire_events=_add_t(stats.focus_fire_events, (fire_active & (~is_reaction) & was_already_damaged).astype(jnp.int32)),
        cover_destroyed=_add_t(stats.cover_destroyed, n_destroyed_b),
        stray_hits=_add_t(stats.stray_hits, is_stray_enemy.astype(jnp.int32)),
        friendly_fire_hits=_add_t(stats.friendly_fire_hits, is_ff.astype(jnp.int32)),
    )

    # Stage 5: Cyberdisc death explosion & HE/Stun weapon splash!
    if params.enable_exact_species_abilities:
        # OpenXcom TileEngine.cpp:1173-1180: Cyberdisc SPECAB_EXPLODEONDEATH (power=120, blastRadius=6)
        # triggers ONLY on direct AP/Laser/Plasma/Acid kills (NOT DT_STUN, DT_HE, DT_IN, DT_MELEE)!
        cyb_dt_ok = (w_dtype == DT_AP) | (w_dtype == DT_LASER) | (w_dtype == DT_PLASMA) | (w_dtype == DT_ACID)
        cyb_explode = killed & (state.unit_species[actual_idx] == SPECIES_CYBERDISC) & cyb_dt_ok
    else:
        cyb_explode = (
            params.enable_true_2x2_footprint
            & lethal_kill
            & (state.unit_species[actual_idx] == SPECIES_CYBERDISC)
        )
    if params.enable_exact_aoe_weapons:
        # OpenXcom ProjectileFlyBState.cpp:566-573 & TileEngine.cpp:1211-1483:
        # All direct-fire AOE weapons (DT_HE Rocket/AC-HE, DT_STUN Stun Bomb, DT_IN Incendiary Rocket)
        # detonate full-power AOE blasts at impact on BOTH hits AND misses!
        aoe_rad_w = params.rules.weapon_blast_radius[shooter_wid]
        he_wpn_splash = fire_active & (aoe_rad_w > jnp.float32(0.0))
        splash_center = jnp.where(
            did_hit,
            actual_pos,
            jnp.where(stray_hit_terr, jnp.array([stray_ty, stray_tx], dtype=jnp.int32), target_pos),
        )
    elif params.enable_ballistic_lof:
        # OpenXcom ProjectileFlyBState.cpp:566-573: HE direct-fire shells explode on BOTH hits AND misses!
        aoe_rad_w = jnp.float32(2.1)
        he_wpn_splash = fire_active & (w_dtype == DT_HE)
        splash_center = jnp.where(
            did_hit,
            actual_pos,
            jnp.where(stray_hit_terr, jnp.array([stray_ty, stray_tx], dtype=jnp.int32), target_pos),
        )
    else:
        aoe_rad_w = jnp.float32(2.1)
        he_wpn_splash = params.enable_alien_roster & did_hit & (w_dtype == DT_HE)
        splash_center = actual_pos
    do_splash = cyb_explode | he_wpn_splash
    rng, k_spl = jax.random.split(rng)

    def _apply_splash(st_in):
        if params.enable_exact_aoe_weapons:
            spl_dtype = jnp.where(cyb_explode, jnp.int32(DT_HE), w_dtype)
            spl_pow = jnp.where(cyb_explode, jnp.float32(120.0), weapon_power.astype(jnp.float32))
            spl_rad = jnp.where(cyb_explode, jnp.float32(6.0), aoe_rad_w)
            spl_fall_rate = jnp.where(
                cyb_explode,
                jnp.float32(1.0 / 6.0),
                jnp.float32(0.75) / jnp.maximum(spl_rad, jnp.float32(1.0)),
            )
        elif params.enable_exact_species_abilities:
            # Cyberdisc death-blast: power=120, blastRadius=6 (xcom1/items.rul:1063-1064, TileEngine.cpp:1173)
            spl_dtype = jnp.int32(DT_HE)
            spl_pow = jnp.where(cyb_explode, jnp.float32(120.0), weapon_power.astype(jnp.float32) * 0.75)
            spl_rad = jnp.where(cyb_explode, jnp.float32(6.0), jnp.float32(2.1))
            spl_fall_rate = jnp.where(cyb_explode, jnp.float32(1.0 / 6.0), jnp.float32(0.32))
        else:
            spl_dtype = jnp.int32(DT_HE)
            spl_pow = jnp.where(cyb_explode, jnp.float32(80.0), weapon_power.astype(jnp.float32) * 0.75)
            spl_rad = jnp.float32(2.1)
            spl_fall_rate = jnp.float32(0.32)
        n_u = st_in.unit_alive.shape[0]
        under_arm_s = (
            st_in.unit_under_armor
            if st_in.unit_under_armor is not None
            else params.rules.armor_under[st_in.unit_armor_id]
        )
        excl_primary = cyb_explode if params.enable_exact_aoe_weapons else (did_hit | cyb_explode)
        if params.enable_exact_aoe_weapons:
            # Exact AOE handling for DT_HE, DT_STUN (Stun Bomb), and DT_IN (Incendiary Rocket)!
            hs, ws = st_in.terrain.shape
            dy_s = jnp.arange(hs, dtype=jnp.int32)[:, None] - splash_center[0]
            dx_s = jnp.arange(ws, dtype=jnp.int32)[None, :] - splash_center[1]
            d_grid = jnp.sqrt((dy_s * dy_s + dx_s * dx_s).astype(jnp.float32))
            if params.enable_exact_zombify_psi_and_blast:
                from jaxcom.mechanics.explosives import compute_linear_blast_map
                p_map = compute_linear_blast_map(
                    st_in.terrain, splash_center, spl_pow, d_grid,
                    wall_block=params.enable_wall_blast_block, is_dt_in=(spl_dtype == DT_IN),
                )
            elif params.enable_wall_blast_block:
                from jaxcom.mechanics.explosives import compute_blast_attenuation_map
                p_map = compute_blast_attenuation_map(st_in.terrain, splash_center, spl_pow, d_grid, falloff_rate=spl_fall_rate)
            else:
                p_map = spl_pow * jnp.maximum(0.0, 1.0 - spl_fall_rate * d_grid)
            spl_dmod = get_damage_modifier(params, st_in.unit_armor_id, spl_dtype)
            is_spl_in = spl_dtype == DT_IN
            is_spl_stun = spl_dtype == DT_STUN
            is_spl_he = spl_dtype == DT_HE
            spl_ew_n = None
            spl_en_n = None
            if params.enable_edge_walls and st_in.edge_w is not None:
                # edge walls shield the splash (2*HE_Block per crossed part); only DT_HE detonates the parts
                # (TileEngine.cpp:1430-1437, 1463-1474)
                p_map, _, ew_sp, en_sp, _ = _EW.blast_with_edges(
                    st_in.edge_w, st_in.edge_n, splash_center, p_map, p_map, d_grid <= spl_rad
                )
                spl_ew_n = jnp.where(is_spl_he, ew_sp, st_in.edge_w)
                spl_en_n = jnp.where(is_spl_he, en_sp, st_in.edge_n)
            if params.enable_large_unit_footprint:
                offs = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32)
                tile_pos = jnp.clip(
                    st_in.unit_pos[:, None, :] + offs[None, :, :],
                    0, jnp.array([hs - 1, ws - 1], dtype=jnp.int32),
                )
                ud4 = jnp.sqrt(jnp.sum((tile_pos - splash_center[None, None, :]) ** 2, axis=-1).astype(jnp.float32))
                tile_active = jnp.array([True, False, False, False], dtype=jnp.bool_)[None, :] | st_in.unit_is_large[:, None]
                eff_p4 = p_map[tile_pos[:, :, 0], tile_pos[:, :, 1]]
                in_b4 = st_in.unit_alive[:, None] & tile_active & (ud4 <= spl_rad) & (eff_p4 > 0.0) & ((~excl_primary) | (jnp.arange(n_u)[:, None] != actual_idx))
                # TileEngine.cpp:1229,1302,1383: DT_HE=50..150%, DT_STUN=0..200%, DT_IN=RNG(5,10)*dmod!
                u01_4 = jax.random.uniform(k_spl, (n_u, 4), minval=0.0, maxval=1.0)
                he_rd4 = jnp.floor(eff_p4 * (0.5 + u01_4) * spl_dmod[:, None]).astype(jnp.int32)
                st_rd4 = jnp.floor(eff_p4 * (2.0 * u01_4) * spl_dmod[:, None]).astype(jnp.int32)
                in_rd4 = jnp.floor((5.0 + jnp.floor(u01_4 * 6.0)) * spl_dmod[:, None]).astype(jnp.int32)
                rd4 = jnp.where(is_spl_in, in_rd4, jnp.where(is_spl_stun, st_rd4, he_rd4))
                if params.enable_under_armor:
                    gz4 = (jnp.abs(tile_pos[:, :, 0] - splash_center[0]) < 2) & (jnp.abs(tile_pos[:, :, 1] - splash_center[1]) < 2)
                    arm4 = jnp.where(is_spl_in, jnp.int32(0), jnp.where(gz4, under_arm_s[:, None], st_in.unit_armor[:, 1:2]))
                else:
                    arm4 = jnp.where(is_spl_in, jnp.int32(0), st_in.unit_armor[:, 1:2])
                nd4 = jnp.where(in_b4, jnp.maximum(0, rd4 - arm4), jnp.int32(0))
                nd = jnp.sum(nd4, axis=-1)
                in_b = jnp.any(in_b4, axis=-1)
                eff_pu_max = jnp.max(jnp.where(tile_active, eff_p4, jnp.float32(0.0)), axis=-1)
            else:
                ud = jnp.sqrt(jnp.sum((st_in.unit_pos - splash_center[None, :]) ** 2, axis=-1).astype(jnp.float32))
                eff_pu_max = p_map[st_in.unit_pos[:, 0], st_in.unit_pos[:, 1]]
                in_b = st_in.unit_alive & (ud <= spl_rad) & (eff_pu_max > 0.0) & ((~excl_primary) | (jnp.arange(n_u) != actual_idx))
                u01_1 = jax.random.uniform(k_spl, (n_u,), minval=0.0, maxval=1.0)
                he_rd1 = jnp.floor(eff_pu_max * (0.5 + u01_1) * spl_dmod).astype(jnp.int32)
                st_rd1 = jnp.floor(eff_pu_max * (2.0 * u01_1) * spl_dmod).astype(jnp.int32)
                in_rd1 = jnp.floor((5.0 + jnp.floor(u01_1 * 6.0)) * spl_dmod).astype(jnp.int32)
                rd = jnp.where(is_spl_in, in_rd1, jnp.where(is_spl_stun, st_rd1, he_rd1))
                if params.enable_under_armor:
                    gz = (jnp.abs(st_in.unit_pos[:, 0] - splash_center[0]) < 2) & (jnp.abs(st_in.unit_pos[:, 1] - splash_center[1]) < 2)
                    arm_s = jnp.where(is_spl_in, jnp.int32(0), jnp.where(gz, under_arm_s, st_in.unit_armor[:, 1]))
                else:
                    arm_s = jnp.where(is_spl_in, jnp.int32(0), st_in.unit_armor[:, 1])
                nd = jnp.where(in_b, jnp.maximum(0, rd - arm_s), jnp.int32(0))
            hp_sub = jnp.where(is_spl_stun, jnp.int32(0), nd)
            stun_add_s = jnp.where(is_spl_stun, nd, jnp.int32(0))
            if params.enable_exact_damage_types:
                # BattleUnit.cpp:1198-1202: DT_HE AOE splash deals collateral stun RNG(0, nd // 4) to stun-vulnerable units!
                k_cs_s = jax.random.fold_in(k_spl, 77)
                smod_s = get_damage_modifier(params, st_in.unit_armor_id, jnp.int32(DT_STUN))
                max_cs_s = jnp.maximum(jnp.int32(0), hp_sub // 4)
                roll_cs_s = jnp.floor(jax.random.uniform(k_cs_s, (n_u,)) * (max_cs_s + 1).astype(jnp.float32)).astype(jnp.int32)
                stun_add_s = stun_add_s + jnp.where(is_spl_he & in_b & (hp_sub > 0) & (smod_s > 0.0), roll_cs_s, jnp.int32(0))
            nhp = jnp.maximum(0, st_in.unit_hp - hp_sub)
            nstun = st_in.unit_stun + stun_add_s
            ko_spl = in_b & (nhp > 0) & (nstun >= nhp)
            if params.enable_exact_unconscious:
                non_cap_s = st_in.unit_is_large | (st_in.unit_species == SPECIES_ZOMBIE)
                instakill_s = ko_spl & non_cap_s
                nhp = jnp.where(instakill_s, jnp.int32(0), nhp)
                ko_spl = ko_spl & (~non_cap_s)
            lethal_spl = in_b & (nhp <= 0)
            k_spl_u = lethal_spl | ko_spl
            nalive = st_in.unit_alive & (~k_spl_u)
            nunc = jnp.where(
                jnp.asarray(params.enable_unconscious_wakeup, dtype=jnp.bool_) & ko_spl,
                jnp.bool_(True),
                jnp.where(lethal_spl, jnp.bool_(False), st_in.unit_unconscious),
            )
            carried_spl = (
                get_carried_body_mask(st_in, params)
                if (params.enable_exact_xcom1_rules_and_cqc or params.enable_exact_unconscious)
                else None
            )
            if params.enable_exact_xcom1_rules_and_cqc:
                # OpenXcom TileEngine.cpp:1314-1320: DT_STUN AOE also adds stun to uncarried unconscious bodies on ground!
                unc_st_d = jnp.sqrt(jnp.sum((st_in.unit_pos - splash_center[None, :]) ** 2, axis=-1).astype(jnp.float32))
                unc_st_hit = is_spl_stun & st_in.unit_unconscious & (~st_in.unit_alive) & (~carried_spl) & (unc_st_d <= spl_rad) & (eff_pu_max > 0.0)
                k_ust = jax.random.fold_in(k_spl, 83)
                ust_roll = jnp.floor(eff_pu_max * (2.0 * jax.random.uniform(k_ust, (n_u,))) * spl_dmod).astype(jnp.int32)
                ust_arm = under_arm_s if params.enable_under_armor else st_in.unit_armor[:, 1]
                ust_net = jnp.where(unc_st_hit, jnp.maximum(0, ust_roll - ust_arm), jnp.int32(0))
                nstun = nstun + ust_net
            if params.enable_exact_unconscious:
                # TileEngine.cpp:1346-1356: HE blast with eff_power > 20 kills uncarried unconscious bodies on ground!
                unc_k = is_spl_he & st_in.unit_unconscious & (~st_in.unit_alive) & (~carried_spl) & (eff_pu_max > 20.0)
                nhp = jnp.where(unc_k, jnp.int32(0), nhp)
                nunc = nunc & (~unc_k)
            new_uarm_spl = st_in.unit_under_armor
            new_sarm_spl = st_in.unit_armor
            if params.enable_under_armor:
                wear_spl = jnp.where(is_spl_he & in_b, core_armor_wear(hp_sub, params), jnp.int32(0))
                gz_spl = (jnp.abs(st_in.unit_pos[:, 0] - splash_center[0]) < 2) & (jnp.abs(st_in.unit_pos[:, 1] - splash_center[1]) < 2)
                if new_uarm_spl is not None:
                    new_uarm_spl = jnp.maximum(0, new_uarm_spl - jnp.where(gz_spl, wear_spl, jnp.int32(0)))
                col1_spl = jnp.maximum(0, new_sarm_spl[:, 1] - jnp.where(~gz_spl, wear_spl, jnp.int32(0)))
                new_sarm_spl = jnp.where(
                    jnp.arange(4, dtype=jnp.int32)[None, :] == 1,
                    col1_spl[:, None].astype(new_sarm_spl.dtype),
                    new_sarm_spl,
                )
            if params.enable_large_unit_footprint:
                ngrid = clear_grid_footprint(st_in.unit_grid, st_in.unit_pos, st_in.unit_is_large, k_spl_u)
            else:
                ngrid = clear_grid_at(st_in.unit_grid, st_in.unit_pos, k_spl_u)
            # Terrain effects: DT_HE destroys walls/cover/doors; DT_IN ignites tiles & units!
            dest_t_cand = is_spl_he & (d_grid <= spl_rad) & (
                (st_in.terrain == TILE_FULL_WALL) | (st_in.terrain == TILE_HALF_COVER) | (st_in.terrain == TILE_DOOR_CLOSED)
            )
            if params.enable_exact_terrain_armor:
                dest_t = dest_t_cand & (p_map >= 2.0 * st_in.terrain_hp.astype(jnp.float32))
            else:
                dest_t = dest_t_cand & (p_map >= st_in.terrain_hp.astype(jnp.float32))
            n_terr = jnp.where(
                dest_t,
                jnp.where(st_in.terrain == TILE_FULL_WALL, jnp.uint8(TILE_HALF_COVER), jnp.uint8(TILE_OPEN)),
                st_in.terrain,
            )
            n_thp = jnp.where(
                dest_t,
                jnp.where(st_in.terrain == TILE_FULL_WALL, jnp.int16(25), jnp.int16(0)),
                st_in.terrain_hp,
            )
            if params.enable_oxce_vision_and_flammability and st_in.tile_flammability is not None and st_in.tile_fuel is not None:
                from jaxcom.mechanics.explosives import ignite_tiles_by_flammability
                n_fire = jnp.where(
                    is_spl_in,
                    ignite_tiles_by_flammability(
                        k_spl, st_in.fire, st_in.tile_flammability, st_in.tile_fuel,
                        spl_pow.astype(jnp.int32), (d_grid <= spl_rad) & (p_map > 0.0) & (n_terr != TILE_FULL_WALL),
                    ),
                    st_in.fire,
                )
            else:
                n_fire = jnp.where(
                    is_spl_in & (d_grid <= spl_rad) & (p_map > 0.0) & (n_terr != TILE_FULL_WALL),
                    jnp.maximum(st_in.fire, jnp.uint8(3)),
                    st_in.fire,
                )
            k_ign_s = jax.random.fold_in(k_spl, 55)
            ign_hi_s = jnp.maximum(jnp.int32(2), jnp.floor(jnp.float32(5.0) * spl_dmod).astype(jnp.int32) + jnp.int32(1))
            ign_dur_s = jnp.floor(jax.random.uniform(k_ign_s, (n_u,)) * ign_hi_s.astype(jnp.float32)).astype(jnp.int8)
            n_ufire = jnp.where(
                is_spl_in & in_b & (nd > 0) & (ign_dur_s > 0),
                jnp.maximum(st_in.unit_fire_turns, ign_dur_s),
                st_in.unit_fire_turns,
            )
            spl_is_e = st_in.unit_team != shooter_team
            spl_e_dmg = jnp.sum(jnp.where(spl_is_e, nd, jnp.int32(0))).astype(jnp.int32)
            spl_e_kills = jnp.sum(k_spl_u & spl_is_e).astype(jnp.int32)
            civ_d_spl = jnp.sqrt(jnp.sum((st_in.civ_pos - splash_center[None, :]) ** 2, axis=-1).astype(jnp.float32))
            civ_k_spl = (
                jnp.asarray(params.enable_civilians, dtype=jnp.bool_)
                & st_in.civ_alive
                & (is_spl_he | is_spl_in)
                & (civ_d_spl <= spl_rad)
                & (p_map[st_in.civ_pos[:, 0], st_in.civ_pos[:, 1]] > 0.0)
            )
            n_civ_alive_spl = st_in.civ_alive & (~civ_k_spl)
            n_civ_k_spl = jnp.sum(civ_k_spl).astype(jnp.int32)
            n_morale = st_in.unit_morale
            if params.enable_exact_morale_panic or params.enable_officer_morale_and_full_panic:
                cas_spl = lethal_spl if params.enable_exact_throw_facing_and_blast_cleanup else k_spl_u
                n_morale = apply_casualty_morale(
                    st_in.unit_morale, st_in.unit_alive, st_in.unit_orig_team, st_in.unit_team,
                    st_in.unit_bravery, st_in.unit_is_large, params, cas_spl, killer_idx=shooter_idx,
                    unit_rank=st_in.unit_rank,
                )
            if params.enable_exact_civilians:
                n_morale = apply_civilian_kill_morale(
                    n_morale, nalive, st_in.unit_orig_team, st_in.unit_team,
                    st_in.unit_bravery, st_in.unit_is_large, params, shooter_team, n_civ_k_spl,
                    killer_idx=shooter_idx, unit_rank=st_in.unit_rank,
                )
            m_spl_st = jnp.arange(2, dtype=jnp.int32) == shooter_team
            _add_spl = lambda arr, v: jnp.where(m_spl_st, arr + v.astype(arr.dtype), arr)
            s_st = st_in.stats.replace(
                death_explosions=add_at(st_in.stats.death_explosions, state.unit_team[actual_idx], cyb_explode.astype(jnp.int32)),
                cover_destroyed=_add_spl(st_in.stats.cover_destroyed, jnp.sum(dest_t).astype(jnp.int32)),
                damage_dealt=_add_spl(st_in.stats.damage_dealt, spl_e_dmg),
                kills=_add_spl(st_in.stats.kills, spl_e_kills),
                civilians_killed=_add_spl(st_in.stats.civilians_killed, n_civ_k_spl),
            )
            spl_upd = dict(
                terrain=n_terr,
                terrain_hp=n_thp,
                fire=n_fire,
                unit_hp=nhp,
                unit_stun=nstun,
                unit_armor=new_sarm_spl,
                unit_alive=nalive,
                unit_unconscious=nunc,
                unit_fire_turns=n_ufire,
                unit_morale=n_morale,
                unit_grid=ngrid,
                unit_got_hit=st_in.unit_got_hit | (nd > 0),
                unit_damaged_this_turn=st_in.unit_damaged_this_turn | (nd > 0),
                civ_alive=n_civ_alive_spl,
                stats=s_st,
            )
            if spl_ew_n is not None:
                spl_upd["edge_w"] = spl_ew_n
                spl_upd["edge_n"] = spl_en_n
            if params.enable_exact_hit_memory_and_berserk and st_in.unit_was_hit_by is not None:
                spl_upd["unit_was_hit_by"] = jnp.where(
                    jnp.arange(n_u, dtype=jnp.int32)[None, :] == shooter_idx,
                    st_in.unit_was_hit_by | (nd > 0)[:, None],
                    st_in.unit_was_hit_by,
                )
            if params.enable_under_armor and new_uarm_spl is not None:
                spl_upd["unit_under_armor"] = new_uarm_spl
            if params.enable_terrain_tu_costs and st_in.terrain_tu_cost is not None:
                rub_m = dest_t & ((st_in.terrain == TILE_FULL_WALL) | (st_in.terrain == TILE_HALF_COVER))
                spl_upd["terrain_tu_cost"] = jnp.where(rub_m, jnp.maximum(st_in.terrain_tu_cost, jnp.uint8(6)), st_in.terrain_tu_cost)
            if params.enable_static_lamps_and_oxce_hand_detonation and st_in.static_light_map is not None:
                spl_upd["static_light_map"] = jnp.where(dest_t, jnp.uint8(0), st_in.static_light_map)
            dest_it_s = is_spl_he & (d_grid <= spl_rad) & (p_map > 20.0)
            if (not params.enable_exact_zombify_psi_and_blast) and params.enable_exact_unconscious and params.enable_ground_loot and st_in.ground_weapon_id is not None and st_in.ground_weapon_ammo is not None:
                spl_upd["ground_weapon_id"] = jnp.where(dest_it_s, jnp.int8(-1), st_in.ground_weapon_id)
                spl_upd["ground_weapon_ammo"] = jnp.where(dest_it_s, jnp.int16(0), st_in.ground_weapon_ammo)
            out_spl = st_in.replace(**spl_upd)
            out_spl = apply_blast_wounds_and_morale(
                jax.random.fold_in(k_spl, 91), out_spl, params, jnp.where(is_spl_he, hp_sub, jnp.int32(0)), in_b & is_spl_he, nalive
            )
            if params.enable_exact_zombify_psi_and_blast:
                out_spl = clear_blasted_ground_items(out_spl, params, dest_it_s, eff_power_map=jnp.where(is_spl_he & (d_grid <= spl_rad), p_map, jnp.float32(0.0)))
            else:
                out_spl = clear_blasted_ground_items(out_spl, params, dest_it_s)
            if params.enable_exact_terrain_armor and out_spl.explosive_terrain is not None:
                out_spl = trigger_chained_terrain_explosions(out_spl, params, dest_t)
            return out_spl, spl_e_dmg, spl_e_kills
        if params.enable_large_unit_footprint:
            # OpenXcom TileEngine.cpp:1279-1345: 2x2 units take up to 4 independent blast hits (one per occupied tile)
            offs = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32)
            tile_pos = st_in.unit_pos[:, None, :] + offs[None, :, :]  # (N, 4, 2)
            ud4 = jnp.sqrt(jnp.sum((tile_pos - splash_center[None, None, :]) ** 2, axis=-1).astype(jnp.float32))
            tile_active = jnp.array([True, False, False, False], dtype=jnp.bool_)[None, :] | st_in.unit_is_large[:, None]
            in_b4 = st_in.unit_alive[:, None] & tile_active & (ud4 <= spl_rad) & ((~excl_primary) | (jnp.arange(n_u)[:, None] != actual_idx))
            fall4 = jnp.maximum(0.0, 1.0 - spl_fall_rate * ud4)
            rd4 = (spl_pow * fall4 * jax.random.uniform(k_spl, (n_u, 4), minval=0.5, maxval=1.5)).astype(jnp.int32)
            if params.enable_under_armor:
                gz4 = (jnp.abs(tile_pos[:, :, 0] - splash_center[0]) < 2) & (jnp.abs(tile_pos[:, :, 1] - splash_center[1]) < 2)
                arm4 = jnp.where(gz4, under_arm_s[:, None], st_in.unit_armor[:, 1:2])
                nd4 = jnp.where(in_b4, jnp.maximum(0, rd4 - arm4), jnp.int32(0))
            else:
                nd4 = jnp.where(in_b4, jnp.maximum(0, rd4 - st_in.unit_armor[:, 1:2]), jnp.int32(0))
            nd = jnp.sum(nd4, axis=-1)
            in_b = jnp.any(in_b4, axis=-1)
        else:
            ud = jnp.sqrt(jnp.sum((st_in.unit_pos - splash_center[None, :]) ** 2, axis=-1).astype(jnp.float32))
            in_b = st_in.unit_alive & (ud <= spl_rad) & ((~excl_primary) | (jnp.arange(n_u) != actual_idx))
            fall = jnp.maximum(0.0, 1.0 - spl_fall_rate * ud)
            rd = (spl_pow * fall * jax.random.uniform(k_spl, (n_u,), minval=0.5, maxval=1.5)).astype(jnp.int32)
            if params.enable_under_armor:
                gz = (jnp.abs(st_in.unit_pos[:, 0] - splash_center[0]) < 2) & (jnp.abs(st_in.unit_pos[:, 1] - splash_center[1]) < 2)
                arm_s = jnp.where(gz, under_arm_s, st_in.unit_armor[:, 1])
                nd = jnp.where(in_b, jnp.maximum(0, rd - arm_s), jnp.int32(0))
            else:
                nd = jnp.where(in_b, jnp.maximum(0, rd - st_in.unit_armor[:, 1]), jnp.int32(0))
        nhp = jnp.maximum(0, st_in.unit_hp - nd)
        k_spl_u = in_b & (nhp <= 0)
        nalive = st_in.unit_alive & (~k_spl_u)
        if params.enable_large_unit_footprint:
            ngrid = clear_grid_footprint(st_in.unit_grid, st_in.unit_pos, st_in.unit_is_large, k_spl_u)
        else:
            ngrid = clear_grid_at(st_in.unit_grid, st_in.unit_pos, k_spl_u)
        s_st = st_in.stats.replace(
            death_explosions=add_at(st_in.stats.death_explosions, state.unit_team[actual_idx], cyb_explode.astype(jnp.int32)),
        )
        return st_in.replace(unit_hp=nhp, unit_alive=nalive, unit_grid=ngrid, stats=s_st)

    upd_b = dict(
        rng=rng,
        terrain=new_terrain,
        terrain_hp=new_terrain_hp,
        unit_grid=new_unit_grid,
        unit_alive=jnp.where(m_act_b, new_alive.astype(state.unit_alive.dtype), state.unit_alive),
        unit_unconscious=jnp.where(m_act_b, new_unconc.astype(state.unit_unconscious.dtype), state.unit_unconscious),
        unit_fire_turns=jnp.where(m_act_b, new_fire_turns.astype(state.unit_fire_turns.dtype), state.unit_fire_turns),
        unit_hp=jnp.where(m_act_b, new_hp.astype(state.unit_hp.dtype), state.unit_hp),
        unit_armor=new_unit_armor,
        unit_stun=jnp.where(m_act_b, new_stun.astype(state.unit_stun.dtype), state.unit_stun),
        unit_wounds=jnp.where(m_act_b, new_wounds.astype(state.unit_wounds.dtype), state.unit_wounds),
        unit_morale=all_morale,
        unit_got_hit=new_got_hit,
        unit_damaged_this_turn=new_damaged_turn,
        stats=new_stats,
    )
    if use_edges:
        upd_b["edge_w"] = new_ew_b
        upd_b["edge_n"] = new_en_b
    if body_wounds_on(params) and new_body_wounds is not None:
        upd_b["unit_body_wounds"] = new_body_wounds
    if params.enable_exact_hit_memory_and_berserk and state.unit_was_hit_by is not None:
        m_whb = m_act_b[:, None] & (u_iota_b[None, :] == shooter_idx)
        upd_b["unit_was_hit_by"] = jnp.where(m_whb & did_hit & (net_dmg > 0), jnp.bool_(True), state.unit_was_hit_by)
    if params.enable_terrain_tu_costs and state.terrain_tu_cost is not None:
        rubble_b = cov_broken & ((cur_t_tile == TILE_FULL_WALL) | (cur_t_tile == TILE_HALF_COVER))
        upd_b["terrain_tu_cost"] = jnp.where(cov_tile_m & rubble_b, jnp.uint8(6), state.terrain_tu_cost)
    new_state = state.replace(**upd_b)
    # Splash computed branch-free and selected per game (identical to lax.cond; avoids a vmap select of 2 states).
    if params.enable_exact_aoe_weapons:
        # Compacted: the splash (blast map, edge walls, AOE damage) only runs for the games that have one.
        spl, spl_ed, spl_ek = compact_gwhen(
            do_splash,
            lambda c: _apply_splash(c[0]),
            (new_state, jnp.int32(0), jnp.int32(0)),
        )
        new_state = spl
        enemy_dmg = enemy_dmg + spl_ed
        enemy_killed = enemy_killed.astype(jnp.int32) + spl_ek
    else:
        spl = _apply_splash(new_state)
        new_state = new_state.replace(
            unit_hp=jnp.where(do_splash, spl.unit_hp, new_state.unit_hp),
            unit_alive=jnp.where(do_splash, spl.unit_alive, new_state.unit_alive),
            unit_grid=jnp.where(do_splash, spl.unit_grid, new_state.unit_grid),
            stats=new_state.stats.replace(
                death_explosions=jnp.where(do_splash, spl.stats.death_explosions, new_state.stats.death_explosions)
            ),
        )
    if params.enable_exact_zombification:
        # UnitDieBState.cpp:228-236: lethal kill on any Zombie unconditionally hatches a Chryssalid!
        primary_lethal = m_act_b & lethal_kill
        splash_lethal = do_splash & state.unit_alive & (~spl.unit_alive) & ((spl.unit_hp <= 0) if params.enable_exact_aoe_weapons else jnp.bool_(True))
        new_state = hatch_dead_zombies(new_state, params, primary_lethal | splash_lethal)
    post_upd = {}
    if params.enable_exact_civilians:
        # OpenXcom BattlescapeGame.cpp:689-699 & TileEngine.cpp:1106:
        # Bullets/stray shots passing through or impacting an alive civilian kill them & apply morale shock!
        imp_y_c = jnp.where(did_hit, actual_pos[0], stray_ty)
        imp_x_c = jnp.where(did_hit, actual_pos[1], stray_tx)
        c_vec = (jnp.array([imp_y_c, imp_x_c], dtype=jnp.float32) - shooter_pos.astype(jnp.float32))
        c_len2 = jnp.maximum(jnp.sum(c_vec * c_vec), 1e-4)
        civ_rel = (new_state.civ_pos - shooter_pos[None, :]).astype(jnp.float32)
        civ_t = jnp.clip((civ_rel[:, 0] * c_vec[0] + civ_rel[:, 1] * c_vec[1]) / c_len2, 0.0, 1.0)
        civ_proj = shooter_pos[None, :].astype(jnp.float32) + civ_t[:, None] * c_vec[None, :]
        civ_d2 = jnp.sum((new_state.civ_pos.astype(jnp.float32) - civ_proj) ** 2, axis=-1)
        civ_at_imp = (new_state.civ_pos[:, 0] == imp_y_c) & (new_state.civ_pos[:, 1] == imp_x_c)
        civ_hit_b = (
            fire_active
            & jnp.asarray(params.enable_civilians, dtype=jnp.bool_)
            & new_state.civ_alive
            & (civ_at_imp | ((civ_t > 0.05) & (civ_t < 0.99) & (civ_d2 <= 0.25)))
            & (raw_dmg >= 10)
        )
        n_civ_kb = jnp.sum(civ_hit_b).astype(jnp.int32)
        civ_m_b = apply_civilian_kill_morale(
            new_state.unit_morale, new_state.unit_alive, state.unit_orig_team, state.unit_team,
            state.unit_bravery, state.unit_is_large, params, shooter_team, n_civ_kb,
            killer_idx=shooter_idx, unit_rank=state.unit_rank,
        )
        post_upd["civ_alive"] = new_state.civ_alive & (~civ_hit_b)
        post_upd["unit_morale"] = civ_m_b
        post_upd["stats"] = new_state.stats.replace(
            civilians_killed=jnp.where(m_t_b, new_state.stats.civilians_killed + n_civ_kb.astype(new_state.stats.civilians_killed.dtype), new_state.stats.civilians_killed),
        )
    if params.enable_static_lamps_and_oxce_hand_detonation and new_state.static_light_map is not None:
        post_upd["static_light_map"] = jnp.where(cov_tile_m & cov_broken, jnp.uint8(0), new_state.static_light_map)
    if post_upd:
        new_state = new_state.replace(**post_upd)
    if params.enable_exact_terrain_armor and new_state.explosive_terrain is not None:
        # R5.6: chained blast at the single broken cover tile (cov_tile_m is the one-hot of (cov_y, cov_x)).
        new_state = trigger_chained_terrain_explosion_at(
            new_state, params, cov_y, cov_x, cov_broken & (new_state.explosive_terrain[cov_y, cov_x] > 0)
        )
    return new_state, enemy_dmg, enemy_killed


def _bullet_rng_only_key(rng: jnp.ndarray) -> jnp.ndarray:
    """Exact RNG advance of resolve_single_bullet for an inactive bullet."""
    rng = jax.random.split(rng, 8)[0]
    rng = jax.random.split(rng)[0]
    rng = jax.random.split(rng)[0]
    return rng


def _bullet_rng_only(state: EnvState) -> EnvState:
    """State after resolve_single_bullet with an inactive bullet: only the RNG chain advances
    (split(.,8)[0] -> split[0] (ignition key) -> split[0] (splash key)); every other leaf is unchanged."""
    return state.replace(rng=_bullet_rng_only_key(state.rng))


def resolve_fire_action(
    state: EnvState,
    params: EnvParams,
    shooter_idx: jnp.ndarray,
    target_idx: jnp.ndarray,
    mode: jnp.ndarray,
    is_reaction: jnp.ndarray,
    act=True,
    max_pellets: int = 3,
    acc_scale_half: bool = False,
) -> tuple[EnvState, jnp.ndarray, jnp.ndarray]:
    """Turn shooter toward target, deduct TUs & ammo, and fire 1 (Snap/Aimed) or 3 (Auto) rounds.

    act: per-game mask of games whose result is actually used (lets bullets 2-3 be skipped batch-wide).
    max_pellets: static upper bound on pellets (1 when mode is statically SNAP)."""
    if params.core_mode:
        # Static JaxCom-Core fire action: 3 classes (Rifle/Sniper/Shotgun), Sniper kneel bonus,
        # magazine ammo consumption, zero host D2H syncs (branchless 1..max_pellets resolution).
        from jaxcom.core_config import CORE_WPN_KNEEL_PCT

        act_b = jnp.asarray(act, dtype=jnp.bool_)
        weapon_id_raw = state.unit_weapon_id[shooter_idx]
        weapon_id = jnp.maximum(jnp.int32(0), weapon_id_raw) if params.core_cpp_rules else weapon_id_raw
        mode_acc, mode_tu_pct, num_pellets = get_weapon_mode_stats(params, weapon_id, mode)
        tu_cost = get_action_tu_cost(state.unit_max_tu[shooter_idx], mode_tu_pct)
        dy = state.unit_pos[target_idx, 0] - state.unit_pos[shooter_idx, 0]
        dx = state.unit_pos[target_idx, 1] - state.unit_pos[shooter_idx, 1]
        if params.core_cpp_rules:
            # BattlescapeGame.cpp:1998-1999 pushes UnitTurnBState before ProjectileFlyBState;
            # UnitTurnBState.cpp:111-120 charges 1 TU/45-deg step; BattleUnit.cpp:1700-1740 22.5-deg octants;
            # ProjectileFlyBState.cpp:89,125-130 (RF free), 374-423 (canTargetUnit LOF check before spendTU).
            from jaxcom.mechanics.los import direction_to_cpp
            old_facing = state.unit_facing[shooter_idx]
            tgt_facing = jnp.where((dy != 0) | (dx != 0), direction_to_cpp(dy, dx), old_facing)
            is_berserk_pend = (
                (state.core_panic_ctl[0] >= 0)
                if (params.core_exact_morale and state.core_panic_ctl is not None)
                else jnp.bool_(False)
            )
            charge_turn = (~is_reaction) & (~is_berserk_pend)
            cur_tu = state.unit_tu[shooter_idx]
            turned_facing, tu_after_turn = turn_towards_with_tu(old_facing, tgt_facing, cur_tu)
            tu_pre_fire = jnp.where(charge_turn, tu_after_turn, cur_tu)
            new_facing = jnp.where(charge_turn, turned_facing, tgt_facing)
            can_fire = jnp.where(charge_turn, tu_pre_fire >= tu_cost, jnp.bool_(True))
            _aim_vox = None
            # ng_rf: reaction shots use the exact C++ aim voxel + ray too; ng_blast: berserk shots when LOF is clear.
            _use_cpp_ray = ~is_berserk_pend
            if params.core_ballistics_v4:
                from jaxcom.mechanics.core_fire_v4 import find_aim_cpp_dyn
                from jaxcom.mechanics.pallas_voxel_3d import pallas_find_aim_single, pallas_voxel_enabled
                _check_lof = act_b & (_use_cpp_ray | is_berserk_pend) & can_fire & state.unit_alive[shooter_idx] & state.unit_alive[target_idx]
                if pallas_voxel_enabled():
                    _lof_ok, _aim_vox = pallas_find_aim_single(state, shooter_idx, target_idx, _check_lof)
                else:
                    def _do_aim(_):
                        return find_aim_cpp_dyn(
                            state, shooter_idx, target_idx,
                            is_player=(state.unit_team[shooter_idx] == jnp.int32(0)),
                        )
                    _lof_ok, _aim_vox = compact_gwhen(
                        _check_lof,
                        _do_aim,
                        (jnp.bool_(True), jnp.zeros((3,), dtype=jnp.int32)),
                    )
                can_fire = can_fire & jnp.where(charge_turn, _lof_ok, jnp.bool_(True))
                _use_cpp_ray = _use_cpp_ray | (is_berserk_pend & _lof_ok)
            can_fire = can_fire & (weapon_id_raw >= 0) & (state.unit_stun[shooter_idx].astype(jnp.int32) < state.unit_hp[shooter_idx].astype(jnp.int32))
            new_tu = jnp.where(can_fire, jnp.maximum(jnp.int32(0), tu_pre_fire - tu_cost), tu_pre_fire)
        else:
            _aim_vox = None
            charge_turn = jnp.bool_(False)
            _use_cpp_ray = jnp.bool_(False)
            new_facing = direction_from_delta(dy, dx)
            can_fire = jnp.bool_(True)
            new_tu = jnp.maximum(0, state.unit_tu[shooter_idx] - tu_cost)

        if params.enable_reload:
            cur_ammo = state.unit_ammo[shooter_idx]
            # --- V4 HOOK weapons begin ---
            if params.core_weapon_set != "classic":
                inf_ammo = params.rules.weapon_clip_size[weapon_id] < 0
                avail_shots = jnp.where(inf_ammo, num_pellets, jnp.minimum(num_pellets, jnp.maximum(jnp.int32(0), cur_ammo)))
                if params.core_cpp_rules:
                    avail_shots = jnp.where(can_fire, avail_shots, jnp.int32(0))
                spend_ammo = jnp.where(act_b & state.unit_alive[shooter_idx] & (~inf_ammo), avail_shots, jnp.int32(0))
            else:
                avail_shots = jnp.minimum(num_pellets, jnp.maximum(jnp.int32(0), cur_ammo))
                if params.core_cpp_rules:
                    avail_shots = jnp.where(can_fire, avail_shots, jnp.int32(0))
                spend_ammo = jnp.where(act_b & state.unit_alive[shooter_idx], avail_shots, jnp.int32(0))
            # --- V4 HOOK weapons end ---
            new_ammo_arr = set_at(state.unit_ammo, shooter_idx, jnp.maximum(jnp.int32(0), cur_ammo - spend_ammo))
        else:
            avail_shots = jnp.where(can_fire, num_pellets, jnp.int32(0)) if params.core_cpp_rules else num_pellets
            new_ammo_arr = state.unit_ammo

        t = state.unit_team[shooter_idx]
        is_intent = act_b & (~is_reaction) & (avail_shots > 0)
        stats = state.stats.replace(
            snap_shots=add_at(state.stats.snap_shots, t, (is_intent & (mode == MODE_SNAP)).astype(jnp.int32)),
            aimed_shots=add_at(state.stats.aimed_shots, t, (is_intent & (mode == MODE_AIMED)).astype(jnp.int32)),
            auto_shots=add_at(state.stats.auto_shots, t, (is_intent & (mode == MODE_AUTO)).astype(jnp.int32)),
        )
        state = state.replace(
            unit_facing=jnp.where(act_b, set_at(state.unit_facing, shooter_idx, new_facing), state.unit_facing),
            unit_tu=jnp.where(act_b, set_at(state.unit_tu, shooter_idx, new_tu), state.unit_tu),
            unit_ammo=new_ammo_arr,
            stats=stats,
        )
        # Base accuracy (with standard kneel 1.15x), then class-specific kneel multiplier (Sniper 1.35x!)
        eff_acc = get_firing_accuracy(
            state.unit_firing[shooter_idx],
            mode_acc,
            state.unit_kneeling[shooter_idx],
            state.unit_hp[shooter_idx],
            state.unit_max_hp[shooter_idx],
            jnp.int32(0),
        )
        # --- V4 HOOK wounds begin ---
        if params.core_wounds:
            from jaxcom.mechanics.core_wounds import get_wounded_firing_accuracy as _v4_wounds_acc
            eff_acc = _v4_wounds_acc(state, shooter_idx, mode_acc)
        # --- V4 HOOK wounds end ---
        # --- V4 HOOK acc begin ---
        if params.core_acc_v4:
            from jaxcom.mechanics.core_acc_v4 import unit_firing_accuracy as _v4_unit_acc
            eff_acc = _v4_unit_acc(state, params, shooter_idx, mode_acc, weapon_id)
        # --- V4 HOOK acc end ---
        # --- V4 HOOK weapons begin ---
        if params.core_weapon_set == "classic":
            wid_c = jnp.clip(weapon_id, 0, 2)
            kneel_pct = jnp.asarray(CORE_WPN_KNEEL_PCT, dtype=jnp.int32)[wid_c]
            eff_acc = jnp.where(state.unit_kneeling[shooter_idx], (eff_acc * kneel_pct) // jnp.int32(115), eff_acc)
        # --- V4 HOOK weapons end ---
        # --- V4 HOOK acc begin ---
        _v4_acc_pre = eff_acc
        # --- V4 HOOK acc end ---
        # --- V4 HOOK brutal begin ---
        if params.core_ballistics_v4:
            from jaxcom.mechanics.core_fire_v4 import core_mode_accuracy
            eff_acc = core_mode_accuracy(eff_acc, state.unit_pos[shooter_idx], state.unit_pos[target_idx], mode)
        # --- V4 HOOK brutal end ---
        # --- V4 HOOK acc begin ---
        if params.core_acc_v4:  # vanilla dropoff: aimRange 200 for every mode (battleUFOExtenderAccuracy off)
            from jaxcom.mechanics.core_acc_v4 import vanilla_dropoff_pct as _v4_drop
            eff_acc = _v4_drop(_v4_acc_pre, state.unit_pos[shooter_idx], state.unit_pos[target_idx])
        # --- V4 HOOK acc end ---

        weapon_power = params.rules.weapon_power[weapon_id]
        st = state
        tot_dmg = jnp.int32(0)
        tot_kills = jnp.int32(0)
        for i in range(max_pellets):
            st, d_i, k_i = resolve_single_bullet(
                st, params, shooter_idx, target_idx, eff_acc, weapon_power, is_reaction,
                act_b & (i < avail_shots), aim_vox=_aim_vox, use_cpp_ray=_use_cpp_ray,
            )
            tot_dmg = tot_dmg + d_i
            tot_kills = tot_kills + k_i.astype(jnp.int32)
        return st, tot_dmg, tot_kills

    weapon_id_raw = state.unit_weapon_id[shooter_idx]
    weapon_id = jnp.maximum(jnp.int32(0), weapon_id_raw)
    mode_acc, mode_tu_pct, num_pellets = get_weapon_mode_stats(params, weapon_id, mode)
    tu_cost = get_action_tu_cost(state.unit_max_tu[shooter_idx], mode_tu_pct)

    # Turn shooter to face target (reaction shots & fire actions face the target)
    dy = state.unit_pos[target_idx, 0] - state.unit_pos[shooter_idx, 0]
    dx = state.unit_pos[target_idx, 1] - state.unit_pos[shooter_idx, 1]
    new_facing = direction_from_delta(dy, dx)

    tu_pre_shot = state.unit_tu[shooter_idx]
    new_tu = jnp.maximum(0, state.unit_tu[shooter_idx] - tu_cost)
    clip_size = params.rules.weapon_clip_size[weapon_id]
    ammo_avail = state.unit_ammo[shooter_idx]
    actual_pellets = jnp.where(
        weapon_id_raw >= 0,
        jnp.where(clip_size < 0, num_pellets, jnp.minimum(num_pellets, ammo_avail)),
        jnp.int32(0),
    )
    new_ammo = jnp.where(clip_size < 0, ammo_avail, jnp.maximum(0, ammo_avail - actual_pellets))

    # Record mode choice telemetry (for non-reaction intentional shots)
    t = state.unit_team[shooter_idx]
    is_intent = ~is_reaction
    stats = state.stats.replace(
        snap_shots=add_at(state.stats.snap_shots, t, (is_intent & (mode == MODE_SNAP)).astype(jnp.int32)),
        aimed_shots=add_at(state.stats.aimed_shots, t, (is_intent & (mode == MODE_AIMED)).astype(jnp.int32)),
        auto_shots=add_at(state.stats.auto_shots, t, (is_intent & (mode == MODE_AUTO)).astype(jnp.int32)),
    )

    if params.enable_hwp_turret and state.unit_turret_facing is not None:
        # OpenXcom BattleUnit.cpp:569, 803-877: HWP/Tank rotates turret independently without exposing side/rear hull armor!
        is_hwp_sh = (state.unit_species[shooter_idx] == SPECIES_HWP) | (state.unit_species[shooter_idx] == SPECIES_HOVERTANK)
        hull_facing = jnp.where(is_hwp_sh, state.unit_facing[shooter_idx], new_facing)
        state = state.replace(
            unit_facing=set_at(state.unit_facing, shooter_idx, hull_facing),
            unit_turret_facing=set_at(state.unit_turret_facing, shooter_idx, new_facing.astype(jnp.int8)),
            unit_tu=set_at(state.unit_tu, shooter_idx, new_tu),
            unit_ammo=set_at(state.unit_ammo, shooter_idx, new_ammo),
            stats=stats,
        )
    else:
        state = state.replace(
            unit_facing=set_at(state.unit_facing, shooter_idx, new_facing),
            unit_tu=set_at(state.unit_tu, shooter_idx, new_tu),
            unit_ammo=set_at(state.unit_ammo, shooter_idx, new_ammo),
            stats=stats,
        )

    if params.enable_exact_accuracy:
        bw_u = (
            state.unit_body_wounds[shooter_idx]
            if state.unit_body_wounds is not None
            else jnp.array([state.unit_wounds[shooter_idx], 0, 0, 0, 0, 0], dtype=jnp.int32)
        )
        off_u = (
            state.unit_offhand_occupied[shooter_idx]
            if state.unit_offhand_occupied is not None
            else jnp.bool_(False)
        )
        eff_acc = get_firing_accuracy_exact(
            state.unit_firing[shooter_idx],
            mode_acc,
            state.unit_kneeling[shooter_idx],
            state.unit_hp[shooter_idx],
            state.unit_max_hp[shooter_idx],
            bw_u,
            params.rules.weapon_two_handed[weapon_id],
            off_u,
        )
    else:
        eff_acc = get_firing_accuracy(
            state.unit_firing[shooter_idx],
            mode_acc,
            state.unit_kneeling[shooter_idx],
            state.unit_hp[shooter_idx],
            state.unit_max_hp[shooter_idx],
            firing_wounds(params, state.unit_body_wounds[shooter_idx] if state.unit_body_wounds is not None else None,
                          state.unit_wounds[shooter_idx], params.rules.weapon_two_handed[weapon_id]),
        )
    if acc_scale_half:
        # OpenXcom ProjectileFlyBState.cpp: berserk shots fire at halved accuracy!
        eff_acc = jnp.maximum(jnp.int32(1), eff_acc // 2)
    if params.enable_oxce_accuracy_dropoff:
        # OXCE Projectile.cpp:342-358: subtract 2%/tile beyond mode upperLimit (auto=7, snap=15, aim=200)!
        eff_acc = apply_oxce_range_dropoff(eff_acc, state.unit_pos[shooter_idx], state.unit_pos[target_idx], mode)
    weapon_power = (
        params.rules.weapon_power_exact[weapon_id]
        if params.enable_exact_species_abilities
        else params.rules.weapon_power[weapon_id]
    )

    def _arc_refund(res):
        # OpenXcom ProjectileFlyBState.cpp:343-380 + BattlescapeGame.cpp:1010-1051 (popState): an arcing shot with no
        # valid parabola fires nothing (no bullet spent, Projectile spendBullet is inside the success branch) and
        # - a player unit's action fails (STR_NO_LINE_OF_FIRE -> actionFailed) so its TU are NOT spent (unless it is a
        #   reaction shot outside the player's turn, where actionFailed stays false);
        # - a berserking unit (panic not handled) gets the shot TU refunded (line 378) -> net 0;
        # - an AI unit's TU are spent by popState.
        if not params.enable_arcing_shots:
            return res
        st_r, d_r, k_r = res
        is_arc_w = params.rules.weapon_arcing[weapon_id] & (weapon_id_raw >= 0)
        no_arc = ~validate_arcing_shot(state.terrain, state.unit_pos[shooter_idx], state.unit_pos[target_idx])
        player_fail = (state.unit_team[shooter_idx] == 0) & (~jnp.asarray(is_reaction, dtype=jnp.bool_))
        refund = is_arc_w & no_arc & (player_fail | jnp.bool_(acc_scale_half))
        st_r = st_r.replace(
            unit_tu=set_at(st_r.unit_tu, shooter_idx, jnp.where(refund, st_r.unit_tu[shooter_idx] + (tu_pre_shot - new_tu), st_r.unit_tu[shooter_idx])),
            unit_ammo=set_at(st_r.unit_ammo, shooter_idx, jnp.where(is_arc_w & no_arc, ammo_avail, st_r.unit_ammo[shooter_idx])),
        )
        return st_r, d_r, k_r

    def _full_bullet(i):
        def _f(st):
            st, dmg, killed = resolve_single_bullet(
                st, params, shooter_idx, target_idx, eff_acc, weapon_power, is_reaction, i < actual_pellets
            )
            return st, dmg, killed.astype(jnp.int32)
        return _f

    def _rng_only(st):
        return _bullet_rng_only(st), jnp.int32(0), jnp.int32(0)

    # Max 3 pellets per burst (classic X-COM auto shot). Unrolled; an inactive bullet only advances the RNG,
    # so bullets 2-3 (auto bursts only) run under a batch-wide gate and SNAP-only callers skip them statically.
    act = jnp.asarray(act, dtype=jnp.bool_)
    if max_pellets > 1 and (params.enable_exact_aoe_weapons or params.enable_physical_ballistics):
        # Single-trace early-exit while_loop (O(1) HLO size, skips pellets 2-3 on snap/aimed bursts & inactive batches).
        def _live_i(i, st_c):
            if params.enable_exact_aoe_weapons:
                return act & ((i == 0) | ((i < actual_pellets) & st_c.unit_alive[shooter_idx]))
            return act & ((i == 0) | ((i < actual_pellets) & st_c.unit_alive[target_idx] & st_c.unit_alive[shooter_idx]))

        def _wcond(c):
            st_c, _, _, i = c
            return (i < max_pellets) & _live_i(i, st_c)

        def _wbody(c):
            st_c, td_c, tk_c, i = c
            live_i = _live_i(i, st_c)
            # Compacted: the bullet only runs for active games that fire pellet i; inactive games get RNG advance only.
            st_rng = _bullet_rng_only(st_c)

            def _do_b(cb):
                s_b = cb[0].replace(rng=cb[1])  # == st_c (only the RNG leaf differs from st_rng)
                sn, dn, kn = resolve_single_bullet(
                    s_b, params, shooter_idx, target_idx, eff_acc, weapon_power, is_reaction, i < actual_pellets
                )
                return sn, cb[1], dn, kn.astype(jnp.int32)

            sn, _, d_i, k_i = compact_gwhen(live_i, _do_b, (st_rng, st_c.rng, jnp.int32(0), jnp.int32(0)))
            return sn, td_c + d_i, tk_c + k_i, i + jnp.int32(1)

        st_f, td_f, tk_f, i_done = jax.lax.while_loop(
            _wcond, _wbody, (state, jnp.int32(0), jnp.int32(0), jnp.int32(0))
        )
        # Branchless O(1) RNG padding for remaining (max_pellets - i_done) inactive bullets (bit-exact to fori_loop).
        rem_pad = jnp.int32(max_pellets) - i_done
        rng_pad = st_f.rng
        for p_k in range(max_pellets):
            rng_pad = jnp.where(p_k < rem_pad, _bullet_rng_only_key(rng_pad), rng_pad)
        st_f = st_f.replace(rng=rng_pad)
        return _arc_refund((st_f, td_f, tk_f))

    st, tot_dmg, tot_kills = _full_bullet(0)(state)
    for i in range(1, 3):
        if i >= max_pellets:
            st, d_i, k_i = _rng_only(st)
        else:
            if params.enable_exact_aoe_weapons:
                # OpenXcom ProjectileFlyBState.cpp:191-275: auto-fire shoots all 3 rounds even if target died on shot 1!
                live = act & (i < actual_pellets) & st.unit_alive[shooter_idx]
            else:
                live = act & (i < actual_pellets) & st.unit_alive[target_idx] & st.unit_alive[shooter_idx]
            st, d_i, k_i = gcond(live, _full_bullet(i), _rng_only, st)
        tot_dmg = tot_dmg + d_i
        tot_kills = tot_kills + k_i
    return _arc_refund((st, tot_dmg, tot_kills))


def get_melee_accuracy(
    melee_stat: jnp.ndarray,
    skill_applied: jnp.ndarray,
    hp: jnp.ndarray,
    max_hp: jnp.ndarray,
    wounds_scalar: jnp.ndarray,
    body_wounds: jnp.ndarray | None = None,
    two_handed: jnp.ndarray | bool = False,
    exact_oxc_mod: bool = False,
) -> jnp.ndarray:
    """OpenXcom BattleUnit.cpp:1514-1521, 1548-1571 (getFiringAccuracy(BA_HIT) & getAccuracyModifier).
    - STR_STUN_ROD (items.rul:645 skillApplied=false, accuracyMelee=100, twoHanded=true):
        acc = 100 * acc_mod // 100
    - Alien melee (CHRYSSALID_WEAPON / ZOMBIE_WEAPON / claws, skillApplied=true, accuracyMelee=100):
        acc = (melee_stat * 100 // 100) * acc_mod // 100
    When exact_oxc_mod=True (BattleUnit.cpp:1570):
        acc_mod = max(10, 25 * hp // max_hp + 75 - 10 * relevant_wounds).
    """
    base = jnp.where(skill_applied, melee_stat.astype(jnp.int32), jnp.int32(100))
    if body_wounds is not None:
        w = body_wounds[BODYPART_HEAD] + body_wounds[BODYPART_RIGHTARM] + jnp.where(
            jnp.asarray(two_handed, dtype=jnp.bool_), body_wounds[BODYPART_LEFTARM], jnp.int32(0)
        )
    else:
        w = wounds_scalar
    if exact_oxc_mod:
        acc_mod = jnp.maximum(jnp.int32(10), (25 * hp) // jnp.maximum(max_hp, 1) + 75 - 10 * w)
    else:
        hp_pct = jnp.where(max_hp > 0, (hp * 100) // jnp.maximum(max_hp, 1), jnp.int32(0))
        w_mod = jnp.maximum(0, 100 - 10 * w)
        acc_mod = (hp_pct * w_mod) // 100
    return jnp.maximum(0, (base * acc_mod) // 100)


def is_valid_melee_pair(
    terrain: jnp.ndarray,
    att_pos: jnp.ndarray,
    tgt_pos: jnp.ndarray,
) -> jnp.ndarray:
    """OpenXcom TileEngine.cpp:2875-2956 (validMeleeRange):
    Melee requires Chebyshev distance == 1 AND diagonal attacks cannot cross a solid wall/closed door corner.
    Supports att_pos (2,) and tgt_pos (..., 2).
    """
    dy = tgt_pos[..., 0] - att_pos[0]
    dx = tgt_pos[..., 1] - att_pos[1]
    cheb = jnp.maximum(jnp.abs(dy), jnp.abs(dx))
    is_diag = (jnp.abs(dy) == 1) & (jnp.abs(dx) == 1)
    h, w = terrain.shape
    ty = jnp.clip(tgt_pos[..., 0], 0, h - 1)
    tx = jnp.clip(tgt_pos[..., 1], 0, w - 1)
    ay = jnp.clip(att_pos[0], 0, h - 1)
    ax = jnp.clip(att_pos[1], 0, w - 1)
    c1 = terrain[ay, tx]
    c2 = terrain[ty, ax]
    c_block = (
        (c1 == TILE_FULL_WALL) | (c1 == TILE_DOOR_CLOSED)
        | (c2 == TILE_FULL_WALL) | (c2 == TILE_DOOR_CLOSED)
    )
    return (cheb == 1) & ((~is_diag) | (~c_block))


def resolve_melee_attack(
    state: EnvState,
    params: EnvParams,
    attacker_idx: jnp.ndarray,
    target_idx: jnp.ndarray,
    is_reaction: jnp.ndarray,
) -> tuple[EnvState, jnp.ndarray, jnp.ndarray]:
    """Exact OpenXcom STR_STUN_ROD (DT_STUN, power=65, 30% TU) / CQC Melee attack (MeleeAttackBState.cpp).

    Deals 0..200% stun damage (humans with Stun Rod) or AP melee damage (aliens) minus directional armor.
    Knocks out target immediately if stun >= hp!
    """
    if params.enable_exact_melee:
        rng, k_side, k_dmg, k_hit = jax.random.split(state.rng, 4)
    else:
        rng, k_side, k_dmg = jax.random.split(state.rng, 3)
        k_hit = k_dmg
    att_pos = state.unit_pos[attacker_idx]
    tgt_pos = state.unit_pos[target_idx]
    att_team = state.unit_team[attacker_idx]

    is_chry_or_zom = (state.unit_species[attacker_idx] == SPECIES_CHRYSSALID) | (state.unit_species[attacker_idx] == SPECIES_ZOMBIE)
    if params.enable_full_xcom1_roster:
        # OpenXcom xcom1/items.rul:1240,1298: REAPER_WEAPON & SILACOID_WEAPON also cost 15 flat TU!
        is_chry_or_zom = is_chry_or_zom | (state.unit_species[attacker_idx] == SPECIES_REAPER) | (state.unit_species[attacker_idx] == SPECIES_SILACOID)
    if params.enable_exact_zombification or params.enable_exact_melee:
        # OpenXcom xcom1/items.rul:1240,1257: STR_CHRYSSALID_WEAPON & STR_ZOMBIE_WEAPON cost 15 flat TU (flatRate: true)!
        tu_cost = jnp.where(
            is_chry_or_zom,
            jnp.int32(15),
            get_action_tu_cost(state.unit_max_tu[attacker_idx], jnp.int32(params.rules.stun_rod_tu_pct)),
        )
    else:
        tu_cost = get_action_tu_cost(state.unit_max_tu[attacker_idx], jnp.int32(params.rules.stun_rod_tu_pct))
    new_facing = direction_from_delta(tgt_pos[0] - att_pos[0], tgt_pos[1] - att_pos[1])
    new_tu = jnp.maximum(0, state.unit_tu[attacker_idx] - tu_cost)

    # Stun Rod (power 65 DT_STUN) for humans; Chryssalid/Zombie/Reaper/Silacoid claws (DT_MELEE) or ranged-alien gun-butt (DT_STUN)
    # SupSuper MeleeAttackBState.cpp:249-262: melee weapon properties belong to species/orig_team, NOT current MC faction!
    if params.enable_exact_mind_control or params.enable_exact_melee:
        is_alien = params.asymmetric_mode & (state.unit_species[attacker_idx] != SPECIES_SOLDIER)
    else:
        is_alien = params.asymmetric_mode & (att_team == 1)
    is_chryssalid = (
        (state.unit_species[attacker_idx] == SPECIES_CHRYSSALID)
        if (params.enable_exact_zombification or params.enable_exact_melee)
        else (params.enable_alien_roster & (state.unit_species[attacker_idx] == SPECIES_CHRYSSALID))
    )
    if params.enable_exact_xcom1_rules_and_cqc:
        # OpenXcom MeleeAttackBState.cpp:249-262 & items.rul:1230-1341:
        # Only BT_MELEE alien species (Chryssalid/Zombie/Reaper/Silacoid) deal lethal DT_MELEE;
        # ranged-only aliens (Sectoid/Muton/Ethereal/Floater/Snakeman/Celatid) deal DT_STUN gun-butt!
        att_sp_m = state.unit_species[attacker_idx]
        is_claw_alien = (
            (att_sp_m == SPECIES_CHRYSSALID)
            | (att_sp_m == SPECIES_ZOMBIE)
            | (att_sp_m == SPECIES_REAPER)
            | (att_sp_m == SPECIES_SILACOID)
        )
        deals_lethal_melee = is_alien & is_claw_alien
    else:
        deals_lethal_melee = is_alien
    if params.enable_exact_melee:
        # OpenXcom MeleeAttackBState.cpp:259-262 & items.rul:1237,1254:
        # Alien melee weapons apply attacker strength (with +2%/level difficulty scaling when enable_exact_xcom1_rules_and_cqc).
        alien_pow = get_effective_alien_strength(state.unit_species[attacker_idx], state.unit_orig_team[attacker_idx], params)
        power = jnp.where(is_alien, alien_pow, jnp.int32(params.rules.stun_rod_power))
        # OpenXcom MeleeAttackBState.cpp:226 & BattleUnit.cpp:1514-1521: RNG::percent(getFiringAccuracy(BA_HIT))
        att_melee_stat = get_effective_alien_melee(state.unit_species[attacker_idx], state.unit_orig_team[attacker_idx], params)
        bw_att = state.unit_body_wounds[attacker_idx] if state.unit_body_wounds is not None else None
        melee_acc = get_melee_accuracy(
            att_melee_stat,
            is_alien,  # STR_STUN_ROD has skillApplied=false (items.rul:645); alien melee has skillApplied=true
            state.unit_hp[attacker_idx],
            state.unit_max_hp[attacker_idx],
            state.unit_wounds[attacker_idx],
            body_wounds=bw_att,
            two_handed=~is_alien,  # STR_STUN_ROD is twoHanded: true (items.rul:642)
            exact_oxc_mod=params.enable_exact_throw_facing_and_blast_cleanup,
        )
        melee_hit = jax.random.randint(k_hit, (), 0, 100) < melee_acc
        if params.enable_oxce_melee_dodge and len(params.armor_melee_dodge) > 0:
            # OXCE TileEngine.cpp:4837-4870 (meleeAttackCalculate) + BattleItem.cpp:1735-1745 default script:
            # success = acc - RNG(0,99); if not same faction: -= meleeDodge, += clamp(dodge*arc*backPenalty/4, 0, dodge); hit if > 0.
            aid = jnp.clip(state.unit_armor_id[target_idx].astype(jnp.int32), 0, len(params.armor_melee_dodge) - 1)
            dodge = jnp.asarray(params.armor_melee_dodge, dtype=jnp.int32)[aid]
            bpen = jnp.asarray(params.armor_melee_dodge_back_penalty or (0,) * len(params.armor_melee_dodge), dtype=jnp.int32)[aid]
            dvec = state.unit_pos[attacker_idx] - state.unit_pos[target_idx]
            dir_to_att = direction_from_delta(dvec[0], dvec[1])
            diff8 = jnp.abs(dir_to_att - state.unit_facing[target_idx]) % 8
            arc = jnp.minimum(diff8, 8 - diff8)  # BattleUnit::getArcDirection: 0 front .. 4 rear
            penalty = jnp.clip((dodge * arc * bpen) // 400, 0, dodge)
            same_fac = state.unit_team[attacker_idx] == state.unit_team[target_idx]
            r = jax.random.randint(k_hit, (), 0, 100)
            success = melee_acc.astype(jnp.int32) - r - jnp.where(same_fac, 0, dodge - penalty)
            melee_hit = success > 0
    else:
        power = jnp.where(is_chryssalid, jnp.int32(110), jnp.where(is_alien, jnp.int32(45), jnp.int32(params.rules.stun_rod_power)))
        melee_hit = jnp.bool_(True)
    raw_side = compute_hit_side(k_side, att_pos, tgt_pos, state.unit_facing[target_idx])
    hit_side = jnp.where(params.enable_directional_armor, raw_side, SIDE_FRONT)
    tgt_armor = state.unit_armor[target_idx, hit_side]

    # Exact OpenXcom 0..200% damage roll (gated by melee_hit when enable_exact_melee=True)
    raw_dmg_base = jax.random.randint(k_dmg, (), 0, 2 * power + 1)
    if params.enable_exact_damage_types:
        # OpenXcom BattleUnit.cpp:1108 & MeleeAttackBState.cpp:249: claw aliens use DT_MELEE (7), Stun Rod & gun-butt use DT_STUN (6)
        melee_dtype = jnp.where(deals_lethal_melee, jnp.int32(DT_MELEE), jnp.int32(DT_STUN))
        m_dmod = get_damage_modifier(params, state.unit_armor_id[target_idx], melee_dtype)
        raw_dmg = jnp.floor(raw_dmg_base.astype(jnp.float32) * m_dmod).astype(jnp.int32)
    else:
        raw_dmg = raw_dmg_base
    net_dmg = jnp.where(melee_hit, jnp.maximum(0, raw_dmg - tgt_armor), jnp.int32(0))

    # Stage 5: Chryssalid Zombification!
    # OpenXcom MeleeAttackBState.cpp:240-241: Chryssalids ONLY zombify human soldiers (SPECIES_SOLDIER) & civilians
    # (never other aliens, Zombies, or Chryssalids even if mind-controlled!).
    if params.enable_exact_zombification:
        zomb_elig_t = (state.unit_species[target_idx] == SPECIES_SOLDIER) & (~state.unit_is_large[target_idx])
    else:
        zomb_elig_t = ~state.unit_is_large[target_idx]
    if params.enable_exact_zombify_psi_and_blast:
        # SupSuper MeleeAttackBState.cpp:236-246: Chryssalid melee hit zombifies BEFORE armor mitigation
        # (even if Power/Flying Suit absorbs net_dmg == 0)!
        do_zombify = melee_hit & is_chryssalid & state.unit_alive[target_idx] & zomb_elig_t
    else:
        do_zombify = melee_hit & is_chryssalid & state.unit_alive[target_idx] & zomb_elig_t & (net_dmg > 0)

    # DT_STUN adds to unit_stun (knockout when stun >= hp); claw alien melee deals direct HP damage
    # OpenXcom MeleeAttackBState.cpp:277 -> BattleUnit::damage: alien DT_MELEE ALSO inflicts armor wear,
    # collateral stun RNG(0, net_dmg//4), fatal wounds & victim morale loss!
    zom_hp = params.rules.species_hp_exact[SPECIES_ZOMBIE] if params.enable_exact_zombification else jnp.int32(80)
    alien_melee_hit = melee_hit & deals_lethal_melee & (~do_zombify) & (net_dmg > 0)
    new_armor_m = state.unit_armor
    melee_cstun = jnp.int32(0)
    melee_w_add = jnp.int32(0)
    melee_morale_t = state.unit_morale[target_idx]
    new_bw_m = state.unit_body_wounds
    if params.enable_exact_melee or params.enable_exact_damage_types:
        k_mcs, k_mwr, k_mwa = jax.random.split(jax.random.fold_in(k_dmg, 41), 3)
        m_wear = jnp.where(alien_melee_hit, core_armor_wear(net_dmg, params), jnp.int32(0))
        new_armor_m = set_at(state.unit_armor, (target_idx, hit_side), jnp.maximum(0, tgt_armor - m_wear))
        m_smod = get_damage_modifier(params, state.unit_armor_id[target_idx], jnp.int32(DT_STUN))
        melee_cstun = jnp.where(
            alien_melee_hit & (m_smod > 0.0),
            jax.random.randint(k_mcs, (), 0, jnp.maximum(1, (net_dmg // 4) + 1)),
            jnp.int32(0),
        )
        if params.enable_exact_unconscious:
            m_woundable = (~state.unit_is_large[target_idx]) & (~(jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (state.unit_orig_team[target_idx] == 1)))
        else:
            m_woundable = ~state.unit_is_large[target_idx]
        if params.enable_body_part_wounds:
            m_woundable = is_woundable_exact(params, state.unit_is_large[target_idx], state.unit_orig_team[target_idx], state.unit_species[target_idx])
        m_w_trig = alien_melee_hit & m_woundable & (jax.random.randint(k_mwr, (), 0, 11) < net_dmg)
        melee_w_add = jnp.where(m_w_trig, jax.random.randint(k_mwa, (), 1, 4), jnp.int32(0))
        if state.unit_body_wounds is not None:
            if params.enable_body_part_wounds:
                # BattleUnit.cpp:1153-1176 via TileEngine::hit: melee strikes the unit's centre (relative.z > 4) ->
                # LEFT/RIGHT ARM when hitting the left/right side, else TORSO.
                bp_m = jnp.where(hit_side == SIDE_LEFT, jnp.int32(BODYPART_LEFTARM), jnp.where(hit_side == SIDE_RIGHT, jnp.int32(BODYPART_RIGHTARM), jnp.int32(BODYPART_TORSO)))
                new_bw_m = add_at(state.unit_body_wounds, (target_idx, bp_m), melee_w_add)
            else:
                new_bw_m = add_at(state.unit_body_wounds, (target_idx, BODYPART_TORSO), melee_w_add)
        brav_m = (110 - state.unit_bravery[target_idx]) // 10
        if params.enable_exact_hit_memory_and_berserk:
            l_mod_m = (
                jnp.where(
                    state.unit_orig_team[target_idx] == 0,
                    get_xcom_leader_morale_mod(state.unit_alive, state.unit_orig_team, state.unit_rank),
                    jnp.int32(100),
                )
                if (params.enable_officer_morale_and_full_panic and state.unit_rank is not None)
                else jnp.int32(100)
            )
            cum_w_m = (new_bw_m[target_idx, bp_m] if params.enable_body_part_wounds else new_bw_m[target_idx, BODYPART_TORSO]) if (new_bw_m is not None and body_wounds_on(params)) else melee_w_add
            m_mloss = jnp.where(
                jnp.asarray(params.enable_morale, dtype=jnp.bool_) & alien_melee_hit & (~state.unit_is_large[target_idx]) & (state.unit_bravery[target_idx] < jnp.int32(110)),
                (100 * ((net_dmg * brav_m) // 10)) // l_mod_m + jnp.where(m_woundable, cum_w_m, jnp.int32(0)),
                jnp.int32(0),
            )
        else:
            m_mloss = jnp.where(
                jnp.asarray(params.enable_morale, dtype=jnp.bool_) & alien_melee_hit & (~state.unit_is_large[target_idx]),
                (net_dmg * brav_m) // 10 + melee_w_add,
                jnp.int32(0),
            )
        melee_morale_t = jnp.maximum(0, state.unit_morale[target_idx] - m_mloss)
    new_stun = jnp.where(do_zombify, jnp.int32(0), jnp.where(deals_lethal_melee, state.unit_stun[target_idx] + melee_cstun, state.unit_stun[target_idx] + net_dmg))
    new_hp_raw = jnp.where(deals_lethal_melee, jnp.maximum(0, state.unit_hp[target_idx] - net_dmg), state.unit_hp[target_idx])
    new_hp = jnp.where(do_zombify, zom_hp, new_hp_raw)
    stun_ko = (~do_zombify) & state.unit_alive[target_idx] & (new_hp > 0) & (new_stun >= new_hp)
    if params.enable_exact_unconscious:
        # OpenXcom UnitDieBState.cpp:220-223: non-capturable units (2x2 large / Zombie) die immediately on stun KO!
        non_cap_m = state.unit_is_large[target_idx] | (state.unit_species[target_idx] == SPECIES_ZOMBIE)
        new_hp = jnp.where(stun_ko & non_cap_m, jnp.int32(0), new_hp)
        stun_ko = stun_ko & (~non_cap_m)
    killed = (~do_zombify) & state.unit_alive[target_idx] & ((new_hp <= 0) | stun_ko)
    new_alive = jnp.where(do_zombify, jnp.bool_(True), jnp.where(killed, False, state.unit_alive[target_idx]))
    new_unconc = jnp.where(
        params.enable_unconscious_wakeup & stun_ko,
        jnp.bool_(True),
        state.unit_unconscious[target_idx],
    )

    if params.enable_large_unit_footprint:
        new_grid = jnp.where(
            killed,
            stamp_grid_unit(state.unit_grid, tgt_pos, state.unit_is_large[target_idx], jnp.int8(-1)),
            state.unit_grid,
        )
    else:
        new_grid = jnp.where(
            killed,
            set_at(state.unit_grid, (tgt_pos[0], tgt_pos[1]), jnp.int8(-1)),
            state.unit_grid,
        )
    stats = state.stats.replace(
        melee_attacks=add_at(state.stats.melee_attacks, att_team, 1),
        melee_kills=add_at(state.stats.melee_kills, att_team, (killed | do_zombify).astype(jnp.int32)),
        zombifications=add_at(state.stats.zombifications, att_team, do_zombify.astype(jnp.int32)),
        reaction_shots=add_at(state.stats.reaction_shots, att_team, is_reaction.astype(jnp.int32)),
        reaction_kills=add_at(state.stats.reaction_kills, att_team, (killed & is_reaction).astype(jnp.int32)),
        damage_dealt=add_at(state.stats.damage_dealt, att_team, net_dmg),
        kills=add_at(state.stats.kills, att_team, (killed | do_zombify).astype(jnp.int32)),
    )
    n_u_m = state.unit_alive.shape[0]
    u_ar_m = jnp.arange(n_u_m, dtype=jnp.int32)
    att_i = jnp.where(attacker_idx < 0, attacker_idx + n_u_m, attacker_idx)
    tgt_i = jnp.where(target_idx < 0, target_idx + n_u_m, target_idx)
    att_m = u_ar_m == att_i
    tgt_m = u_ar_m == tgt_i
    tgt_m2 = tgt_m[:, None]
    z_m = do_zombify & tgt_m
    z_m2 = z_m[:, None]

    # Single shared (H, W) mask for tgt_pos (reused by Silacoid burn + zombify weapon/grenade drops).
    h_m, w_m = state.terrain.shape
    tpy = jnp.where(tgt_pos[0] < 0, tgt_pos[0] + h_m, tgt_pos[0])
    tpx = jnp.where(tgt_pos[1] < 0, tgt_pos[1] + w_m, tgt_pos[1])
    tgt_tile_m = (jnp.arange(h_m, dtype=jnp.int32)[:, None] == tpy) & (jnp.arange(w_m, dtype=jnp.int32)[None, :] == tpx)

    new_fire_m = state.fire
    if params.enable_exact_xcom1_rules_and_cqc:
        # OpenXcom MeleeAttackBState.cpp:139-142 (SPECAB_BURNFLOOR): Silacoid melee attack ignites the target tile!
        is_sil_m = (state.unit_species[attacker_idx] == SPECIES_SILACOID) & jnp.asarray(params.enable_fire, dtype=jnp.bool_) & (state.terrain[tgt_pos[0], tgt_pos[1]] != TILE_FULL_WALL)
        if params.enable_oxce_vision_and_flammability and state.tile_flammability is not None and state.tile_fuel is not None:
            is_sil_m = is_sil_m & (state.tile_flammability[tgt_pos[0], tgt_pos[1]] != 255) & (state.tile_fuel[tgt_pos[0], tgt_pos[1]] > 0)
        new_fire_m = jnp.where(
            is_sil_m & tgt_tile_m,
            jnp.maximum(state.fire[tgt_pos[0], tgt_pos[1]], jnp.uint8(3)),
            state.fire,
        )

    # Coalesce all melee + zombify field updates into ONE PackedState.replace (was 13 sequential replaces).
    u_tu = jnp.where(att_m, new_tu.astype(state.unit_tu.dtype), state.unit_tu)
    u_team = jnp.where(tgt_m, jnp.where(do_zombify, att_team, state.unit_team[target_idx]).astype(state.unit_team.dtype), state.unit_team)
    u_oteam = jnp.where(tgt_m, jnp.where(do_zombify, att_team, state.unit_orig_team[target_idx]).astype(state.unit_orig_team.dtype), state.unit_orig_team)
    u_wounds = jnp.where(tgt_m, (state.unit_wounds[target_idx] + melee_w_add).astype(state.unit_wounds.dtype), state.unit_wounds)
    u_morale = jnp.where(tgt_m, melee_morale_t.astype(state.unit_morale.dtype), state.unit_morale)
    u_wpn = jnp.where(tgt_m, jnp.where(do_zombify, jnp.int32(WEAPON_PISTOL), state.unit_weapon_id[target_idx]).astype(state.unit_weapon_id.dtype), state.unit_weapon_id)
    u_ammo = jnp.where(tgt_m, jnp.where(do_zombify, jnp.int32(0), state.unit_ammo[target_idx]).astype(state.unit_ammo.dtype), state.unit_ammo)
    u_arm = new_armor_m

    rep = dict(
        rng=rng,
        fire=new_fire_m,
        unit_facing=jnp.where(att_m, new_facing.astype(state.unit_facing.dtype), state.unit_facing),
        unit_grid=new_grid,
        unit_alive=jnp.where(tgt_m, new_alive.astype(state.unit_alive.dtype), state.unit_alive),
        unit_unconscious=jnp.where(tgt_m, new_unconc.astype(state.unit_unconscious.dtype), state.unit_unconscious),
        unit_species=jnp.where(tgt_m, jnp.where(do_zombify, jnp.int8(SPECIES_ZOMBIE), state.unit_species[target_idx]).astype(state.unit_species.dtype), state.unit_species),
        unit_hp=jnp.where(tgt_m, new_hp.astype(state.unit_hp.dtype), state.unit_hp),
        unit_max_hp=jnp.where(tgt_m, jnp.where(do_zombify, zom_hp, state.unit_max_hp[target_idx]).astype(state.unit_max_hp.dtype), state.unit_max_hp),
        unit_stun=jnp.where(tgt_m, new_stun.astype(state.unit_stun.dtype), state.unit_stun),
        unit_got_hit=jnp.where(tgt_m, state.unit_got_hit[target_idx] | (net_dmg > 0), state.unit_got_hit),
        unit_damaged_this_turn=(
            jnp.where(tgt_m, state.unit_damaged_this_turn[target_idx] | (net_dmg > 0), state.unit_damaged_this_turn)
            if (params.enable_exact_melee or params.enable_exact_damage_types)
            else state.unit_damaged_this_turn
        ),
        stats=stats,
    )
    if new_bw_m is not None:
        rep["unit_body_wounds"] = jnp.where(z_m2, jnp.int32(0), new_bw_m)
    if params.enable_exact_hit_memory_and_berserk and state.unit_was_hit_by is not None:
        rep["unit_was_hit_by"] = jnp.where(
            tgt_m[:, None] & att_m[None, :],
            state.unit_was_hit_by[target_idx, attacker_idx] | (net_dmg > 0),
            state.unit_was_hit_by,
        )
    if params.enable_exact_zombification:
        # Exact STR_ZOMBIE stats from xcom1/units.rul:834-858 + ZOMBIE_ARMOR [4,4,4,4]
        zom_arm = params.rules.armor_sides_exact[ARMOR_ZOMBIE]
        if params.enable_exact_zombify_psi_and_blast:
            # SupSuper SavedBattleGame.cpp:1124-1168 (convertUnit):
            # Zombie spawns as FACTION_HOSTILE (team=1, orig_team=1), TU=0, difficulty-scaled stats,
            # drops victim's weapon & held primed grenade onto the tile, and clears all victim inventory!
            diff_z = max(0, min(4, int(params.difficulty_level))) if (params.enable_exact_alien_ai_rules or params.enable_difficulty_scaling) else 0
            z_max_tu = jnp.int32(40 + (40 * diff_z * 4) // 100)
            z_max_en = jnp.int32(110 + (110 * diff_z * 4) // 100)
            z_react = jnp.int32(40 + (40 * diff_z * 6) // 100)
            u_team = jnp.where(z_m, jnp.int32(1).astype(u_team.dtype), u_team)
            u_oteam = jnp.where(z_m, jnp.int32(1).astype(u_oteam.dtype), u_oteam)
            u_arm = jnp.where(z_m2, zom_arm.astype(u_arm.dtype), u_arm)
            u_tu = jnp.where(z_m, jnp.int32(0).astype(u_tu.dtype), u_tu)
            u_wounds = jnp.where(z_m, jnp.int32(0).astype(u_wounds.dtype), u_wounds)
            u_morale = jnp.where(z_m, jnp.int32(100).astype(u_morale.dtype), u_morale)
            u_wpn = jnp.where(z_m, jnp.int32(-1).astype(u_wpn.dtype), u_wpn)
            u_ammo = jnp.where(z_m, jnp.int32(0).astype(u_ammo.dtype), u_ammo)
            rep.update(
                unit_armor_id=jnp.where(z_m, jnp.int8(ARMOR_ZOMBIE).astype(state.unit_armor_id.dtype), state.unit_armor_id),
                unit_max_tu=jnp.where(z_m, z_max_tu.astype(state.unit_max_tu.dtype), state.unit_max_tu),
                unit_energy=jnp.where(z_m, z_max_en.astype(state.unit_energy.dtype), state.unit_energy),
                unit_max_energy=jnp.where(z_m, z_max_en.astype(state.unit_max_energy.dtype), state.unit_max_energy),
                unit_reactions=jnp.where(z_m, z_react.astype(state.unit_reactions.dtype), state.unit_reactions),
                unit_bravery=jnp.where(z_m, jnp.int32(110).astype(state.unit_bravery.dtype), state.unit_bravery),
                unit_panicked=jnp.where(z_m, jnp.bool_(False), state.unit_panicked),
                unit_mind_controlled=jnp.where(z_m, jnp.bool_(False), state.unit_mind_controlled),
                unit_spare_clips=jnp.where(z_m, jnp.int32(0).astype(state.unit_spare_clips.dtype), state.unit_spare_clips),
                unit_he_grenades=jnp.where(z_m, jnp.int32(0).astype(state.unit_he_grenades.dtype), state.unit_he_grenades),
                unit_smoke_grenades=jnp.where(z_m, jnp.int32(0).astype(state.unit_smoke_grenades.dtype), state.unit_smoke_grenades),
                unit_flares=jnp.where(z_m, jnp.int32(0).astype(state.unit_flares.dtype), state.unit_flares),
                unit_prox_mines=jnp.where(z_m, jnp.int32(0).astype(state.unit_prox_mines.dtype), state.unit_prox_mines),
                unit_medikit=jnp.where(z_m, jnp.int32(0).astype(state.unit_medikit.dtype), state.unit_medikit),
            )
            if state.ground_weapon_id is not None and state.ground_weapon_ammo is not None:
                drop_zw = do_zombify & (state.unit_weapon_id[target_idx] >= 0)
                rep["ground_weapon_id"] = jnp.where(drop_zw & tgt_tile_m, state.unit_weapon_id[target_idx].astype(jnp.int8), state.ground_weapon_id)
                rep["ground_weapon_ammo"] = jnp.where(drop_zw & tgt_tile_m, state.unit_ammo[target_idx].astype(jnp.int16), state.ground_weapon_ammo)
            if state.unit_sec_weapon_id is not None:
                rep["unit_sec_weapon_id"] = jnp.where(z_m, jnp.int8(-1).astype(state.unit_sec_weapon_id.dtype), state.unit_sec_weapon_id)
            if state.unit_sec_ammo is not None:
                rep["unit_sec_ammo"] = jnp.where(z_m, jnp.int16(0).astype(state.unit_sec_ammo.dtype), state.unit_sec_ammo)
            if state.unit_c4_count is not None:
                rep["unit_c4_count"] = jnp.where(z_m, jnp.int8(0).astype(state.unit_c4_count.dtype), state.unit_c4_count)
            if state.unit_medikit_charges is not None:
                rep["unit_medikit_charges"] = jnp.where(z_m2, jnp.int32(0), state.unit_medikit_charges)
            if state.unit_primed_grenade is not None:
                drop_zpg = do_zombify & (state.unit_primed_grenade[target_idx] >= 0)
                rep["ground_grenade_timer"] = jnp.where(drop_zpg & tgt_tile_m, state.unit_primed_grenade[target_idx], state.ground_grenade_timer)
                rep["ground_grenade_owner"] = jnp.where(drop_zpg & tgt_tile_m, state.unit_team[target_idx].astype(jnp.int8), state.ground_grenade_owner)
                rep["unit_primed_grenade"] = jnp.where(z_m, jnp.int8(-1).astype(state.unit_primed_grenade.dtype), state.unit_primed_grenade)
            if state.unit_carrying_body is not None:
                rep["unit_carrying_body"] = jnp.where(z_m, jnp.int8(-1).astype(state.unit_carrying_body.dtype), state.unit_carrying_body)
            if state.unit_offhand_occupied is not None:
                rep["unit_offhand_occupied"] = jnp.where(z_m, jnp.bool_(False), state.unit_offhand_occupied)
        else:
            u_arm = jnp.where(z_m2, zom_arm.astype(u_arm.dtype), u_arm)
            u_tu = jnp.where(z_m, jnp.int32(40).astype(u_tu.dtype), u_tu)
            u_wounds = jnp.where(z_m, jnp.int32(0).astype(u_wounds.dtype), u_wounds)
            u_morale = jnp.where(z_m, jnp.int32(100).astype(u_morale.dtype), u_morale)
            rep.update(
                unit_armor_id=jnp.where(z_m, jnp.int8(ARMOR_ZOMBIE).astype(state.unit_armor_id.dtype), state.unit_armor_id),
                unit_max_tu=jnp.where(z_m, jnp.int32(40).astype(state.unit_max_tu.dtype), state.unit_max_tu),
                unit_energy=jnp.where(z_m, jnp.int32(110).astype(state.unit_energy.dtype), state.unit_energy),
                unit_max_energy=jnp.where(z_m, jnp.int32(110).astype(state.unit_max_energy.dtype), state.unit_max_energy),
                unit_reactions=jnp.where(z_m, jnp.int32(40).astype(state.unit_reactions.dtype), state.unit_reactions),
                unit_bravery=jnp.where(z_m, jnp.int32(110).astype(state.unit_bravery.dtype), state.unit_bravery),
                unit_panicked=jnp.where(z_m, jnp.bool_(False), state.unit_panicked),
                unit_mind_controlled=jnp.where(z_m, jnp.bool_(False), state.unit_mind_controlled),
            )
        if state.unit_under_armor is not None:
            rep["unit_under_armor"] = jnp.where(
                z_m, params.rules.armor_under[ARMOR_ZOMBIE].astype(state.unit_under_armor.dtype), state.unit_under_armor
            )

    rep.update(
        unit_tu=u_tu,
        unit_team=u_team,
        unit_orig_team=u_oteam,
        unit_armor=u_arm,
        unit_wounds=u_wounds,
        unit_morale=u_morale,
        unit_weapon_id=u_wpn,
        unit_ammo=u_ammo,
    )
    new_state = state.replace(**rep)
    if params.enable_exact_zombification:
        # If melee lethally killed a Zombie (not stun KO), hatch Chryssalid!
        melee_lethal = tgt_m & killed & (~stun_ko)
        new_state = hatch_dead_zombies(new_state, params, melee_lethal)
    if params.enable_exact_morale_panic or params.enable_officer_morale_and_full_panic:
        m_killed_mor = (killed & (~stun_ko)) if params.enable_exact_throw_facing_and_blast_cleanup else killed
        cas_m = (m_killed_mor | do_zombify) if params.enable_exact_zombification else m_killed_mor
        mk_vec = tgt_m & cas_m
        new_state = new_state.replace(
            unit_morale=apply_casualty_morale(
                new_state.unit_morale, state.unit_alive, state.unit_orig_team, state.unit_team,
                state.unit_bravery, state.unit_is_large, params, mk_vec, killer_idx=attacker_idx,
                unit_rank=state.unit_rank,
            )
        )
    return new_state, net_dmg, (killed | do_zombify).astype(jnp.int32)


def resolve_free_fire_tile(
    state: EnvState,
    params: EnvParams,
    shooter_idx: jnp.ndarray,
    target_pos: jnp.ndarray,
    mode: jnp.ndarray,
    acc_scale_half: bool = False,
    act: jnp.ndarray | bool = True,
) -> tuple[EnvState, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """OpenXcom ProjectileFlyBState.cpp:191-275 & TileEngine.cpp:643-804 (canTargetTile):
    Free-fire weapon at ANY tile `target_pos` (walls, doors, ground for HE splash, or blind-fire into smoke/darkness).
    Returns (new_state, enemy_dmg, enemy_kills, self_dmg, self_kills).
    """
    h, w = state.terrain.shape
    mode = jnp.asarray(mode, dtype=jnp.int32)
    weapon_id_raw = state.unit_weapon_id[shooter_idx]
    weapon_id = jnp.maximum(jnp.int32(0), weapon_id_raw)
    shooter_team = state.unit_team[shooter_idx]
    shooter_pos = state.unit_pos[shooter_idx]
    mode_acc, mode_tu_pct, num_pellets = get_weapon_mode_stats(params, weapon_id, mode)
    tu_cost = get_action_tu_cost(state.unit_max_tu[shooter_idx], mode_tu_pct)
    new_facing = direction_from_delta(target_pos[0] - shooter_pos[0], target_pos[1] - shooter_pos[1])

    clip_size = params.rules.weapon_clip_size[weapon_id]
    ammo_avail = state.unit_ammo[shooter_idx]
    actual_pellets = jnp.where(
        weapon_id_raw >= 0,
        jnp.where(clip_size < 0, num_pellets, jnp.minimum(num_pellets, ammo_avail)),
        jnp.int32(0),
    )
    new_ammo = jnp.where(clip_size < 0, ammo_avail, jnp.maximum(0, ammo_avail - actual_pellets))
    new_tu = jnp.maximum(0, state.unit_tu[shooter_idx] - tu_cost)

    if params.enable_hwp_turret and state.unit_turret_facing is not None:
        is_hwp_ff = (state.unit_species[shooter_idx] == SPECIES_HWP) | (state.unit_species[shooter_idx] == SPECIES_HOVERTANK)
        hull_ff = jnp.where(is_hwp_ff, state.unit_facing[shooter_idx], new_facing)
        state = state.replace(
            unit_facing=set_at(state.unit_facing, shooter_idx, hull_ff),
            unit_turret_facing=set_at(state.unit_turret_facing, shooter_idx, new_facing.astype(jnp.int8)),
            unit_tu=set_at(state.unit_tu, shooter_idx, new_tu),
            unit_ammo=set_at(state.unit_ammo, shooter_idx, new_ammo),
            stats=state.stats.replace(
                snap_shots=add_at(state.stats.snap_shots, shooter_team, (mode == MODE_SNAP).astype(jnp.int32)),
                aimed_shots=add_at(state.stats.aimed_shots, shooter_team, (mode == MODE_AIMED).astype(jnp.int32)),
                auto_shots=add_at(state.stats.auto_shots, shooter_team, (mode == MODE_AUTO).astype(jnp.int32)),
            ),
        )
    else:
        state = state.replace(
            unit_facing=set_at(state.unit_facing, shooter_idx, new_facing),
            unit_tu=set_at(state.unit_tu, shooter_idx, new_tu),
            unit_ammo=set_at(state.unit_ammo, shooter_idx, new_ammo),
            stats=state.stats.replace(
                snap_shots=add_at(state.stats.snap_shots, shooter_team, (mode == MODE_SNAP).astype(jnp.int32)),
                aimed_shots=add_at(state.stats.aimed_shots, shooter_team, (mode == MODE_AIMED).astype(jnp.int32)),
                auto_shots=add_at(state.stats.auto_shots, shooter_team, (mode == MODE_AUTO).astype(jnp.int32)),
            ),
        )

    if params.enable_exact_accuracy and state.unit_body_wounds is not None:
        off_u = state.unit_offhand_occupied[shooter_idx] if state.unit_offhand_occupied is not None else jnp.bool_(False)
        eff_acc = get_firing_accuracy_exact(
            state.unit_firing[shooter_idx], mode_acc, state.unit_kneeling[shooter_idx],
            state.unit_hp[shooter_idx], state.unit_max_hp[shooter_idx],
            state.unit_body_wounds[shooter_idx], params.rules.weapon_two_handed[weapon_id], off_u,
        )
    else:
        eff_acc = get_firing_accuracy(
            state.unit_firing[shooter_idx], mode_acc, state.unit_kneeling[shooter_idx],
            state.unit_hp[shooter_idx], state.unit_max_hp[shooter_idx],
            firing_wounds(params, state.unit_body_wounds[shooter_idx] if state.unit_body_wounds is not None else None,
                          state.unit_wounds[shooter_idx], params.rules.weapon_two_handed[weapon_id]),
        )
    if params.enable_oxce_accuracy_dropoff:
        eff_acc = apply_oxce_range_dropoff(eff_acc, shooter_pos, target_pos, mode)
    if params.enable_exact_zombify_psi_and_blast:
        # OXCE Projectile.cpp:388-412: noLOSAccuracyPenalty (0.75x when blind-firing at an unseen tile)!
        has_vis_t = state.visible[shooter_team, target_pos[0], target_pos[1]]
        eff_acc = jnp.where(has_vis_t, eff_acc, jnp.maximum(jnp.int32(1), (eff_acc * 75) // 100))
    if acc_scale_half:
        # OpenXcom ProjectileFlyBState.cpp:312-315: berserk shots fire at halved accuracy!
        eff_acc = jnp.maximum(jnp.int32(1), eff_acc // 2)
    wpn_pow = (
        params.rules.weapon_power_exact[weapon_id]
        if params.enable_exact_species_abilities
        else params.rules.weapon_power[weapon_id]
    )
    w_dtype = params.rules.weapon_damage_type[weapon_id]

    use_edges_ff = params.enable_edge_walls and state.edge_w is not None

    def _one_pellet(st: EnvState, p_idx: int):
        active = (p_idx < actual_pellets) & st.unit_alive[shooter_idx]
        rng, k_hit, k_sy, k_sx, k_dmg, k_side, k_spl = jax.random.split(st.rng, 7)

        # Apply accuracy scatter around target_pos (Projectile.cpp:371-398)
        hit_p = compute_hit_probability(eff_acc, shooter_pos, target_pos, jnp.bool_(False), jnp.bool_(False))
        on_target = jax.random.uniform(k_hit) < hit_p
        jy = jnp.where(on_target, jnp.int32(0), jax.random.randint(k_sy, (), -1, 2))
        jx = jnp.where(on_target, jnp.int32(0), jax.random.randint(k_sx, (), -1, 2))
        aim_y = jnp.clip(target_pos[0] + jy, 0, h - 1)
        aim_x = jnp.clip(target_pos[1] + jx, 0, w - 1)

        # Trace 20-step ray from shooter_pos through aim tile (stopping at first wall/door/unit or aim tile)
        ts = jnp.linspace(0.05, 1.0, 20, dtype=jnp.float32)
        sy = jnp.clip(jnp.floor(shooter_pos[0].astype(jnp.float32) + 0.5 + ts * (aim_y - shooter_pos[0]).astype(jnp.float32)).astype(jnp.int32), 0, h - 1)
        sx = jnp.clip(jnp.floor(shooter_pos[1].astype(jnp.float32) + 0.5 + ts * (aim_x - shooter_pos[1]).astype(jnp.float32)).astype(jnp.int32), 0, w - 1)
        not_orig = ~((sy == shooter_pos[0]) & (sx == shooter_pos[1]))
        t_vals = st.terrain[sy, sx]
        u_vals = st.unit_grid[sy, sx].astype(jnp.int32)
        is_wall_hit = not_orig & ((t_vals == TILE_FULL_WALL) | (t_vals == TILE_DOOR_CLOSED) | ((sy == aim_y) & (sx == aim_x) & (t_vals == TILE_HALF_COVER)))
        is_unit_hit = not_orig & (u_vals >= 0) & (u_vals != shooter_idx) & st.unit_alive[jnp.maximum(0, u_vals)]
        any_evt = is_wall_hit | is_unit_hit
        has_evt = jnp.any(any_evt)
        fi = jnp.argmax(any_evt)

        if use_edges_ff:
            # Free fire at / through edge walls (ProjectileFlyBState.cpp:191-275 lets the player target a wall part;
            # TileEngine::calculateLineHitObjects stops the bullet at the first O_WESTWALL/O_NORTHWALL voxel):
            # first Stop_LOS edge part on the path (or the partial-LOFT part crossed into the aimed tile).
            ys_e = jnp.concatenate([shooter_pos[0:1], sy])
            xs_e = jnp.concatenate([shooter_pos[1:2], sx])
            ones_e = jnp.ones_like(ys_e, dtype=jnp.bool_)
            e_hit, e_k, e_y, e_x, e_slot = _EW.first_solid_crossing_direct(
                st.edge_w, st.edge_n, ys_e, xs_e, ones_e, prop_lut=_EW.STOP_LOS
            )
            e_first = e_hit & ((~has_evt) | (e_k <= fi))
            c_hit, c_k, c_y, c_x, c_slot = _EW.first_solid_crossing_direct(
                st.edge_w, st.edge_n, ys_e, xs_e, ones_e, prop_lut=_EW.COVER
            )
            c_first = (~e_first) & (~has_evt) & c_hit & (sy[c_k] == aim_y) & (sx[c_k] == aim_x)
            e_strike = active & (e_first | c_first)
            e_sy = jnp.where(e_first, e_y, c_y)
            e_sx = jnp.where(e_first, e_x, c_x)
            e_ss = jnp.where(e_first, e_slot, c_slot)
            # bullet stops on the near side of the struck edge (impact tile = last tile before the crossing)
            pre_y = jnp.where(e_k >= 1, sy[jnp.maximum(e_k - 1, 0)], shooter_pos[0])
            pre_x = jnp.where(e_k >= 1, sx[jnp.maximum(e_k - 1, 0)], shooter_pos[1])
            has_evt = has_evt & (~e_first)
        hit_u = active & has_evt & is_unit_hit[fi]
        hit_uid = jnp.where(hit_u, u_vals[fi], jnp.int32(0))
        hit_t = active & has_evt & (~is_unit_hit[fi]) & is_wall_hit[fi]
        imp_y = jnp.where(has_evt, sy[fi], aim_y)
        imp_x = jnp.where(has_evt, sx[fi], aim_x)
        if use_edges_ff:
            imp_y = jnp.where(e_first, pre_y, imp_y)
            imp_x = jnp.where(e_first, pre_x, imp_x)

        # Direct bullet damage on struck unit (works on unseen enemies in smoke/darkness!)
        if params.enable_exact_zombify_psi_and_blast:
            ff_dr = jnp.where(w_dtype == DT_HE, jnp.int32(50), jnp.int32(100))
            raw_roll = jax.random.randint(k_dmg, (), (wpn_pow * (100 - ff_dr)) // 100, (wpn_pow * (100 + ff_dr)) // 100 + 1)
        else:
            raw_roll = jax.random.randint(k_dmg, (), 0, 2 * wpn_pow + 1)
        dmod_u = get_damage_modifier(params, st.unit_armor_id[hit_uid], w_dtype)
        raw_u = jnp.floor(raw_roll.astype(jnp.float32) * dmod_u).astype(jnp.int32)
        hside = jnp.where(
            params.enable_directional_armor,
            compute_hit_side(k_side, shooter_pos, st.unit_pos[hit_uid], st.unit_facing[hit_uid]),
            jnp.int32(SIDE_FRONT),
        )
        t_arm = st.unit_armor[hit_uid, hside]
        is_ff_aoe_w = (params.rules.weapon_blast_radius[weapon_id] > jnp.float32(0.0)) if params.enable_exact_aoe_weapons else jnp.bool_(False)
        net_u = jnp.where(hit_u & (~is_ff_aoe_w), jnp.maximum(0, raw_u - t_arm), jnp.int32(0))
        is_stun_w = w_dtype == DT_STUN
        hp_d = jnp.where(is_stun_w, jnp.int32(0), net_u)
        new_hp_u = jnp.maximum(0, st.unit_hp[hit_uid] - hp_d)
        ff_cstun = jnp.int32(0)
        not_inc_ff = (w_dtype != DT_IN) if params.enable_exact_fire_smoke else jnp.bool_(True)
        if params.enable_exact_damage_types:
            k_fcs = jax.random.fold_in(k_dmg, 77)
            smod_ff = get_damage_modifier(params, st.unit_armor_id[hit_uid], jnp.int32(DT_STUN))
            ff_cstun = jnp.where(
                hit_u & (hp_d > 0) & not_inc_ff & (smod_ff > 0.0),
                jax.random.randint(k_fcs, (), 0, jnp.maximum(1, (hp_d // 4) + 1)),
                jnp.int32(0),
            )
        new_stun_u = st.unit_stun[hit_uid] + jnp.where(is_stun_w, net_u, ff_cstun)
        stun_ko_u = hit_u & (net_u > 0) & (new_hp_u > 0) & (new_stun_u >= new_hp_u)
        if params.enable_exact_unconscious:
            nc_ff_dir = st.unit_is_large[hit_uid] | (st.unit_species[hit_uid] == SPECIES_ZOMBIE)
            new_hp_u = jnp.where(stun_ko_u & nc_ff_dir, jnp.int32(0), new_hp_u)
            stun_ko_u = stun_ko_u & (~nc_ff_dir)
        lethal_u = hit_u & (net_u > 0) & (new_hp_u <= 0)
        killed_u = lethal_u | stun_ko_u

        # Direct-hit fatal wounds & hit morale (BattleUnit.cpp:1154-1176, TileEngine.cpp:1168)
        k_fw1, k_fw2 = jax.random.split(jax.random.fold_in(k_dmg, 83))
        if params.enable_exact_unconscious:
            wable_ff = (~st.unit_is_large[hit_uid]) & (~(jnp.asarray(params.asymmetric_mode, dtype=jnp.bool_) & (st.unit_orig_team[hit_uid] == 1)))
        else:
            wable_ff = ~st.unit_is_large[hit_uid]
        if params.enable_body_part_wounds:
            wable_ff = is_woundable_exact(params, st.unit_is_large[hit_uid], st.unit_orig_team[hit_uid], st.unit_species[hit_uid])
        n_u = st.unit_alive.shape[0]
        u_iota_f = jnp.arange(n_u, dtype=jnp.int32)
        m_hit_f = u_iota_f == hit_uid
        m_sh_f = jnp.arange(2, dtype=jnp.int32) == shooter_team
        imp_tile_m = (
            (jnp.arange(h, dtype=jnp.int32)[:, None] == imp_y)
            & (jnp.arange(w, dtype=jnp.int32)[None, :] == imp_x)
        )
        w_trig_ff = hit_u & (hp_d > 0) & wable_ff & not_inc_ff & (jax.random.randint(k_fw1, (), 0, 11) < hp_d)
        w_add_ff = jnp.where(w_trig_ff, jax.random.randint(k_fw2, (), 1, 4), jnp.int32(0))
        new_w_arr = jnp.where(m_hit_f, st.unit_wounds + w_add_ff.astype(st.unit_wounds.dtype), st.unit_wounds)
        new_bw_arr = st.unit_body_wounds
        if params.enable_body_part_wounds and st.unit_body_wounds is not None:
            # BattleUnit.cpp:1153-1176: body part from impact height & side (as for aimed bullets)
            h_ff = jnp.where(st.unit_kneeling[hit_uid], jnp.int32(14), jnp.int32(22))
            bp_ff = wound_body_part(jax.random.fold_in(k_fw2, 5), hside, h_ff)
            m_bp_f = m_hit_f[:, None] & (jnp.arange(6, dtype=jnp.int32)[None, :] == bp_ff)
            new_bw_arr = jnp.where(m_bp_f, st.unit_body_wounds + w_add_ff.astype(st.unit_body_wounds.dtype), st.unit_body_wounds)
        elif params.enable_exact_accuracy and st.unit_body_wounds is not None:
            m_bp_f = m_hit_f[:, None] & (jnp.arange(6, dtype=jnp.int32)[None, :] == BODYPART_TORSO)
            new_bw_arr = jnp.where(m_bp_f, st.unit_body_wounds + w_add_ff.astype(st.unit_body_wounds.dtype), st.unit_body_wounds)
        if params.enable_exact_hit_memory_and_berserk:
            # SupSuper TileEngine.cpp:1168 & BattleUnit.cpp:1209: leader_mod hit morale & cumulative body-part wounds (incl. DT_STUN)!
            if params.enable_officer_morale_and_full_panic and st.unit_rank is not None:
                t0_alive_ff = st.unit_alive & (st.unit_orig_team == 0) & (~st.unit_is_large)
                max_r0_ff = jnp.max(jnp.where(t0_alive_ff, st.unit_rank.astype(jnp.int32), jnp.int32(-1)))
                l_mod_ff = jnp.where(
                    (st.unit_orig_team[hit_uid] == 0) & (max_r0_ff >= 2),
                    jnp.int32(100) + jnp.minimum(jnp.int32(50), (max_r0_ff - jnp.int32(1)) * jnp.int32(10) + jnp.int32(10)),
                    jnp.int32(100),
                )
            else:
                l_mod_ff = jnp.int32(100)
            hit_ml_ff = ((net_u * (110 - st.unit_bravery[hit_uid])) // 100) * jnp.int32(100) // jnp.maximum(jnp.int32(1), l_mod_ff)
            cum_w_ff = (
                jnp.where((hp_d > 0) & wable_ff & not_inc_ff, new_bw_arr[hit_uid, bp_ff if params.enable_body_part_wounds else BODYPART_TORSO], jnp.int32(0))
                if (body_wounds_on(params) and new_bw_arr is not None)
                else w_add_ff
            )
            mloss_ff = jnp.where(
                jnp.asarray(params.enable_morale, dtype=jnp.bool_) & hit_u & (net_u > 0) & (~st.unit_is_large[hit_uid]) & (st.unit_bravery[hit_uid] < 110),
                hit_ml_ff + cum_w_ff,
                jnp.int32(0),
            )
        else:
            mloss_ff = jnp.where(
                jnp.asarray(params.enable_morale, dtype=jnp.bool_) & hit_u & (hp_d > 0) & (~st.unit_is_large[hit_uid]) & (st.unit_bravery[hit_uid] < 110),
                ((hp_d * (110 - st.unit_bravery[hit_uid])) // 100) + w_add_ff,
                jnp.int32(0),
            )
        new_morale_arr = jnp.where(m_hit_f, jnp.maximum(0, st.unit_morale - mloss_ff).astype(st.unit_morale.dtype), st.unit_morale)

        new_hp_arr = jnp.where(m_hit_f & hit_u, new_hp_u.astype(st.unit_hp.dtype), st.unit_hp)
        new_stun_arr = jnp.where(m_hit_f & hit_u, new_stun_u.astype(st.unit_stun.dtype), st.unit_stun)
        new_alive_arr = jnp.where(m_hit_f & killed_u, jnp.bool_(False), st.unit_alive)
        if params.enable_large_unit_footprint:
            new_grid = jnp.where(killed_u, stamp_grid_unit(st.unit_grid, st.unit_pos[hit_uid], st.unit_is_large[hit_uid], jnp.int8(-1)), st.unit_grid)
        else:
            new_grid = jnp.where(killed_u, set_at(st.unit_grid, (st.unit_pos[hit_uid, 0], st.unit_pos[hit_uid, 1]), jnp.int8(-1)), st.unit_grid)
        wear_u = jnp.where(not_inc_ff, core_armor_wear(hp_d, params), jnp.int32(0))
        m_arm_f = m_hit_f[:, None] & (jnp.arange(4, dtype=jnp.int32)[None, :] == hside)
        new_arm_arr = jnp.where(m_arm_f & hit_u, jnp.maximum(0, t_arm - wear_u).astype(st.unit_armor.dtype), st.unit_armor)

        # Destructible wall / door / half-cover damage on impact tile
        cur_t = st.terrain[imp_y, imp_x]
        cur_thp = st.terrain_hp[imp_y, imp_x].astype(jnp.int32)
        dest_t = hit_t & ((cur_t == TILE_FULL_WALL) | (cur_t == TILE_DOOR_CLOSED) | (cur_t == TILE_HALF_COVER))
        if params.enable_exact_terrain_armor:
            # TileEngine.cpp:1120-1130: bullet rolls 25%..75% weapon power vs single-hit tile armor (NO HP chipping!)
            t_lo_ff = wpn_pow // 4
            t_hi_ff = jnp.maximum(t_lo_ff + 1, (wpn_pow * 3) // 4 + 1)
            t_roll_ff = jax.random.randint(k_dmg, (), t_lo_ff, t_hi_ff)
            broken_t = dest_t & (t_roll_ff >= cur_thp)
            rem_thp = jnp.where(broken_t, jnp.int32(0), cur_thp)
        else:
            rem_thp = cur_thp - jnp.where(dest_t, raw_roll, jnp.int32(0))
            broken_t = dest_t & (rem_thp <= 0)
        next_t_val = jnp.where(broken_t, jnp.where(cur_t == TILE_FULL_WALL, jnp.uint8(TILE_HALF_COVER), jnp.uint8(TILE_OPEN)), cur_t)
        next_thp_val = jnp.where(broken_t, jnp.where(cur_t == TILE_FULL_WALL, jnp.int16(25), jnp.int16(0)), jnp.maximum(0, rem_thp).astype(jnp.int16))
        new_terr = jnp.where(imp_tile_m, next_t_val, st.terrain)
        new_thp = jnp.where(imp_tile_m, next_thp_val, st.terrain_hp)
        ff_ew = st.edge_w
        ff_en = st.edge_n
        if use_edges_ff:
            # TileEngine::hit (TileEngine.cpp:1120-1130): RNG(power/4, 3*power/4) >= part armor destroys the part
            e_lo = wpn_pow // 4
            e_roll = jax.random.randint(jax.random.fold_in(k_dmg, 0xED6E), (), e_lo, jnp.maximum(e_lo + 1, (wpn_pow * 3) // 4 + 1))
            ff_ew, ff_en, e_kill_ff = _EW.damage_edge(ff_ew, ff_en, e_sy, e_sx, e_ss, e_roll, e_strike)
            n_edge_dest_ff = e_kill_ff.astype(jnp.int32)

        # Ground-aim AOE splash at (imp_y, imp_x): DT_HE, DT_STUN (Stun Bomb), DT_IN (Incendiary Rocket)!
        spl_center = jnp.array([imp_y, imp_x], dtype=jnp.int32)
        new_unconc_val_f = jnp.where(
            jnp.asarray(params.enable_unconscious_wakeup, dtype=jnp.bool_) & stun_ko_u,
            jnp.bool_(True),
            jnp.where(lethal_u, jnp.bool_(False), st.unit_unconscious[hit_uid]),
        )
        new_unconc_arr = jnp.where(m_hit_f, new_unconc_val_f, st.unit_unconscious)
        new_fire_ff = st.fire
        new_ufire_ff = st.unit_fire_turns
        new_uarm_ff = st.unit_under_armor
        new_civ_ff = st.civ_alive
        n_civ_k_ff = jnp.int32(0)
        dest_spl_ff = jnp.zeros_like(st.terrain, dtype=jnp.bool_)
        in_spl = jnp.zeros((n_u,), dtype=jnp.bool_)
        spl_he_hp = jnp.zeros((n_u,), dtype=jnp.int32)
        dest_it_ff = jnp.zeros_like(st.terrain, dtype=jnp.bool_)
        if params.enable_exact_aoe_weapons:
            aoe_r_ff = params.rules.weapon_blast_radius[weapon_id]
            do_he_spl = active & (aoe_r_ff > jnp.float32(0.0))
            is_ff_in = w_dtype == DT_IN
            is_ff_stun = w_dtype == DT_STUN
            is_ff_he = w_dtype == DT_HE
            spl_pow_ff = wpn_pow.astype(jnp.float32)
            spl_fall_ff = jnp.float32(0.75) / jnp.maximum(aoe_r_ff, jnp.float32(1.0))
            dy_f = jnp.arange(h, dtype=jnp.int32)[:, None] - imp_y
            dx_f = jnp.arange(w, dtype=jnp.int32)[None, :] - imp_x
            d_grid_f = jnp.sqrt((dy_f * dy_f + dx_f * dx_f).astype(jnp.float32))
            if params.enable_exact_zombify_psi_and_blast:
                from jaxcom.mechanics.explosives import compute_linear_blast_map
                p_map_ff = compute_linear_blast_map(
                    new_terr, spl_center, spl_pow_ff, d_grid_f,
                    wall_block=params.enable_wall_blast_block, is_dt_in=is_ff_in,
                )
            elif params.enable_wall_blast_block:
                from jaxcom.mechanics.explosives import compute_blast_attenuation_map
                p_map_ff = compute_blast_attenuation_map(new_terr, spl_center, spl_pow_ff, d_grid_f, falloff_rate=spl_fall_ff)
            else:
                p_map_ff = spl_pow_ff * jnp.maximum(0.0, 1.0 - spl_fall_ff * d_grid_f)
            if use_edges_ff:
                # edge walls shield the splash; only DT_HE detonates them (TileEngine.cpp:1430-1437, 1463-1474)
                p_map_ff, _, ew_sf, en_sf, nd_sf = _EW.blast_with_edges(
                    ff_ew, ff_en, spl_center, p_map_ff, p_map_ff, d_grid_f <= aoe_r_ff
                )
                det_ff = do_he_spl & is_ff_he
                ff_ew = jnp.where(det_ff, ew_sf, ff_ew)
                ff_en = jnp.where(det_ff, en_sf, ff_en)
                n_edge_dest_ff = n_edge_dest_ff + jnp.where(det_ff, nd_sf, jnp.int32(0))
            aoe_dm_ff = get_damage_modifier(params, st.unit_armor_id, w_dtype)
            if params.enable_large_unit_footprint:
                offs_f = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=jnp.int32)
                tp4_f = jnp.clip(st.unit_pos[:, None, :] + offs_f[None, :, :], 0, jnp.array([h - 1, w - 1], dtype=jnp.int32))
                ud4_f = jnp.sqrt(jnp.sum((tp4_f - spl_center[None, None, :]) ** 2, axis=-1).astype(jnp.float32))
                ta4_f = jnp.array([True, False, False, False], dtype=jnp.bool_)[None, :] | st.unit_is_large[:, None]
                ep4_f = p_map_ff[tp4_f[:, :, 0], tp4_f[:, :, 1]]
                in4_f = do_he_spl & new_alive_arr[:, None] & ta4_f & (ud4_f <= aoe_r_ff) & (ep4_f > 0.0)
                u01_f4 = jax.random.uniform(k_spl, (n_u, 4), minval=0.0, maxval=1.0)
                he_sr4 = jnp.floor(ep4_f * (0.5 + u01_f4) * aoe_dm_ff[:, None]).astype(jnp.int32)
                st_sr4 = jnp.floor(ep4_f * (2.0 * u01_f4) * aoe_dm_ff[:, None]).astype(jnp.int32)
                in_sr4 = jnp.floor((5.0 + jnp.floor(u01_f4 * 6.0)) * aoe_dm_ff[:, None]).astype(jnp.int32)
                sr4_f = jnp.where(is_ff_in, in_sr4, jnp.where(is_ff_stun, st_sr4, he_sr4))
                if params.enable_under_armor:
                    ua_f = st.unit_under_armor if st.unit_under_armor is not None else params.rules.armor_under[st.unit_armor_id]
                    gz4_f = (jnp.abs(tp4_f[:, :, 0] - imp_y) < 2) & (jnp.abs(tp4_f[:, :, 1] - imp_x) < 2)
                    sa4_f = jnp.where(is_ff_in, jnp.int32(0), jnp.where(gz4_f, ua_f[:, None], new_arm_arr[:, 1:2]))
                else:
                    sa4_f = jnp.where(is_ff_in, jnp.int32(0), new_arm_arr[:, 1:2])
                spl_net = jnp.sum(jnp.where(in4_f, jnp.maximum(0, sr4_f - sa4_f), jnp.int32(0)), axis=-1)
                in_spl = jnp.any(in4_f, axis=-1)
                ep_max_f = jnp.max(jnp.where(ta4_f, ep4_f, jnp.float32(0.0)), axis=-1)
            else:
                u_dist = jnp.sqrt(jnp.sum((st.unit_pos - spl_center[None, :]) ** 2, axis=-1).astype(jnp.float32))
                ep_max_f = p_map_ff[st.unit_pos[:, 0], st.unit_pos[:, 1]]
                in_spl = do_he_spl & new_alive_arr & (u_dist <= aoe_r_ff) & (ep_max_f > 0.0)
                u01_f1 = jax.random.uniform(k_spl, (n_u,), minval=0.0, maxval=1.0)
                he_sr1 = jnp.floor(ep_max_f * (0.5 + u01_f1) * aoe_dm_ff).astype(jnp.int32)
                st_sr1 = jnp.floor(ep_max_f * (2.0 * u01_f1) * aoe_dm_ff).astype(jnp.int32)
                in_sr1 = jnp.floor((5.0 + jnp.floor(u01_f1 * 6.0)) * aoe_dm_ff).astype(jnp.int32)
                spl_raw = jnp.where(is_ff_in, in_sr1, jnp.where(is_ff_stun, st_sr1, he_sr1))
                if params.enable_under_armor:
                    ua_s = st.unit_under_armor if st.unit_under_armor is not None else params.rules.armor_under[st.unit_armor_id]
                    gz_s = (jnp.abs(st.unit_pos[:, 0] - imp_y) < 2) & (jnp.abs(st.unit_pos[:, 1] - imp_x) < 2)
                    spl_arm = jnp.where(is_ff_in, jnp.int32(0), jnp.where(gz_s, ua_s, new_arm_arr[:, 1]))
                else:
                    spl_arm = jnp.where(is_ff_in, jnp.int32(0), new_arm_arr[:, 1])
                spl_net = jnp.where(in_spl, jnp.maximum(0, spl_raw - spl_arm), jnp.int32(0))
            spl_he_hp = jnp.where(is_ff_he, spl_net, jnp.int32(0))
            new_hp_arr = jnp.maximum(0, new_hp_arr - jnp.where(is_ff_stun, jnp.int32(0), spl_net))
            ff_spl_cs = jnp.int32(0)
            if params.enable_exact_damage_types:
                k_fcs2 = jax.random.fold_in(k_spl, 77)
                smod_f2 = get_damage_modifier(params, st.unit_armor_id, jnp.int32(DT_STUN))
                max_fcs2 = jnp.maximum(jnp.int32(0), spl_he_hp // 4)
                ff_spl_cs = jnp.where(
                    in_spl & is_ff_he & (spl_he_hp > 0) & (smod_f2 > 0.0),
                    jnp.floor(jax.random.uniform(k_fcs2, (n_u,)) * (max_fcs2 + 1).astype(jnp.float32)).astype(jnp.int32),
                    jnp.int32(0),
                )
            new_stun_arr = new_stun_arr + jnp.where(is_ff_stun, spl_net, ff_spl_cs)
            spl_ko_f = in_spl & (new_hp_arr > 0) & (new_stun_arr >= new_hp_arr)
            if params.enable_exact_unconscious:
                nc_f = st.unit_is_large | (st.unit_species == SPECIES_ZOMBIE)
                new_hp_arr = jnp.where(spl_ko_f & nc_f, jnp.int32(0), new_hp_arr)
                spl_ko_f = spl_ko_f & (~nc_f)
            spl_lethal_f = in_spl & (new_hp_arr <= 0)
            spl_killed = spl_lethal_f | spl_ko_f
            new_alive_arr = new_alive_arr & (~spl_killed)
            new_unconc_arr = jnp.where(
                jnp.asarray(params.enable_unconscious_wakeup, dtype=jnp.bool_) & spl_ko_f,
                jnp.bool_(True),
                jnp.where(spl_lethal_f, jnp.bool_(False), new_unconc_arr),
            )
            carried_ff_all = (
                get_carried_body_mask(st, params)
                if (params.enable_exact_unconscious or params.enable_exact_xcom1_rules_and_cqc)
                else None
            )
            if params.enable_exact_unconscious:
                unc_kf = do_he_spl & is_ff_he & new_unconc_arr & (~new_alive_arr) & (~carried_ff_all) & (ep_max_f > 20.0)
                new_hp_arr = jnp.where(unc_kf, jnp.int32(0), new_hp_arr)
                new_unconc_arr = new_unconc_arr & (~unc_kf)
            if params.enable_exact_xcom1_rules_and_cqc:
                # OpenXcom TileEngine.cpp:1314-1320: DT_STUN AOE also adds stun to uncarried unconscious bodies on ground!
                u_dist_unc = jnp.sqrt(jnp.sum((st.unit_pos - spl_center[None, :]) ** 2, axis=-1).astype(jnp.float32))
                unc_stun_f = do_he_spl & is_ff_stun & new_unconc_arr & (~new_alive_arr) & (~carried_ff_all) & (u_dist_unc <= aoe_r_ff) & (ep_max_f > 0.0)
                k_us_ff = jax.random.fold_in(k_spl, 63)
                unc_s_raw = jnp.floor(ep_max_f * jax.random.uniform(k_us_ff, (n_u,), minval=0.0, maxval=2.0) * aoe_dm_ff).astype(jnp.int32)
                ua_ff_s = st.unit_under_armor if st.unit_under_armor is not None else params.rules.armor_under[st.unit_armor_id]
                unc_s_net = jnp.where(unc_stun_f, jnp.maximum(0, unc_s_raw - ua_ff_s), jnp.int32(0))
                new_stun_arr = new_stun_arr + unc_s_net
            dest_it_ff = do_he_spl & is_ff_he & (d_grid_f <= aoe_r_ff) & (p_map_ff > 20.0)
            if params.enable_under_armor:
                wear_ff_s = jnp.where(in_spl & is_ff_he, core_armor_wear(spl_he_hp, params), jnp.int32(0))
                gz_ff_s = (jnp.abs(st.unit_pos[:, 0] - imp_y) < 2) & (jnp.abs(st.unit_pos[:, 1] - imp_x) < 2)
                if new_uarm_ff is not None:
                    new_uarm_ff = jnp.maximum(0, new_uarm_ff - jnp.where(gz_ff_s, wear_ff_s, jnp.int32(0)))
                col1_ff = jnp.maximum(0, new_arm_arr[:, 1] - jnp.where(~gz_ff_s, wear_ff_s, jnp.int32(0)))
                new_arm_arr = jnp.where(
                    jnp.arange(4, dtype=jnp.int32)[None, :] == 1,
                    col1_ff[:, None].astype(new_arm_arr.dtype),
                    new_arm_arr,
                )
            # Ground-aimed HE destroys walls/cover/doors; DT_IN ignites tiles & units!
            dest_cand_f = do_he_spl & is_ff_he & (d_grid_f <= aoe_r_ff) & (
                (new_terr == TILE_FULL_WALL) | (new_terr == TILE_HALF_COVER) | (new_terr == TILE_DOOR_CLOSED)
            )
            if params.enable_exact_terrain_armor:
                dest_spl_ff = dest_cand_f & (p_map_ff >= 2.0 * new_thp.astype(jnp.float32))
            else:
                dest_spl_ff = dest_cand_f & (p_map_ff >= new_thp.astype(jnp.float32))
            new_terr = jnp.where(dest_spl_ff, jnp.where(new_terr == TILE_FULL_WALL, jnp.uint8(TILE_HALF_COVER), jnp.uint8(TILE_OPEN)), new_terr)
            new_thp = jnp.where(dest_spl_ff, jnp.where(new_terr == TILE_HALF_COVER, jnp.int16(25), jnp.int16(0)), new_thp)
            if params.enable_oxce_vision_and_flammability and st.tile_flammability is not None and st.tile_fuel is not None:
                from jaxcom.mechanics.explosives import ignite_tiles_by_flammability
                new_fire_ff = jnp.where(
                    do_he_spl & is_ff_in,
                    ignite_tiles_by_flammability(
                        k_spl, st.fire, st.tile_flammability, st.tile_fuel,
                        spl_pow_ff.astype(jnp.int32), (d_grid_f <= aoe_r_ff) & (p_map_ff > 0.0) & (new_terr != TILE_FULL_WALL),
                    ),
                    st.fire,
                )
            else:
                new_fire_ff = jnp.where(
                    do_he_spl & is_ff_in & (d_grid_f <= aoe_r_ff) & (p_map_ff > 0.0) & (new_terr != TILE_FULL_WALL),
                    jnp.maximum(st.fire, jnp.uint8(3)),
                    st.fire,
                )
            k_ign_ff = jax.random.fold_in(k_spl, 55)
            ign_hi_ff = jnp.maximum(jnp.int32(2), jnp.floor(jnp.float32(5.0) * aoe_dm_ff).astype(jnp.int32) + jnp.int32(1))
            ign_dur_ff = jnp.floor(jax.random.uniform(k_ign_ff, (n_u,)) * ign_hi_ff.astype(jnp.float32)).astype(jnp.int8)
            new_ufire_ff = jnp.where(
                do_he_spl & is_ff_in & in_spl & (spl_net > 0) & (ign_dur_ff > 0),
                jnp.maximum(st.unit_fire_turns, ign_dur_ff),
                st.unit_fire_turns,
            )
            civ_df = jnp.sqrt(jnp.sum((st.civ_pos - spl_center[None, :]) ** 2, axis=-1).astype(jnp.float32))
            civ_kf = jnp.asarray(params.enable_civilians, dtype=jnp.bool_) & st.civ_alive & do_he_spl & (is_ff_he | is_ff_in) & (civ_df <= aoe_r_ff) & (p_map_ff[st.civ_pos[:, 0], st.civ_pos[:, 1]] > 0.0)
            new_civ_ff = st.civ_alive & (~civ_kf)
            n_civ_k_ff = jnp.sum(civ_kf).astype(jnp.int32)
        else:
            do_he_spl = active & (w_dtype == DT_HE)
            he_pow = wpn_pow.astype(jnp.float32) * 0.85
            he_dm = get_damage_modifier(params, st.unit_armor_id, jnp.int32(DT_HE))
            u_dist = jnp.sqrt(jnp.sum((st.unit_pos - spl_center[None, :]) ** 2, axis=-1).astype(jnp.float32))
            in_spl = do_he_spl & new_alive_arr & (u_dist <= 2.1) & ((~hit_u) | (jnp.arange(n_u) != hit_uid))
            spl_raw = (he_pow * jnp.maximum(0.0, 1.0 - 0.30 * u_dist) * jax.random.uniform(k_spl, (n_u,), minval=0.5, maxval=1.5) * he_dm).astype(jnp.int32)
            if params.enable_under_armor:
                ua_s = st.unit_under_armor if st.unit_under_armor is not None else params.rules.armor_under[st.unit_armor_id]
                gz_s = (jnp.abs(st.unit_pos[:, 0] - imp_y) < 2) & (jnp.abs(st.unit_pos[:, 1] - imp_x) < 2)
                spl_arm = jnp.where(gz_s, ua_s, new_arm_arr[:, 1])
            else:
                spl_arm = new_arm_arr[:, 1]
            spl_net = jnp.where(in_spl, jnp.maximum(0, spl_raw - spl_arm), jnp.int32(0))
            new_hp_arr = jnp.maximum(0, new_hp_arr - spl_net)
            spl_killed = in_spl & (new_hp_arr <= 0)
            spl_lethal_f = spl_killed
            new_alive_arr = new_alive_arr & (~spl_killed)
        if params.enable_large_unit_footprint:
            new_grid = clear_grid_footprint(new_grid, st.unit_pos, st.unit_is_large, spl_killed)
        else:
            new_grid = clear_grid_at(new_grid, st.unit_pos, spl_killed)

        # Tally enemy vs self damage/kills
        is_e_dir = hit_u & (st.unit_team[hit_uid] != shooter_team)
        is_a_dir = hit_u & (st.unit_team[hit_uid] == shooter_team)
        ed = jnp.where(is_e_dir, net_u, jnp.int32(0)) + jnp.sum(jnp.where(st.unit_team != shooter_team, spl_net, 0)).astype(jnp.int32)
        sd = jnp.where(is_a_dir, net_u, jnp.int32(0)) + jnp.sum(jnp.where(st.unit_team == shooter_team, spl_net, 0)).astype(jnp.int32)
        ek = (is_e_dir & killed_u).astype(jnp.int32) + jnp.sum(spl_killed & (st.unit_team != shooter_team)).astype(jnp.int32)
        sk = (is_a_dir & killed_u).astype(jnp.int32) + jnp.sum(spl_killed & (st.unit_team == shooter_team)).astype(jnp.int32)

        ff_hit_v = (spl_net > 0) | (m_hit_f & (net_u > 0))
        _add_sh = lambda arr, v: jnp.where(m_sh_f, arr + v.astype(arr.dtype), arr)
        ff_upd = dict(
            rng=rng,
            terrain=new_terr,
            terrain_hp=new_thp,
            fire=new_fire_ff,
            unit_grid=new_grid,
            unit_alive=new_alive_arr,
            unit_unconscious=new_unconc_arr,
            unit_hp=new_hp_arr,
            unit_stun=new_stun_arr,
            unit_wounds=new_w_arr,
            unit_morale=new_morale_arr,
            unit_armor=new_arm_arr,
            unit_fire_turns=new_ufire_ff,
            unit_got_hit=st.unit_got_hit | ff_hit_v,
            unit_damaged_this_turn=st.unit_damaged_this_turn | ff_hit_v,
            civ_alive=new_civ_ff,
            stats=st.stats.replace(
                shots_fired=_add_sh(st.stats.shots_fired, active.astype(jnp.int32)),
                shots_hit=_add_sh(st.stats.shots_hit, (hit_u | jnp.any(spl_net > 0)).astype(jnp.int32)),
                damage_dealt=_add_sh(st.stats.damage_dealt, ed),
                kills=_add_sh(st.stats.kills, ek),
                cover_destroyed=_add_sh(st.stats.cover_destroyed, broken_t.astype(jnp.int32) + jnp.sum(dest_spl_ff).astype(jnp.int32) + (n_edge_dest_ff if use_edges_ff else 0)),
                civilians_killed=_add_sh(st.stats.civilians_killed, n_civ_k_ff),
            ),
        )
        if use_edges_ff:
            ff_upd["edge_w"] = ff_ew
            ff_upd["edge_n"] = ff_en
        if body_wounds_on(params) and new_bw_arr is not None:
            ff_upd["unit_body_wounds"] = new_bw_arr
        if params.enable_exact_hit_memory_and_berserk and st.unit_was_hit_by is not None:
            ff_upd["unit_was_hit_by"] = jnp.where(
                u_iota_f[None, :] == shooter_idx,
                st.unit_was_hit_by | ff_hit_v[:, None],
                st.unit_was_hit_by,
            )
        if params.enable_under_armor and new_uarm_ff is not None:
            ff_upd["unit_under_armor"] = new_uarm_ff
        if params.enable_exact_aoe_weapons and params.enable_exact_unconscious and params.enable_ground_loot and st.ground_weapon_id is not None and st.ground_weapon_ammo is not None:
            ff_upd["ground_weapon_id"] = jnp.where(dest_it_ff, jnp.int8(-1), st.ground_weapon_id)
            ff_upd["ground_weapon_ammo"] = jnp.where(dest_it_ff, jnp.int16(0), st.ground_weapon_ammo)
        if params.enable_terrain_tu_costs and st.terrain_tu_cost is not None:
            rubble_ff = broken_t & ((cur_t == TILE_FULL_WALL) | (cur_t == TILE_HALF_COVER))
            rubble_spl = dest_spl_ff & ((st.terrain == TILE_FULL_WALL) | (st.terrain == TILE_HALF_COVER))
            t_tu_n = jnp.where(imp_tile_m & rubble_ff, jnp.uint8(6), st.terrain_tu_cost)
            ff_upd["terrain_tu_cost"] = jnp.where(rubble_spl, jnp.maximum(t_tu_n, jnp.uint8(6)), t_tu_n)
        dest_all_ff = dest_spl_ff | (imp_tile_m & broken_t)
        if params.enable_static_lamps_and_oxce_hand_detonation and st.static_light_map is not None:
            ff_upd["static_light_map"] = jnp.where(dest_all_ff, jnp.uint8(0), st.static_light_map)
        st_o = st.replace(**ff_upd)
        if params.enable_exact_aoe_weapons:
            st_o = apply_blast_wounds_and_morale(jax.random.fold_in(k_spl, 91), st_o, params, spl_he_hp, in_spl & (w_dtype == DT_HE), new_alive_arr)
            st_o = clear_blasted_ground_items(st_o, params, dest_it_ff)
        all_k_ff = spl_killed | (m_hit_f & killed_u)
        all_lethal = spl_lethal_f | (m_hit_f & lethal_u)
        if params.enable_exact_zombification:
            st_o = hatch_dead_zombies(st_o, params, all_lethal)
        if params.enable_exact_morale_panic or params.enable_officer_morale_and_full_panic or params.enable_exact_civilians:
            m_ff = st_o.unit_morale
            if params.enable_exact_morale_panic or params.enable_officer_morale_and_full_panic:
                cas_ff = all_lethal if params.enable_exact_throw_facing_and_blast_cleanup else all_k_ff
                m_ff = apply_casualty_morale(
                    m_ff, st.unit_alive, st.unit_orig_team, st.unit_team,
                    st.unit_bravery, st.unit_is_large, params, cas_ff, killer_idx=shooter_idx,
                    unit_rank=st.unit_rank,
                )
            if params.enable_exact_civilians:
                m_ff = apply_civilian_kill_morale(
                    m_ff, st_o.unit_alive, st.unit_orig_team, st.unit_team,
                    st.unit_bravery, st.unit_is_large, params, shooter_team, n_civ_k_ff,
                    killer_idx=shooter_idx, unit_rank=st.unit_rank,
                )
            st_o = st_o.replace(unit_morale=m_ff)
        if params.enable_exact_species_abilities:
            # OpenXcom TileEngine.cpp:1173-1180: Cyberdisc killed by direct AP/Laser/Plasma/Acid free-fire detonates (power=120, r=6)!
            cyb_dt_ff = (w_dtype == DT_AP) | (w_dtype == DT_LASER) | (w_dtype == DT_PLASMA) | (w_dtype == DT_ACID)
            cyb_exp_ff = killed_u & (st.unit_species[hit_uid] == SPECIES_CYBERDISC) & cyb_dt_ff

            def _cyb_ff_blast(s_cb):
                cb_pos = st.unit_pos[hit_uid]
                k_cb = jax.random.fold_in(k_spl, 113)
                d_cb = jnp.sqrt(jnp.sum((s_cb.unit_pos - cb_pos[None, :]) ** 2, axis=-1).astype(jnp.float32))
                in_cb = s_cb.unit_alive & (d_cb <= 6.0)
                dm_cb = get_damage_modifier(params, s_cb.unit_armor_id, jnp.int32(DT_HE))
                p_cb = jnp.float32(120.0) * jnp.maximum(0.0, 1.0 - d_cb / 6.0)
                raw_cb = jnp.floor(p_cb * jax.random.uniform(k_cb, (n_u,), minval=0.5, maxval=1.5) * dm_cb).astype(jnp.int32)
                ua_cb = s_cb.unit_under_armor if (params.enable_under_armor and s_cb.unit_under_armor is not None) else params.rules.armor_under[s_cb.unit_armor_id]
                gz_cb = (jnp.abs(s_cb.unit_pos[:, 0] - cb_pos[0]) < 2) & (jnp.abs(s_cb.unit_pos[:, 1] - cb_pos[1]) < 2)
                arm_cb = jnp.where(gz_cb & params.enable_under_armor, ua_cb, s_cb.unit_armor[:, 1])
                net_cb = jnp.where(in_cb, jnp.maximum(0, raw_cb - arm_cb), jnp.int32(0))
                nhp_cb = jnp.maximum(0, s_cb.unit_hp - net_cb)
                k_cb_m = in_cb & (nhp_cb <= 0)
                nal_cb = s_cb.unit_alive & (~k_cb_m)
                ng_cb = clear_grid_footprint(s_cb.unit_grid, s_cb.unit_pos, s_cb.unit_is_large, k_cb_m) if params.enable_large_unit_footprint else clear_grid_at(s_cb.unit_grid, s_cb.unit_pos, k_cb_m)
                return s_cb.replace(
                    unit_hp=nhp_cb,
                    unit_alive=nal_cb,
                    unit_grid=ng_cb,
                    stats=s_cb.stats.replace(death_explosions=add_at(s_cb.stats.death_explosions, st.unit_team[hit_uid], jnp.int32(1))),
                )

            st_o = compact_gwhen(cyb_exp_ff, _cyb_ff_blast, st_o)
        if params.enable_exact_terrain_armor and st_o.explosive_terrain is not None:
            st_o = trigger_chained_terrain_explosions(st_o, params, dest_all_ff)
        return st_o, ed, ek, sd, sk

    # R5.4: only games with act (default True = unchanged) run their pellets, compacted (exact per game).
    act_b = jnp.asarray(act, dtype=jnp.bool_)

    def _pellet_body(i, carry):
        st_c, t_ed, t_ek, t_sd, t_sk = carry
        p_act = act_b & (i < actual_pellets) & st_c.unit_alive[shooter_idx]
        st_n, ed_i, ek_i, sd_i, sk_i = compact_gwhen(
            p_act,
            lambda c: _one_pellet(c[0], i),
            (st_c, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)),
        )
        return st_n, t_ed + ed_i, t_ek + ek_i, t_sd + sd_i, t_sk + sk_i

    return jax.lax.fori_loop(
        0, 3, _pellet_body, (state, jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0))
    )
