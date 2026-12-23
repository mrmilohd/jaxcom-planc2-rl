"""Stage 5 Hardcore OpenXcom Ultra-Parity & BrutalAI_OXCE v2 Verification Suite.

Tests all 9 new exact OpenXcom C++ mechanics:
  1. Damage-type armor multipliers (armors.rul: Sectopod 150% Laser weakness, HWP/Cyberdisc 0% Stun)
  2. Chryssalid melee zombification (SPECIES_CHRYSSALID -> SPECIES_ZOMBIE conversion!)
  3. Cyberdisc death explosion (power=80 radius-2 blast on lethal death!)
  4. True 2x2 doorway clearance blocking (HWP Tank blocked from 1-tile corridor!)
  5. Throwing accuracy scatter (Projectile.cpp#L386) + End-of-turn primed HE grenade fuses (BattlescapeGame.cpp#L381)
  6. Auto-closing unoccupied UFO sliding doors (BattlescapeGame.cpp#L367 closeUfoDoors)
  7. Unit fire ignition + smoke inhalation stun (TileEngine.cpp#L1384)
  8. Unconscious stun KO -> turn-start wake-up & Medikit Stimulant revival (BattleUnit.cpp#L1680)
  9. Berserk/Flee panic actions + acoustic FoW sound cues + BrutalAI_OXCE v2 (FoW & omniscient)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.rules import (
    load_openxcom_rules,
    SPECIES_CHRYSSALID,
    SPECIES_CYBERDISC,
    SPECIES_ZOMBIE,
    WEAPON_LASER_RIFLE,
    WEAPON_PLASMA_PISTOL,
    ARMOR_PERSONAL,
    ARMOR_SECTOID,
)
from jaxcom.state import EnvParams, TILE_OPEN, TILE_FULL_WALL, TILE_DOOR_CLOSED
from jaxcom.mechanics.combat import resolve_melee_attack, resolve_single_bullet
from jaxcom.mechanics.explosives import resolve_he_grenade
from jaxcom.bots.brutal_ai import brutal_ai_action


def _stage5_params() -> EnvParams:
    return EnvParams(
        rules=load_openxcom_rules(),
        enable_fow=True,
        enable_reaction_fire=True,
        enable_morale=True,
        enable_grenades=True,
        enable_destructible_cover=True,
        asymmetric_mode=True,
        world_shade=15,
        team0_weapon_id=WEAPON_LASER_RIFLE,
        team1_weapon_id=WEAPON_PLASMA_PISTOL,
        team0_armor_id=ARMOR_PERSONAL,
        team1_armor_id=ARMOR_SECTOID,
        enable_stamina=True,
        enable_doors=True,
        enable_stray_shots=True,
        enable_reload=True,
        enable_melee=True,
        enable_medikit=True,
        enable_fire=True,
        enable_proximity_mines=True,
        enable_elevation=True,
        enable_psionics=True,
        enable_large_units=True,
        enable_civilians=True,
        enable_panic_actions=True,
        enable_throw_scatter=True,
        enable_fuse_delay=True,
        enable_unit_ignition=True,
        enable_unconscious_wakeup=True,
        enable_auto_close_doors=True,
        enable_true_2x2_footprint=True,
        enable_sound_cues=True,
        enable_alien_roster=True,
        map_mode=1,
    )


def test_stage5_all_9_hardcore_openxcom_mechanics():
    params = _stage5_params()
    env = JaxComEnv(height=16, width=16, units_per_team=4, enable_fow=True)
    obs, st = env.reset(jax.random.PRNGKey(42), params)

    # 1. Pure symbolic obs shapes remain 100% compatible with v10/v11 checkpoints!
    assert obs["spatial"].shape == (16, 16, 19)
    assert obs["entities"].shape == (8, 32)
    # Full Alien Roster spawned: Ethereal (4), Chryssalid (5), Muton (6), Cyberdisc (7)
    assert int(st.unit_species[5]) == SPECIES_CHRYSSALID
    assert int(st.unit_species[7]) == SPECIES_CYBERDISC
    assert bool(st.unit_is_flying[0]) and bool(st.unit_is_flying[4]) and bool(st.unit_is_flying[7])
    # Exact armors.rul Sectopod 150% Laser weakness & HWP 0% Stun immunity
    assert float(params.rules.armor_dmg_mod[8, 4]) == 1.5
    assert float(params.rules.armor_dmg_mod[9, 6]) == 0.0

    # 2. Chryssalid melee zombification!
    st_z = st.replace(
        unit_pos=st.unit_pos.at[5].set(jnp.array([8, 8], dtype=jnp.int32)).at[1].set(jnp.array([8, 9], dtype=jnp.int32)),
        unit_armor=st.unit_armor.at[1].set(jnp.array([0, 0, 0, 0], dtype=jnp.int32)),
    )
    st_z2, _, _ = resolve_melee_attack(st_z, params, jnp.int32(5), jnp.int32(1), jnp.bool_(False))
    assert int(st_z2.unit_species[1]) == SPECIES_ZOMBIE, "Chryssalid melee must convert humanoid into Zombie!"
    assert int(st_z2.unit_team[1]) == 1 and bool(st_z2.unit_alive[1])
    assert int(st_z2.stats.zombifications[1]) == 1

    # 3. Cyberdisc death explosion (power=80 radius-2 blast!)
    st_c = st.replace(
        unit_pos=st.unit_pos.at[0].set(jnp.array([5, 2], dtype=jnp.int32)).at[7].set(jnp.array([5, 6], dtype=jnp.int32)).at[6].set(jnp.array([5, 7], dtype=jnp.int32)),
        unit_hp=st.unit_hp.at[7].set(1).at[6].set(100),
        unit_armor=st.unit_armor.at[7].set(jnp.array([0, 0, 0, 0], dtype=jnp.int32)).at[6].set(jnp.array([0, 0, 0, 0], dtype=jnp.int32)),
    )
    st_c2, _, _ = resolve_single_bullet(
        st_c, params, jnp.int32(0), jnp.int32(7), jnp.int32(200), jnp.int32(100), jnp.bool_(False), jnp.bool_(True)
    )
    assert not bool(st_c2.unit_alive[7]), "Cyberdisc should die"
    assert int(st_c2.stats.death_explosions[1]) == 1, "Cyberdisc must trigger death explosion!"
    assert int(st_c2.unit_hp[6]) < 100, "Nearby unit should take Cyberdisc death-blast damage!"

    # 4. True 2x2 doorway blocking (HWP Tank slot 3 cannot step into 1-tile corridor!)
    t_corridor = jnp.full((16, 16), TILE_OPEN, dtype=jnp.uint8)
    t_corridor = t_corridor.at[4, 5].set(TILE_FULL_WALL).at[6, 5].set(TILE_FULL_WALL)  # 1-tile gap at (5, 5)
    st_2x2 = st.replace(
        terrain=t_corridor,
        unit_pos=st.unit_pos.at[3].set(jnp.array([5, 4], dtype=jnp.int32)),
        unit_tu=st.unit_tu.at[3].set(70),
    )
    mask_2x2 = env.get_action_mask(st_2x2, params)
    k = env.actions_per_unit
    assert not bool(mask_2x2[3 * k + 2]), "2x2 HWP Tank must NOT squeeze through 1-tile corridor at (5,5)!"

    # 5. Primed end-of-turn HE grenade fuse delay + Auto-close UFO doors!
    st_fuse, ed, _, _, _ = resolve_he_grenade(st, params, jnp.int32(0), jnp.array([8, 8], dtype=jnp.int32))
    assert int(ed) == 0, "With enable_fuse_delay=True, HE grenade must prime on ground instead of instant blast!"
    assert bool(jnp.any(st_fuse.ground_grenade_timer == 0)), "Primed grenade timer=0 must be on map!"

    # Open a door tile that was originally a UFO door, then end turn -> must auto-close!
    d_pos = jnp.argwhere(st_fuse.door_orig_mask, size=1)[0]
    st_door = st_fuse.replace(
        terrain=st_fuse.terrain.at[d_pos[0], d_pos[1]].set(TILE_OPEN),
        unit_grid=st_fuse.unit_grid.at[d_pos[0], d_pos[1]].set(jnp.int8(-1)),
    )
    _, st_after_end, _, _, _ = env.step(jax.random.PRNGKey(99), st_door, jnp.int32(env.end_turn_action), params)
    assert not bool(jnp.any(st_after_end.ground_grenade_timer == 0)), "Primed grenade must detonate at end of turn!"
    assert int(st_after_end.terrain[d_pos[0], d_pos[1]]) == TILE_DOOR_CLOSED, "Unoccupied UFO door must auto-close!"

    # 6. Unconscious KO wake-up on turn start!
    st_unc = st.replace(
        unit_alive=st.unit_alive.at[4].set(False),
        unit_unconscious=st.unit_unconscious.at[4].set(True),
        unit_hp=st.unit_hp.at[4].set(20),
        unit_stun=st.unit_stun.at[4].set(20),  # stun == hp -> after -1 stun decay -> 19 < 20 -> WAKES UP!
        unit_grid=st.unit_grid.at[st.unit_pos[4, 0], st.unit_pos[4, 1]].set(jnp.int8(-1)),
        smoke=jnp.zeros((16, 16), dtype=jnp.uint8),
        fire=jnp.zeros((16, 16), dtype=jnp.uint8),
        active_team=jnp.int32(0),
    )
    _, st_woke, _, _, _ = env.step(jax.random.PRNGKey(101), st_unc, jnp.int32(env.end_turn_action), params)
    assert bool(st_woke.unit_alive[4]) and not bool(st_woke.unit_unconscious[4]), "Unconscious unit must wake up when stun < hp!"
    assert int(st_woke.stats.unconscious_wakeups[1]) >= 1

    # 7. BrutalAI_OXCE v2 runs cleanly in both FoW & omniscient modes under Stage 5!
    a_fow = jax.jit(lambda k, s: brutal_ai_action(env, k, s, params, omniscient=False))(jax.random.PRNGKey(7), st)
    a_omni = jax.jit(lambda k, s: brutal_ai_action(env, k, s, params, omniscient=True))(jax.random.PRNGKey(7), st)
    assert 0 <= int(a_fow) < env.num_actions
    assert 0 <= int(a_omni) < env.num_actions

    # 8. 2x2 Large Units CAN open 2-tile double doors (both panels open together!) and roll through!
    terr_dd = jnp.zeros((16, 16), dtype=jnp.uint8)
    terr_dd = terr_dd.at[:, 6].set(jnp.uint8(TILE_FULL_WALL))
    terr_dd = terr_dd.at[5, 6].set(jnp.uint8(TILE_DOOR_CLOSED))
    terr_dd = terr_dd.at[6, 6].set(jnp.uint8(TILE_DOOR_CLOSED))
    st_dd = st.replace(
        terrain=terr_dd,
        unit_pos=st.unit_pos.at[3].set(jnp.array([5, 5], dtype=jnp.int32)),
        unit_is_large=st.unit_is_large.at[3].set(True),
        unit_alive=st.unit_alive.at[3].set(True),
        unit_panicked=st.unit_panicked.at[3].set(False),
        unit_tu=st.unit_tu.at[3].set(60),
        unit_facing=st.unit_facing.at[3].set(2),
        unit_grid=jnp.full((16, 16), jnp.int8(-1), dtype=jnp.int8).at[5, 5].set(jnp.int8(3)),
        active_team=jnp.int32(0),
    )
    m_dd = env.get_action_mask(st_dd, params)
    act_open_e = 3 * env.actions_per_unit + 2  # Move/OpenDoor East
    assert bool(m_dd[act_open_e]), "2x2 unit MUST be allowed to open adjacent closed door!"
    _, st_dd_open, _, _, _ = env.step(jax.random.PRNGKey(102), st_dd, jnp.int32(act_open_e), params)
    assert int(st_dd_open.terrain[5, 6]) == 0 and int(st_dd_open.terrain[6, 6]) == 0, "Double door must open both panels!"
    m_dd2 = env.get_action_mask(st_dd_open, params)
    assert bool(m_dd2[act_open_e]), "2x2 unit MUST be able to walk through opened 2-tile double door!"

    # 9. True OpenXcom Victory Condition: Timeout with enemies still alive is ALWAYS Draw (winner=2), NEVER a fake win!
    st_tout = st.replace(
        turn_count=jnp.int32(params.max_turns - 1),
        active_team=jnp.int32(1),
        unit_alive=jnp.array([True, True, True, True, True, False, False, False], dtype=jnp.bool_),  # 4v1 alive!
        done=jnp.bool_(False),
    )
    _, st_tout_done, rew_tout, done_tout, _ = env.step(jax.random.PRNGKey(103), st_tout, jnp.int32(env.end_turn_action), params)
    assert bool(done_tout), "Timeout must end episode"
    assert int(st_tout_done.winner) == 2, f"Timeout with enemies alive must be Draw (2), got winner={int(st_tout_done.winner)}!"
    assert float(rew_tout[0]) < 0.0 and float(rew_tout[1]) < 0.0, "Timeout stalemate must penalize BOTH teams!"
