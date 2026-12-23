"""Ported OpenXcom Dynamic Lighting tests (personal light, fire light, burning units, roof shade & Brutal AI).

Cites OpenXcom C++ ground truth:
- TileEngine.cpp:72-111 (calculateSunShading & roof shade -2 power when globalShade <= 4)
- TileEngine.cpp:116-158 (calculateTerrainLighting: fireLightPower=15, flares)
- TileEngine.cpp:163-188 (calculateUnitLighting: personalLightPower=15 for FACTION_PLAYER, fireLightPower=15 for burning units)
- Tile.cpp:423-456 (Tile::getShade = 15 - max(layer0, layer1, layer2))
- Xilmi AIModule.cpp:5176 (skip flare / night cap check when tile shade <= maxDarkness or fire > 0)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jaxcom.env import JaxComEnv
from jaxcom.bots.brutal_ai import brutal_ai_action
from jaxcom.mechanics.lighting import compute_effective_shade_from_state
from jaxcom.rules import load_openxcom_rules, WEAPON_RIFLE
from jaxcom.state import EnvParams, TILE_OPEN


def _night_state(env: JaxComEnv, params: EnvParams):
    _, st = env.reset(jax.random.PRNGKey(0), params)
    h, w = env.height, env.width
    pos = jnp.array([[6, 1], [6, 10], [6, 15], [1, 15]], dtype=jnp.int32)
    grid = jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8)
    for i in range(4):
        grid = grid.at[pos[i, 0], pos[i, 1]].set(jnp.int8(i))
    return st.replace(
        terrain=jnp.full((h, w), TILE_OPEN, dtype=jnp.uint8),
        terrain_hp=jnp.zeros((h, w), dtype=jnp.int16),
        terrain_elev=jnp.zeros((h, w), dtype=jnp.int8),
        smoke=jnp.zeros((h, w), dtype=jnp.uint8),
        fire=jnp.zeros((h, w), dtype=jnp.uint8),
        light_map=jnp.zeros((h, w), dtype=jnp.int16),
        prox_mine=jnp.full((h, w), jnp.int8(-1), dtype=jnp.int8),
        unit_pos=pos,
        # Sniper 0 faces East (2) toward alien at (6,15) [dist=14]; Scout 1 at (6,10) faces WEST (6) AWAY from alien!
        unit_facing=jnp.array([2, 6, 6, 6], dtype=jnp.int32),
        unit_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_orig_team=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        unit_alive=jnp.array([True, True, True, True], dtype=jnp.bool_),
        unit_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_max_tu=jnp.array([60, 60, 60, 60], dtype=jnp.int32),
        unit_weapon_id=jnp.full((4,), WEAPON_RIFLE, dtype=jnp.int32),
        unit_ammo=jnp.full((4,), 20, dtype=jnp.int32),
        unit_flares=jnp.array([2, 0, 0, 0], dtype=jnp.int32),
        unit_fire_turns=jnp.zeros((4,), dtype=jnp.int8),
        unit_grid=grid,
        active_team=jnp.int32(0),
        done=jnp.bool_(False),
    )


def test_personal_light_scout_illuminates_for_sniper():
    """OpenXcom TileEngine.cpp:163-188:
    Every conscious Team 0 soldier emits personalLightPower=15 (lighting tiles <= 6 away to shade <= 9),
    enabling a distant sniper (dist=14) to spot an enemy lit by a forward scout even when the scout faces away!
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=18, units_per_team=2, enable_fow=True)
    p_on = EnvParams(rules=rules, enable_fow=True, world_shade=15, asymmetric_mode=True, enable_personal_light=True)
    p_off = EnvParams(rules=rules, enable_fow=True, world_shade=15, asymmetric_mode=True, enable_personal_light=False)

    st = _night_state(env, p_on)
    # Dist from Scout 1 (6,10) to Alien 2 (6,15) is 5 -> personal light = 15 - 5 = 10 -> eff_shade = 15 - 10 = 5 <= 9!
    sh_on = compute_effective_shade_from_state(st, p_on)
    sh_off = compute_effective_shade_from_state(st, p_off)
    assert int(sh_on[6, 15]) == 5, f"Expected shade 5 at dist 5 from scout, got {int(sh_on[6, 15])}"
    assert int(sh_off[6, 15]) == 15, "With enable_personal_light=False, midnight tile must stay pitch black (15)"

    uvis_on, vis_on = env._compute_full_vis(
        st.terrain, st.smoke, st.light_map, st.unit_pos, st.unit_facing, st.unit_team, st.unit_alive, p_on,
        eff_shade_override=sh_on,
    )
    uvis_off, vis_off = env._compute_full_vis(
        st.terrain, st.smoke, st.light_map, st.unit_pos, st.unit_facing, st.unit_team, st.unit_alive, p_off,
    )
    # Scout 1 faces WEST so Scout 1 itself does NOT see (6,15), yet Sniper 0 (dist=14) sees (6,15) ONLY with personal light!
    assert not bool(uvis_on[1, 6, 15]), "Scout facing West must not see East"
    assert bool(uvis_on[0, 6, 15]) and bool(vis_on[0, 6, 15]), "Sniper at dist=14 MUST see enemy lit by Scout's personal light!"
    assert not bool(uvis_off[0, 6, 15]), "Without personal light, Sniper at dist=14 cannot see unlit midnight enemy"


def test_fire_light_burning_units_roof_shade_and_brutal_ai():
    """OpenXcom TileEngine.cpp:88-188 & Xilmi AIModule.cpp:5176:
    - Burning tile (fire > 0) and burning unit (unit_fire_turns > 0) emit fireLightPower=15.
    - Roof shade reduces sun light by -2 (+2 shade) when world_shade <= 4, NOT at night (> 4).
    - Brutal AI does NOT waste an Electro-Flare when target zone is already lit by fire/personal light!
    """
    rules = load_openxcom_rules()
    env = JaxComEnv(height=12, width=18, units_per_team=2, enable_fow=True)
    p_fire = EnvParams(rules=rules, enable_fow=True, world_shade=15, asymmetric_mode=True, enable_fire_light=True)

    # 1. Burning tile at (6, 14) lights Alien 2 at (6, 15) [dist=1 -> light=14 -> shade=1]
    st_f = _night_state(env, p_fire).replace(
        unit_alive=jnp.array([True, False, True, False], dtype=jnp.bool_),  # no scout
        fire=jnp.zeros((12, 18), dtype=jnp.uint8).at[6, 14].set(3),
    )
    sh_f = compute_effective_shade_from_state(st_f, p_fire)
    assert int(sh_f[6, 14]) == 0 and int(sh_f[6, 15]) == 1 and int(sh_f[6, 8]) == 6 and int(sh_f[6, 5]) == 9
    uvis_f, _ = env._compute_full_vis(
        st_f.terrain, st_f.smoke, st_f.light_map, st_f.unit_pos, st_f.unit_facing, st_f.unit_team, st_f.unit_alive, p_fire,
        eff_shade_override=sh_f,
    )
    assert bool(uvis_f[0, 6, 15]), "Sniper at dist=14 must see enemy illuminated by nearby burning tile!"

    # 2. Burning enemy unit (unit_fire_turns[2] = 3) illuminates itself (TileEngine.cpp:183-186)
    st_bu = st_f.replace(
        fire=jnp.zeros((12, 18), dtype=jnp.uint8),
        unit_fire_turns=jnp.array([0, 0, 3, 0], dtype=jnp.int8),
    )
    sh_bu = compute_effective_shade_from_state(st_bu, p_fire)
    assert int(sh_bu[6, 15]) == 0, "Burning unit must emit fireLightPower=15 at its own tile (shade=0)"

    # 3. Roof shade (TileEngine.cpp:88-111): +2 shade indoors when world_shade <= 4; +0 at night (world_shade=10)
    rm = jnp.zeros((12, 18), dtype=jnp.bool_).at[3:6, 3:6].set(True)
    p_day = EnvParams(rules=rules, world_shade=0, enable_roof_shade=True)
    p_dusk = EnvParams(rules=rules, world_shade=4, enable_roof_shade=True)
    p_nght = EnvParams(rules=rules, world_shade=10, enable_roof_shade=True)
    st_r = st_bu.replace(unit_fire_turns=jnp.zeros((4,), dtype=jnp.int8), roof_mask=rm)
    sh_day = compute_effective_shade_from_state(st_r, p_day)
    sh_dusk = compute_effective_shade_from_state(st_r, p_dusk)
    sh_nght = compute_effective_shade_from_state(st_r, p_nght)
    assert int(sh_day[0, 0]) == 0 and int(sh_day[4, 4]) == 2, "Daytime roof must add +2 shade (0 -> 2)"
    assert int(sh_dusk[0, 0]) == 4 and int(sh_dusk[4, 4]) == 6, "world_shade=4 roof must add +2 shade (4 -> 6)"
    assert int(sh_nght[0, 0]) == 10 and int(sh_nght[4, 4]) == 10, "Nighttime (world_shade > 4) roof adds 0 shade"

    # 4. Brutal AI flare discipline: Soldier 0 at (6,1) facing East -> flare lands at (6,6).
    #    When fire is burning at (6,6) [already lit, eff_shade=0 <= 9], Brutal AI must NOT throw an Electro-Flare!
    n = env.units_per_team
    flare_act = 12 + 4 * n
    p_ai = EnvParams(
        rules=rules, enable_fow=True, world_shade=15, asymmetric_mode=True,
        enable_fire_light=True, enable_personal_light=False, enable_reaction_fire=False,
    )
    st_lit = _night_state(env, p_ai).replace(
        unit_alive=jnp.array([True, False, True, False], dtype=jnp.bool_),
        fire=jnp.zeros((12, 18), dtype=jnp.uint8).at[6, 6].set(3),
        visible=jnp.zeros((2, 12, 18), dtype=jnp.bool_),
        explored=jnp.zeros((2, 12, 18), dtype=jnp.bool_),
    )
    act_lit = int(jax.jit(lambda k, s: brutal_ai_action(env, k, s, p_ai))(jax.random.PRNGKey(0), st_lit))
    assert act_lit != flare_act, "Brutal AI must NOT waste Electro-Flare onto a zone already lit by fire!"

    # When fire is extinguished (pitch black at (6,6)), Brutal AI DOES throw an Electro-Flare!
    st_dark = st_lit.replace(fire=jnp.zeros((12, 18), dtype=jnp.uint8))
    act_dark = int(jax.jit(lambda k, s: brutal_ai_action(env, k, s, p_ai))(jax.random.PRNGKey(0), st_dark))
    assert act_dark == flare_act, f"In pitch-black darkness with no personal/fire light, Brutal AI should throw flare ({flare_act}), got {act_dark}"
