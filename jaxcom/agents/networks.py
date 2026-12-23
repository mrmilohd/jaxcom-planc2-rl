"""AlphaStar-Style Spatial-Gather + Entity-Attention + Per-Unit Action Head Actor-Critic.

Fixes the v1 spatial blindness bug (where global avg/max pooling destroyed (y, x) cover geometry):
1. CoordConv + ResNet CNN over full-resolution (H, W) map -> preserves exact tile coordinates.
2. Per-Unit Spatial Gather: extracts each unit's exact tile feature AND its 4 orthogonal
   neighbor features (N, E, S, W) directly from the CNN map so every soldier immediately sees
   adjacent cover, walls, smoke, and flanking angles!
3. Spatial Pyramid Flatten (3x3x32) instead of global pooling -> keeps coarse spatial layout.
4. Per-Unit Action Scoring Head: scores each allied unit u's actions directly from
   [unit_u_contextual_token, global_memory_h], plus END_TURN from global_memory_h!
5. Unbiased Informed Asymmetric Critic V(h_t, s_priv) (Baisero & Amato 2022; Ebi et al. ICML 2026).
"""

from __future__ import annotations

from typing import Dict, Tuple
import jax
import jax.numpy as jnp
import flax.linen as nn
from flax.linen.initializers import orthogonal, constant


def _get_compute_dtype() -> jnp.dtype:
    """Auto-select safe Tensor Core compute dtype: fp16 on Turing T4, bf16 on Ampere+/TPU, fp32 on CPU."""
    try:
        dev = jax.devices()[0]
        if dev.platform == "tpu":
            return jnp.bfloat16
        if dev.platform == "gpu":
            kind = getattr(dev, "device_kind", "").lower()
            if any(k in kind for k in ("t4", "v100", "p100", "2080", "2070")):
                return jnp.float16
            return jnp.bfloat16
    except Exception:
        pass
    return jnp.float32


def _base_memory_type(memory_type: str) -> str:
    """Strip only an optional "_lite" suffix (v1_lite). Other names ("gru_gated", "gru_econ", ...) stay unchanged:
    they are memory-less pass-through cores in the base networks and must not turn into a plain GRU."""
    return memory_type[: -len("_lite")] if memory_type.endswith("_lite") else memory_type


def _resolve_compute_dtype(use_mixed_precision: bool, compute_dtype: str = "auto") -> jnp.dtype:
    """Resolve Tensor Core compute dtype from explicit override or device auto-detection."""
    if not use_mixed_precision:
        return jnp.float32
    key = (compute_dtype or "auto").lower()
    if key == "auto":
        return _get_compute_dtype()
    if key in ("bf16", "bfloat16"):
        return jnp.bfloat16
    if key in ("fp16", "float16"):
        return jnp.float16
    if key in ("fp32", "float32"):
        return jnp.float32
    raise ValueError(f"Unsupported compute_dtype={compute_dtype!r}")


def _resolve_obs_store_dtype(use_mixed_precision: bool = True, compute_dtype: str = "auto", obs_store_dtype: str = "auto") -> jnp.dtype:
    """Pick rollout-buffer storage dtype for spatial grids (bf16 on bf16 GPUs, fp16 otherwise)."""
    key = (obs_store_dtype or "auto").lower()
    if key == "auto":
        cd = _resolve_compute_dtype(use_mixed_precision, compute_dtype)
        return jnp.bfloat16 if cd == jnp.bfloat16 else jnp.float16
    if key in ("bf16", "bfloat16"):
        return jnp.bfloat16
    if key in ("fp16", "float16"):
        return jnp.float16
    if key in ("fp32", "float32"):
        return jnp.float32
    raise ValueError(f"Unsupported obs_store_dtype={obs_store_dtype!r}")


class TacticalActorCritic(nn.Module):
    """Spatial-Gather + Entity-Attention + GRU / Sable-RetNet Memory Actor with Unbiased Informed AAC.

    arch_version:
      - "v1": Legacy architecture (exact bit-for-bit compatibility for v1..v16 checkpoints).
      - "v1_lite": Slimmer v1 trunk (16-ch full-res convs, 24/16 pyramid, 48-dim entities, 64-dim unit head).
      - "fast": Ultra-compact bf16-first policy network for high-batch (B=4096-8192) RL (~5-6x fewer full-res conv FLOPs).
      - "fast_c": Plan-C slim network: stride-2 first conv stem (40x40->20x20, 4x fewer conv FLOPs), exact raw-tile
                  + half-res per-unit spatial gather, compact entity attention, GRU hidden_dim=128, bf16 compute.
      - "v2": Multi-Scale Dilated ResNet (33x33 global RF) + True 8-Direction Spatial Move Head +
              AlphaStar Pairwise (Ally x Enemy) Target Pointer Head + 2-Layer Entity Transformer +
              100% FoW-Legal Action-Mask Feature Conditioning (v17+).
    """
    num_actions: int
    hidden_dim: int = 128
    use_gru: bool = True
    memory_type: str = "gru"              # "gru" | "retnet" | "none" (optional "_lite" suffix on v1)
    use_asymmetric_critic: bool = True
    use_mixed_precision: bool = True
    arch_version: str = "v1"
    compute_dtype: str = "auto"           # "auto" | "bf16" | "fp16" | "fp32"

    def _call_v2(
        self,
        obs: Dict[str, jnp.ndarray],
        carry: jnp.ndarray,
        done: jnp.ndarray,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        cdtype = _resolve_compute_dtype(self.use_mixed_precision, self.compute_dtype)
        spatial = obs["spatial"].astype(cdtype)       # (B, H, W, C_s)
        entities = obs["entities"]                    # fp32 for exact index rounding & geometry
        turn_info = obs["turn_info"].astype(cdtype)   # (B, 8)
        action_mask = obs["action_mask"]              # (B, A) bool

        b, h_dim, w_dim, _ = spatial.shape
        num_ent = entities.shape[1]
        n_allies = num_ent // 2
        actions_per_unit = (self.num_actions - 1) // n_allies

        # 1. CoordConv + Multi-Scale Dilated ResNet (dilation 1, 1, 2, 4, 8 -> 33x33 global RF at 1:1 resolution!)
        ys = jnp.linspace(-1.0, 1.0, h_dim, dtype=cdtype)[:, None]
        xs = jnp.linspace(-1.0, 1.0, w_dim, dtype=cdtype)[None, :]
        coord_y = jnp.broadcast_to(ys[None, :, :, None], (b, h_dim, w_dim, 1))
        coord_x = jnp.broadcast_to(xs[None, :, :, None], (b, h_dim, w_dim, 1))
        raw_ch = spatial.shape[-1] + 2
        pad_needed = (-raw_ch) % 8
        if pad_needed > 0:
            s_in = jnp.concatenate([spatial, coord_y, coord_x, jnp.zeros((b, h_dim, w_dim, pad_needed), dtype=cdtype)], axis=-1)
        else:
            s_in = jnp.concatenate([spatial, coord_y, coord_x], axis=-1)

        x = nn.relu(nn.Conv(32, (3, 3), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(s_in))
        for dil in (1, 2, 4, 8):
            r = nn.relu(nn.Conv(
                32, (3, 3), padding="SAME", kernel_dilation=(dil, dil),
                dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)),
            )(x))
            x = nn.LayerNorm(dtype=jnp.float32)((x + jnp.asarray(0.5, cdtype) * r).astype(jnp.float32)).astype(cdtype)
        feat_map = x  # (B, H, W, 32) full-resolution normalized 33x33-RF spatial map!

        # 2. True Directional 8-Neighbor Spatial Gather (EXACT OpenXcom DIR_DY/DIR_DX, ZERO averaging!)
        ey = jnp.clip(jnp.round(entities[:, :, 2] * float(h_dim)).astype(jnp.int32), 0, h_dim - 1)
        ex = jnp.clip(jnp.round(entities[:, :, 3] * float(w_dim)).astype(jnp.int32), 0, w_dim - 1)
        batch_idx = jnp.arange(b, dtype=jnp.int32)[:, None]

        dir_dy = jnp.array([-1, -1, 0, 1, 1, 1, 0, -1], dtype=jnp.int32)
        dir_dx = jnp.array([0, 1, 1, 1, 0, -1, -1, -1], dtype=jnp.int32)
        ny_raw = ey[:, :, None] + dir_dy[None, None, :]   # (B, 2N, 8)
        nx_raw = ex[:, :, None] + dir_dx[None, None, :]   # (B, 2N, 8)
        in_bounds = ((ny_raw >= 0) & (ny_raw < h_dim) & (nx_raw >= 0) & (nx_raw < w_dim)).astype(cdtype)
        ny = jnp.clip(ny_raw, 0, h_dim - 1)
        nx = jnp.clip(nx_raw, 0, w_dim - 1)

        f_center = feat_map[batch_idx, ey, ex]                          # (B, 2N, 32)
        f_dirs_deep = feat_map[batch_idx[:, :, None], ny, nx] * in_bounds[:, :, :, None]  # (B, 2N, 8, 32)
        f_dirs_raw = spatial[batch_idx[:, :, None], ny, nx] * in_bounds[:, :, :, None]    # (B, 2N, 8, 19) exact raw tile channels!
        f_dirs = jnp.concatenate([f_dirs_deep, f_dirs_raw], axis=-1)    # (B, 2N, 8, 51)
        alive_mask = entities[:, :, 0:1].astype(cdtype)
        f_center = f_center * alive_mask
        f_dirs = f_dirs * alive_mask[:, :, :, None]

        # Direction-preserving local summary (each of 8 dirs gets its own 8-dim slot -> 64 dims!)
        dir_compact = nn.relu(nn.Dense(8, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(f_dirs))
        local_spatial = jnp.concatenate([f_center, dir_compact.reshape(b, num_ent, 64)], axis=-1)  # (B, 2N, 96)

        # 3. 100% FoW-Legal Action-Mask Feature Extraction (tells units exact LOS/TU/walkability BEFORE heads!)
        u_mask = action_mask[:, :-1].reshape(b, n_allies, actions_per_unit).astype(cdtype)
        move_mask = u_mask[:, :, :8]                                    # (B, N, 8)
        tk_mask = u_mask[:, :, 8:11]                                    # (B, N, 3)
        # Indices 11..11+4N-1 = [SNAP(N), AIMED(N), AUTO(N), HE(N)] -> (B, N, N, 4)
        target_mask = u_mask[:, :, 11:11 + 4 * n_allies].reshape(b, n_allies, 4, n_allies).swapaxes(2, 3)
        self_mask = u_mask[:, :, 11 + 4 * n_allies:18 + 4 * n_allies]   # (B, N, 7)

        any_tgt_mode = jnp.max(target_mask, axis=2)                     # (B, N, 4) can snap/aim/auto/he any enemy?
        ally_legal_feat = jnp.concatenate([move_mask, tk_mask, any_tgt_mode, self_mask], axis=-1)  # (B, N, 22)
        # For enemies, expose whether ANY ally currently has legal LOS/attack on enemy e (100% FoW-legal!)
        enemy_targetable = jnp.max(target_mask, axis=1)                 # (B, N, 4)
        enemy_legal_feat = jnp.concatenate(
            [jnp.zeros((b, n_allies, 11), dtype=cdtype), enemy_targetable, jnp.zeros((b, n_allies, 7), dtype=cdtype)],
            axis=-1,
        )
        legal_feat = jnp.concatenate([ally_legal_feat, enemy_legal_feat], axis=1)  # (B, 2N, 22)

        # 4. Macro Spatial Pyramid (global strategic context)
        p1 = nn.relu(nn.Conv(32, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(feat_map))
        p2 = nn.relu(nn.Conv(24, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(p1))
        if h_dim >= 24 or w_dim >= 24:
            p2 = nn.relu(nn.Conv(24, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(p2))
        if h_dim >= 48 or w_dim >= 48:
            p2 = nn.relu(nn.Conv(24, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(p2))
        spatial_emb = nn.relu(nn.Dense(128, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(p2.reshape(b, -1)))

        # 5. 2-Layer Relational Entity Transformer across all 2N units (allies + visible enemies)
        ent_in = jnp.concatenate([entities.astype(cdtype), local_spatial, legal_feat], axis=-1)
        e_tok = nn.relu(nn.Dense(96, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(ent_in))
        for _ in range(2):
            e_attn = nn.MultiHeadDotProductAttention(
                num_heads=4, qkv_features=96, out_features=96,
                dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(1.0),
            )(e_tok, e_tok)
            e_tok = nn.LayerNorm(dtype=jnp.float32)((e_tok + e_attn).astype(jnp.float32)).astype(cdtype)
            e_ff = nn.Dense(96, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(1.0))(
                nn.relu(nn.Dense(128, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(e_tok))
            )
            e_tok = nn.LayerNorm(dtype=jnp.float32)((e_tok + e_ff).astype(jnp.float32)).astype(cdtype)

        e_global = nn.relu(nn.Dense(96, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(e_tok.reshape(b, -1)))
        fused = jnp.concatenate([spatial_emb, e_global, turn_info], axis=-1)
        actor_in = nn.relu(nn.Dense(self.hidden_dim, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(fused)).astype(jnp.float32)

        # 6. Recurrent Memory Core (GRU or Sable-RetNet, strictly fp32 carry)
        base_mem = _base_memory_type(self.memory_type)
        mem_kind = base_mem if self.use_gru else "none"
        if mem_kind == "gru":
            reset_carry = jnp.where(done[:, None], jnp.zeros_like(carry), carry)
            new_carry, h = nn.GRUCell(features=self.hidden_dim)(reset_carry, actor_in)
        elif mem_kind == "retnet":
            reset_carry = jnp.where(done[:, None], jnp.zeros_like(carry), carry)
            n_heads = 4
            head_dim = self.hidden_dim // n_heads
            gammas = 1.0 - jnp.power(2.0, -5.0 - jnp.arange(n_heads, dtype=jnp.float32))
            gamma_vec = jnp.repeat(gammas, head_dim)[None, :]
            q = nn.Dense(self.hidden_dim, dtype=jnp.float32, kernel_init=orthogonal(1.0))(actor_in)
            k = jnp.tanh(nn.Dense(self.hidden_dim, dtype=jnp.float32, kernel_init=orthogonal(1.0))(actor_in))
            v = nn.Dense(self.hidden_dim, dtype=jnp.float32, kernel_init=orthogonal(1.0))(actor_in)
            g = nn.silu(nn.Dense(self.hidden_dim, dtype=jnp.float32, kernel_init=orthogonal(1.0))(actor_in))
            new_carry = gamma_vec * reset_carry + k * v
            ret_out = nn.LayerNorm(dtype=jnp.float32)(q * new_carry)
            h = actor_in + g * ret_out
        else:
            new_carry = carry
            h = actor_in

        # 7. Structured Factorized Tactical Action Heads (EXACT OpenXcom Action Indices!)
        ally_toks = e_tok[:, :n_allies, :]                              # (B, N, 96)
        enemy_toks = e_tok[:, n_allies:, :]                             # (B, N, 96)
        h_proj = nn.relu(nn.Dense(64, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(h.astype(cdtype)))  # (B, 64)
        h_u = jnp.broadcast_to(h_proj[:, None, :], (b, n_allies, 64))

        # 7A. 8-Direction Spatial Move Head (indices 0..7): scores each dir d from destination tile feat_map[y+dy, x+dx]!
        f_c_ally = f_center[:, :n_allies, :]                            # (B, N, 32)
        f_d_ally = f_dirs[:, :n_allies, :, :]                           # (B, N, 8, 32)
        ib_ally = in_bounds[:, :n_allies, :, None]                      # (B, N, 8, 1)
        dir_oh = jnp.broadcast_to(jnp.eye(8, dtype=cdtype)[None, None, :, :], (b, n_allies, 8, 8))
        move_in = jnp.concatenate([
            jnp.broadcast_to(ally_toks[:, :, None, :], (b, n_allies, 8, 96)),
            jnp.broadcast_to(h_u[:, :, None, :], (b, n_allies, 8, 64)),
            jnp.broadcast_to(f_c_ally[:, :, None, :], (b, n_allies, 8, 32)),
            f_d_ally,
            dir_oh,
            move_mask[:, :, :, None],
            ib_ally,
        ], axis=-1)  # (B, N, 8, 234)
        move_h = nn.relu(nn.Dense(64, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(move_in))
        move_logits = nn.Dense(1, dtype=jnp.float32, param_dtype=jnp.float32, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(
            move_h.astype(jnp.float32)
        ).squeeze(-1)  # (B, N, 8)

        # 7B. AlphaStar Pairwise (Ally u x Enemy e) Target Pointer Head (indices 11..11+4N-1: Snap, Aimed, Auto, HE)
        ay = entities[:, :n_allies, 2:3]                                # (B, N, 1) fp32
        ax = entities[:, :n_allies, 3:4]                                # (B, N, 1) fp32
        eny = entities[:, n_allies:, 2:3]                               # (B, N, 1) fp32
        enx = entities[:, n_allies:, 3:4]                               # (B, N, 1) fp32
        en_vis = entities[:, n_allies:, 0:1]                            # (B, N, 1) fp32
        rel_dy = (eny[:, None, :, :] - ay[:, :, None, :]).astype(cdtype)
        rel_dx = (enx[:, None, :, :] - ax[:, :, None, :]).astype(cdtype)
        rel_dist = jnp.sqrt((eny[:, None, :, :] - ay[:, :, None, :]) ** 2 + (enx[:, None, :, :] - ax[:, :, None, :]) ** 2 + 1e-6).astype(cdtype)
        en_vis_b = jnp.broadcast_to(en_vis[:, None, :, :].astype(cdtype), (b, n_allies, n_allies, 1))

        a_pair = jnp.broadcast_to(ally_toks[:, :, None, :], (b, n_allies, n_allies, 96))
        e_pair = jnp.broadcast_to(enemy_toks[:, None, :, :], (b, n_allies, n_allies, 96))
        h_pair = jnp.broadcast_to(h_proj[:, None, None, :], (b, n_allies, n_allies, 64))
        pair_in = jnp.concatenate([a_pair, e_pair, a_pair * e_pair, h_pair, rel_dy, rel_dx, rel_dist, en_vis_b, target_mask], axis=-1)
        pair_h = nn.relu(nn.Dense(96, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(pair_in))
        pair_logits = nn.Dense(4, dtype=jnp.float32, param_dtype=jnp.float32, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(
            pair_h.astype(jnp.float32)
        )  # (B, N, N, 4) -> [SNAP, AIMED, AUTO, HE]
        # Reorder (B, N, N, 4) -> (B, N, 4, N) -> (B, N, 4N) to match env.py indices 11..11+4N-1 EXACTLY!
        target_logits = pair_logits.swapaxes(2, 3).reshape(b, n_allies, 4 * n_allies)

        # 7C. Per-Unit Local Head: TurnL/TurnR/Kneel (8..10) + Smoke/Flare/Reload/Melee/Medikit/Mine/Psi (11+4N..17+4N)
        local_in = jnp.concatenate([ally_toks, f_c_ally, h_u, tk_mask, self_mask], axis=-1)
        local_h = nn.relu(nn.Dense(64, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(local_in))
        local_logits = nn.Dense(10, dtype=jnp.float32, param_dtype=jnp.float32, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(
            local_h.astype(jnp.float32)
        )
        tk_logits = local_logits[:, :, :3]
        self_logits = local_logits[:, :, 3:]

        _parts = [move_logits, tk_logits, target_logits, self_logits]
        extra_n = actions_per_unit - (18 + 4 * n_allies)
        if extra_n > 0:  # slots after the 18+4N core layout (e.g. STAY under core_cpp_rules)
            _parts.append(nn.Dense(extra_n, dtype=jnp.float32, param_dtype=jnp.float32, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(
                local_h.astype(jnp.float32)))
        unit_logits = jnp.concatenate(_parts, axis=-1).reshape(b, n_allies * actions_per_unit)

        # 7D. End-Turn Head conditioned on remaining legal combat actions!
        rem_moves = jnp.mean(move_mask, axis=(1, 2), keepdims=False)[:, None]
        rem_shots = jnp.max(target_mask, axis=(1, 2, 3))[:, None]
        end_in = jnp.concatenate([h.astype(cdtype), rem_moves, rem_shots], axis=-1)
        end_h = nn.relu(nn.Dense(64, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(end_in))
        end_logit = nn.Dense(1, dtype=jnp.float32, param_dtype=jnp.float32, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(end_h.astype(jnp.float32))

        raw_logits = jnp.concatenate([unit_logits, end_logit], axis=-1)
        masked_logits = jnp.where(action_mask, raw_logits, jnp.float32(-1e9))

        # 8. Unbiased Informed Asymmetric Critic V(h_t, s_priv) (strictly fp32 output!)
        if self.use_asymmetric_critic:
            ps = obs["priv_spatial"].astype(cdtype)
            pe = obs["priv_entities"].astype(cdtype)
            px = nn.relu(nn.Conv(24, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(ps))
            px = nn.relu(nn.Conv(16, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(px))
            if h_dim >= 24 or w_dim >= 24:
                px = nn.relu(nn.Conv(16, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(px))
            if h_dim >= 48 or w_dim >= 48:
                px = nn.relu(nn.Conv(16, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(px))
            priv_emb = nn.relu(nn.Dense(96, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(
                jnp.concatenate([px.reshape(b, -1), pe.reshape(b, -1)], axis=-1)
            ))
            critic_in = jnp.concatenate([h.astype(cdtype), priv_emb], axis=-1)
        else:
            critic_in = h.astype(cdtype)

        v_h = nn.relu(nn.Dense(self.hidden_dim, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(critic_in))
        value = nn.Dense(1, dtype=jnp.float32, param_dtype=jnp.float32, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(v_h.astype(jnp.float32)).squeeze(-1)
        return masked_logits, value, new_carry

    def _call_fast(
        self,
        obs: Dict[str, jnp.ndarray],
        carry: jnp.ndarray,
        done: jnp.ndarray,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Compact bf16-first tactical network (R4.2) for high-B (4096-8192) throughput.

        Cuts full-res 40x40 conv FLOPs by ~6x and full-res activation VRAM by 2-3x vs v1 while preserving
        exact per-unit spatial gather, relational entity attention, fp32 recurrent carry, fp32 masked logits,
        and informed asymmetric critic.
        """
        cdtype = _resolve_compute_dtype(self.use_mixed_precision, self.compute_dtype)
        spatial = obs["spatial"].astype(cdtype)       # (B, H, W, C_s)
        entities = obs["entities"]                    # fp32 for exact index rounding!
        turn_info = obs["turn_info"].astype(cdtype)   # (B, C_t)
        action_mask = obs["action_mask"]              # (B, A) bool

        b, h_dim, w_dim, _ = spatial.shape
        num_ent = entities.shape[1]
        n_allies = num_ent // 2
        actions_per_unit = (self.num_actions - 1) // n_allies

        # 1. CoordConv + Lightweight Single-3x3 + 1x1 Residual Full-Res Stem (16 ch, Tensor-Core multiple of 8)
        ys = jnp.linspace(-1.0, 1.0, h_dim, dtype=cdtype)[:, None]
        xs = jnp.linspace(-1.0, 1.0, w_dim, dtype=cdtype)[None, :]
        coord_y = jnp.broadcast_to(ys[None, :, :, None], (b, h_dim, w_dim, 1))
        coord_x = jnp.broadcast_to(xs[None, :, :, None], (b, h_dim, w_dim, 1))
        raw_ch = spatial.shape[-1] + 2
        pad_needed = (-raw_ch) % 8
        if pad_needed > 0:
            s_in = jnp.concatenate([spatial, coord_y, coord_x, jnp.zeros((b, h_dim, w_dim, pad_needed), dtype=cdtype)], axis=-1)
        else:
            s_in = jnp.concatenate([spatial, coord_y, coord_x], axis=-1)

        c1 = nn.relu(nn.Conv(16, (3, 3), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(s_in))
        c2 = nn.relu(nn.Conv(16, (1, 1), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(c1))
        feat_map = c1 + c2  # (B, H, W, 16)

        # 2. Per-Unit Spatial Gather (exact tile + 4-neighbor cover average -> 32 dims)
        ey = jnp.clip(jnp.round(entities[:, :, 2] * float(h_dim)).astype(jnp.int32), 0, h_dim - 1)
        ex = jnp.clip(jnp.round(entities[:, :, 3] * float(w_dim)).astype(jnp.int32), 0, w_dim - 1)
        batch_idx = jnp.arange(b, dtype=jnp.int32)[:, None]

        f_center = feat_map[batch_idx, ey, ex]
        f_north = feat_map[batch_idx, jnp.clip(ey - 1, 0, h_dim - 1), ex]
        f_south = feat_map[batch_idx, jnp.clip(ey + 1, 0, h_dim - 1), ex]
        f_east = feat_map[batch_idx, ey, jnp.clip(ex + 1, 0, w_dim - 1)]
        f_west = feat_map[batch_idx, ey, jnp.clip(ex - 1, 0, w_dim - 1)]
        local_spatial = jnp.concatenate(
            [f_center, jnp.asarray(0.25, cdtype) * (f_north + f_south + f_east + f_west)], axis=-1
        )  # (B, 2N, 32)
        local_spatial = local_spatial * entities[:, :, 0:1].astype(cdtype)

        # 3. Compact Spatial Pyramid (16 ch throughout)
        p1 = nn.relu(nn.Conv(16, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(feat_map))
        p2 = nn.relu(nn.Conv(16, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(p1))
        if h_dim >= 24 or w_dim >= 24:
            p2 = nn.relu(nn.Conv(16, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(p2))
        if h_dim >= 48 or w_dim >= 48:
            p2 = nn.relu(nn.Conv(16, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(p2))
        spatial_emb = nn.relu(nn.Dense(64, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(p2.reshape(b, -1)))

        # 4. Compact Entity Attention (48-dim, 4 heads)
        ent_in = jnp.concatenate([entities.astype(cdtype), local_spatial], axis=-1)
        e = nn.relu(nn.Dense(48, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(ent_in))
        e_attn = nn.MultiHeadDotProductAttention(
            num_heads=4, qkv_features=48, out_features=48,
            dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(1.0),
        )(e, e)
        e_tok = nn.LayerNorm(dtype=jnp.float32)((e + e_attn).astype(jnp.float32))
        e_global = nn.relu(nn.Dense(48, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(e_tok.reshape(b, -1).astype(cdtype)))

        fused = jnp.concatenate([spatial_emb, e_global, turn_info], axis=-1)
        actor_in = nn.relu(nn.Dense(self.hidden_dim, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(fused)).astype(jnp.float32)

        # 5. Recurrent Memory Core (strictly fp32 carry)
        base_mem = _base_memory_type(self.memory_type)
        mem_kind = base_mem if self.use_gru else "none"
        if mem_kind == "gru":
            reset_carry = jnp.where(done[:, None], jnp.zeros_like(carry), carry)
            new_carry, h = nn.GRUCell(features=self.hidden_dim)(reset_carry, actor_in)
        elif mem_kind == "retnet":
            reset_carry = jnp.where(done[:, None], jnp.zeros_like(carry), carry)
            n_heads = 4
            head_dim = self.hidden_dim // n_heads
            gammas = 1.0 - jnp.power(2.0, -5.0 - jnp.arange(n_heads, dtype=jnp.float32))
            gamma_vec = jnp.repeat(gammas, head_dim)[None, :]
            q = nn.Dense(self.hidden_dim, dtype=jnp.float32, kernel_init=orthogonal(1.0))(actor_in)
            k = jnp.tanh(nn.Dense(self.hidden_dim, dtype=jnp.float32, kernel_init=orthogonal(1.0))(actor_in))
            v = nn.Dense(self.hidden_dim, dtype=jnp.float32, kernel_init=orthogonal(1.0))(actor_in)
            g = nn.silu(nn.Dense(self.hidden_dim, dtype=jnp.float32, kernel_init=orthogonal(1.0))(actor_in))
            new_carry = gamma_vec * reset_carry + k * v
            ret_out = nn.LayerNorm(dtype=jnp.float32)(q * new_carry)
            h = actor_in + g * ret_out
        else:
            new_carry = carry
            h = actor_in

        # 6. Compact Per-Unit Action Head (fp32 logits before -1e9 mask)
        ally_toks = e_tok[:, :n_allies, :].astype(cdtype)
        h_exp = jnp.broadcast_to(h[:, None, :].astype(cdtype), (b, n_allies, self.hidden_dim))
        unit_h = nn.relu(nn.Dense(64, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(jnp.concatenate([ally_toks, h_exp], axis=-1)))
        unit_logits = nn.Dense(
            actions_per_unit, dtype=jnp.float32, param_dtype=jnp.float32, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(unit_h.astype(jnp.float32)).reshape(b, n_allies * actions_per_unit)

        end_h = nn.relu(nn.Dense(32, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(h.astype(cdtype)))
        end_logit = nn.Dense(1, dtype=jnp.float32, param_dtype=jnp.float32, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(end_h.astype(jnp.float32))

        raw_logits = jnp.concatenate([unit_logits, end_logit], axis=-1)
        masked_logits = jnp.where(action_mask, raw_logits, jnp.float32(-1e9))

        # 7. Compact Unbiased Informed Asymmetric Critic (fp32 value output)
        if self.use_asymmetric_critic:
            ps = obs["priv_spatial"].astype(cdtype)
            pe = obs["priv_entities"].astype(cdtype)
            px = nn.relu(nn.Conv(16, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(ps))
            px = nn.relu(nn.Conv(12, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(px))
            if h_dim >= 24 or w_dim >= 24:
                px = nn.relu(nn.Conv(12, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(px))
            if h_dim >= 48 or w_dim >= 48:
                px = nn.relu(nn.Conv(12, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(px))
            priv_emb = nn.relu(nn.Dense(48, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(
                jnp.concatenate([px.reshape(b, -1), pe.reshape(b, -1)], axis=-1)
            ))
            critic_in = jnp.concatenate([h.astype(cdtype), priv_emb], axis=-1)
        else:
            critic_in = h.astype(cdtype)

        v_h = nn.relu(nn.Dense(self.hidden_dim, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(critic_in))
        value = nn.Dense(1, dtype=jnp.float32, param_dtype=jnp.float32, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(v_h.astype(jnp.float32)).squeeze(-1)
        return masked_logits, value, new_carry

    def _call_fast_c(
        self,
        obs: Dict[str, jnp.ndarray],
        carry: jnp.ndarray,
        done: jnp.ndarray,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Plan-C slim network (<= 1.5 us/env-step @ update_epochs=1, bf16):
        stride-2 first conv stem (40x40->20x20), exact raw-tile + half-res per-unit gather,
        compact entity attention, GRU hidden_dim=128 (fp32 carry), slim asymmetric critic.
        """
        cdtype = _resolve_compute_dtype(self.use_mixed_precision, self.compute_dtype)
        spatial = obs["spatial"].astype(cdtype)       # (B, H, W, C_s)
        entities = obs["entities"]                    # fp32 for exact index rounding
        turn_info = obs["turn_info"].astype(cdtype)   # (B, C_t)
        action_mask = obs["action_mask"]              # (B, A) bool

        b, h_dim, w_dim, _ = spatial.shape
        num_ent = entities.shape[1]
        n_allies = num_ent // 2
        actions_per_unit = (self.num_actions - 1) // n_allies

        # 1. Stride-2 CoordConv Stem (40x40 -> 20x20 immediately: 4x fewer conv FLOPs & activations!)
        ys = jnp.linspace(-1.0, 1.0, h_dim, dtype=cdtype)[:, None]
        xs = jnp.linspace(-1.0, 1.0, w_dim, dtype=cdtype)[None, :]
        coord_y = jnp.broadcast_to(ys[None, :, :, None], (b, h_dim, w_dim, 1))
        coord_x = jnp.broadcast_to(xs[None, :, :, None], (b, h_dim, w_dim, 1))
        raw_ch = spatial.shape[-1] + 2
        pad_needed = (-raw_ch) % 8
        if pad_needed > 0:
            s_in = jnp.concatenate([spatial, coord_y, coord_x, jnp.zeros((b, h_dim, w_dim, pad_needed), dtype=cdtype)], axis=-1)
        else:
            s_in = jnp.concatenate([spatial, coord_y, coord_x], axis=-1)

        p1 = nn.relu(nn.Conv(16, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(s_in))
        if h_dim >= 24 or w_dim >= 24:
            p2 = nn.relu(nn.Conv(16, (4, 4), strides=(4, 4), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(p1))
        else:
            p2 = nn.relu(nn.Conv(16, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(p1))
        if h_dim >= 48 or w_dim >= 48:
            p2 = nn.relu(nn.Conv(16, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(p2))
        spatial_emb = nn.relu(nn.Dense(64, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(p2.reshape(b, -1)))

        # 2. Exact Full-Res Raw-Tile Gather + Half-Res Feature Gather (stop_gradient on raw input skips 5x 40x40 backward scatters!)
        ey = jnp.clip(jnp.round(entities[:, :, 2] * float(h_dim)).astype(jnp.int32), 0, h_dim - 1)
        ex = jnp.clip(jnp.round(entities[:, :, 3] * float(w_dim)).astype(jnp.int32), 0, w_dim - 1)
        batch_idx = jnp.arange(b, dtype=jnp.int32)[:, None]

        sp_sg = jax.lax.stop_gradient(spatial)
        r_c = sp_sg[batch_idx, ey, ex]
        r_n = sp_sg[batch_idx, jnp.clip(ey - 1, 0, h_dim - 1), ex]
        r_s = sp_sg[batch_idx, jnp.clip(ey + 1, 0, h_dim - 1), ex]
        r_e = sp_sg[batch_idx, ey, jnp.clip(ex + 1, 0, w_dim - 1)]
        r_w = sp_sg[batch_idx, ey, jnp.clip(ex - 1, 0, w_dim - 1)]
        p1_h, p1_w = p1.shape[1], p1.shape[2]
        f_half = p1[batch_idx, jnp.clip(ey >> 1, 0, p1_h - 1), jnp.clip(ex >> 1, 0, p1_w - 1)]
        local_spatial = jnp.concatenate(
            [r_c, jnp.asarray(0.25, cdtype) * (r_n + r_s + r_e + r_w), f_half], axis=-1
        ) * entities[:, :, 0:1].astype(cdtype)

        # 3. Slim Entity Relational Encoder (DeepSets mean+max global squad/enemy context -> zero 4D attention overhead!)
        ent_in = jnp.concatenate([entities.astype(cdtype), local_spatial], axis=-1)
        e = nn.relu(nn.Dense(32, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(ent_in))
        e_mean = jnp.broadcast_to(jnp.mean(e, axis=1, keepdims=True), e.shape)
        e_max = jnp.broadcast_to(jnp.max(e, axis=1, keepdims=True), e.shape)
        e_rel = nn.relu(nn.Dense(32, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(1.0))(
            jnp.concatenate([e, e_mean, e_max], axis=-1)
        ))
        e_tok = (e + e_rel).astype(cdtype)
        e_global = nn.relu(nn.Dense(48, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(e_tok.reshape(b, -1)))

        fused = jnp.concatenate([spatial_emb, e_global, turn_info], axis=-1)
        actor_in = nn.relu(nn.Dense(self.hidden_dim, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(fused)).astype(jnp.float32)

        # 4. Recurrent Memory Core (GRU hidden_dim=128, fp32 carry)
        base_mem = _base_memory_type(self.memory_type)
        mem_kind = base_mem if self.use_gru else "none"
        if mem_kind == "gru":
            reset_carry = jnp.where(done[:, None], jnp.zeros_like(carry), carry)
            new_carry, h = nn.GRUCell(features=self.hidden_dim)(reset_carry, actor_in)
        elif mem_kind == "retnet":
            reset_carry = jnp.where(done[:, None], jnp.zeros_like(carry), carry)
            n_heads = 4
            head_dim = self.hidden_dim // n_heads
            gammas = 1.0 - jnp.power(2.0, -5.0 - jnp.arange(n_heads, dtype=jnp.float32))
            gamma_vec = jnp.repeat(gammas, head_dim)[None, :]
            q = nn.Dense(self.hidden_dim, dtype=jnp.float32, kernel_init=orthogonal(1.0))(actor_in)
            k = jnp.tanh(nn.Dense(self.hidden_dim, dtype=jnp.float32, kernel_init=orthogonal(1.0))(actor_in))
            v = nn.Dense(self.hidden_dim, dtype=jnp.float32, kernel_init=orthogonal(1.0))(actor_in)
            g = nn.silu(nn.Dense(self.hidden_dim, dtype=jnp.float32, kernel_init=orthogonal(1.0))(actor_in))
            new_carry = gamma_vec * reset_carry + k * v
            ret_out = nn.LayerNorm(dtype=jnp.float32)(q * new_carry)
            h = actor_in + g * ret_out
        else:
            new_carry = carry
            h = actor_in

        # 5. Slim Per-Unit Action Head (fp32 logits before -1e9 mask)
        ally_toks = e_tok[:, :n_allies, :].astype(cdtype)
        h_exp = jnp.broadcast_to(h[:, None, :].astype(cdtype), (b, n_allies, self.hidden_dim))
        unit_h = nn.relu(nn.Dense(48, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(jnp.concatenate([ally_toks, h_exp], axis=-1)))
        unit_logits = nn.Dense(
            actions_per_unit, dtype=jnp.float32, param_dtype=jnp.float32, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(unit_h.astype(jnp.float32)).reshape(b, n_allies * actions_per_unit)

        end_h = nn.relu(nn.Dense(32, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(h.astype(cdtype)))
        end_logit = nn.Dense(1, dtype=jnp.float32, param_dtype=jnp.float32, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(end_h.astype(jnp.float32))

        raw_logits = jnp.concatenate([unit_logits, end_logit], axis=-1)
        masked_logits = jnp.where(action_mask, raw_logits, jnp.float32(-1e9))

        # 6. Slim Asymmetric Critic (stride-4 first conv 40x40->10x10 -> 5x5 -> Dense(48))
        if self.use_asymmetric_critic:
            ps = obs["priv_spatial"].astype(cdtype)
            pe = obs["priv_entities"].astype(cdtype)
            px = nn.relu(nn.Conv(12, (4, 4), strides=(4, 4), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(ps))
            if h_dim >= 24 or w_dim >= 24:
                px = nn.relu(nn.Conv(12, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(px))
            priv_emb = nn.relu(nn.Dense(48, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(
                jnp.concatenate([px.reshape(b, -1), pe.reshape(b, -1)], axis=-1)
            ))
            critic_in = jnp.concatenate([h.astype(cdtype), priv_emb], axis=-1)
        else:
            critic_in = h.astype(cdtype)

        v_h = nn.relu(nn.Dense(self.hidden_dim, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(critic_in))
        value = nn.Dense(1, dtype=jnp.float32, param_dtype=jnp.float32, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(v_h.astype(jnp.float32)).squeeze(-1)
        return masked_logits, value, new_carry

    @nn.compact
    def __call__(
        self,
        obs: Dict[str, jnp.ndarray],
        carry: jnp.ndarray,
        done: jnp.ndarray,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        if self.arch_version == "v2":
            return self._call_v2(obs, carry, done)
        if self.arch_version == "fast":
            return self._call_fast(obs, carry, done)
        if self.arch_version == "fast_c":
            return self._call_fast_c(obs, carry, done)
        base_mem = _base_memory_type(self.memory_type)
        is_lite = (self.arch_version == "v1_lite") or self.memory_type.endswith("_lite")
        fm_ch = 16 if is_lite else 32
        p1_ch = 24 if is_lite else 32
        p2_ch = 16 if self.arch_version == "v1_lite" else 24
        ent_dim = 48 if self.arch_version == "v1_lite" else 64
        unit_h_dim = 64 if self.arch_version == "v1_lite" else 96
        priv_c1 = 16 if self.arch_version == "v1_lite" else 24
        priv_c2 = 12 if self.arch_version == "v1_lite" else 16
        cdtype = _resolve_compute_dtype(self.use_mixed_precision, self.compute_dtype)
        spatial = obs["spatial"].astype(cdtype)       # (B, H, W, C_s)
        entities = obs["entities"]                    # keep fp32 for exact index rounding!
        turn_info = obs["turn_info"].astype(cdtype)   # (B, 3)
        action_mask = obs["action_mask"]              # (B, A) bool

        b, h_dim, w_dim, _ = spatial.shape
        num_ent = entities.shape[1]
        n_allies = num_ent // 2
        actions_per_unit = (self.num_actions - 1) // n_allies

        # 1. CoordConv + Full-Resolution Spatial Backbone (auto-padded to multiple of 8 -> T4 HMMA Tensor Core aligned!)
        ys = jnp.linspace(-1.0, 1.0, h_dim, dtype=cdtype)[:, None]
        xs = jnp.linspace(-1.0, 1.0, w_dim, dtype=cdtype)[None, :]
        coord_y = jnp.broadcast_to(ys[None, :, :, None], (b, h_dim, w_dim, 1))
        coord_x = jnp.broadcast_to(xs[None, :, :, None], (b, h_dim, w_dim, 1))
        raw_ch = spatial.shape[-1] + 2
        pad_needed = (-raw_ch) % 8
        if pad_needed > 0:
            pad_ch = jnp.zeros((b, h_dim, w_dim, pad_needed), dtype=cdtype)
            s_in = jnp.concatenate([spatial, coord_y, coord_x, pad_ch], axis=-1)
        else:
            s_in = jnp.concatenate([spatial, coord_y, coord_x], axis=-1)

        c1 = nn.relu(nn.Conv(fm_ch, (3, 3), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(s_in))
        c2 = nn.relu(nn.Conv(fm_ch, (3, 3), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(c1))
        feat_map = c1 + c2  # (B, H, W, fm_ch) full-resolution spatial features!

        # 2. Per-Unit Spatial Gather (AlphaStar Gather: exact tile + N/E/S/W immediate cover!)
        ey = jnp.clip(jnp.round(entities[:, :, 2] * float(h_dim)).astype(jnp.int32), 0, h_dim - 1)
        ex = jnp.clip(jnp.round(entities[:, :, 3] * float(w_dim)).astype(jnp.int32), 0, w_dim - 1)
        batch_idx = jnp.arange(b, dtype=jnp.int32)[:, None]

        f_center = feat_map[batch_idx, ey, ex]
        f_north = feat_map[batch_idx, jnp.clip(ey - 1, 0, h_dim - 1), ex]
        f_south = feat_map[batch_idx, jnp.clip(ey + 1, 0, h_dim - 1), ex]
        f_east = feat_map[batch_idx, ey, jnp.clip(ex + 1, 0, w_dim - 1)]
        f_west = feat_map[batch_idx, ey, jnp.clip(ex - 1, 0, w_dim - 1)]
        local_spatial = jnp.concatenate(
            [f_center, jnp.asarray(0.25, cdtype) * (f_north + f_south + f_east + f_west)], axis=-1
        )  # (B, 2N, 64)
        alive_mask = entities[:, :, 0:1].astype(cdtype)
        local_spatial = local_spatial * alive_mask

        # 3. Spatial Pyramid Flatten (auto-adds 3rd stride-2 Conv on large 24x24..60x60 maps!)
        p1 = nn.relu(nn.Conv(p1_ch, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(feat_map))
        p2 = nn.relu(nn.Conv(p2_ch, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(p1))
        if h_dim >= 24 or w_dim >= 24:
            p2 = nn.relu(nn.Conv(p2_ch, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(p2))
        if h_dim >= 48 or w_dim >= 48:
            p2 = nn.relu(nn.Conv(p2_ch, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(p2))
        spatial_flat = p2.reshape(b, -1)
        spatial_emb = nn.relu(nn.Dense(96, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(spatial_flat))

        # 4. Entity + Local Spatial Fusion + Relational Self-Attention across all units
        ent_in = jnp.concatenate([entities.astype(cdtype), local_spatial], axis=-1)
        e = nn.relu(nn.Dense(ent_dim, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(ent_in))
        e_attn = nn.MultiHeadDotProductAttention(
            num_heads=4,
            qkv_features=ent_dim,
            out_features=ent_dim,
            dtype=cdtype,
            param_dtype=jnp.float32,
            kernel_init=orthogonal(1.0),
        )(e, e)
        # Keep LayerNorm in float32 for numerical stability!
        e_tok = nn.LayerNorm(dtype=jnp.float32)((e + e_attn).astype(jnp.float32))

        e_flat = e_tok.reshape(b, -1).astype(cdtype)
        e_global = nn.relu(nn.Dense(ent_dim, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(e_flat))

        fused = jnp.concatenate([spatial_emb, e_global, turn_info], axis=-1)
        actor_in = nn.relu(nn.Dense(self.hidden_dim, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(fused)).astype(jnp.float32)

        # 5. Recurrent Memory Core (GRU OR Sable/RetNet multi-scale exponential retention; carry strictly fp32!)
        mem_kind = base_mem if self.use_gru else "none"
        if mem_kind == "gru":
            reset_carry = jnp.where(done[:, None], jnp.zeros_like(carry), carry)
            new_carry, h = nn.GRUCell(features=self.hidden_dim)(reset_carry, actor_in)
        elif mem_kind == "retnet":
            # Sable (ICML 2025) / RetNet multi-scale gated retention with fixed multi-horizon decay gammas!
            reset_carry = jnp.where(done[:, None], jnp.zeros_like(carry), carry)
            n_heads = 4
            head_dim = self.hidden_dim // n_heads
            gammas = 1.0 - jnp.power(2.0, -5.0 - jnp.arange(n_heads, dtype=jnp.float32))  # [0.96875, 0.984375, 0.9921875, 0.99609375]
            gamma_vec = jnp.repeat(gammas, head_dim)[None, :]
            q = nn.Dense(self.hidden_dim, dtype=jnp.float32, kernel_init=orthogonal(1.0))(actor_in)
            k = jnp.tanh(nn.Dense(self.hidden_dim, dtype=jnp.float32, kernel_init=orthogonal(1.0))(actor_in))
            v = nn.Dense(self.hidden_dim, dtype=jnp.float32, kernel_init=orthogonal(1.0))(actor_in)
            g = nn.silu(nn.Dense(self.hidden_dim, dtype=jnp.float32, kernel_init=orthogonal(1.0))(actor_in))
            new_carry = gamma_vec * reset_carry + k * v
            ret_out = nn.LayerNorm(dtype=jnp.float32)(q * new_carry)
            h = actor_in + g * ret_out
        else:
            new_carry = carry
            h = actor_in

        # 6. Per-Unit Action Head (cast logits strictly to fp32 BEFORE -1e9 invalid action mask!)
        ally_toks = e_tok[:, :n_allies, :].astype(cdtype)
        h_exp = jnp.broadcast_to(h[:, None, :].astype(cdtype), (b, n_allies, self.hidden_dim))
        unit_head_in = jnp.concatenate([ally_toks, h_exp], axis=-1)
        unit_h = nn.relu(nn.Dense(unit_h_dim, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(unit_head_in))
        unit_logits = nn.Dense(
            actions_per_unit, dtype=jnp.float32, param_dtype=jnp.float32, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(unit_h.astype(jnp.float32)).reshape(b, n_allies * actions_per_unit)

        end_h = nn.relu(nn.Dense(64, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(h.astype(cdtype)))
        end_logit = nn.Dense(1, dtype=jnp.float32, param_dtype=jnp.float32, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(end_h.astype(jnp.float32))

        raw_logits = jnp.concatenate([unit_logits, end_logit], axis=-1)
        masked_logits = jnp.where(action_mask, raw_logits, jnp.float32(-1e9))

        # 7. Unbiased Informed Asymmetric Critic V(h_t, s_priv) (strictly fp32 output!)
        if self.use_asymmetric_critic:
            ps = obs["priv_spatial"].astype(cdtype)
            pe = obs["priv_entities"].astype(cdtype)
            px = nn.relu(nn.Conv(priv_c1, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(ps))
            px = nn.relu(nn.Conv(priv_c2, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(px))
            if h_dim >= 24 or w_dim >= 24:
                px = nn.relu(nn.Conv(priv_c2, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(px))
            if h_dim >= 48 or w_dim >= 48:
                px = nn.relu(nn.Conv(priv_c2, (3, 3), strides=(2, 2), padding="SAME", dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(px))
            px_flat = px.reshape(b, -1)
            pe_flat = pe.reshape(b, -1)
            priv_emb = nn.relu(nn.Dense(64, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(jnp.concatenate([px_flat, pe_flat], axis=-1)))
            critic_in = jnp.concatenate([h.astype(cdtype), priv_emb], axis=-1)
        else:
            critic_in = h.astype(cdtype)

        v_h = nn.relu(nn.Dense(self.hidden_dim, dtype=cdtype, param_dtype=jnp.float32, kernel_init=orthogonal(jnp.sqrt(2.0)))(critic_in))
        value = nn.Dense(1, dtype=jnp.float32, param_dtype=jnp.float32, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(v_h.astype(jnp.float32)).squeeze(-1)

        return masked_logits, value, new_carry

    @staticmethod
    def init_carry(batch_size: int, hidden_dim: int) -> jnp.ndarray:
        return jnp.zeros((batch_size, hidden_dim), dtype=jnp.float32)


def masked_categorical_log_prob_and_entropy(
    masked_logits: jnp.ndarray, action: jnp.ndarray, action_mask: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Numerically stable log_prob and entropy over strictly valid actions."""
    masked_logits = masked_logits.astype(jnp.float32)
    max_l = jnp.max(masked_logits, axis=-1, keepdims=True)
    shifted = jnp.where(action_mask, masked_logits - max_l, jnp.float32(-1e9))
    exp_l = jnp.where(action_mask, jnp.exp(shifted), jnp.float32(0.0))
    sum_exp = jnp.maximum(jnp.sum(exp_l, axis=-1, keepdims=True), 1e-12)
    probs = exp_l / sum_exp
    log_probs = jnp.where(action_mask, shifted - jnp.log(sum_exp), jnp.float32(-1e9))

    chosen_log_prob = jnp.take_along_axis(log_probs, action[:, None], axis=-1).squeeze(-1)
    entropy = -jnp.sum(jnp.where(action_mask & (probs > 1e-12), probs * log_probs, 0.0), axis=-1)
    return chosen_log_prob, entropy


def masked_kl_divergence(
    logits_p: jnp.ndarray, logits_q: jnp.ndarray, action_mask: jnp.ndarray
) -> jnp.ndarray:
    """KL(P || Q) strictly over valid actions (Magnetic Mirror Descent / R-NaD)."""
    def _probs_logprobs(logits):
        logits = logits.astype(jnp.float32)
        m = jnp.max(logits, axis=-1, keepdims=True)
        sh = jnp.where(action_mask, logits - m, jnp.float32(-1e9))
        ex = jnp.where(action_mask, jnp.exp(sh), 0.0)
        z = jnp.maximum(jnp.sum(ex, axis=-1, keepdims=True), 1e-12)
        return ex / z, sh - jnp.log(z)

    p, log_p = _probs_logprobs(logits_p)
    _, log_q = _probs_logprobs(logits_q)
    return jnp.sum(jnp.where(action_mask & (p > 1e-12), p * (log_p - log_q), 0.0), axis=-1)
