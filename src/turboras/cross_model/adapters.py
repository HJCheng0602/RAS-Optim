"""Model-specific TurboRAS adapters for 5 classic & cutting-edge (2024–2026) Image/Video DiTs:

1. pixart_sigma : PixArt-Sigma-XL-2 (2024 Classic Cross-Attn DiT, DPM-Solver, 28L, 0.6B)
2. cogvideox_2b : CogVideoX-2B      (2024 Classic 3D Dual-Stream Video MMDiT, 30L, 2B, N=17,550)
3. wan22_5b     : Wan2.2-TI2V-5B    (2025 Modern 5B 3D Full-Attn Video DiT + 3D RoPE, 30L)
4. flux2_klein  : FLUX.2-klein-4B   (2026 Brand-New Dual+Single Hybrid MMDiT + 4D RoPE, 4B)
5. z_image      : Tongyi-MAI Z-Image(2026 Brand-New Unified Single-Stream S3-DiT + 3D mRoPE, 6B)

Every adapter physically slices visual hidden states to S < N active tokens through
all main transformer blocks, maintains full-length self/joint-attention KV caches so
active queries attend to all N visual (+ text) keys/values, caches static text/RoPE
embeddings across steps, updates a single-stage visual residual cache, and evaluates
the fresh output head on all N visual tokens.
"""

from __future__ import annotations

import types
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.modeling_outputs import Transformer2DModelOutput

from .core import CrossAlgoConfig, CrossModelState


class BaseCrossAdapter:
    """Common lifecycle wrapper for installing/restoring a TurboRAS adapter."""

    def __init__(self, pipe: Any, cfg: CrossAlgoConfig, calls_per_step: int = 1):
        self.pipe = pipe
        self.transformer = pipe.transformer
        self.cfg = cfg
        self.state = CrossModelState(cfg, calls_per_step=calls_per_step)
        self._orig_forward = self.transformer.forward
        self._orig_processors: Dict[str, Any] = {}
        self._installed = False

    def reset(self) -> None:
        self.state.reset()

    def install(self) -> "BaseCrossAdapter":
        raise NotImplementedError

    def restore(self) -> None:
        if not self._installed:
            return
        self.transformer.forward = self._orig_forward
        for name, proc in self._orig_processors.items():
            mod = self.transformer.get_submodule(name)
            mod.set_processor(proc)
        self._orig_processors.clear()
        self._installed = False
        self.state.reset()


# =============================================================================
# 1. PixArt-Sigma-XL-2 (2024 Classic Cross-Attn DiT, DPM-Solver)
# =============================================================================

class _PixArtSparseSelfAttnProcessor:
    def __init__(self, state: CrossModelState, layer_idx: int):
        self.state = state
        self.layer_idx = layer_idx

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, S, _ = hidden_states.shape
        q = attn.to_q(hidden_states)
        k = attn.to_k(hidden_states)
        v = attn.to_v(hidden_states)

        head_dim = k.shape[-1] // attn.heads
        q = q.view(B, S, attn.heads, head_dim).transpose(1, 2)
        k = k.view(B, S, attn.heads, head_dim).transpose(1, 2)
        v = v.view(B, S, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            q = attn.norm_q(q)
        if attn.norm_k is not None:
            k = attn.norm_k(k)

        k_full, v_full = self.state.update_kv_cache(
            self.state._cur_branch, self.layer_idx, k, v, self.state._cur_active_idx
        )
        out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=None, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(B, S, attn.heads * head_dim).to(q.dtype)
        out = attn.to_out[0](out)
        out = attn.to_out[1](out)
        return out


class _PixArtCachedCrossAttnProcessor:
    def __init__(self, state: CrossModelState, layer_idx: int):
        self.state = state
        self.layer_idx = layer_idx

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, S, _ = hidden_states.shape
        q = attn.to_q(hidden_states)
        head_dim = q.shape[-1] // attn.heads
        q = q.view(B, S, attn.heads, head_dim).transpose(1, 2)
        if attn.norm_q is not None:
            q = attn.norm_q(q)

        branch = self.state._cur_branch
        xcache = self.state.cross_kv_caches.setdefault(branch, {})
        if self.state.cfg.cache_cross_kv and self.layer_idx in xcache:
            k, v = xcache[self.layer_idx]
        else:
            enc = encoder_hidden_states if encoder_hidden_states is not None else hidden_states
            k = attn.to_k(enc).view(B, -1, attn.heads, head_dim).transpose(1, 2)
            v = attn.to_v(enc).view(B, -1, attn.heads, head_dim).transpose(1, 2)
            if attn.norm_k is not None:
                k = attn.norm_k(k)
            if self.state.cfg.cache_cross_kv:
                xcache[self.layer_idx] = (k.contiguous(), v.contiguous())

        mask = attention_mask.unsqueeze(1) if (attention_mask is not None and attention_mask.ndim == 3) else attention_mask
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(B, S, attn.heads * head_dim).to(q.dtype)
        out = attn.to_out[0](out)
        out = attn.to_out[1](out)
        return out


class PixArtSigmaAdapter(BaseCrossAdapter):
    def __init__(self, pipe: Any, cfg: CrossAlgoConfig):
        super().__init__(pipe, cfg, calls_per_step=1)

    def install(self) -> "PixArtSigmaAdapter":
        t = self.transformer
        for i, blk in enumerate(t.transformer_blocks):
            self._orig_processors[f"transformer_blocks.{i}.attn1"] = blk.attn1.processor
            self._orig_processors[f"transformer_blocks.{i}.attn2"] = blk.attn2.processor
            blk.attn1.set_processor(_PixArtSparseSelfAttnProcessor(self.state, i))
            blk.attn2.set_processor(_PixArtCachedCrossAttnProcessor(self.state, i))

        adapter = self

        def _sparse_forward(
            model,
            hidden_states: torch.Tensor,
            encoder_hidden_states: Optional[torch.Tensor] = None,
            timestep: Optional[torch.LongTensor] = None,
            added_cond_kwargs: Optional[Dict[str, torch.Tensor]] = None,
            cross_attention_kwargs: Optional[Dict[str, Any]] = None,
            attention_mask: Optional[torch.Tensor] = None,
            encoder_attention_mask: Optional[torch.Tensor] = None,
            return_dict: bool = True,
        ):
            if encoder_attention_mask is not None and encoder_attention_mask.ndim == 2:
                encoder_attention_mask = (1 - encoder_attention_mask.to(hidden_states.dtype)) * -10000.0
                encoder_attention_mask = encoder_attention_mask.unsqueeze(1)

            batch_size = hidden_states.shape[0]
            p = model.config.patch_size
            height, width = hidden_states.shape[-2] // p, hidden_states.shape[-1] // p
            hidden_states = model.pos_embed(hidden_states)

            timestep_emb, embedded_timestep = model.adaln_single(
                timestep, added_cond_kwargs, batch_size=batch_size, hidden_dtype=hidden_states.dtype
            )
            if model.caption_projection is not None:
                encoder_hidden_states = model.caption_projection(encoder_hidden_states)
                encoder_hidden_states = encoder_hidden_states.view(batch_size, -1, hidden_states.shape[-1])

            vis_in = hidden_states
            step_idx, branch_idx, active_idx = adapter.state.begin_forward(vis_in, (height, width))
            adapter.state._cur_branch = branch_idx
            adapter.state._cur_active_idx = active_idx

            if active_idx is not None:
                hidden_states = vis_in[:, active_idx, :]

            for block in model.transformer_blocks:
                hidden_states = block(
                    hidden_states,
                    attention_mask=None,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    timestep=timestep_emb,
                    cross_attention_kwargs=cross_attention_kwargs,
                    class_labels=None,
                )

            hidden_states = adapter.state.update_residual(branch_idx, vis_in, hidden_states, active_idx)
            adapter.state.end_forward()

            shift, scale = (
                model.scale_shift_table[None] + embedded_timestep[:, None].to(model.scale_shift_table.device)
            ).chunk(2, dim=1)
            hidden_states = model.norm_out(hidden_states)
            hidden_states = hidden_states * (1 + scale.to(hidden_states.device)) + shift.to(hidden_states.device)
            hidden_states = model.proj_out(hidden_states).squeeze(1)

            hidden_states = hidden_states.reshape(-1, height, width, p, p, model.out_channels)
            hidden_states = torch.einsum("nhwpqc->nchpwq", hidden_states)
            output = hidden_states.reshape(-1, model.out_channels, height * p, width * p)
            return (output,) if not return_dict else Transformer2DModelOutput(sample=output)

        t.forward = types.MethodType(_sparse_forward, t)
        self._installed = True
        return self


# =============================================================================
# 2. CogVideoX-2B (2024 Classic 3D Dual-Stream Video MMDiT, Joint Attn)
# =============================================================================

class _CogVideoXSparseJointAttnProcessor:
    def __init__(self, state: CrossModelState, layer_idx: int):
        self.state = state
        self.layer_idx = layer_idx

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        text_seq_length = encoder_hidden_states.size(1)
        joint = torch.cat([encoder_hidden_states, hidden_states], dim=1)
        B, S_joint, _ = joint.shape

        q = attn.to_q(joint)
        k = attn.to_k(joint)
        v = attn.to_v(joint)

        head_dim = k.shape[-1] // attn.heads
        q = q.view(B, S_joint, attn.heads, head_dim).transpose(1, 2)
        k = k.view(B, S_joint, attn.heads, head_dim).transpose(1, 2)
        v = v.view(B, S_joint, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            q = attn.norm_q(q)
        if attn.norm_k is not None:
            k = attn.norm_k(k)

        if image_rotary_emb is not None:
            q[:, :, text_seq_length:] = apply_rotary_emb(q[:, :, text_seq_length:], image_rotary_emb)
            if not attn.is_cross_attention:
                k[:, :, text_seq_length:] = apply_rotary_emb(k[:, :, text_seq_length:], image_rotary_emb)

        k_full, v_full = self.state.update_kv_cache(
            self.state._cur_branch,
            self.layer_idx,
            k,
            v,
            self.state._cur_active_idx,
            prefix_len=text_seq_length,
        )

        out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=None, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(B, S_joint, attn.heads * head_dim)
        out = attn.to_out[0](out)
        out = attn.to_out[1](out)

        enc_out, vis_out = out.split([text_seq_length, S_joint - text_seq_length], dim=1)
        return vis_out, enc_out


class CogVideoXAdapter(BaseCrossAdapter):
    def __init__(self, pipe: Any, cfg: CrossAlgoConfig):
        super().__init__(pipe, cfg, calls_per_step=1)

    def install(self) -> "CogVideoXAdapter":
        t = self.transformer
        for i, blk in enumerate(t.transformer_blocks):
            self._orig_processors[f"transformer_blocks.{i}.attn1"] = blk.attn1.processor
            blk.attn1.set_processor(_CogVideoXSparseJointAttnProcessor(self.state, i))

        adapter = self

        def _sparse_forward(
            model,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            timestep,
            timestep_cond: Optional[torch.Tensor] = None,
            ofs=None,
            image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
            attention_kwargs: Optional[Dict[str, Any]] = None,
            return_dict: bool = True,
        ):
            batch_size, num_frames, channels, height, width = hidden_states.shape
            t_emb = model.time_proj(timestep).to(dtype=hidden_states.dtype)
            emb = model.time_embedding(t_emb, timestep_cond)
            if model.ofs_embedding is not None:
                ofs_emb = model.ofs_proj(ofs).to(dtype=hidden_states.dtype)
                emb = emb + model.ofs_embedding(ofs_emb)

            hidden_states = model.patch_embed(encoder_hidden_states, hidden_states)
            hidden_states = model.embedding_dropout(hidden_states)

            text_seq_length = encoder_hidden_states.shape[1]
            encoder_hidden_states = hidden_states[:, :text_seq_length]
            hidden_states = hidden_states[:, text_seq_length:]

            p = model.config.patch_size
            p_t = model.config.patch_size_t
            gt = num_frames if p_t is None else (num_frames + p_t - 1) // p_t
            gh, gw = height // p, width // p

            vis_in = hidden_states
            step_idx, branch_idx, active_idx = adapter.state.begin_forward(vis_in, (gt, gh, gw))
            adapter.state._cur_branch = branch_idx
            adapter.state._cur_active_idx = active_idx

            if active_idx is not None:
                hidden_states = vis_in[:, active_idx, :]
                active_rope = (
                    (image_rotary_emb[0][active_idx], image_rotary_emb[1][active_idx])
                    if image_rotary_emb is not None
                    else None
                )
            else:
                active_rope = image_rotary_emb

            for block in model.transformer_blocks:
                hidden_states, encoder_hidden_states = block(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    temb=emb,
                    image_rotary_emb=active_rope,
                    attention_kwargs=attention_kwargs,
                )

            hidden_states = adapter.state.update_residual(branch_idx, vis_in, hidden_states, active_idx)
            adapter.state.end_forward()

            hidden_states = model.norm_final(hidden_states)
            hidden_states = model.norm_out(hidden_states, temb=emb)
            hidden_states = model.proj_out(hidden_states)

            if p_t is None:
                output = hidden_states.reshape(batch_size, num_frames, gh, gw, -1, p, p)
                output = output.permute(0, 1, 4, 2, 5, 3, 6).flatten(5, 6).flatten(3, 4)
            else:
                output = hidden_states.reshape(batch_size, gt, gh, gw, -1, p_t, p, p)
                output = output.permute(0, 1, 5, 4, 2, 6, 3, 7).flatten(6, 7).flatten(4, 5).flatten(1, 2)

            return (output,) if not return_dict else Transformer2DModelOutput(sample=output)

        t.forward = types.MethodType(_sparse_forward, t)
        self._installed = True
        return self


# =============================================================================
# 3. Wan2.2-TI2V-5B / Wan2.1 (2025 Modern 3D Full-Attn Video DiT + 3D RoPE)
# =============================================================================

def _wan_apply_rope(x: torch.Tensor, freqs_cos: torch.Tensor, freqs_sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
    cos = freqs_cos[..., 0::2]
    sin = freqs_sin[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out.type_as(x)


class _WanSparseSelfAttnProcessor:
    def __init__(self, state: CrossModelState, layer_idx: int):
        self.state = state
        self.layer_idx = layer_idx

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        q = attn.norm_q(attn.to_q(hidden_states)).unflatten(2, (attn.heads, -1))
        k = attn.norm_k(attn.to_k(hidden_states)).unflatten(2, (attn.heads, -1))
        v = attn.to_v(hidden_states).unflatten(2, (attn.heads, -1))

        if rotary_emb is not None:
            q = _wan_apply_rope(q, *rotary_emb)
            k = _wan_apply_rope(k, *rotary_emb)

        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        k_full, v_full = self.state.update_kv_cache(
            self.state._cur_branch, self.layer_idx, k, v, self.state._cur_active_idx
        )
        out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=None, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).flatten(2, 3).type_as(q)
        out = attn.to_out[0](out)
        out = attn.to_out[1](out)
        return out


class _WanCachedCrossAttnProcessor:
    def __init__(self, state: CrossModelState, layer_idx: int):
        self.state = state
        self.layer_idx = layer_idx

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        q = attn.norm_q(attn.to_q(hidden_states)).unflatten(2, (attn.heads, -1)).transpose(1, 2)

        branch = self.state._cur_branch
        xcache = self.state.cross_kv_caches.setdefault(branch, {})
        if self.state.cfg.cache_cross_kv and self.layer_idx in xcache:
            k_ctx, v_ctx = xcache[self.layer_idx]
        else:
            k_ctx = attn.norm_k(attn.to_k(encoder_hidden_states)).unflatten(2, (attn.heads, -1)).transpose(1, 2)
            v_ctx = attn.to_v(encoder_hidden_states).unflatten(2, (attn.heads, -1)).transpose(1, 2)
            if self.state.cfg.cache_cross_kv:
                xcache[self.layer_idx] = (k_ctx.contiguous(), v_ctx.contiguous())

        out = F.scaled_dot_product_attention(q, k_ctx, v_ctx, attn_mask=None, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).flatten(2, 3).type_as(q)
        out = attn.to_out[0](out)
        out = attn.to_out[1](out)
        return out


class WanAdapter(BaseCrossAdapter):
    """Supports both Wan2.1 (1D timestep) and Wan2.2-TI2V-5B (1D or 2D per-token timestep)."""

    def __init__(self, pipe: Any, cfg: CrossAlgoConfig):
        super().__init__(pipe, cfg, calls_per_step=2)
        self._cached_rope_key: Optional[Tuple[int, ...]] = None
        self._cached_rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    def install(self) -> "WanAdapter":
        t = self.transformer
        for i, blk in enumerate(t.blocks):
            self._orig_processors[f"blocks.{i}.attn1"] = blk.attn1.processor
            self._orig_processors[f"blocks.{i}.attn2"] = blk.attn2.processor
            blk.attn1.set_processor(_WanSparseSelfAttnProcessor(self.state, i))
            blk.attn2.set_processor(_WanCachedCrossAttnProcessor(self.state, i))

        adapter = self

        def _sparse_forward(
            model,
            hidden_states: torch.Tensor,
            timestep: torch.LongTensor,
            encoder_hidden_states: torch.Tensor,
            encoder_hidden_states_image: Optional[torch.Tensor] = None,
            return_dict: bool = True,
            attention_kwargs: Optional[Dict[str, Any]] = None,
        ):
            batch_size, _, num_frames, height, width = hidden_states.shape
            p_t, p_h, p_w = model.config.patch_size
            gt, gh, gw = num_frames // p_t, height // p_h, width // p_w

            rope_key = (num_frames, height, width)
            if adapter._cached_rope_key == rope_key and adapter._cached_rope is not None:
                rotary_emb = adapter._cached_rope
            else:
                rotary_emb = model.rope(hidden_states)
                adapter._cached_rope_key = rope_key
                adapter._cached_rope = rotary_emb

            hidden_states = model.patch_embedding(hidden_states).flatten(2).transpose(1, 2).contiguous()

            if timestep.ndim == 2:
                ts_seq_len = timestep.shape[1]
                timestep_flat = timestep.flatten()
            else:
                ts_seq_len = None
                timestep_flat = timestep

            temb, timestep_proj, enc_proj, enc_img = model.condition_embedder(
                timestep_flat, encoder_hidden_states, encoder_hidden_states_image, timestep_seq_len=ts_seq_len
            )
            if ts_seq_len is not None:
                timestep_proj = timestep_proj.unflatten(2, (6, -1))
            else:
                timestep_proj = timestep_proj.unflatten(1, (6, -1))
            if enc_img is not None:
                enc_proj = torch.concat([enc_img, enc_proj], dim=1)

            vis_in = hidden_states
            step_idx, branch_idx, active_idx = adapter.state.begin_forward(vis_in, (gt, gh, gw))
            adapter.state._cur_branch = branch_idx
            adapter.state._cur_active_idx = active_idx

            if active_idx is not None:
                hidden_states = vis_in[:, active_idx, :]
                active_rope = (rotary_emb[0][:, active_idx], rotary_emb[1][:, active_idx])
                act_tproj = timestep_proj[:, active_idx] if timestep_proj.ndim == 4 else timestep_proj
            else:
                active_rope = rotary_emb
                act_tproj = timestep_proj

            for block in model.blocks:
                hidden_states = block(hidden_states, enc_proj, act_tproj, active_rope)

            hidden_states = adapter.state.update_residual(branch_idx, vis_in, hidden_states, active_idx)
            adapter.state.end_forward()

            if temb.ndim == 3:
                shift, scale = (model.scale_shift_table.unsqueeze(0).to(temb.device) + temb.unsqueeze(2)).chunk(2, dim=2)
                shift, scale = shift.squeeze(2), scale.squeeze(2)
            else:
                shift, scale = (model.scale_shift_table.to(temb.device) + temb.unsqueeze(1)).chunk(2, dim=1)
            shift, scale = shift.to(hidden_states.device), scale.to(hidden_states.device)

            hidden_states = (model.norm_out(hidden_states.float()) * (1 + scale) + shift).type_as(hidden_states)
            hidden_states = model.proj_out(hidden_states)

            hidden_states = hidden_states.reshape(batch_size, gt, gh, gw, p_t, p_h, p_w, -1)
            hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
            output = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)
            return (output,) if not return_dict else Transformer2DModelOutput(sample=output)

        t.forward = types.MethodType(_sparse_forward, t)
        self._installed = True
        return self


# =============================================================================
# 4. FLUX.2-klein-base-4B (2026 Dual-Stream + Parallel Single-Stream MMDiT)
# =============================================================================

class _Flux2DoubleSparseAttnProcessor:
    def __init__(self, state: CrossModelState, layer_idx: int):
        self.state = state
        self.layer_idx = layer_idx

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        q = attn.norm_q(attn.to_q(hidden_states).unflatten(-1, (-1, attn.head_dim)))
        k = attn.norm_k(attn.to_k(hidden_states).unflatten(-1, (-1, attn.head_dim)))
        v = attn.to_v(hidden_states).unflatten(-1, (-1, attn.head_dim))

        txt_len = encoder_hidden_states.shape[1]
        eq = attn.norm_added_q(attn.add_q_proj(encoder_hidden_states).unflatten(-1, (-1, attn.head_dim)))
        ek = attn.norm_added_k(attn.add_k_proj(encoder_hidden_states).unflatten(-1, (-1, attn.head_dim)))
        ev = attn.add_v_proj(encoder_hidden_states).unflatten(-1, (-1, attn.head_dim))

        query = torch.cat([eq, q], dim=1)
        key = torch.cat([ek, k], dim=1)
        value = torch.cat([ev, v], dim=1)

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        query, key, value = query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        k_full, v_full = self.state.update_kv_cache(
            self.state._cur_branch,
            self.layer_idx,
            key,
            value,
            self.state._cur_active_idx,
            prefix_len=txt_len,
        )

        out = F.scaled_dot_product_attention(query, k_full, v_full, attn_mask=None, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).flatten(2, 3).to(query.dtype)

        enc_out, img_out = out.split_with_sizes([txt_len, out.shape[1] - txt_len], dim=1)
        enc_out = attn.to_add_out(enc_out)
        img_out = attn.to_out[0](img_out)
        img_out = attn.to_out[1](img_out)
        return img_out, enc_out


class _Flux2SingleSparseAttnProcessor:
    def __init__(self, state: CrossModelState, layer_idx: int):
        self.state = state
        self.layer_idx = layer_idx

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        proj = attn.to_qkv_mlp_proj(hidden_states)
        qkv_dim = 3 * attn.inner_dim
        mlp_dim = attn.mlp_hidden_dim * attn.mlp_mult_factor
        local_qkv = proj.shape[-1] * qkv_dim // (qkv_dim + mlp_dim)
        qkv, mlp_hidden_states = torch.split(proj, [local_qkv, proj.shape[-1] - local_qkv], dim=-1)

        query, key, value = qkv.chunk(3, dim=-1)
        query = attn.norm_q(query.unflatten(-1, (-1, attn.head_dim)))
        key = attn.norm_k(key.unflatten(-1, (-1, attn.head_dim)))
        value = value.unflatten(-1, (-1, attn.head_dim))

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        query, key, value = query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        k_full, v_full = self.state.update_kv_cache(
            self.state._cur_branch,
            self.layer_idx,
            key,
            value,
            self.state._cur_active_idx,
            prefix_len=self.state._cur_prefix_len,
        )

        out = F.scaled_dot_product_attention(query, k_full, v_full, attn_mask=None, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).flatten(2, 3).to(query.dtype)

        mlp_hidden_states = attn.mlp_act_fn(mlp_hidden_states)
        out = torch.cat([out, mlp_hidden_states], dim=-1)
        return attn.to_out(out)


class Flux2Adapter(BaseCrossAdapter):
    """TurboRAS adapter for FLUX.2-klein-base-4B (Double + Parallel Single MMDiT blocks)."""

    def __init__(self, pipe: Any, cfg: CrossAlgoConfig):
        # Flux2KleinPipeline runs sequential CFG: cond (branch 0), then uncond (branch 1)
        super().__init__(pipe, cfg, calls_per_step=2)
        self._branch_rope_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._branch_txt_cache: Dict[int, torch.Tensor] = {}

    def reset(self) -> None:
        super().reset()
        self._branch_rope_cache.clear()
        self._branch_txt_cache.clear()

    def install(self) -> "Flux2Adapter":
        t = self.transformer
        n_double = len(t.transformer_blocks)
        for i, blk in enumerate(t.transformer_blocks):
            self._orig_processors[f"transformer_blocks.{i}.attn"] = blk.attn.processor
            blk.attn.set_processor(_Flux2DoubleSparseAttnProcessor(self.state, i))
        for j, blk in enumerate(t.single_transformer_blocks):
            self._orig_processors[f"single_transformer_blocks.{j}.attn"] = blk.attn.processor
            blk.attn.set_processor(_Flux2SingleSparseAttnProcessor(self.state, n_double + j))

        adapter = self

        def _sparse_forward(
            model,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor = None,
            timestep: torch.LongTensor = None,
            img_ids: torch.Tensor = None,
            txt_ids: torch.Tensor = None,
            guidance: Optional[torch.Tensor] = None,
            joint_attention_kwargs: Optional[Dict[str, Any]] = None,
            return_dict: bool = True,
            **kwargs,
        ):
            num_txt_tokens = encoder_hidden_states.shape[1]
            ts = timestep.to(hidden_states.dtype) * 1000
            g_emb = guidance.to(hidden_states.dtype) * 1000 if guidance is not None else None
            temb = model.time_guidance_embed(ts, g_emb)

            double_mod_img = model.double_stream_modulation_img(temb)
            double_mod_txt = model.double_stream_modulation_txt(temb)
            single_mod = model.single_stream_modulation(temb)

            vis_in = model.x_embedder(hidden_states)
            N_img = vis_in.shape[1]
            side = int(round(N_img ** 0.5))
            grid_shape = (side, N_img // side) if side * (N_img // side) == N_img else (N_img,)

            step_idx, branch_idx, active_idx = adapter.state.begin_forward(vis_in, grid_shape)
            adapter.state._cur_branch = branch_idx
            adapter.state._cur_active_idx = active_idx
            adapter.state._cur_prefix_len = num_txt_tokens

            # Cache static context projection and 4D RoPE tables per branch at step 0
            if adapter.cfg.cache_cross_kv and branch_idx in adapter._branch_txt_cache:
                enc_h = adapter._branch_txt_cache[branch_idx]
                txt_cos, txt_sin, img_cos, img_sin = adapter._branch_rope_cache[branch_idx]
            else:
                enc_h = model.context_embedder(encoder_hidden_states)
                ii = img_ids[0] if img_ids.ndim == 3 else img_ids
                ti = txt_ids[0] if txt_ids.ndim == 3 else txt_ids
                img_cos, img_sin = model.pos_embed(ii)
                txt_cos, txt_sin = model.pos_embed(ti)
                if adapter.cfg.cache_cross_kv:
                    adapter._branch_txt_cache[branch_idx] = enc_h
                    adapter._branch_rope_cache[branch_idx] = (txt_cos, txt_sin, img_cos, img_sin)

            if active_idx is not None:
                img_h = vis_in[:, active_idx, :]
                concat_rope = (
                    torch.cat([txt_cos, img_cos[active_idx]], dim=0),
                    torch.cat([txt_sin, img_sin[active_idx]], dim=0),
                )
            else:
                img_h = vis_in
                concat_rope = (
                    torch.cat([txt_cos, img_cos], dim=0),
                    torch.cat([txt_sin, img_sin], dim=0),
                )

            for block in model.transformer_blocks:
                enc_h, img_h = block(
                    hidden_states=img_h,
                    encoder_hidden_states=enc_h,
                    temb_mod_img=double_mod_img,
                    temb_mod_txt=double_mod_txt,
                    image_rotary_emb=concat_rope,
                    joint_attention_kwargs=joint_attention_kwargs,
                )

            joint_h = torch.cat([enc_h, img_h], dim=1)
            for block in model.single_transformer_blocks:
                joint_h = block(
                    hidden_states=joint_h,
                    encoder_hidden_states=None,
                    temb_mod=single_mod,
                    image_rotary_emb=concat_rope,
                    joint_attention_kwargs=joint_attention_kwargs,
                )

            vis_out_active = joint_h[:, num_txt_tokens:, :]
            vis_full = adapter.state.update_residual(branch_idx, vis_in, vis_out_active, active_idx)
            adapter.state.end_forward()

            vis_full = model.norm_out(vis_full, temb)
            output = model.proj_out(vis_full)
            if not return_dict:
                return (output,)
            from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModelOutput
            return Flux2Transformer2DModelOutput(sample=output)

        t.forward = types.MethodType(_sparse_forward, t)
        self._installed = True
        return self


# =============================================================================
# 5. Tongyi-MAI Z-Image (2026 Brand-New 6B Unified Single-Stream S3-DiT)
# =============================================================================

class _ZImageSparseAttnProcessor:
    def __init__(self, state: CrossModelState, layer_idx: int):
        self.state = state
        self.layer_idx = layer_idx

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cis: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1))
        k = attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1))
        v = attn.to_v(hidden_states).unflatten(-1, (attn.heads, -1))

        if attn.norm_q is not None:
            q = attn.norm_q(q)
        if attn.norm_k is not None:
            k = attn.norm_k(k)

        if freqs_cis is not None:
            with torch.amp.autocast("cuda", enabled=False):
                fc = freqs_cis.unsqueeze(2)
                q = torch.view_as_real(
                    torch.view_as_complex(q.float().reshape(*q.shape[:-1], -1, 2)) * fc
                ).flatten(3).type_as(q)
                k = torch.view_as_real(
                    torch.view_as_complex(k.float().reshape(*k.shape[:-1], -1, 2)) * fc
                ).flatten(3).type_as(k)

        dtype = q.dtype
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        # Z-Image basic order: [visual tokens FIRST, caption tokens SECOND]
        k_full, v_full = self.state.update_kv_cache(
            self.state._cur_branch,
            self.layer_idx,
            k,
            v,
            self.state._cur_active_idx,
            suffix_len=self.state._cur_suffix_len,
        )

        mask = self.state._cur_full_mask
        if mask is not None and mask.ndim == 2:
            mask = mask[:, None, None, :]

        out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=mask, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).flatten(2, 3).to(dtype)
        out = attn.to_out[0](out)
        if len(attn.to_out) > 1:
            out = attn.to_out[1](out)
        return out


class ZImageAdapter(BaseCrossAdapter):
    """TurboRAS adapter for Tongyi-MAI/Z-Image (2026 6B Single-Stream S3-DiT)."""

    def __init__(self, pipe: Any, cfg: CrossAlgoConfig):
        # ZImagePipeline batches CFG into B=2 inside a single transformer call
        super().__init__(pipe, cfg, calls_per_step=1)
        self._cached_cap: Optional[Tuple[torch.Tensor, torch.Tensor, List[int]]] = None

    def reset(self) -> None:
        super().reset()
        self._cached_cap = None

    def install(self) -> "ZImageAdapter":
        t = self.transformer
        for i, layer in enumerate(t.layers):
            self._orig_processors[f"layers.{i}.attention"] = layer.attention.processor
            layer.attention.set_processor(_ZImageSparseAttnProcessor(self.state, i))

        adapter = self

        def _sparse_forward(
            model,
            x: List[torch.Tensor],
            t_in,
            cap_feats: List[torch.Tensor],
            return_dict: bool = True,
            controlnet_block_samples=None,
            siglip_feats=None,
            image_noise_mask=None,
            patch_size: int = 2,
            f_patch_size: int = 1,
            joint_attention_kwargs=None,
        ):
            device = x[0].device
            adaln_input = model.t_embedder(t_in * model.t_scale).type_as(x[0])

            (
                x_list,
                cap_list,
                x_size,
                x_pos_ids,
                cap_pos_ids,
                x_pad_mask,
                cap_pad_mask,
            ) = model.patchify_and_embed(x, cap_feats, patch_size, f_patch_size)

            x_seqlens = [len(xi) for xi in x_list]
            x_emb = model.all_x_embedder[f"{patch_size}-{f_patch_size}"](torch.cat(x_list, dim=0))
            x_seq, x_freqs, x_mask, _, _ = model._prepare_sequence(
                list(x_emb.split(x_seqlens, dim=0)), x_pos_ids, x_pad_mask, model.x_pad_token, None, device
            )
            for layer in model.noise_refiner:
                x_seq = layer(x_seq, x_mask, x_freqs, adaln_input, None, None, None)

            # Cache static caption embedder + context_refiner across all 30 steps!
            if adapter.cfg.cache_cross_kv and adapter._cached_cap is not None:
                cap_seq, cap_freqs, cap_seqlens = adapter._cached_cap
            else:
                cap_seqlens = [len(ci) for ci in cap_list]
                cap_emb = model.cap_embedder(torch.cat(cap_list, dim=0))
                cap_seq, cap_freqs, cap_mask, _, _ = model._prepare_sequence(
                    list(cap_emb.split(cap_seqlens, dim=0)), cap_pos_ids, cap_pad_mask, model.cap_pad_token, None, device
                )
                for layer in model.context_refiner:
                    cap_seq = layer(cap_seq, cap_mask, cap_freqs)
                if adapter.cfg.cache_cross_kv:
                    adapter._cached_cap = (cap_seq, cap_freqs, cap_seqlens)

            # All images in CFG batch have identical size (N = x_seqlens[0])
            B = len(x_seqlens)
            N_vis = x_seqlens[0]
            vis_in = x_seq[:, :N_vis, :]
            vis_freqs = x_freqs[:, :N_vis]
            cap_max = cap_seq.shape[1]

            # Derive exact 2D patch grid (gh, gw) from x_size[0] = (F, H, W)
            _, img_h, img_w = x_size[0]
            gh, gw = img_h // patch_size, img_w // patch_size
            grid_shape = (gh, gw) if gh * gw == N_vis else (N_vis,)

            step_idx, branch_idx, active_idx = adapter.state.begin_forward(vis_in, grid_shape)
            adapter.state._cur_branch = branch_idx
            adapter.state._cur_active_idx = active_idx
            adapter.state._cur_suffix_len = cap_max

            # Build full-length attention mask [B, N_vis + cap_max] for K/V cache
            if all(cl == cap_max for cl in cap_seqlens):
                full_mask = None
            else:
                full_mask = torch.zeros((B, N_vis + cap_max), dtype=torch.bool, device=device)
                full_mask[:, :N_vis] = True
                for bi, cl in enumerate(cap_seqlens):
                    full_mask[bi, N_vis : N_vis + cl] = True
            adapter.state._cur_full_mask = full_mask

            if active_idx is not None:
                s_vis = active_idx.numel()
                unified = torch.cat([vis_in[:, active_idx, :], cap_seq], dim=1)
                unified_freqs = torch.cat([vis_freqs[:, active_idx], cap_freqs], dim=1)
            else:
                s_vis = N_vis
                unified = torch.cat([vis_in, cap_seq], dim=1)
                unified_freqs = torch.cat([vis_freqs, cap_freqs], dim=1)

            for layer in model.layers:
                unified = layer(unified, None, unified_freqs, adaln_input, None, None, None)

            vis_out_active = unified[:, :s_vis, :]
            vis_full = adapter.state.update_residual(branch_idx, vis_in, vis_out_active, active_idx)
            adapter.state.end_forward()

            vis_full = model.all_final_layer[f"{patch_size}-{f_patch_size}"](vis_full, c=adaln_input)
            out_list = model.unpatchify(list(vis_full.unbind(dim=0)), x_size, patch_size, f_patch_size, None)
            return (out_list,) if not return_dict else Transformer2DModelOutput(sample=out_list)

        t.forward = types.MethodType(_sparse_forward, t)
        self._installed = True
        return self


# =============================================================================
# 6. Qwen/Qwen-Image-2.1 (2026-09 Block-Causal Prefix-KV-Cached MMDiT, 40 steps)
# =============================================================================

class _Qwen21SparseAttnProcessor:
    """TurboRAS visual KV-cache processor composing orthogonally on top of Qwen-Image-2.1 prefix KV cache."""

    _attention_backend = None
    _parallel_config = None

    def __init__(self, state: CrossModelState, layer_idx: int):
        self.state = state
        self.layer_idx = layer_idx

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        attention_mask: Any = None,
        rotary_emb: Optional[torch.Tensor] = None,
        layer_cache: Any = None,
        kv_cache_mode: Optional[str] = None,
        cache_write_slice: Optional[slice] = None,
        segments: Optional[List[Tuple[int, int, bool]]] = None,
        key_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from diffusers.models.attention_dispatch import dispatch_attention_fn
        from diffusers.models.transformers.transformer_qwenimage21 import (
            _qwenimage21_prepare_qkv,
            apply_rotary_emb_qwen,
        )

        branch = self.state._cur_branch
        active_idx = self.state._cur_active_idx

        if kv_cache_mode != "cached" or layer_cache is None:
            # Step 0 prefill ("extract") or uncached dense mode: run exact native Qwen2.1 path
            query, key, value, _ = _qwenimage21_prepare_qkv(
                attn, hidden_states, rotary_emb, layer_cache, kv_cache_mode, cache_write_slice
            )
            prefix_len = self.state._cur_prefix_len
            # Seed TurboRAS visual KV cache with the target image tokens [prefix_len:]
            self.state.update_kv_cache_blhd(
                branch, self.layer_idx, key[:, prefix_len:], value[:, prefix_len:], None
            )

            if segments is None:
                out = dispatch_attention_fn(
                    query,
                    key,
                    value,
                    attn_mask=attention_mask,
                    dropout_p=0.0,
                    backend=self._attention_backend,
                    parallel_config=self._parallel_config,
                )
            else:
                seg_prefix_len = segments[-1][1] if segments else 0
                outputs = []
                for start, end, is_text in segments:
                    seg_mask = None
                    if is_text:
                        seg_len = end - start
                        seg_mask = torch.cat(
                            [
                                torch.ones(seg_len, start, dtype=torch.bool, device=query.device),
                                torch.tril(torch.ones(seg_len, seg_len, dtype=torch.bool, device=query.device)),
                            ],
                            dim=1,
                        )[None, None]
                    if key_valid is not None:
                        seg_key_valid = key_valid[:, None, None, :end]
                        seg_mask = seg_key_valid if seg_mask is None else (seg_mask & seg_key_valid)
                    outputs.append(
                        dispatch_attention_fn(
                            query[:, start:end],
                            key[:, :end],
                            value[:, :end],
                            attn_mask=seg_mask,
                            dropout_p=0.0,
                            backend=None,
                            parallel_config=self._parallel_config,
                        )
                    )
                outputs.append(
                    dispatch_attention_fn(
                        query[:, seg_prefix_len:],
                        key,
                        value,
                        attn_mask=None if key_valid is None else key_valid[:, None, None, :],
                        dropout_p=0.0,
                        backend=None,
                        parallel_config=self._parallel_config,
                    )
                )
                out = torch.cat(outputs, dim=1)
        else:
            # Decode steps ("cached"): hidden_states contains ONLY active target visual tokens [B, S, D]
            query = attn.to_q(hidden_states)
            key = attn.to_k(hidden_states)
            value = attn.to_v(hidden_states)

            head_dim = attn.inner_dim // attn.heads
            query = query.unflatten(-1, (-1, head_dim))
            key = key.unflatten(-1, (-1, head_dim))
            value = value.unflatten(-1, (-1, head_dim))

            query = attn.norm_q(query).to(value.dtype)
            key = attn.norm_k(key).to(value.dtype)

            if rotary_emb is not None:
                query = apply_rotary_emb_qwen(query, rotary_emb, use_real=False)
                key = apply_rotary_emb_qwen(key, rotary_emb, use_real=False)

            k_vis, v_vis = self.state.update_kv_cache_blhd(
                branch, self.layer_idx, key, value, active_idx
            )
            cached_k, cached_v = layer_cache.get()
            k_full = torch.cat([cached_k, k_vis], dim=1)
            v_full = torch.cat([cached_v, v_vis], dim=1)

            out = dispatch_attention_fn(
                query,
                k_full,
                v_full,
                attn_mask=attention_mask,
                dropout_p=0.0,
                backend=self._attention_backend,
                parallel_config=self._parallel_config,
            )

        out = out.flatten(2, 3).type_as(query)
        out = attn.to_out[0](out)
        return attn.to_out[1](out)


class QwenImage21Adapter(BaseCrossAdapter):
    """TurboRAS adapter for Qwen/Qwen-Image-2.1 (2026-09 Block-Causal Prefix-KV-Cached MMDiT)."""

    def __init__(self, pipe: Any, cfg: CrossAlgoConfig, calls_per_step: int = 1):
        super().__init__(pipe, cfg, calls_per_step=calls_per_step)
        self._static_decode_meta: Dict[int, Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], int]] = {}

    def reset(self) -> None:
        super().reset()
        self._static_decode_meta.clear()

    def install(self) -> "QwenImage21Adapter":
        t = self.transformer
        for i, blk in enumerate(t.transformer_blocks):
            self._orig_processors[f"transformer_blocks.{i}.attn"] = blk.attn.processor
            blk.attn.set_processor(_Qwen21SparseAttnProcessor(self.state, i))

        adapter = self

        def _sparse_forward(
            model,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            timestep: torch.Tensor,
            img_shapes: List[List[Tuple[int, int, int]]],
            img_mask: torch.Tensor,
            encoder_hidden_states_mask: Optional[torch.Tensor] = None,
            attention_kwargs: Optional[Dict[str, Any]] = None,
            kv_cache: Any = None,
            kv_cache_mode: Optional[str] = None,
            return_dict: bool = True,
        ):
            import math
            from diffusers.models.transformers.transformer_qwenimage21 import (
                _IMG_TOKENS_PER_SLOT,
                _qwenimage21_prefix_segments,
            )

            batch_size = hidden_states.shape[0]
            target_tokens = math.prod(img_shapes[0][-1])
            _, gh, gw = img_shapes[0][-1]
            grid_shape = (gh, gw) if gh * gw == target_tokens else (target_tokens,)

            # Fast path on cached T2I steps: skip txt_in / pos_embed / repeat_interleave completely
            use_fast_cached = (
                kv_cache_mode == "cached"
                and hidden_states.shape[1] == target_tokens
                and adapter.cfg.cache_cross_kv
            )

            img_emb = model.img_in(hidden_states)
            timestep_in = timestep.to(img_emb.dtype)
            if model.config.causal_condition:
                timestep_in = torch.cat([timestep_in, timestep_in.new_zeros(1)], dim=0)
            temb = model.time_text_embed(timestep_in, img_emb)
            modulation = model.modulation(temb)

            if use_fast_cached:
                vis_in = img_emb
                step_idx, branch_idx, active_idx = adapter.state.begin_forward(vis_in, grid_shape)
                rotary_vis, mod_mask_vis, attention_mask, prefix_len = adapter._static_decode_meta[branch_idx]
                adapter.state._cur_branch = branch_idx
                adapter.state._cur_active_idx = active_idx
                adapter.state._cur_prefix_len = prefix_len

                if active_idx is not None:
                    h = vis_in[:, active_idx, :]
                    rope_act = rotary_vis[active_idx]
                    mod_mask_act = mod_mask_vis[active_idx]
                else:
                    h = vis_in
                    rope_act = rotary_vis
                    mod_mask_act = mod_mask_vis

                for index_block, block in enumerate(model.transformer_blocks):
                    layer_cache = kv_cache.get_layer(index_block) if kv_cache is not None else None
                    h = block(
                        hidden_states=h,
                        modulation=modulation,
                        rotary_emb=rope_act,
                        attention_mask=attention_mask,
                        target_token_mask=mod_mask_act,
                        layer_cache=layer_cache,
                        kv_cache_mode="cached",
                        cache_write_slice=None,
                        segments=None,
                        key_valid=None,
                    )

                vis_full = adapter.state.update_residual(branch_idx, vis_in, h, active_idx)
                adapter.state.end_forward()

                out_norm = model.norm_out(vis_full, temb, mod_mask_vis)
                output = model.proj_out(out_norm)
                return (output,) if not return_dict else Transformer2DModelOutput(sample=output)

            # Standard prefill ("extract") or non-cached path
            enc_emb = model.txt_in(encoder_hidden_states)
            repeats = torch.where(img_mask, _IMG_TOKENS_PER_SLOT, 1)[0]
            image_pad_mask = torch.repeat_interleave(img_mask[0], repeats)

            joint_hidden_states = torch.cat(
                [
                    enc_emb,
                    enc_emb.new_zeros(batch_size, target_tokens // 4, enc_emb.shape[2]),
                ],
                dim=1,
            )
            joint_hidden_states = joint_hidden_states.repeat_interleave(repeats, dim=1)
            joint_hidden_states[:, image_pad_mask] = img_emb

            rotary_emb = model.pos_embed(img_shapes[0], image_pad_mask, device=img_emb.device)
            image_ids, target_token_mask = model.build_token_metadata(image_pad_mask, img_shapes[0])
            modulation_mask = target_token_mask if model.config.causal_condition else None

            joint_key_valid = None
            if encoder_hidden_states_mask is not None:
                joint_key_valid = torch.ones(
                    batch_size, image_pad_mask.shape[0], dtype=torch.bool, device=img_emb.device
                )
                text_positions = (~image_pad_mask).nonzero(as_tuple=True)[0]
                vlm_text_positions = ~img_mask[0][: encoder_hidden_states_mask.shape[1]]
                joint_key_valid[:, text_positions] = encoder_hidden_states_mask.bool()[:, vlm_text_positions]

            prefix_len = int((~target_token_mask).sum())
            vis_in = joint_hidden_states[:, prefix_len:, :]

            step_idx, branch_idx, active_idx = adapter.state.begin_forward(vis_in, grid_shape)
            adapter.state._cur_branch = branch_idx
            adapter.state._cur_active_idx = None if kv_cache_mode != "cached" else active_idx
            adapter.state._cur_prefix_len = prefix_len

            if kv_cache_mode == "extract":
                # Save static decode metadata for steps 1..N-1
                rotary_vis = rotary_emb[prefix_len:].contiguous()
                mod_mask_vis = modulation_mask[prefix_len:].contiguous() if modulation_mask is not None else None
                decode_mask = None if joint_key_valid is None else joint_key_valid[:, None, None, :].contiguous()
                adapter._static_decode_meta[branch_idx] = (rotary_vis, mod_mask_vis, decode_mask, prefix_len)

            if kv_cache_mode == "cached":
                rotary_vis = rotary_emb[prefix_len:]
                mod_mask_vis = modulation_mask[prefix_len:] if modulation_mask is not None else None
                attention_mask = None if joint_key_valid is None else joint_key_valid[:, None, None, :]
                h = vis_in[:, active_idx, :] if active_idx is not None else vis_in
                rope_act = rotary_vis[active_idx] if active_idx is not None else rotary_vis
                mod_mask_act = (
                    mod_mask_vis[active_idx] if (active_idx is not None and mod_mask_vis is not None) else mod_mask_vis
                )
                for index_block, block in enumerate(model.transformer_blocks):
                    layer_cache = kv_cache.get_layer(index_block) if kv_cache is not None else None
                    h = block(
                        hidden_states=h,
                        modulation=modulation,
                        rotary_emb=rope_act,
                        attention_mask=attention_mask,
                        target_token_mask=mod_mask_act,
                        layer_cache=layer_cache,
                        kv_cache_mode="cached",
                        cache_write_slice=None,
                        segments=None,
                        key_valid=None,
                    )
                vis_full = adapter.state.update_residual(branch_idx, vis_in, h, active_idx)
                adapter.state.end_forward()
                out_norm = model.norm_out(vis_full, temb, mod_mask_vis)
                output = model.proj_out(out_norm)
            else:
                block_segments = _qwenimage21_prefix_segments(image_ids, prefix_len)
                cache_write_slice = slice(0, prefix_len) if kv_cache_mode == "extract" else None
                h = joint_hidden_states
                for index_block, block in enumerate(model.transformer_blocks):
                    layer_cache = kv_cache.get_layer(index_block) if kv_cache is not None else None
                    h = block(
                        hidden_states=h,
                        modulation=modulation,
                        rotary_emb=rotary_emb,
                        attention_mask=None,
                        target_token_mask=modulation_mask,
                        layer_cache=layer_cache,
                        kv_cache_mode=kv_cache_mode,
                        cache_write_slice=cache_write_slice,
                        segments=block_segments,
                        key_valid=joint_key_valid,
                    )
                adapter.state.update_residual(branch_idx, vis_in, h[:, prefix_len:, :], None)
                adapter.state.end_forward()
                h = model.norm_out(h, temb, modulation_mask)
                output = model.proj_out(h)

            return (output,) if not return_dict else Transformer2DModelOutput(sample=output)

        t.forward = types.MethodType(_sparse_forward, t)
        self._installed = True
        return self


# =============================================================================
# 7. baidu/ERNIE-Image (2026-04 Shared-AdaLN Single-Stream DiT + 3D RoPE, 50 steps)
# =============================================================================

class _ErnieSparseAttnProcessor:
    _attention_backend = None
    _parallel_config = None

    def __init__(self, state: CrossModelState, layer_idx: int):
        self.state = state
        self.layer_idx = layer_idx

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cis: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from diffusers.models.attention_dispatch import dispatch_attention_fn

        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        if freqs_cis is not None:
            rot_dim = freqs_cis.shape[-1]
            cos_ = torch.cos(freqs_cis).to(query.dtype)
            sin_ = torch.sin(freqs_cis).to(query.dtype)

            def _rot(x_in: torch.Tensor) -> torch.Tensor:
                x, x_pass = x_in[..., :rot_dim], x_in[..., rot_dim:]
                x1, x2 = x.chunk(2, dim=-1)
                x_rotated = torch.cat((-x2, x1), dim=-1)
                return torch.cat((x * cos_ + x_rotated * sin_, x_pass), dim=-1)

            query = _rot(query)
            key = _rot(key)

        dtype = query.dtype
        query, key = query.to(dtype), key.to(dtype)

        # ERNIE-Image order: [visual tokens FIRST, text tokens SECOND] -> suffix_len = Tmax
        k_full, v_full = self.state.update_kv_cache_blhd(
            self.state._cur_branch,
            self.layer_idx,
            key,
            value,
            self.state._cur_active_idx,
            suffix_len=self.state._cur_suffix_len,
        )

        if attention_mask is not None and attention_mask.ndim == 2:
            attention_mask = attention_mask[:, None, None, :]

        out = dispatch_attention_fn(
            query,
            k_full,
            v_full,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        out = out.flatten(2, 3).to(dtype)
        return attn.to_out[0](out)


class ErnieImageAdapter(BaseCrossAdapter):
    """TurboRAS adapter for baidu/ERNIE-Image (2026-04 Shared-AdaLN Single-Stream DiT)."""

    def __init__(self, pipe: Any, cfg: CrossAlgoConfig):
        # ErnieImagePipeline batches CFG into B=2 inside a single transformer call
        super().__init__(pipe, cfg, calls_per_step=1)
        self._static_cache: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = None

    def reset(self) -> None:
        super().reset()
        self._static_cache = None

    def install(self) -> "ErnieImageAdapter":
        t = self.transformer
        for i, layer in enumerate(t.layers):
            self._orig_processors[f"layers.{i}.self_attention"] = layer.self_attention.processor
            layer.self_attention.set_processor(_ErnieSparseAttnProcessor(self.state, i))

        adapter = self

        def _sparse_forward(
            model,
            hidden_states: torch.Tensor,
            timestep: torch.Tensor,
            text_bth: torch.Tensor,
            text_lens: torch.Tensor,
            return_dict: bool = True,
        ):
            from diffusers.models.transformers.transformer_ernie_image import ErnieImageTransformer2DModelOutput

            device, dtype = hidden_states.device, hidden_states.dtype
            B, C, H, W = hidden_states.shape
            p, Hp, Wp = model.patch_size, H // model.patch_size, W // model.patch_size
            N_img = Hp * Wp

            img_sbh = model.x_embedder(hidden_states).transpose(0, 1).contiguous()
            vis_in = img_sbh.transpose(0, 1).contiguous()  # [B, N_img, D]

            # Cache static text projection + 3D RoPE + attention mask across all 50 steps
            if adapter.cfg.cache_cross_kv and adapter._static_cache is not None:
                text_sbh, rotary_pos_emb, attention_mask, Tmax = adapter._static_cache
            else:
                tb = model.text_proj(text_bth) if (model.text_proj is not None and text_bth.numel() > 0) else text_bth
                Tmax = tb.shape[1]
                text_sbh = tb.transpose(0, 1).contiguous()

                text_ids = (
                    torch.cat(
                        [
                            torch.arange(Tmax, device=device, dtype=torch.float32).view(1, Tmax, 1).expand(B, -1, -1),
                            torch.zeros((B, Tmax, 2), device=device),
                        ],
                        dim=-1,
                    )
                    if Tmax > 0
                    else torch.zeros((B, 0, 3), device=device)
                )
                grid_yx = torch.stack(
                    torch.meshgrid(
                        torch.arange(Hp, device=device, dtype=torch.float32),
                        torch.arange(Wp, device=device, dtype=torch.float32),
                        indexing="ij",
                    ),
                    dim=-1,
                ).reshape(-1, 2)
                image_ids = torch.cat(
                    [text_lens.float().view(B, 1, 1).expand(-1, N_img, -1), grid_yx.view(1, N_img, 2).expand(B, -1, -1)],
                    dim=-1,
                )
                rotary_pos_emb = model.pos_embed(torch.cat([image_ids, text_ids], dim=1))

                valid_text = (
                    torch.arange(Tmax, device=device).view(1, Tmax) < text_lens.view(B, 1)
                    if Tmax > 0
                    else torch.zeros((B, 0), device=device, dtype=torch.bool)
                )
                attention_mask = torch.cat(
                    [torch.ones((B, N_img), device=device, dtype=torch.bool), valid_text], dim=1
                )[:, None, None, :]

                if adapter.cfg.cache_cross_kv:
                    adapter._static_cache = (text_sbh, rotary_pos_emb, attention_mask, Tmax)

            step_idx, branch_idx, active_idx = adapter.state.begin_forward(vis_in, (Hp, Wp))
            adapter.state._cur_branch = branch_idx
            adapter.state._cur_active_idx = active_idx
            adapter.state._cur_suffix_len = Tmax

            if active_idx is not None:
                s_img = active_idx.numel()
                x = torch.cat([img_sbh[active_idx], text_sbh], dim=0)
                rope_act = torch.cat([rotary_pos_emb[:, active_idx], rotary_pos_emb[:, N_img:]], dim=1)
            else:
                s_img = N_img
                x = torch.cat([img_sbh, text_sbh], dim=0)
                rope_act = rotary_pos_emb
            S_act = x.shape[0]

            sample = model.time_proj(timestep).to(dtype=dtype)
            c = model.time_embedding(sample)
            temb = [
                t_mod.unsqueeze(0).expand(S_act, -1, -1).contiguous()
                for t_mod in model.adaLN_modulation(c).chunk(6, dim=-1)
            ]

            for layer in model.layers:
                x = layer(x, rope_act, temb, attention_mask)

            vis_out_active = x[:s_img].transpose(0, 1)  # [B, s_img, D]
            vis_full = adapter.state.update_residual(branch_idx, vis_in, vis_out_active, active_idx)
            adapter.state.end_forward()

            vis_full_sbh = vis_full.transpose(0, 1).contiguous()
            x_out = model.final_norm(vis_full_sbh, c).type_as(vis_full_sbh)
            patches = model.final_linear(x_out).transpose(0, 1).contiguous()
            output = (
                patches.view(B, Hp, Wp, p, p, model.out_channels)
                .permute(0, 5, 1, 3, 2, 4)
                .contiguous()
                .view(B, model.out_channels, H, W)
            )
            return ErnieImageTransformer2DModelOutput(sample=output) if return_dict else (output,)

        t.forward = types.MethodType(_sparse_forward, t)
        self._installed = True
        return self


# =============================================================================
# 8. kandinskylab/Kandinsky-6.0-Lite-5s (2026-09 3D Video DiT + 3D RoPE, 50 steps)
# =============================================================================

class _Kandinsky6SparseSelfAttnProcessor:
    _attention_backend = None
    _parallel_config = None

    def __init__(self, state: CrossModelState, layer_idx: int):
        self.state = state
        self.layer_idx = layer_idx

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        rotary_emb: Optional[torch.Tensor] = None,
        rotary_emb_kv: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from diffusers.models.attention_dispatch import dispatch_attention_fn
        from diffusers.models.transformers.transformer_kandinsky6 import apply_rotary

        query = attn.to_query(hidden_states)
        key = attn.to_key(hidden_states)
        value = attn.to_value(hidden_states)

        query = query.reshape(*query.shape[:-1], attn.num_heads, -1)
        key = key.reshape(*key.shape[:-1], attn.num_heads, -1)
        value = value.reshape(*value.shape[:-1], attn.num_heads, -1)
        query = attn.query_norm(query)
        key = attn.key_norm(key)

        if rotary_emb is not None:
            query = apply_rotary(query, rotary_emb).to(dtype=query.dtype)
        if rotary_emb_kv is not None:
            key = apply_rotary(key, rotary_emb_kv).to(dtype=key.dtype)

        k_full, v_full = self.state.update_kv_cache_blhd(
            self.state._cur_branch,
            self.layer_idx,
            key,
            value,
            self.state._cur_active_idx,
        )

        output = dispatch_attention_fn(
            query,
            k_full,
            v_full,
            attn_mask=attn_mask,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        return attn.out_layer(output.flatten(-2, -1))


class Kandinsky6Adapter(BaseCrossAdapter):
    """TurboRAS adapter for kandinskylab/Kandinsky-6.0-Lite-5s-Diffusers (2026-09 3D Video DiT)."""

    def __init__(self, pipe: Any, cfg: CrossAlgoConfig, calls_per_step: int = 2):
        # Kandinsky6TI2VAPipeline calls transformer sequentially for cond then uncond
        super().__init__(pipe, cfg, calls_per_step=calls_per_step)
        self._cached_vis_rope: Optional[Tuple[Tuple[int, int, int], torch.Tensor]] = None

    def reset(self) -> None:
        super().reset()
        self._cached_vis_rope = None

    def install(self) -> "Kandinsky6Adapter":
        t = self.transformer
        for i, blk in enumerate(t.visual_transformer_blocks):
            self._orig_processors[f"visual_transformer_blocks.{i}.video_dec_block.self_attention"] = (
                blk.video_dec_block.self_attention.processor
            )
            blk.video_dec_block.self_attention.set_processor(_Kandinsky6SparseSelfAttnProcessor(self.state, i))

        adapter = self

        def _sparse_forward(
            model,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            pooled_projections: torch.Tensor,
            timestep: torch.Tensor,
            audio_hidden_states: Optional[torch.Tensor] = None,
            visual_rope_pos: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
            encoder_attention_mask: Optional[torch.Tensor] = None,
            visual_token_type_ids: Optional[torch.Tensor] = None,
            return_dict: bool = True,
        ):
            from diffusers.models.transformers.transformer_kandinsky6 import Kandinsky6TransformerOutput

            device = hidden_states.device

            # 1. Text branch (skip unused audio text branch when audio_hidden_states is None!)
            text_pos = torch.arange(encoder_hidden_states.shape[1], device=device)
            video_text_rope = model.video_text_rope_embeddings(text_pos)
            video_text_embed = model.video_text_embeddings(encoder_hidden_states)
            video_temb = model.video_time_embeddings(timestep) + model.video_pooled_text_embeddings(pooled_projections)
            for block in model.video_text_transformer_blocks:
                video_text_embed = block(video_text_embed, video_temb, video_text_rope, encoder_attention_mask)

            audio_text_embed = audio_temb = audio_embed = audio_rope = None
            if audio_hidden_states is not None:
                audio_text_rope = model.audio_text_rope_embeddings(text_pos)
                audio_text_embed = model.audio_text_embeddings(encoder_hidden_states)
                audio_temb = model.audio_time_embeddings(timestep) + model.audio_pooled_text_embeddings(pooled_projections)
                for block in model.audio_text_transformer_blocks:
                    audio_text_embed = block(audio_text_embed, audio_temb, audio_text_rope, encoder_attention_mask)
                audio_embed = model.audio_embeddings(audio_hidden_states)
                audio_rope = model.audio_rope_embeddings(torch.arange(audio_hidden_states.shape[1], device=device))

            # 2. Patchify video latents and 3D RoPE
            visual_embed = model.visual_embeddings(hidden_states)
            if visual_token_type_ids is not None:
                token_types = model.visual_token_type_embeddings(visual_token_type_ids)
                visual_embed = visual_embed + token_types[:, :, None, None, :]
            visual_shape = tuple(visual_embed.shape[1:4])  # (T, H, W)
            if visual_rope_pos is None and adapter._cached_vis_rope is not None and adapter._cached_vis_rope[0] == visual_shape:
                visual_rope = adapter._cached_vis_rope[1]
            else:
                rpos = visual_rope_pos if visual_rope_pos is not None else tuple(
                    torch.arange(size, device=device) for size in visual_shape
                )
                visual_rope = model.visual_rope_embeddings(rpos, model.scale_factor).flatten(0, 2)
                if visual_rope_pos is None:
                    adapter._cached_vis_rope = (visual_shape, visual_rope)

            vis_in = visual_embed.flatten(1, 3)  # [B, T*H*W, D]

            # 3. TurboRAS 3D video token slicing
            step_idx, branch_idx, active_idx = adapter.state.begin_forward(vis_in, visual_shape)
            adapter.state._cur_branch = branch_idx
            adapter.state._cur_active_idx = active_idx

            if active_idx is not None:
                h = vis_in[:, active_idx, :]
                rope_act = visual_rope[active_idx]
            else:
                h = vis_in
                rope_act = visual_rope

            for block in model.visual_transformer_blocks:
                h, audio_embed = block(
                    h,
                    audio_embed,
                    video_text_embed,
                    audio_text_embed,
                    (video_temb, audio_temb),
                    rope_act,
                    audio_rope,
                    encoder_attention_mask,
                )

            vis_full = adapter.state.update_residual(branch_idx, vis_in, h, active_idx)
            adapter.state.end_forward()

            vis_full = vis_full.reshape(-1, *visual_shape, vis_full.shape[-1])
            video_out = model.out_layer(vis_full, video_temb)
            audio_out = model.audio_out_layer(audio_embed, audio_temb) if audio_embed is not None else None

            if not return_dict:
                return (video_out,) if audio_out is None else (video_out, audio_out)
            return Kandinsky6TransformerOutput(sample=video_out, audio_sample=audio_out)

        t.forward = types.MethodType(_sparse_forward, t)
        self._installed = True
        return self


# =============================================================================
# 9. MiniMaxAI/MiniMax-H3-Image (2026-11 Ultra-Large 35B Packed DiT + 6-Step PDD)
# =============================================================================

class _MiniMaxH3SparseAttnProcessor:
    _attention_backend = None
    _parallel_config = None

    def __init__(self, state: CrossModelState, layer_idx: int):
        self.state = state
        self.layer_idx = layer_idx

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from diffusers.models.attention_dispatch import dispatch_attention_fn
        from diffusers.models.transformers.transformer_minimax_h3_image import _apply_rotary_emb

        if getattr(attn, "fused_projections", False):
            query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            query = attn.to_q(hidden_states)
            key = attn.to_k(hidden_states)
            value = attn.to_v(hidden_states)

        query = query.unflatten(-1, (-1, attn.head_dim))
        key = key.unflatten(-1, (-1, attn.head_dim))
        value = value.unflatten(-1, (-1, attn.head_dim))

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        if rotary_emb is not None:
            query = _apply_rotary_emb(query, *rotary_emb)
            key = _apply_rotary_emb(key, *rotary_emb)

        k_full, v_full = self.state.update_kv_cache_blhd(
            self.state._cur_branch,
            self.layer_idx,
            key,
            value,
            self.state._cur_active_idx,
            sel_pos=self.state._cur_sel_pos,
        )

        out = dispatch_attention_fn(
            query,
            k_full,
            v_full,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        out = out.flatten(2, 3).type_as(query)
        out = attn.to_out[0](out)
        return attn.to_out[1](out)


class MiniMaxH3ImageAdapter(BaseCrossAdapter):
    """TurboRAS adapter for MiniMaxAI/MiniMax-H3-Image (2026-11 35B 50L Packed DiT + 6-Step PDD).

    Crucially, TurboRAS caches pre-head transformer residuals BEFORE MiniMax-H3's
    step-specific PDD output heads (`pdd_proj_out[pdd_step_index]`), so every step
    still evaluates its own exact PDD head over all N image tokens.
    """

    def __init__(self, pipe: Any, cfg: CrossAlgoConfig):
        # Guidance-distilled: 1 forward pass per step, fixed 6 PDD steps
        super().__init__(pipe, cfg, calls_per_step=1)
        self._static_cache: Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor, Tuple[int, ...]]] = None

    def reset(self) -> None:
        super().reset()
        self._static_cache = None

    def install(self) -> "MiniMaxH3ImageAdapter":
        t = self.transformer
        for i, blk in enumerate(t.transformer_blocks):
            self._orig_processors[f"transformer_blocks.{i}.attn"] = blk.attn.processor
            blk.attn.set_processor(_MiniMaxH3SparseAttnProcessor(self.state, i))

        adapter = self

        def _sparse_forward(
            model,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            timestep: torch.Tensor,
            timestep_indices: torch.Tensor,
            token_tags: torch.Tensor,
            position_ids: torch.Tensor,
            image_indices: torch.Tensor,
            text_indices: torch.Tensor,
            pdd_step_index: int,
            return_dict: bool = True,
        ):
            from diffusers.models.modeling_utils import get_parameter_dtype
            from diffusers.models.transformers.transformer_minimax_h3_image import MINIMAX_H3_MODALITY_NUM

            sequence_length = position_ids.shape[0]
            N_img = image_indices.shape[0]

            # Cache static 3-axis RoPE + refined text stream + 2D grid across all 6 PDD steps
            if adapter.cfg.cache_cross_kv and adapter._static_cache is not None:
                rotary_emb, text_embeds, grid_shape = adapter._static_cache
            else:
                rotary_emb = model.rope(position_ids)
                text_embeds = model.context_embedder(
                    encoder_hidden_states.to(get_parameter_dtype(model.context_embedder))
                )
                text_embeds = model.token_refiner(text_embeds)
                img_pos = position_ids[image_indices]
                gh = int(torch.unique(img_pos[:, 1]).numel())
                gw = int(torch.unique(img_pos[:, 2]).numel())
                grid_shape = (gh, gw) if gh * gw == N_img else (N_img,)
                if adapter.cfg.cache_cross_kv:
                    adapter._static_cache = (rotary_emb, text_embeds, grid_shape)

            image_embeds = model.proj_in(hidden_states.to(get_parameter_dtype(model.proj_in))).to(text_embeds.dtype)

            temb = model.time_proj(timestep)
            temb = model.time_embedder(temb.to(get_parameter_dtype(model.time_embedder)))
            adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags

            step_idx, branch_idx, active_idx = adapter.state.begin_forward(image_embeds, grid_shape)
            adapter.state._cur_branch = branch_idx
            adapter.state._cur_active_idx = active_idx

            if active_idx is None:
                h = text_embeds.new_zeros((text_embeds.shape[0], sequence_length, text_embeds.shape[-1]))
                h = h.index_copy(1, text_indices, text_embeds)
                h = h.index_copy(1, image_indices, image_embeds)
                adaln_act = adaln_indices
                rope_act = rotary_emb
                adapter.state._cur_sel_pos = None
            else:
                sel_pos = torch.cat([text_indices, image_indices[active_idx]], dim=0)
                h = torch.cat([text_embeds, image_embeds[:, active_idx, :]], dim=1)
                adaln_act = adaln_indices[sel_pos]
                rope_act = (rotary_emb[0][sel_pos], rotary_emb[1][sel_pos])
                adapter.state._cur_sel_pos = sel_pos

            for block in model.transformer_blocks:
                h = block(h, temb, adaln_act, rope_act)

            if active_idx is None:
                vis_out_active = h.index_select(1, image_indices)
            else:
                vis_out_active = h[:, text_embeds.shape[1] :, :]

            vis_full = adapter.state.update_residual(branch_idx, image_embeds, vis_out_active, active_idx)
            adapter.state.end_forward()

            # Evaluate step-specific norm_out + PDD head on ALL N_img reconstructed visual tokens
            img_t_idx = timestep_indices[image_indices]
            proj_out = model.pdd_proj_out[pdd_step_index]
            vis_normed = model.norm_out(vis_full, temb, img_t_idx).to(get_parameter_dtype(proj_out))
            output = proj_out(vis_normed)

            return (output,) if not return_dict else Transformer2DModelOutput(sample=output)

        t.forward = types.MethodType(_sparse_forward, t)
        self._installed = True
        return self


ADAPTER_REGISTRY = {
    "pixart_sigma": PixArtSigmaAdapter,
    "cogvideox_2b": CogVideoXAdapter,
    "wan22_5b": WanAdapter,
    "flux2_klein": Flux2Adapter,
    "z_image": ZImageAdapter,
    "qwen_image_21": QwenImage21Adapter,
    "ernie_image": ErnieImageAdapter,
    "kandinsky6_lite": Kandinsky6Adapter,
    "minimax_h3_image": MiniMaxH3ImageAdapter,
}
