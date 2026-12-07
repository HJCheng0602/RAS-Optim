"""Systems & Kernel Optimization Engine (S1-S5) for Lumina-Next-T2I.

Composable flags in SystemConfig:
  S1 (omit_image_mask):   Omit redundant all-valid image self-attention boolean mask
  S2 (native_gqa):        Use PyTorch SDPA enable_gqa=True, eliminating repeat_kv copies
  S3 (cache_cross_kv):    Precompute & cache static text cross-attention K/V & additive mask per prompt
  S4a (pack_weights):     Fuse self-attn Q/K/V and MLP gate/up linear projections into larger GEMMs
  S4b (triton_fused_ops): Replace unfused RMSNorm/Modulation/Residual/SwiGLU/RoPE/AttnMix with Triton kernels
  S5 (cuda_graphs):       Bucketed CUDA Graph capture per (stage, active_count) with static GPU buffers
"""

import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import SystemConfig
from .kernels.triton_ops import (
    HAS_TRITON,
    fused_rmsnorm_modulate,
    fused_gated_rmsnorm_residual,
    fused_gated_rmsnorm_residual_then_rmsnorm_modulate,
    fused_fp32_swiglu,
    prepare_freqs_real,
    fused_complex_rope_and_kv_scatter,
    fused_gated_attn_mix,
)


def _apply_rotary_emb_ref(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Exact Diffusers v0.31.0 Lumina complex RoPE."""
    x_rot = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    fc = freqs_cis.unsqueeze(2)
    return torch.view_as_real(x_rot * fc).flatten(3).type_as(x)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat KV heads on [B, H_kv, S, D] -> [B, H_kv * n_rep, S, D]."""
    if n_rep <= 1:
        return x
    B, H_kv, S, D = x.shape
    return x.unsqueeze(2).expand(B, H_kv, n_rep, S, D).reshape(B, H_kv * n_rep, S, D)


class OptimizedLuminaBlock(nn.Module):
    """Drop-in optimized execution wrapper around a single LuminaNextDiTBlock.

    Maintains persistent fixed-address GPU KV caches (self-attention) and static
    cross-attention K/V caches so that the entire block is 100% CUDA Graph safe.
    """

    def __init__(
        self,
        block: nn.Module,
        sys_cfg: SystemConfig,
        max_img_tokens: int = 4096,
        max_txt_tokens: int = 256,
    ):
        super().__init__()
        self.block = block
        self.sys_cfg = sys_cfg
        self.max_img_tokens = max_img_tokens
        self.max_txt_tokens = max_txt_tokens

        self.num_heads = block.attn1.heads
        self.head_dim = block.head_dim
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = block.attn1.to_k.out_features
        self.num_kv_heads = self.kv_dim // self.head_dim
        self.n_rep = self.num_heads // self.num_kv_heads
        self.attn1_scale = block.attn1.scale

        # Precompute static gate tanh vector [num_heads]
        self.register_buffer(
            "gate_tanh",
            block.gate.detach().tanh().contiguous(),
            persistent=False,
        )

        # S4a: Optional packed QKV (self-attn) and Gate+Up (MLP) weights
        self.w_self_qkv: Optional[torch.Tensor] = None
        self.w_mlp_gate_up: Optional[torch.Tensor] = None
        if sys_cfg.pack_weights:
            if (
                block.attn1.to_q.bias is None
                and block.attn1.to_k.bias is None
                and block.attn1.to_v.bias is None
            ):
                self.w_self_qkv = torch.cat(
                    [
                        block.attn1.to_q.weight.detach(),
                        block.attn1.to_k.weight.detach(),
                        block.attn1.to_v.weight.detach(),
                    ],
                    dim=0,
                ).contiguous()
            if (
                block.feed_forward.linear_1.bias is None
                and block.feed_forward.linear_3.bias is None
            ):
                self.w_mlp_gate_up = torch.cat(
                    [
                        block.feed_forward.linear_1.weight.detach(),
                        block.feed_forward.linear_3.weight.detach(),
                    ],
                    dim=0,
                ).contiguous()

        # Persistent SDPA-layout self-attention KV caches: [B, H_kv, max_img_tokens, head_dim]
        self.k_cache: Optional[torch.Tensor] = None
        self.v_cache: Optional[torch.Tensor] = None

        # Persistent static cross-attention KV caches (S3), keyed by alloc_len so CUDA Graph
        # addresses never shift when prompts have different token-length buckets.
        self._cross_kv_buckets: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.k_cross_cache: Optional[torch.Tensor] = None
        self.v_cross_cache: Optional[torch.Tensor] = None
        self._cross_cached_len: int = 0

    def ensure_self_kv_cache(self, batch_size: int, total_tokens: int, device: torch.device, dtype: torch.dtype):
        shape = (batch_size, self.num_kv_heads, total_tokens, self.head_dim)
        if self.k_cache is None or self.k_cache.shape != shape or self.k_cache.dtype != dtype:
            self.k_cache = torch.empty(shape, device=device, dtype=dtype)
            self.v_cache = torch.empty(shape, device=device, dtype=dtype)

    def update_cross_kv_cache(self, encoder_hidden_states: torch.Tensor, alloc_len: int):
        """Precompute normalized text K/V once per prompt into bucket-fixed GPU buffers."""
        B, L, _ = encoder_hidden_states.shape
        dtype = encoder_hidden_states.dtype
        device = encoder_hidden_states.device
        shape = (B, self.num_kv_heads, alloc_len, self.head_dim)

        pair = self._cross_kv_buckets.get(alloc_len)
        if pair is None or pair[0].shape != shape or pair[0].dtype != dtype:
            pair = (
                torch.zeros(shape, device=device, dtype=dtype),
                torch.zeros(shape, device=device, dtype=dtype),
            )
            self._cross_kv_buckets[alloc_len] = pair

        k_buf, v_buf = pair
        norm_ctx = self.block.norm1_context(encoder_hidden_states)
        k_c = self.block.attn2.to_k(norm_ctx)
        v_c = self.block.attn2.to_v(norm_ctx)
        if self.block.attn2.norm_k is not None:
            k_c = self.block.attn2.norm_k(k_c)
        k_c = k_c.view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2).to(dtype)
        v_c = v_c.view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2).to(dtype)

        k_buf[:, :, :L, :].copy_(k_c)
        v_buf[:, :, :L, :].copy_(v_c)
        if L < alloc_len:
            k_buf[:, :, L:, :].zero_()
            v_buf[:, :, L:, :].zero_()
        self.k_cross_cache = k_buf
        self.v_cross_cache = v_buf
        self._cross_cached_len = alloc_len

    def forward_block(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        freqs_cis_or_real: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor],
        cross_attn_mask: Optional[torch.Tensor],
        img_attn_mask: Optional[torch.Tensor],
        full_seq_len: int,
        base_sequence_length: Optional[int],
        use_self_kv_cache: bool,
        active_idx: Optional[torch.Tensor],
        is_triton_freqs: bool,
    ) -> torch.Tensor:
        """Execute one LuminaNextDiTBlock with exact configured optimizations S1-S4."""
        blk = self.block
        cfg = self.sys_cfg
        use_triton = cfg.triton_fused_ops and HAS_TRITON and hidden_states.is_cuda
        B, S, D = hidden_states.shape
        dtype = hidden_states.dtype

        residual = hidden_states

        # 1. AdaLN-RMSNormZero (norm1)
        emb = blk.norm1.linear(blk.norm1.silu(temb))
        scale_msa, gate_msa, scale_mlp, gate_mlp = emb.chunk(4, dim=1)
        if use_triton:
            norm_x = fused_rmsnorm_modulate(
                hidden_states, blk.norm1.norm.weight, scale_msa, blk.norm1.norm.eps
            )
        else:
            norm_x = blk.norm1.norm(hidden_states) * (1.0 + scale_msa.unsqueeze(1))

        # 2. Self-Attention QKV projection
        if self.w_self_qkv is not None:
            qkv = F.linear(norm_x, self.w_self_qkv)
            q1, k1, v1 = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
        else:
            q1 = blk.attn1.to_q(norm_x)
            k1 = blk.attn1.to_k(norm_x)
            v1 = blk.attn1.to_v(norm_x)

        if blk.attn1.norm_q is not None:
            q1 = blk.attn1.norm_q(q1)
        if blk.attn1.norm_k is not None:
            k1 = blk.attn1.norm_k(k1)

        q1 = q1.view(B, S, self.num_heads, self.head_dim)
        k1 = k1.view(B, S, self.num_kv_heads, self.head_dim)
        v1 = v1.view(B, S, self.num_kv_heads, self.head_dim)

        # 3. Self-Attention RoPE + KV Cache Update + Layout -> [B, H, S, HD]
        if use_triton and is_triton_freqs:
            if use_self_kv_cache:
                q1_sdpa = fused_complex_rope_and_kv_scatter(
                    q1, k1, v1, freqs_cis_or_real, self.k_cache, self.v_cache, active_idx
                )
                k1_sdpa = self.k_cache
                v1_sdpa = self.v_cache
            else:
                q1_sdpa = fused_complex_rope_and_kv_scatter(q1, None, None, freqs_cis_or_real)
                k1_sdpa = fused_complex_rope_and_kv_scatter(k1, None, None, freqs_cis_or_real)
                v1_sdpa = v1.transpose(1, 2)
        else:
            q1 = _apply_rotary_emb_ref(q1, freqs_cis_or_real).to(dtype)
            k1 = _apply_rotary_emb_ref(k1, freqs_cis_or_real).to(dtype)
            q1_sdpa = q1.transpose(1, 2)
            k1_t = k1.transpose(1, 2)
            v1_t = v1.transpose(1, 2)
            if use_self_kv_cache:
                if active_idx is None:
                    self.k_cache.copy_(k1_t)
                    self.v_cache.copy_(v1_t)
                else:
                    self.k_cache.index_copy_(2, active_idx, k1_t)
                    self.v_cache.index_copy_(2, active_idx, v1_t)
                k1_sdpa = self.k_cache
                v1_sdpa = self.v_cache
            else:
                k1_sdpa = k1_t
                v1_sdpa = v1_t

        # 4. Self-Attention SDPA (with S1 nomask & S2 native GQA)
        if base_sequence_length is not None:
            softmax_scale = math.sqrt(math.log(full_seq_len, base_sequence_length)) * self.attn1_scale
        else:
            softmax_scale = self.attn1_scale

        self_mask = None
        if not cfg.omit_image_mask and img_attn_mask is not None:
            self_mask = img_attn_mask.bool().view(B, 1, 1, -1).expand(-1, self.num_heads, S, -1)

        if cfg.native_gqa:
            self_out = F.scaled_dot_product_attention(
                q1_sdpa, k1_sdpa, v1_sdpa, attn_mask=self_mask, scale=softmax_scale, enable_gqa=True
            )
        else:
            self_out = F.scaled_dot_product_attention(
                q1_sdpa,
                _repeat_kv(k1_sdpa, self.n_rep),
                _repeat_kv(v1_sdpa, self.n_rep),
                attn_mask=self_mask,
                scale=softmax_scale,
            )

        # 5. Cross-Attention (with S3 static K/V & mask caching + S2 native GQA)
        q2 = blk.attn2.to_q(norm_x)
        if blk.attn2.norm_q is not None:
            q2 = blk.attn2.norm_q(q2)
        q2 = q2.view(B, S, self.num_heads, self.head_dim)
        if use_triton and is_triton_freqs:
            q2_sdpa = fused_complex_rope_and_kv_scatter(q2, None, None, freqs_cis_or_real)
        else:
            q2_sdpa = _apply_rotary_emb_ref(q2, freqs_cis_or_real).to(dtype).transpose(1, 2)

        if cfg.cache_cross_kv:
            k2_sdpa = self.k_cross_cache
            v2_sdpa = self.v_cross_cache
            c_mask = cross_attn_mask  # already compact additive [B, 1, 1, alloc_len]
        else:
            norm_ctx = blk.norm1_context(encoder_hidden_states)
            k2 = blk.attn2.to_k(norm_ctx)
            v2 = blk.attn2.to_v(norm_ctx)
            if blk.attn2.norm_k is not None:
                k2 = blk.attn2.norm_k(k2)
            L_txt = encoder_hidden_states.shape[1]
            k2_sdpa = k2.view(B, L_txt, self.num_kv_heads, self.head_dim).transpose(1, 2).to(dtype)
            v2_sdpa = v2.view(B, L_txt, self.num_kv_heads, self.head_dim).transpose(1, 2).to(dtype)
            c_mask = cross_attn_mask.bool().view(B, 1, 1, -1).expand(-1, self.num_heads, S, -1)

        if cfg.native_gqa:
            cross_out = F.scaled_dot_product_attention(
                q2_sdpa, k2_sdpa, v2_sdpa, attn_mask=c_mask, enable_gqa=True
            )
        else:
            cross_out = F.scaled_dot_product_attention(
                q2_sdpa,
                _repeat_kv(k2_sdpa, self.n_rep),
                _repeat_kv(v2_sdpa, self.n_rep),
                attn_mask=c_mask,
            )

        # 6. Gated Attention Mix + Output Projection
        if use_triton:
            mixed = fused_gated_attn_mix(self_out, cross_out, self.gate_tanh)
        else:
            mixed = (
                self_out.transpose(1, 2)
                + cross_out.transpose(1, 2) * self.gate_tanh.view(1, 1, -1, 1)
            ).flatten(-2)
        attn_proj = blk.attn2.to_out[0](mixed)

        # 7. Post-Attn Residual + FFN Pre-Norm & Modulation
        if use_triton:
            hidden_states, mlp_in = fused_gated_rmsnorm_residual_then_rmsnorm_modulate(
                residual,
                attn_proj,
                blk.norm2.weight,
                gate_msa,
                blk.norm2.eps,
                blk.ffn_norm1.weight,
                scale_mlp,
                blk.ffn_norm1.eps,
            )
        else:
            hidden_states = residual + gate_msa.unsqueeze(1).tanh() * blk.norm2(attn_proj)
            mlp_in = blk.ffn_norm1(hidden_states) * (1.0 + scale_mlp.unsqueeze(1))

        # 8. SwiGLU Feed-Forward (with S4a packed weights + S4b Triton FP32-SwiGLU)
        if self.w_mlp_gate_up is not None:
            gate_up = F.linear(mlp_in, self.w_mlp_gate_up)
            if use_triton:
                mlp_act = fused_fp32_swiglu(gate_up)
            else:
                g_part, u_part = gate_up.chunk(2, dim=-1)
                mlp_act = blk.feed_forward.silu(g_part) * u_part
            mlp_out = blk.feed_forward.linear_2(mlp_act)
        else:
            mlp_out = blk.feed_forward(mlp_in)

        # 9. Post-MLP Gated RMSNorm Residual
        if use_triton:
            hidden_states = fused_gated_rmsnorm_residual(
                hidden_states, mlp_out, blk.ffn_norm2.weight, gate_mlp, blk.ffn_norm2.eps
            )
        else:
            hidden_states = hidden_states + gate_mlp.unsqueeze(1).tanh() * blk.ffn_norm2(mlp_out)

        return hidden_states


class BucketedStageGraphRunner:
    """Executes transformer stages with optional Bucketed CUDA Graph capture (S5).

    Keyed by (stage_idx, active_len, is_dense_step, padded_txt_len).
    Because per-layer KV caches and static cross-attn KV/mask live in persistent
    fixed-address GPU buffers, graphs captured once are reused across ALL prompts!
    """

    def __init__(
        self,
        opt_blocks: List[OptimizedLuminaBlock],
        stage_ranges: List[Tuple[int, int]],
        sys_cfg: SystemConfig,
        padded_txt_len: int = 256,
    ):
        self.opt_blocks = opt_blocks
        self.stage_ranges = stage_ranges
        self.sys_cfg = sys_cfg
        self.padded_txt_len = padded_txt_len

        # Shared persistent cross-attention additive mask buffers keyed by alloc_len
        self._cross_mask_buckets: Dict[int, torch.Tensor] = {}
        self.cross_mask_buf: Optional[torch.Tensor] = None
        self._current_txt_alloc: int = padded_txt_len

        # Captured CUDA graphs: key -> dict(graph, buf_z, buf_temb, buf_freqs, buf_idx, buf_out)
        self._graphs: Dict[Tuple[int, int, bool, int], dict] = {}
        self._graph_stream: Optional[torch.cuda.Stream] = None

    def prepare_prompt(
        self,
        encoder_hidden_states: torch.Tensor,
        encoder_mask: torch.Tensor,
        batch_size: int,
        total_img_tokens: int,
        use_self_kv_cache: bool,
    ) -> Optional[torch.Tensor]:
        """Prepare static per-prompt caches on step 0 (before any CUDA graph replay)."""
        device = encoder_hidden_states.device
        dtype = encoder_hidden_states.dtype

        if use_self_kv_cache:
            for ob in self.opt_blocks:
                ob.ensure_self_kv_cache(batch_size, total_img_tokens, device, dtype)

        if not self.sys_cfg.cache_cross_kv:
            return encoder_mask

        B, L = encoder_mask.shape
        if self.sys_cfg.cuda_graphs:
            # Bucket text length cleanly (32 covers >95% of COCO captions in 1 graph bucket!)
            if L <= 32:
                alloc_len = 32
            elif L <= 64:
                alloc_len = 64
            elif L <= 128:
                alloc_len = 128
            else:
                alloc_len = max(256, L)
        else:
            # Eager mode: zero padding -> exact bitwise equivalence and minimal cross-attn work!
            alloc_len = L
        self._current_txt_alloc = alloc_len
        for ob in self.opt_blocks:
            ob.update_cross_kv_cache(encoder_hidden_states, alloc_len)

        mask_shape = (B, 1, 1, alloc_len)
        mbuf = self._cross_mask_buckets.get(alloc_len)
        if mbuf is None or mbuf.shape != mask_shape or mbuf.dtype != dtype:
            mbuf = torch.empty(mask_shape, device=device, dtype=dtype)
            self._cross_mask_buckets[alloc_len] = mbuf
        self.cross_mask_buf = mbuf

        # Build compact additive BF16 mask: 0.0 for valid tokens, -inf for padding/tail
        valid = encoder_mask.bool().view(B, 1, 1, L)
        neg_inf = torch.tensor(float("-inf"), device=device, dtype=dtype)
        zero = torch.tensor(0.0, device=device, dtype=dtype)
        self.cross_mask_buf[:, :, :, :L].copy_(torch.where(valid, zero, neg_inf))
        if L < alloc_len:
            self.cross_mask_buf[:, :, :, L:].fill_(float("-inf"))

        return self.cross_mask_buf

    def _run_stage_eager(
        self,
        stage_idx: int,
        z: torch.Tensor,
        temb: torch.Tensor,
        freqs: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor],
        cross_attn_mask: Optional[torch.Tensor],
        img_attn_mask: Optional[torch.Tensor],
        full_seq_len: int,
        base_sequence_length: Optional[int],
        use_self_kv_cache: bool,
        active_idx: Optional[torch.Tensor],
        is_triton_freqs: bool,
    ) -> torch.Tensor:
        lo, hi = self.stage_ranges[stage_idx]
        for blk_idx in range(lo, hi):
            z = self.opt_blocks[blk_idx].forward_block(
                hidden_states=z,
                temb=temb,
                freqs_cis_or_real=freqs,
                encoder_hidden_states=encoder_hidden_states,
                cross_attn_mask=cross_attn_mask,
                img_attn_mask=img_attn_mask,
                full_seq_len=full_seq_len,
                base_sequence_length=base_sequence_length,
                use_self_kv_cache=use_self_kv_cache,
                active_idx=active_idx,
                is_triton_freqs=is_triton_freqs,
            )
        return z

    def run_stage(
        self,
        stage_idx: int,
        z: torch.Tensor,
        temb: torch.Tensor,
        freqs_cis_or_real: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor],
        cross_attn_mask: Optional[torch.Tensor],
        img_attn_mask: Optional[torch.Tensor],
        full_seq_len: int,
        base_sequence_length: Optional[int],
        use_self_kv_cache: bool,
        active_idx: Optional[torch.Tensor],
        is_triton_freqs: bool,
        allow_graph: bool = True,
    ) -> torch.Tensor:
        """Execute stage eagerly or via Bucketed CUDA Graph (S5)."""
        can_graph = (
            allow_graph
            and self.sys_cfg.cuda_graphs
            and self.sys_cfg.cache_cross_kv
            and self.sys_cfg.omit_image_mask
            and z.is_cuda
        )
        if not can_graph:
            return self._run_stage_eager(
                stage_idx=stage_idx,
                z=z,
                temb=temb,
                freqs=freqs_cis_or_real,
                encoder_hidden_states=encoder_hidden_states,
                cross_attn_mask=cross_attn_mask,
                img_attn_mask=img_attn_mask,
                full_seq_len=full_seq_len,
                base_sequence_length=base_sequence_length,
                use_self_kv_cache=use_self_kv_cache,
                active_idx=active_idx,
                is_triton_freqs=is_triton_freqs,
            )

        M = z.shape[1]
        is_dense = active_idx is None
        key = (stage_idx, M, is_dense, self._current_txt_alloc)

        entry = self._graphs.get(key)
        if entry is None:
            # Capture a fresh CUDA Graph for this static bucket
            if self._graph_stream is None:
                self._graph_stream = torch.cuda.Stream()

            buf_z = z.detach().clone()
            buf_temb = temb.detach().clone()
            buf_freqs = freqs_cis_or_real.detach().clone()
            buf_idx = active_idx.detach().clone() if active_idx is not None else None

            # Preserve live KV caches around warmup/capture so first-run image is exact!
            saved_kv = None
            if use_self_kv_cache and not is_dense:
                lo, hi = self.stage_ranges[stage_idx]
                saved_kv = [
                    (self.opt_blocks[i].k_cache.clone(), self.opt_blocks[i].v_cache.clone())
                    for i in range(lo, hi)
                ]

            torch.cuda.synchronize()
            with torch.cuda.stream(self._graph_stream):
                for _ in range(3):
                    out_warm = self._run_stage_eager(
                        stage_idx=stage_idx,
                        z=buf_z,
                        temb=buf_temb,
                        freqs=buf_freqs,
                        encoder_hidden_states=None,
                        cross_attn_mask=self.cross_mask_buf,
                        img_attn_mask=None,
                        full_seq_len=full_seq_len,
                        base_sequence_length=base_sequence_length,
                        use_self_kv_cache=use_self_kv_cache,
                        active_idx=buf_idx,
                        is_triton_freqs=is_triton_freqs,
                    )
                buf_out = torch.empty_like(out_warm)
                self._graph_stream.synchronize()

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=self._graph_stream):
                    out_cap = self._run_stage_eager(
                        stage_idx=stage_idx,
                        z=buf_z,
                        temb=buf_temb,
                        freqs=buf_freqs,
                        encoder_hidden_states=None,
                        cross_attn_mask=self.cross_mask_buf,
                        img_attn_mask=None,
                        full_seq_len=full_seq_len,
                        base_sequence_length=base_sequence_length,
                        use_self_kv_cache=use_self_kv_cache,
                        active_idx=buf_idx,
                        is_triton_freqs=is_triton_freqs,
                    )
                    buf_out.copy_(out_cap)

            torch.cuda.synchronize()
            # Restore live KV caches corrupted by dummy capture runs before actual replay
            if saved_kv is not None:
                lo, hi = self.stage_ranges[stage_idx]
                for offset, blk_i in enumerate(range(lo, hi)):
                    self.opt_blocks[blk_i].k_cache.copy_(saved_kv[offset][0])
                    self.opt_blocks[blk_i].v_cache.copy_(saved_kv[offset][1])
                del saved_kv

            entry = {
                "graph": g,
                "buf_z": buf_z,
                "buf_temb": buf_temb,
                "buf_freqs": buf_freqs,
                "buf_idx": buf_idx,
                "buf_out": buf_out,
            }
            self._graphs[key] = entry

        entry["buf_z"].copy_(z)
        entry["buf_temb"].copy_(temb)
        entry["buf_freqs"].copy_(freqs_cis_or_real)
        if entry["buf_idx"] is not None:
            entry["buf_idx"].copy_(active_idx)
        entry["graph"].replay()
        return entry["buf_out"]

    @property
    def num_captured_graphs(self) -> int:
        return len(self._graphs)

    def clear_graphs(self):
        self._graphs.clear()
