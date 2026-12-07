"""Custom Triton fused kernels for Lumina-Next-T2I DiT acceleration.

Targets the exact GPU bottlenecks identified in B300/H200 traces:
  1. fused_rmsnorm_modulate: RMSNorm(x, w, eps) * (1 + scale)  [replaces ~10 kernels]
  2. fused_gated_rmsnorm_residual_then_rmsnorm_modulate:
       h = residual + tanh(gate) * RMSNorm(y, w1, eps)
       mlp_in = RMSNorm(h, w2, eps) * (1 + scale_mlp)           [replaces ~22 kernels & 3 HBM passes]
  3. fused_gated_rmsnorm_residual:
       out = residual + tanh(gate) * RMSNorm(y, w, eps)         [replaces ~12 kernels]
  4. fused_fp32_swiglu:
       out = silu(gate.float()).to(dtype) * up                  [replaces 4 kernels + FP32 HBM write]
  5. fused_complex_rope_and_kv_scatter:
       Applies Lumina complex RoPE to Q (outputting SDPA-contiguous [B, Hq, M, D]) and
       K (writing directly into SDPA-contiguous k_cache/v_cache [B, Hkv, N, D] via idx).
       Eliminates complex view overhead, explicit transposes, and scatter copies.
  6. fused_gated_attn_mix:
       out[b, s, h*d] = self_out[b, h, s, d] + gate_tanh[h] * cross_out[b, h, s, d]
       Fuses dual transpose + gated residual add into one contiguous [B, S, H*D] write.

All kernels avoid host-device syncs and dynamic memory layouts so they are 100% CUDA Graph safe.
"""

from typing import Optional, Tuple
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _rmsnorm_modulate_kernel(
        X_ptr,
        W_ptr,
        S_ptr,
        OUT_ptr,
        stride_x_row,
        stride_s_b,
        stride_o_row,
        seq_len,
        D: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
    ):
        row = tl.program_id(0)
        b = row // seq_len
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D

        x = tl.load(X_ptr + row * stride_x_row + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / D
        inv_rms = tl.rsqrt(var + eps)
        y = x * inv_rms

        if HAS_WEIGHT:
            w = tl.load(W_ptr + offs, mask=mask, other=1.0).to(tl.float32)
            y = y * w

        scale = tl.load(S_ptr + b * stride_s_b + offs, mask=mask, other=0.0).to(tl.float32)
        y = y * (1.0 + scale)
        tl.store(OUT_ptr + row * stride_o_row + offs, y.to(OUT_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _gated_rmsnorm_residual_kernel(
        RES_ptr,
        Y_ptr,
        W_ptr,
        GATE_ptr,
        OUT_ptr,
        stride_res_row,
        stride_y_row,
        stride_g_b,
        stride_o_row,
        seq_len,
        D: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
    ):
        row = tl.program_id(0)
        b = row // seq_len
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D

        y = tl.load(Y_ptr + row * stride_y_row + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(y * y, axis=0) / D
        inv_rms = tl.rsqrt(var + eps)
        y_norm = y * inv_rms
        if HAS_WEIGHT:
            w = tl.load(W_ptr + offs, mask=mask, other=1.0).to(tl.float32)
            y_norm = y_norm * w

        g = tl.load(GATE_ptr + b * stride_g_b + offs, mask=mask, other=0.0).to(tl.float32)
        tanh_g = 2.0 * tl.sigmoid(2.0 * g) - 1.0
        res = tl.load(RES_ptr + row * stride_res_row + offs, mask=mask, other=0.0).to(tl.float32)
        out = res + tanh_g * y_norm
        tl.store(OUT_ptr + row * stride_o_row + offs, out.to(OUT_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _gated_rmsnorm_res_then_rmsnorm_mod_kernel(
        RES_ptr,
        Y_ptr,
        W1_ptr,
        GATE_ptr,
        W2_ptr,
        SCALE_ptr,
        H_OUT_ptr,
        MLP_IN_ptr,
        stride_res_row,
        stride_y_row,
        stride_g_b,
        stride_s_b,
        stride_h_row,
        stride_m_row,
        seq_len,
        D: tl.constexpr,
        eps1: tl.constexpr,
        eps2: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_W1: tl.constexpr,
        HAS_W2: tl.constexpr,
    ):
        row = tl.program_id(0)
        b = row // seq_len
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D

        # Stage 1: h = residual + tanh(gate) * RMSNorm(y, w1, eps1)
        y = tl.load(Y_ptr + row * stride_y_row + offs, mask=mask, other=0.0).to(tl.float32)
        var1 = tl.sum(y * y, axis=0) / D
        y_norm = y * tl.rsqrt(var1 + eps1)
        if HAS_W1:
            w1 = tl.load(W1_ptr + offs, mask=mask, other=1.0).to(tl.float32)
            y_norm = y_norm * w1

        g = tl.load(GATE_ptr + b * stride_g_b + offs, mask=mask, other=0.0).to(tl.float32)
        tanh_g = 2.0 * tl.sigmoid(2.0 * g) - 1.0
        res = tl.load(RES_ptr + row * stride_res_row + offs, mask=mask, other=0.0).to(tl.float32)
        h = res + tanh_g * y_norm
        h_cast = h.to(H_OUT_ptr.dtype.element_ty)
        tl.store(H_OUT_ptr + row * stride_h_row + offs, h_cast, mask=mask)

        # Stage 2: mlp_in = RMSNorm(h, w2, eps2) * (1 + scale_mlp), reusing h in registers
        h_f32 = h_cast.to(tl.float32)
        var2 = tl.sum(h_f32 * h_f32, axis=0) / D
        h_norm = h_f32 * tl.rsqrt(var2 + eps2)
        if HAS_W2:
            w2 = tl.load(W2_ptr + offs, mask=mask, other=1.0).to(tl.float32)
            h_norm = h_norm * w2
        s = tl.load(SCALE_ptr + b * stride_s_b + offs, mask=mask, other=0.0).to(tl.float32)
        mlp_in = h_norm * (1.0 + s)
        tl.store(MLP_IN_ptr + row * stride_m_row + offs, mlp_in.to(MLP_IN_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _fp32_swiglu_kernel(
        GATE_UP_ptr,
        OUT_ptr,
        stride_in_row,
        stride_out_row,
        H,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < H

        gate = tl.load(GATE_UP_ptr + row * stride_in_row + offs, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(GATE_UP_ptr + row * stride_in_row + H + offs, mask=mask, other=0.0).to(tl.float32)
        silu_gate = (gate * tl.sigmoid(gate)).to(OUT_ptr.dtype.element_ty).to(tl.float32)
        out = silu_gate * up
        tl.store(OUT_ptr + row * stride_out_row + offs, out.to(OUT_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rope_q_transpose_kernel(
        Q_ptr,
        FREQS_ptr,
        OUT_ptr,
        stride_qb,
        stride_qs,
        stride_qh,
        stride_qd,
        stride_fb,
        stride_fs,
        stride_fd,
        stride_ob,
        stride_oh,
        stride_os,
        stride_od,
        S,
        H,
        NUM_S_BLOCKS,
        HALF_D: tl.constexpr,
        BLOCK_HALF_D: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        # Grid: (B * cdiv(S, BLOCK_S), H)
        pid_bs = tl.program_id(0)
        h = tl.program_id(1)
        b = pid_bs // NUM_S_BLOCKS
        sb = pid_bs - b * NUM_S_BLOCKS

        s_offs = sb * BLOCK_S + tl.arange(0, BLOCK_S)
        k_offs = tl.arange(0, BLOCK_HALF_D)
        s_mask = s_offs < S
        k_mask = k_offs < HALF_D
        mask = s_mask[:, None] & k_mask[None, :]

        q_base = Q_ptr + b * stride_qb + s_offs[:, None] * stride_qs + h * stride_qh
        q_r = tl.load(q_base + (2 * k_offs[None, :]) * stride_qd, mask=mask, other=0.0).to(tl.float32)
        q_i = tl.load(q_base + (2 * k_offs[None, :] + 1) * stride_qd, mask=mask, other=0.0).to(tl.float32)

        f_base = FREQS_ptr + b * stride_fb + s_offs[:, None] * stride_fs + k_offs[None, :] * stride_fd
        cos = tl.load(f_base, mask=mask, other=1.0).to(tl.float32)
        sin = tl.load(f_base + 1, mask=mask, other=0.0).to(tl.float32)

        o_r = q_r * cos - q_i * sin
        o_i = q_r * sin + q_i * cos

        o_base = OUT_ptr + b * stride_ob + h * stride_oh + s_offs[:, None] * stride_os
        tl.store(o_base + (2 * k_offs[None, :]) * stride_od, o_r.to(OUT_ptr.dtype.element_ty), mask=mask)
        tl.store(o_base + (2 * k_offs[None, :] + 1) * stride_od, o_i.to(OUT_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rope_kv_scatter_transpose_kernel(
        K_ptr,
        V_ptr,
        FREQS_ptr,
        IDX_ptr,
        K_CACHE_ptr,
        V_CACHE_ptr,
        stride_kb,
        stride_ks,
        stride_kh,
        stride_kd,
        stride_vb,
        stride_vs,
        stride_vh,
        stride_vd,
        stride_fb,
        stride_fs,
        stride_fd,
        stride_kcb,
        stride_kch,
        stride_kcs,
        stride_kcd,
        stride_vcb,
        stride_vch,
        stride_vcs,
        stride_vcd,
        S,
        NUM_S_BLOCKS,
        USE_IDX: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_HALF_D: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        # Grid: (B * cdiv(S, BLOCK_S), H_kv)
        pid_bs = tl.program_id(0)
        h = tl.program_id(1)
        b = pid_bs // NUM_S_BLOCKS
        sb = pid_bs - b * NUM_S_BLOCKS

        s_offs = sb * BLOCK_S + tl.arange(0, BLOCK_S)
        k_offs = tl.arange(0, BLOCK_HALF_D)
        s_mask = s_offs < S
        k_mask = k_offs < HALF_D
        mask = s_mask[:, None] & k_mask[None, :]

        if USE_IDX:
            dst_s = tl.load(IDX_ptr + s_offs, mask=s_mask, other=0)
        else:
            dst_s = s_offs

        k_base = K_ptr + b * stride_kb + s_offs[:, None] * stride_ks + h * stride_kh
        k_r = tl.load(k_base + (2 * k_offs[None, :]) * stride_kd, mask=mask, other=0.0).to(tl.float32)
        k_i = tl.load(k_base + (2 * k_offs[None, :] + 1) * stride_kd, mask=mask, other=0.0).to(tl.float32)

        f_base = FREQS_ptr + b * stride_fb + s_offs[:, None] * stride_fs + k_offs[None, :] * stride_fd
        cos = tl.load(f_base, mask=mask, other=1.0).to(tl.float32)
        sin = tl.load(f_base + 1, mask=mask, other=0.0).to(tl.float32)

        ko_r = k_r * cos - k_i * sin
        ko_i = k_r * sin + k_i * cos

        kc_base = K_CACHE_ptr + b * stride_kcb + h * stride_kch + dst_s[:, None] * stride_kcs
        tl.store(kc_base + (2 * k_offs[None, :]) * stride_kcd, ko_r.to(K_CACHE_ptr.dtype.element_ty), mask=mask)
        tl.store(kc_base + (2 * k_offs[None, :] + 1) * stride_kcd, ko_i.to(K_CACHE_ptr.dtype.element_ty), mask=mask)

        v_base = V_ptr + b * stride_vb + s_offs[:, None] * stride_vs + h * stride_vh
        v_r = tl.load(v_base + (2 * k_offs[None, :]) * stride_vd, mask=mask, other=0.0)
        v_i = tl.load(v_base + (2 * k_offs[None, :] + 1) * stride_vd, mask=mask, other=0.0)
        vc_base = V_CACHE_ptr + b * stride_vcb + h * stride_vch + dst_s[:, None] * stride_vcs
        tl.store(vc_base + (2 * k_offs[None, :]) * stride_vcd, v_r, mask=mask)
        tl.store(vc_base + (2 * k_offs[None, :] + 1) * stride_vcd, v_i, mask=mask)

    @triton.jit
    def _gated_attn_mix_kernel(
        SELF_ptr,
        CROSS_ptr,
        GATE_TANH_ptr,
        OUT_ptr,
        stride_sb,
        stride_sh,
        stride_ss,
        stride_sd,
        stride_cb,
        stride_ch,
        stride_cs,
        stride_cd,
        stride_ob,
        stride_os,
        stride_od,
        S,
        H,
        NUM_S_BLOCKS,
        HEAD_D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        # Grid: (B * cdiv(S, BLOCK_S), H) -> reads [B, H, S, HEAD_D], writes [B, S, H * HEAD_D]
        pid_bs = tl.program_id(0)
        h = tl.program_id(1)
        b = pid_bs // NUM_S_BLOCKS
        sb = pid_bs - b * NUM_S_BLOCKS

        s_offs = sb * BLOCK_S + tl.arange(0, BLOCK_S)
        d_offs = tl.arange(0, BLOCK_D)
        mask = (s_offs[:, None] < S) & (d_offs[None, :] < HEAD_D)

        s_val = tl.load(
            SELF_ptr + b * stride_sb + h * stride_sh + s_offs[:, None] * stride_ss + d_offs[None, :] * stride_sd,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        c_val = tl.load(
            CROSS_ptr + b * stride_cb + h * stride_ch + s_offs[:, None] * stride_cs + d_offs[None, :] * stride_cd,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        g = tl.load(GATE_TANH_ptr + h).to(tl.float32)
        out = s_val + c_val * g

        o_ptr = OUT_ptr + b * stride_ob + s_offs[:, None] * stride_os + (h * HEAD_D + d_offs[None, :]) * stride_od
        tl.store(o_ptr, out.to(OUT_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# Python wrappers with automatic PyTorch fallback when Triton/CUDA unavailable
# ---------------------------------------------------------------------------

def _pytorch_rmsnorm(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float) -> torch.Tensor:
    input_dtype = x.dtype
    variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    if weight is not None:
        if weight.dtype in (torch.float16, torch.bfloat16):
            x = x.to(weight.dtype)
        x = x * weight
    else:
        x = x.to(input_dtype)
    return x


def fused_rmsnorm_modulate(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    scale: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Compute RMSNorm(x, weight, eps) * (1 + scale[:, None, :])."""
    if not (HAS_TRITON and x.is_cuda):
        return _pytorch_rmsnorm(x, weight, eps) * (1.0 + scale.unsqueeze(1))

    B, S, D = x.shape
    x_2d = x.contiguous().view(B * S, D)
    s_2d = scale.contiguous().view(B, D)
    out = torch.empty_like(x_2d)
    BLOCK_D = triton.next_power_of_2(D)
    w_ptr = weight.contiguous() if weight is not None else x_2d
    _rmsnorm_modulate_kernel[(B * S,)](
        x_2d,
        w_ptr,
        s_2d,
        out,
        x_2d.stride(0),
        s_2d.stride(0),
        out.stride(0),
        S,
        D=D,
        eps=eps,
        BLOCK_D=BLOCK_D,
        HAS_WEIGHT=weight is not None,
        num_warps=8 if BLOCK_D >= 2048 else 4,
    )
    return out.view(B, S, D)


def fused_gated_rmsnorm_residual(
    residual: torch.Tensor,
    y: torch.Tensor,
    weight: Optional[torch.Tensor],
    gate: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Compute residual + tanh(gate[:, None, :]) * RMSNorm(y, weight, eps)."""
    if not (HAS_TRITON and y.is_cuda):
        return residual + gate.unsqueeze(1).tanh() * _pytorch_rmsnorm(y, weight, eps)

    B, S, D = y.shape
    res_2d = residual.contiguous().view(B * S, D)
    y_2d = y.contiguous().view(B * S, D)
    g_2d = gate.contiguous().view(B, D)
    out = torch.empty_like(y_2d)
    BLOCK_D = triton.next_power_of_2(D)
    w_ptr = weight.contiguous() if weight is not None else y_2d
    _gated_rmsnorm_residual_kernel[(B * S,)](
        res_2d,
        y_2d,
        w_ptr,
        g_2d,
        out,
        res_2d.stride(0),
        y_2d.stride(0),
        g_2d.stride(0),
        out.stride(0),
        S,
        D=D,
        eps=eps,
        BLOCK_D=BLOCK_D,
        HAS_WEIGHT=weight is not None,
        num_warps=8 if BLOCK_D >= 2048 else 4,
    )
    return out.view(B, S, D)


def fused_gated_rmsnorm_residual_then_rmsnorm_modulate(
    residual: torch.Tensor,
    y: torch.Tensor,
    w1: Optional[torch.Tensor],
    gate: torch.Tensor,
    eps1: float,
    w2: Optional[torch.Tensor],
    scale: torch.Tensor,
    eps2: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute (h, mlp_in) in a single fused kernel pass."""
    if not (HAS_TRITON and y.is_cuda):
        h = residual + gate.unsqueeze(1).tanh() * _pytorch_rmsnorm(y, w1, eps1)
        mlp_in = _pytorch_rmsnorm(h, w2, eps2) * (1.0 + scale.unsqueeze(1))
        return h, mlp_in

    B, S, D = y.shape
    res_2d = residual.contiguous().view(B * S, D)
    y_2d = y.contiguous().view(B * S, D)
    g_2d = gate.contiguous().view(B, D)
    s_2d = scale.contiguous().view(B, D)
    h_out = torch.empty_like(y_2d)
    mlp_in = torch.empty_like(y_2d)
    BLOCK_D = triton.next_power_of_2(D)
    w1_ptr = w1.contiguous() if w1 is not None else y_2d
    w2_ptr = w2.contiguous() if w2 is not None else y_2d
    _gated_rmsnorm_res_then_rmsnorm_mod_kernel[(B * S,)](
        res_2d,
        y_2d,
        w1_ptr,
        g_2d,
        w2_ptr,
        s_2d,
        h_out,
        mlp_in,
        res_2d.stride(0),
        y_2d.stride(0),
        g_2d.stride(0),
        s_2d.stride(0),
        h_out.stride(0),
        mlp_in.stride(0),
        S,
        D=D,
        eps1=eps1,
        eps2=eps2,
        BLOCK_D=BLOCK_D,
        HAS_W1=w1 is not None,
        HAS_W2=w2 is not None,
        num_warps=8 if BLOCK_D >= 2048 else 4,
    )
    return h_out.view(B, S, D), mlp_in.view(B, S, D)


def fused_fp32_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """Compute silu(gate.float()).to(dtype) * up from packed [..., 2*H] tensor."""
    if not (HAS_TRITON and gate_up.is_cuda):
        gate, up = gate_up.chunk(2, dim=-1)
        return F.silu(gate.float()).to(gate.dtype) * up

    orig_shape = gate_up.shape[:-1]
    H = gate_up.shape[-1] // 2
    x_2d = gate_up.contiguous().view(-1, 2 * H)
    M = x_2d.shape[0]
    out = torch.empty((M, H), device=gate_up.device, dtype=gate_up.dtype)
    BLOCK_H = 1024
    grid = (M, triton.cdiv(H, BLOCK_H))
    _fp32_swiglu_kernel[grid](
        x_2d,
        out,
        x_2d.stride(0),
        out.stride(0),
        H,
        BLOCK_H=BLOCK_H,
        num_warps=4,
    )
    return out.view(*orig_shape, H)


def prepare_freqs_real(freqs_cis: torch.Tensor) -> torch.Tensor:
    """Convert complex freqs_cis ([S, D/2] or [B, S, D/2]) to float32 [B_f, S, D/2, 2]."""
    if freqs_cis.is_complex():
        fr = torch.view_as_real(freqs_cis.to(torch.complex64))
    else:
        fr = freqs_cis.float()
    if fr.ndim == 3:
        fr = fr.unsqueeze(0)
    return fr.contiguous()


def fused_complex_rope_and_kv_scatter(
    q: torch.Tensor,
    k: Optional[torch.Tensor],
    v: Optional[torch.Tensor],
    freqs_real: torch.Tensor,
    k_cache: Optional[torch.Tensor] = None,
    v_cache: Optional[torch.Tensor] = None,
    active_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply complex RoPE to Q (returning [B, Hq, S, D]) and optionally RoPE+scatter K,V into caches.

    Args:
        q: [B, S, Hq, D]
        k: optional [B, S, Hkv, D] (for self-attention)
        v: optional [B, S, Hkv, D] (for self-attention)
        freqs_real: float32 [B_f, S, D//2, 2] contiguous (cos, sin)
        k_cache: [B, Hkv, N_full, D] SDPA-native layout (updated in-place if provided)
        v_cache: [B, Hkv, N_full, D] SDPA-native layout (updated in-place if provided)
        active_idx: optional int64 [S] token destinations in [0, N_full)

    Returns:
        q_out: [B, Hq, S, D] contiguous in SDPA layout
    """
    B, S, Hq, D = q.shape
    HALF_D = D // 2

    if not (HAS_TRITON and q.is_cuda):
        fc = torch.complex(freqs_real[..., 0], freqs_real[..., 1]).unsqueeze(2)
        q_rot = torch.view_as_real(torch.view_as_complex(q.float().reshape(B, S, Hq, HALF_D, 2)) * fc).flatten(3).to(q.dtype)
        q_out = q_rot.transpose(1, 2).contiguous()
        if k is not None and v is not None and k_cache is not None and v_cache is not None:
            Hkv = k.shape[2]
            k_rot = torch.view_as_real(torch.view_as_complex(k.float().reshape(B, S, Hkv, HALF_D, 2)) * fc).flatten(3).to(k.dtype)
            if active_idx is None:
                k_cache.copy_(k_rot.transpose(1, 2))
                v_cache.copy_(v.transpose(1, 2))
            else:
                k_cache.index_copy_(2, active_idx, k_rot.transpose(1, 2))
                v_cache.index_copy_(2, active_idx, v.transpose(1, 2))
        return q_out

    q_out = torch.empty((B, Hq, S, D), device=q.device, dtype=q.dtype)
    stride_fb = freqs_real.stride(0) if freqs_real.shape[0] > 1 else 0
    BLOCK_HALF_D = triton.next_power_of_2(HALF_D)
    BLOCK_S_Q = 32
    num_sb_q = triton.cdiv(S, BLOCK_S_Q)

    _rope_q_transpose_kernel[(B * num_sb_q, Hq)](
        q,
        freqs_real,
        q_out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        stride_fb,
        freqs_real.stride(1),
        freqs_real.stride(2),
        q_out.stride(0),
        q_out.stride(1),
        q_out.stride(2),
        q_out.stride(3),
        S,
        Hq,
        num_sb_q,
        HALF_D=HALF_D,
        BLOCK_HALF_D=BLOCK_HALF_D,
        BLOCK_S=BLOCK_S_Q,
        num_warps=4,
    )

    if k is not None and v is not None and k_cache is not None and v_cache is not None:
        Hkv = k.shape[2]
        idx_ptr = active_idx if active_idx is not None else q_out  # dummy ptr when USE_IDX=False
        BLOCK_S_KV = 32
        num_sb_kv = triton.cdiv(S, BLOCK_S_KV)
        _rope_kv_scatter_transpose_kernel[(B * num_sb_kv, Hkv)](
            k,
            v,
            freqs_real,
            idx_ptr,
            k_cache,
            v_cache,
            k.stride(0),
            k.stride(1),
            k.stride(2),
            k.stride(3),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            v.stride(3),
            stride_fb,
            freqs_real.stride(1),
            freqs_real.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            k_cache.stride(3),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            v_cache.stride(3),
            S,
            num_sb_kv,
            USE_IDX=active_idx is not None,
            HALF_D=HALF_D,
            BLOCK_HALF_D=BLOCK_HALF_D,
            BLOCK_S=BLOCK_S_KV,
            num_warps=4,
        )

    return q_out


def fused_gated_attn_mix(
    self_out: torch.Tensor,
    cross_out: torch.Tensor,
    gate_tanh: torch.Tensor,
) -> torch.Tensor:
    """Compute (self_out + cross_out * gate_tanh[None, :, None, None]).transpose(1,2).flatten(-2).

    Args:
        self_out:  [B, H, S, HEAD_D] (SDPA output layout)
        cross_out: [B, H, S, HEAD_D] (SDPA output layout)
        gate_tanh: [H] precomputed tanh(block.gate)
    Returns:
        mixed: [B, S, H * HEAD_D] contiguous
    """
    B, H, S, HEAD_D = self_out.shape
    if not (HAS_TRITON and self_out.is_cuda):
        mixed = self_out + cross_out * gate_tanh.view(1, H, 1, 1)
        return mixed.transpose(1, 2).contiguous().view(B, S, H * HEAD_D)

    out = torch.empty((B, S, H * HEAD_D), device=self_out.device, dtype=self_out.dtype)
    BLOCK_D = triton.next_power_of_2(HEAD_D)
    BLOCK_S = 32
    num_sb = triton.cdiv(S, BLOCK_S)
    _gated_attn_mix_kernel[(B * num_sb, H)](
        self_out,
        cross_out,
        gate_tanh.contiguous(),
        out,
        self_out.stride(0),
        self_out.stride(1),
        self_out.stride(2),
        self_out.stride(3),
        cross_out.stride(0),
        cross_out.stride(1),
        cross_out.stride(2),
        cross_out.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        S,
        H,
        num_sb,
        HEAD_D=HEAD_D,
        BLOCK_D=BLOCK_D,
        BLOCK_S=BLOCK_S,
        num_warps=4,
    )
    return out
