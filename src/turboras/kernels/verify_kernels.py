"""Unit tests and microbenchmarks for all custom Triton fused kernels vs PyTorch references."""

import json
import time
import torch
import torch.nn.functional as F

from .triton_ops import (
    HAS_TRITON,
    fused_rmsnorm_modulate,
    fused_gated_rmsnorm_residual,
    fused_gated_rmsnorm_residual_then_rmsnorm_modulate,
    fused_fp32_swiglu,
    prepare_freqs_real,
    fused_complex_rope_and_kv_scatter,
    fused_gated_attn_mix,
)


def _ref_rmsnorm(x, w, eps):
    v = x.float().pow(2).mean(-1, keepdim=True)
    y = (x * torch.rsqrt(v + eps)).to(w.dtype) * w
    return y


def _bench(fn, warmup=20, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters * 1000.0  # us


def run_all_kernel_checks(seq_lens=(4096, 2048, 1024)):
    assert torch.cuda.is_available(), "CUDA required for kernel verification"
    assert HAS_TRITON, "Triton required for kernel verification"
    torch.manual_seed(42)
    B, D, H_q, H_kv, HD = 2, 2304, 32, 8, 72
    H_ffn = 6144
    eps = 1e-5
    results = {"gpu": torch.cuda.get_device_name(), "triton": True, "cases": {}}

    for S in seq_lens:
        case = {}
        x = torch.randn(B, S, D, device="cuda", dtype=torch.bfloat16)
        y = torch.randn(B, S, D, device="cuda", dtype=torch.bfloat16)
        w1 = torch.randn(D, device="cuda", dtype=torch.bfloat16)
        w2 = torch.randn(D, device="cuda", dtype=torch.bfloat16)
        scale = torch.randn(B, D, device="cuda", dtype=torch.bfloat16) * 0.2
        gate = torch.randn(B, D, device="cuda", dtype=torch.bfloat16) * 0.5

        # 1. RMSNorm + Modulate
        ref1 = _ref_rmsnorm(x, w1, eps) * (1.0 + scale.unsqueeze(1))
        ref1_fp32 = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)) * w1.float() * (1.0 + scale.float().unsqueeze(1))
        out1 = fused_rmsnorm_modulate(x, w1, scale, eps)
        err1 = (ref1.float() - out1.float()).abs().max().item()
        mae1 = (ref1.float() - out1.float()).abs().mean().item()
        torch.testing.assert_close(out1, ref1_fp32.to(torch.bfloat16), rtol=2e-2, atol=2e-2)
        t_ref1 = _bench(lambda: _ref_rmsnorm(x, w1, eps) * (1.0 + scale.unsqueeze(1)))
        t_tri1 = _bench(lambda: fused_rmsnorm_modulate(x, w1, scale, eps))
        case["rmsnorm_modulate"] = {"max_abs_err": err1, "mean_abs_err": mae1, "ref_us": t_ref1, "triton_us": t_tri1, "speedup": t_ref1 / t_tri1}

        # 2. Gated RMSNorm Residual + RMSNorm Modulate
        def ref2_fn():
            h = x + gate.unsqueeze(1).tanh() * _ref_rmsnorm(y, w1, eps)
            m = _ref_rmsnorm(h, w2, eps) * (1.0 + scale.unsqueeze(1))
            return h, m

        ref_h, ref_m = ref2_fn()
        out_h, out_m = fused_gated_rmsnorm_residual_then_rmsnorm_modulate(x, y, w1, gate, eps, w2, scale, eps)
        err2_h = (ref_h.float() - out_h.float()).abs().max().item()
        err2_m = (ref_m.float() - out_m.float()).abs().max().item()
        mae2_h = (ref_h.float() - out_h.float()).abs().mean().item()
        mae2_m = (ref_m.float() - out_m.float()).abs().mean().item()
        torch.testing.assert_close(out_h, ref_h, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(out_m, ref_m, rtol=4e-2, atol=4e-2)
        t_ref2 = _bench(ref2_fn)
        t_tri2 = _bench(lambda: fused_gated_rmsnorm_residual_then_rmsnorm_modulate(x, y, w1, gate, eps, w2, scale, eps))
        case["gated_res_then_rmsnorm_mod"] = {
            "max_abs_err_h": err2_h,
            "mean_abs_err_h": mae2_h,
            "max_abs_err_mlp": err2_m,
            "mean_abs_err_mlp": mae2_m,
            "ref_us": t_ref2,
            "triton_us": t_tri2,
            "speedup": t_ref2 / t_tri2,
        }

        # 3. Gated RMSNorm Residual
        ref3 = x + gate.unsqueeze(1).tanh() * _ref_rmsnorm(y, w1, eps)
        out3 = fused_gated_rmsnorm_residual(x, y, w1, gate, eps)
        err3 = (ref3.float() - out3.float()).abs().max().item()
        mae3 = (ref3.float() - out3.float()).abs().mean().item()
        torch.testing.assert_close(out3, ref3, rtol=3e-2, atol=3e-2)
        t_ref3 = _bench(lambda: x + gate.unsqueeze(1).tanh() * _ref_rmsnorm(y, w1, eps))
        t_tri3 = _bench(lambda: fused_gated_rmsnorm_residual(x, y, w1, gate, eps))
        case["gated_rmsnorm_residual"] = {"max_abs_err": err3, "mean_abs_err": mae3, "ref_us": t_ref3, "triton_us": t_tri3, "speedup": t_ref3 / t_tri3}

        # 4. FP32-SwiGLU
        gu = torch.randn(B, S, 2 * H_ffn, device="cuda", dtype=torch.bfloat16)
        def ref4_fn():
            g_part, u_part = gu.chunk(2, dim=-1)
            return F.silu(g_part.float()).to(gu.dtype) * u_part
        ref4 = ref4_fn()
        out4 = fused_fp32_swiglu(gu)
        err4 = (ref4.float() - out4.float()).abs().max().item()
        mae4 = (ref4.float() - out4.float()).abs().mean().item()
        torch.testing.assert_close(out4, ref4, rtol=2e-2, atol=2e-2)
        t_ref4 = _bench(ref4_fn)
        t_tri4 = _bench(lambda: fused_fp32_swiglu(gu))
        case["fp32_swiglu"] = {"max_abs_err": err4, "mean_abs_err": mae4, "ref_us": t_ref4, "triton_us": t_tri4, "speedup": t_ref4 / t_tri4}

        # 5. Complex RoPE + KV Cache Scatter
        q = torch.randn(B, S, H_q, HD, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(B, S, H_kv, HD, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(B, S, H_kv, HD, device="cuda", dtype=torch.bfloat16)
        angles = torch.randn(1, S, HD // 2, device="cuda", dtype=torch.float32)
        freqs_cis = torch.polar(torch.ones_like(angles), angles)
        freqs_real = prepare_freqs_real(freqs_cis)
        idx = torch.randperm(4096, device="cuda")[:S].sort().values if S < 4096 else None
        kc_ref = torch.zeros(B, 4096, H_kv, HD, device="cuda", dtype=torch.bfloat16)
        vc_ref = torch.zeros(B, 4096, H_kv, HD, device="cuda", dtype=torch.bfloat16)
        kc_tri = torch.zeros(B, H_kv, 4096, HD, device="cuda", dtype=torch.bfloat16)
        vc_tri = torch.zeros(B, H_kv, 4096, HD, device="cuda", dtype=torch.bfloat16)

        def ref5_fn():
            fc = freqs_cis.unsqueeze(2)
            q_rot = torch.view_as_real(torch.view_as_complex(q.float().reshape(B, S, H_q, HD // 2, 2)) * fc).flatten(3).to(q.dtype)
            k_rot = torch.view_as_real(torch.view_as_complex(k.float().reshape(B, S, H_kv, HD // 2, 2)) * fc).flatten(3).to(k.dtype)
            if idx is None:
                kc_ref.copy_(k_rot)
                vc_ref.copy_(v)
            else:
                kc_ref[:, idx] = k_rot
                vc_ref[:, idx] = v
            return q_rot.transpose(1, 2), kc_ref.transpose(1, 2), vc_ref.transpose(1, 2)

        qr_ref, kcr_ref, vcr_ref = ref5_fn()
        qr_tri = fused_complex_rope_and_kv_scatter(q, k, v, freqs_real, kc_tri, vc_tri, idx)
        err5_q = (qr_ref.float() - qr_tri.float()).abs().max().item()
        err5_k = (kcr_ref.float() - kc_tri.float()).abs().max().item()
        err5_v = (vcr_ref.float() - vc_tri.float()).abs().max().item()
        torch.testing.assert_close(qr_tri, qr_ref, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(kc_tri, kcr_ref, rtol=2e-2, atol=2e-2)
        assert err5_v == 0.0, err5_v
        t_ref5 = _bench(ref5_fn)
        t_tri5 = _bench(lambda: fused_complex_rope_and_kv_scatter(q, k, v, freqs_real, kc_tri, vc_tri, idx))
        case["rope_kv_scatter"] = {
            "max_abs_err_q": err5_q,
            "max_abs_err_k": err5_k,
            "max_abs_err_v": err5_v,
            "ref_us": t_ref5,
            "triton_us": t_tri5,
            "speedup": t_ref5 / t_tri5,
        }

        # 6. Gated Attention Mix
        s_out = torch.randn(B, H_q, S, HD, device="cuda", dtype=torch.bfloat16)
        c_out = torch.randn(B, H_q, S, HD, device="cuda", dtype=torch.bfloat16)
        g_head = torch.randn(H_q, device="cuda", dtype=torch.bfloat16)
        g_tanh = g_head.tanh()

        def ref6_fn():
            return (s_out.transpose(1, 2) + c_out.transpose(1, 2) * g_head.tanh().view(1, 1, -1, 1)).flatten(-2)

        ref6 = ref6_fn()
        out6 = fused_gated_attn_mix(s_out, c_out, g_tanh)
        err6 = (ref6.float() - out6.float()).abs().max().item()
        torch.testing.assert_close(out6, ref6, rtol=2e-2, atol=2e-2)
        t_ref6 = _bench(ref6_fn)
        t_tri6 = _bench(lambda: fused_gated_attn_mix(s_out, c_out, g_tanh))
        case["gated_attn_mix"] = {"max_abs_err": err6, "ref_us": t_ref6, "triton_us": t_tri6, "speedup": t_ref6 / t_tri6}

        results["cases"][str(S)] = case

    return results


if __name__ == "__main__":
    print(json.dumps(run_all_kernel_checks(), indent=2))
