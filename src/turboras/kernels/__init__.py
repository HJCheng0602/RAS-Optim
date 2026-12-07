"""Custom Triton fused operators for Lumina-Next-T2I DiT acceleration."""

from .triton_ops import (
    HAS_TRITON,
    fused_rmsnorm_modulate,
    fused_gated_rmsnorm_residual,
    fused_gated_rmsnorm_residual_then_rmsnorm_modulate,
    fused_fp32_swiglu,
    fused_complex_rope_and_kv_scatter,
    fused_gated_attn_mix,
)

__all__ = [
    "HAS_TRITON",
    "fused_rmsnorm_modulate",
    "fused_gated_rmsnorm_residual",
    "fused_gated_rmsnorm_residual_then_rmsnorm_modulate",
    "fused_fp32_swiglu",
    "fused_complex_rope_and_kv_scatter",
    "fused_gated_attn_mix",
]
