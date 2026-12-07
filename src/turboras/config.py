"""Declarative configuration for algorithmic and systems co-design experiments."""

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple


@dataclass
class AlgoConfig:
    """Algorithmic strategy configuration for token-sparse DiT inference."""

    # Mode:
    # - "dense": full 4096 tokens every step
    # - "ras_orig": official Microsoft RAS (noise-output cache, std score, exp(+k*D))
    # - "ras_starvation_fix": RAS with corrected anti-starvation sign (exp(-k*D) for low-score keep)
    # - "residual_cache": temporal residual caching + fresh output head + dense FlowMatch scheduler
    mode: str = "dense"

    # Active token budget parameters
    sample_ratio: float = 1.0
    num_steps: int = 30
    start_step: int = 4
    end_step: int = 30
    reset_steps: Tuple[int, ...] = (12, 22)

    # Schedule style:
    # - "ras_dynamic": official RAS step-varying skip count (delta every 4 steps)
    # - "static": constant active count on all sparse steps (ideal for minimal CUDA Graph buckets)
    # - "bucketed_dynamic": RAS dynamic quantized to a small set of multiples (e.g. 256/512)
    schedule_type: str = "ras_dynamic"
    skip_num_step: int = 256
    skip_num_step_length: int = 4
    bucket_align: int = 128

    # Residual caching structure
    # stage_splits: e.g. (24,) for single-stage, (6, 6, 6, 6) for 4 uniform stages,
    # or (4, 16, 4) for non-uniform depth allocation.
    stage_splits: Tuple[int, ...] = (24,)
    # Optional per-stage relative ratio multipliers (must match len(stage_splits) if set).
    # Average weighted by stage length is normalized to match the target step budget.
    stage_ratio_multipliers: Optional[Tuple[float, ...]] = None
    shared_stage_indices: bool = False

    # Scoring strategy for residual_cache:
    # - "drift_age": RMS input drift on strided channels (both CFG branches) + age_weight * age + overdue bonus
    # - "drift_only": RMS input drift only (age_weight=0, no hard overdue bonus)
    # - "age_round_robin": pure age-based refresh (ablation)
    # - "ras_std": previous-step noise update std (mirrors RAS scoring, with/without starvation fix)
    scoring: str = "drift_age"
    feature_stride: int = 72  # 2304 // 72 = 32 channels
    age_weight: float = 0.25
    overdue_age: int = 3  # Set <= 0 to disable hard overdue bonus
    starvation_scale: float = 0.1
    high_ratio: float = 1.0

    # Whether to run the final norm_out / unpatchify on all tokens (True) or cache noise output (False)
    fresh_output_head: bool = True

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class SystemConfig:
    """Systems & kernel optimization flags (each individually toggleable for waterfall ablation)."""

    # S1: Omit redundant all-valid image self-attention boolean mask
    omit_image_mask: bool = True

    # S2: Native GQA SDPA (enable_gqa=True) eliminating repeat_kv HBM copies
    native_gqa: bool = False

    # S3: Precompute & cache static text cross-attention K/V and compact additive mask once per prompt
    cache_cross_kv: bool = False

    # S4a: Pack self-attn Q/K/V weights and MLP gate/up weights into single larger GEMMs
    pack_weights: bool = False

    # S4b: Custom Triton fused kernels (RMSNorm+Modulation, GatedResidual+RMSNorm, FP32-SwiGLU,
    #      Complex RoPE + KV-Cache Scatter, Gated Cross-Attn Mix)
    triton_fused_ops: bool = False

    # S5a: Eliminate 30x/image CPU 384x384 RoPE rebuild + 2.55GB PCIe copy + 30x host syncs
    eliminate_host_sync_rope: bool = False

    # S5b: Bucketed CUDA Graph capture per unique active-token count M_t
    cuda_graphs: bool = False

    # Optional: torch.compile fallback / comparison mode (mutually exclusive with manual cuda_graphs)
    torch_compile: bool = False
    torch_compile_mode: str = "reduce-overhead"

    def to_dict(self) -> Dict:
        return asdict(self)

    @property
    def tag(self) -> str:
        flags = []
        if self.omit_image_mask:
            flags.append("S1_nomask")
        if self.native_gqa:
            flags.append("S2_gqa")
        if self.cache_cross_kv:
            flags.append("S3_xkv")
        if self.pack_weights:
            flags.append("S4a_pack")
        if self.triton_fused_ops:
            flags.append("S4b_triton")
        if self.eliminate_host_sync_rope:
            flags.append("S5a_ropecache")
        if self.cuda_graphs:
            flags.append("S5b_graph")
        if self.torch_compile:
            flags.append(f"compile_{self.torch_compile_mode}")
        return "+".join(flags) if flags else "S0_raw"


@dataclass
class ExperimentConfig:
    name: str
    algo: AlgoConfig = field(default_factory=AlgoConfig)
    system: SystemConfig = field(default_factory=SystemConfig)
    description: str = ""

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "description": self.description,
            "algo": self.algo.to_dict(),
            "system": self.system.to_dict(),
        }


# Full system optimization stack helper
SYS_S0 = SystemConfig(omit_image_mask=False)
SYS_S1 = SystemConfig(omit_image_mask=True)
SYS_S2 = SystemConfig(omit_image_mask=True, native_gqa=True)
SYS_S3 = SystemConfig(omit_image_mask=True, native_gqa=True, cache_cross_kv=True)
SYS_S4 = SystemConfig(
    omit_image_mask=True,
    native_gqa=True,
    cache_cross_kv=True,
    pack_weights=True,
    triton_fused_ops=True,
)
SYS_S5A = SystemConfig(
    omit_image_mask=True,
    native_gqa=True,
    cache_cross_kv=True,
    pack_weights=True,
    triton_fused_ops=True,
    eliminate_host_sync_rope=True,
    cuda_graphs=False,
)
SYS_S5 = SystemConfig(
    omit_image_mask=True,
    native_gqa=True,
    cache_cross_kv=True,
    pack_weights=True,
    triton_fused_ops=True,
    eliminate_host_sync_rope=True,
    cuda_graphs=True,
)


PRESETS: Dict[str, ExperimentConfig] = {
    # --- Baselines & System Waterfall on Dense ---
    "dense_s0": ExperimentConfig(
        name="dense_s0",
        description="Out-of-the-box Diffusers 0.31.0 Dense (with redundant image mask)",
        algo=AlgoConfig(mode="dense", sample_ratio=1.0),
        system=SYS_S0,
    ),
    "dense_s1": ExperimentConfig(
        name="dense_s1",
        description="Clean Dense baseline (S1: omit all-valid image mask)",
        algo=AlgoConfig(mode="dense", sample_ratio=1.0),
        system=SYS_S1,
    ),
    "dense_s2": ExperimentConfig(
        name="dense_s2",
        description="Dense + S1 + S2 (native GQA SDPA)",
        algo=AlgoConfig(mode="dense", sample_ratio=1.0),
        system=SYS_S2,
    ),
    "dense_s3": ExperimentConfig(
        name="dense_s3",
        description="Dense + S1 + S2 + S3 (static cross-attn K/V & mask cache)",
        algo=AlgoConfig(mode="dense", sample_ratio=1.0),
        system=SYS_S3,
    ),
    "dense_s4": ExperimentConfig(
        name="dense_s4",
        description="Dense + S1-S4 (packed weights + custom Triton fused kernels)",
        algo=AlgoConfig(mode="dense", sample_ratio=1.0),
        system=SYS_S4,
    ),
    "dense_s5a": ExperimentConfig(
        name="dense_s5a",
        description="Dense + S1-S4 + S5a (zero-sync GPU RoPE cache, eliminates 2.55GB PCIe/sync)",
        algo=AlgoConfig(mode="dense", sample_ratio=1.0),
        system=SYS_S5A,
    ),
    "dense_s5": ExperimentConfig(
        name="dense_s5",
        description="Dense + S1-S5 (full systems stack: Triton + zero-sync RoPE + CUDA Graph)",
        algo=AlgoConfig(mode="dense", sample_ratio=1.0),
        system=SYS_S5,
    ),
    # --- Original RAS Baselines ---
    "ras50_s1": ExperimentConfig(
        name="ras50_s1",
        description="Official Microsoft RAS 50% (dynamic delta=256, S1 nomask)",
        algo=AlgoConfig(mode="ras_orig", sample_ratio=0.5, skip_num_step=256),
        system=SYS_S1,
    ),
    "ras25_s1": ExperimentConfig(
        name="ras25_s1",
        description="Official Microsoft RAS 25% (dynamic delta=128, S1 nomask)",
        algo=AlgoConfig(mode="ras_orig", sample_ratio=0.25, skip_num_step=128),
        system=SYS_S1,
    ),
    "ras12_5_s1": ExperimentConfig(
        name="ras12_5_s1",
        description="Official Microsoft RAS 12.5% (dynamic delta=128, S1 nomask)",
        algo=AlgoConfig(mode="ras_orig", sample_ratio=0.125, skip_num_step=128),
        system=SYS_S1,
    ),
    "ras50_starvation_fix_s1": ExperimentConfig(
        name="ras50_starvation_fix_s1",
        description="Ablation A1: Official RAS 50% with anti-starvation sign bug fixed",
        algo=AlgoConfig(mode="ras_starvation_fix", sample_ratio=0.5, skip_num_step=256),
        system=SYS_S1,
    ),
    # --- Algorithmic Ablations (all on S1 for clean quality attribution) ---
    "rc1_ras_score_50_s1": ExperimentConfig(
        name="rc1_ras_score_50_s1",
        description="Ablation A2: Single-stage residual cache + fresh head + RAS std scoring (50%)",
        algo=AlgoConfig(
            mode="residual_cache",
            sample_ratio=0.5,
            skip_num_step=256,
            stage_splits=(24,),
            scoring="ras_std",
        ),
        system=SYS_S1,
    ),
    "rc1_drift_only_50_s1": ExperimentConfig(
        name="rc1_drift_only_50_s1",
        description="Ablation A3a: Single-stage residual cache + drift scoring only (no age/overdue)",
        algo=AlgoConfig(
            mode="residual_cache",
            sample_ratio=0.5,
            skip_num_step=256,
            stage_splits=(24,),
            scoring="drift_only",
            age_weight=0.0,
            overdue_age=0,
        ),
        system=SYS_S1,
    ),
    "rc1_age_only_50_s1": ExperimentConfig(
        name="rc1_age_only_50_s1",
        description="Ablation A3b: Single-stage residual cache + pure age round-robin (50%)",
        algo=AlgoConfig(
            mode="residual_cache",
            sample_ratio=0.5,
            skip_num_step=256,
            stage_splits=(24,),
            scoring="age_round_robin",
        ),
        system=SYS_S1,
    ),
    "rc1_50_s1": ExperimentConfig(
        name="rc1_50_s1",
        description="Ours (Algo): Single-stage residual cache + drift/age scoring (50%, S1)",
        algo=AlgoConfig(
            mode="residual_cache",
            sample_ratio=0.5,
            skip_num_step=256,
            stage_splits=(24,),
            scoring="drift_age",
        ),
        system=SYS_S1,
    ),
    "rc4_50_s1": ExperimentConfig(
        name="rc4_50_s1",
        description="Four uniform stages residual cache + drift/age scoring (50%, S1)",
        algo=AlgoConfig(
            mode="residual_cache",
            sample_ratio=0.5,
            skip_num_step=256,
            stage_splits=(6, 6, 6, 6),
            scoring="drift_age",
        ),
        system=SYS_S1,
    ),
    "rc3_nonuniform_50_s1": ExperimentConfig(
        name="rc3_nonuniform_50_s1",
        description="Depth-nonuniform 3-stage (4/16/4 blocks, edge-heavy 1.3x/0.85x/1.3x budget, avg 50%)",
        algo=AlgoConfig(
            mode="residual_cache",
            sample_ratio=0.5,
            skip_num_step=256,
            stage_splits=(4, 16, 4),
            stage_ratio_multipliers=(1.3, 0.85, 1.3),
            scoring="drift_age",
        ),
        system=SYS_S1,
    ),
    # --- Full Co-Design (Ours: Single-Stage Residual Cache + S1-S5) across Pareto Frontier ---
    "turboras_50_s4": ExperimentConfig(
        name="turboras_50_s4",
        description="TurboRAS 50% (Residual Cache + S1-S4 Triton/GQA/CrossKV, no CUDA Graph)",
        algo=AlgoConfig(
            mode="residual_cache",
            sample_ratio=0.5,
            schedule_type="ras_dynamic",
            skip_num_step=256,
            stage_splits=(24,),
            scoring="drift_age",
        ),
        system=SYS_S4,
    ),
    "turboras_50_s5a": ExperimentConfig(
        name="turboras_50_s5a",
        description="TurboRAS 50% (Residual Cache + S1-S4 + S5a zero-sync RoPE, no CUDA Graph)",
        algo=AlgoConfig(
            mode="residual_cache",
            sample_ratio=0.5,
            schedule_type="ras_dynamic",
            skip_num_step=256,
            stage_splits=(24,),
            scoring="drift_age",
        ),
        system=SYS_S5A,
    ),
    "turboras_50_s5": ExperimentConfig(
        name="turboras_50_s5",
        description="TurboRAS 50% Full Co-Design (Residual Cache + S1-S5 Bucketed CUDA Graphs)",
        algo=AlgoConfig(
            mode="residual_cache",
            sample_ratio=0.5,
            schedule_type="ras_dynamic",
            skip_num_step=256,
            stage_splits=(24,),
            scoring="drift_age",
        ),
        system=SYS_S5,
    ),
    "turboras_35_s5": ExperimentConfig(
        name="turboras_35_s5",
        description="TurboRAS 35% Full Co-Design (Pareto sweet spot: faster than RAS50 & better quality)",
        algo=AlgoConfig(
            mode="residual_cache",
            sample_ratio=0.35,
            schedule_type="static",
            skip_num_step=0,
            stage_splits=(24,),
            scoring="drift_age",
            overdue_age=4,
        ),
        system=SYS_S5,
    ),
    "turboras_25_s5": ExperimentConfig(
        name="turboras_25_s5",
        description="TurboRAS 25% Full Co-Design (aggressive sparsity on Pareto curve)",
        algo=AlgoConfig(
            mode="residual_cache",
            sample_ratio=0.25,
            schedule_type="static",
            skip_num_step=0,
            stage_splits=(24,),
            scoring="drift_age",
            overdue_age=5,
        ),
        system=SYS_S5,
    ),
    "turboras_15_s5": ExperimentConfig(
        name="turboras_15_s5",
        description="TurboRAS 15% Full Co-Design (extreme sparsity benchmark)",
        algo=AlgoConfig(
            mode="residual_cache",
            sample_ratio=0.15,
            schedule_type="static",
            skip_num_step=0,
            stage_splits=(24,),
            scoring="drift_age",
            overdue_age=7,
        ),
        system=SYS_S5,
    ),
    "turboras_nonuniform_35_s5": ExperimentConfig(
        name="turboras_nonuniform_35_s5",
        description="TurboRAS 35% Depth-Nonuniform (4/16/4 edge-heavy) + S1-S5",
        algo=AlgoConfig(
            mode="residual_cache",
            sample_ratio=0.35,
            schedule_type="static",
            skip_num_step=0,
            stage_splits=(4, 16, 4),
            stage_ratio_multipliers=(1.35, 0.825, 1.35),
            scoring="drift_age",
            overdue_age=4,
        ),
        system=SYS_S5,
    ),
    # --- Bayer 2D-Stratified Spatiotemporal Residual Caching (TurboRAS-Bayer) ---
    "rc1_bayer_50_s1": ExperimentConfig(
        name="rc1_bayer_50_s1",
        description="Ablation A3c: Single-stage residual cache + 2D Bayer round-robin (50%, S1)",
        algo=AlgoConfig(
            mode="residual_cache",
            sample_ratio=0.5,
            schedule_type="ras_dynamic",
            skip_num_step=256,
            stage_splits=(24,),
            scoring="bayer_rr",
        ),
        system=SYS_S1,
    ),
    "turboras_bayer_50_s5": ExperimentConfig(
        name="turboras_bayer_50_s5",
        description="TurboRAS-Bayer 50% (2D checkerboard round-robin + residual cache + S1-S5)",
        algo=AlgoConfig(
            mode="residual_cache",
            sample_ratio=0.5,
            schedule_type="static",
            skip_num_step=0,
            stage_splits=(24,),
            scoring="bayer_rr",
        ),
        system=SYS_S5,
    ),
    "turboras_bayer_35_s5": ExperimentConfig(
        name="turboras_bayer_35_s5",
        description="TurboRAS-Bayer 35% (2D Bayer round-robin + residual cache + S1-S5)",
        algo=AlgoConfig(
            mode="residual_cache",
            sample_ratio=0.35,
            schedule_type="static",
            skip_num_step=0,
            stage_splits=(24,),
            scoring="bayer_rr",
        ),
        system=SYS_S5,
    ),
    "turboras_bayer_25_s5": ExperimentConfig(
        name="turboras_bayer_25_s5",
        description="TurboRAS-Bayer 25% (exact 2x2 Bayer cycling + residual cache + S1-S5)",
        algo=AlgoConfig(
            mode="residual_cache",
            sample_ratio=0.25,
            schedule_type="static",
            skip_num_step=0,
            stage_splits=(24,),
            scoring="bayer_rr",
        ),
        system=SYS_S5,
    ),
    "turboras_bayer_15_s5": ExperimentConfig(
        name="turboras_bayer_15_s5",
        description="TurboRAS-Bayer 15% (extreme sparsity Bayer round-robin + S1-S5)",
        algo=AlgoConfig(
            mode="residual_cache",
            sample_ratio=0.15,
            schedule_type="static",
            skip_num_step=0,
            stage_splits=(24,),
            scoring="bayer_rr",
        ),
        system=SYS_S5,
    ),
    "turboras_bayer_backheavy_35_s5": ExperimentConfig(
        name="turboras_bayer_backheavy_35_s5",
        description="TurboRAS-Bayer 35% Back-Heavy (18/6 layers, 0.8x/1.6x sensitivity-guided) + S1-S5",
        algo=AlgoConfig(
            mode="residual_cache",
            sample_ratio=0.35,
            schedule_type="static",
            skip_num_step=0,
            stage_splits=(18, 6),
            stage_ratio_multipliers=(0.8, 1.6),
            scoring="bayer_rr",
        ),
        system=SYS_S5,
    ),
    "turboras_bayer_backheavy_25_s5": ExperimentConfig(
        name="turboras_bayer_backheavy_25_s5",
        description="TurboRAS-Bayer 25% Back-Heavy (18/6 layers, 0.75x/1.75x sensitivity-guided) + S1-S5",
        algo=AlgoConfig(
            mode="residual_cache",
            sample_ratio=0.25,
            schedule_type="static",
            skip_num_step=0,
            stage_splits=(18, 6),
            stage_ratio_multipliers=(0.75, 1.75),
            scoring="bayer_rr",
        ),
        system=SYS_S5,
    ),
    # --- Spatially-Contiguous Progressive Round-Robin (TurboRAS-RR, Main Co-Design Pareto Curve) ---
    "turboras_rr_50_s5": ExperimentConfig(
        name="turboras_rr_50_s5",
        description="TurboRAS-RR 50% (Contiguous RR + Residual Cache + Dynamic Schedule + S1-S5)",
        algo=AlgoConfig(
            mode="residual_cache",
            sample_ratio=0.5,
            schedule_type="ras_dynamic",
            skip_num_step=256,
            stage_splits=(24,),
            scoring="contig_rr",
        ),
        system=SYS_S5,
    ),
    "turboras_rr_35_s5": ExperimentConfig(
        name="turboras_rr_35_s5",
        description="TurboRAS-RR 35% (Contiguous RR + Progressive 4-Bucket Decay + S1-S5)",
        algo=AlgoConfig(
            mode="residual_cache",
            sample_ratio=0.35,
            schedule_type="progressive",
            skip_num_step=0,
            stage_splits=(24,),
            scoring="contig_rr",
        ),
        system=SYS_S5,
    ),
    "turboras_rr_25_s5": ExperimentConfig(
        name="turboras_rr_25_s5",
        description="TurboRAS-RR 25% (Contiguous RR + Progressive 4-Bucket Decay + S1-S5)",
        algo=AlgoConfig(
            mode="residual_cache",
            sample_ratio=0.25,
            schedule_type="progressive",
            skip_num_step=0,
            stage_splits=(24,),
            scoring="contig_rr",
        ),
        system=SYS_S5,
    ),
    "turboras_rr_15_s5": ExperimentConfig(
        name="turboras_rr_15_s5",
        description="TurboRAS-RR 15% (Contiguous RR + Progressive 4-Bucket Decay + S1-S5)",
        algo=AlgoConfig(
            mode="residual_cache",
            sample_ratio=0.15,
            schedule_type="progressive",
            skip_num_step=0,
            stage_splits=(24,),
            scoring="contig_rr",
        ),
        system=SYS_S5,
    ),
}
