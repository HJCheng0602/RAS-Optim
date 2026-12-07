"""Token budget schedule construction for dense, dynamic RAS, static, and depth-nonuniform modes."""

from typing import List, Tuple
from .config import AlgoConfig


def _round_to_multiple(val: int, multiple: int, lo: int, hi: int) -> int:
    if multiple <= 1:
        return max(lo, min(hi, int(val)))
    rounded = int(round(val / multiple)) * multiple
    return max(lo, min(hi, rounded))


def build_active_schedule(cfg: AlgoConfig, total_tokens: int = 4096) -> List[List[int]]:
    """Build per-step, per-stage active token counts: shape [num_steps][num_stages].

    Guarantees:
      - Dense steps (t < start_step, t >= end_step, or t in reset_steps) use total_tokens.
      - Sparse step counts are clamped to [min_tokens, total_tokens] and aligned cleanly
        for Tensor Core efficiency (multiple of 64/128 where applicable).
      - For ras_dynamic with sample_ratio=0.5, skip_num_step=256, matches official RAS
        and the archived 2026-11-19 controlled baseline step-for-step.
    """
    num_stages = len(cfg.stage_splits)
    assert sum(cfg.stage_splits) == 24, f"Expected 24 layers, got {cfg.stage_splits}"

    if cfg.mode == "dense" or cfg.sample_ratio >= 1.0:
        return [[total_tokens] * num_stages for _ in range(cfg.num_steps)]

    reset_set = set(cfg.reset_steps)
    min_tokens = max(128, cfg.bucket_align)

    # First compute step-level average active token count
    step_counts: List[int] = []
    base_skip = int(round((1.0 - cfg.sample_ratio) * total_tokens))
    for t in range(cfg.num_steps):
        if t < cfg.start_step or t >= cfg.end_step or t in reset_set:
            step_counts.append(total_tokens)
            continue

        if cfg.schedule_type == "ras_dynamic" and cfg.skip_num_step > 0 and cfg.skip_num_step_length > 0:
            # Exact official RAS formula used in Lumina_Next_T2I_example.sh & layergroups.py
            # Note: at step t, block_idx = t // skip_num_step_length; centered around 4
            skip = base_skip + cfg.skip_num_step * (t // cfg.skip_num_step_length - 4)
            active = total_tokens - skip
            active = max(min_tokens, min(total_tokens, active))
        elif cfg.schedule_type == "bucketed_dynamic" and cfg.skip_num_step > 0:
            skip = base_skip + cfg.skip_num_step * (t // max(cfg.skip_num_step_length, 1) - 4)
            active = _round_to_multiple(total_tokens - skip, cfg.bucket_align, min_tokens, total_tokens)
        elif cfg.schedule_type == "progressive":
            # 4-bucket progressive decay: more tokens during early structure-forming steps (4-11),
            # fewer tokens in late refinement steps (20-29), normalized so mean sparse ratio ~= sample_ratio.
            # Multipliers across [4..7, 8..11, 13..19, 20..29] (weighted mean = 1.0 over 24 sparse steps):
            # 4*1.40 + 4*1.15 + 7*1.00 + 9*0.75 = 5.6 + 4.6 + 7.0 + 6.75 = 23.95 / 24 ~= 0.998
            if t < 8:
                mult = 1.40
            elif t < 12:
                mult = 1.15
            elif t < 20:
                mult = 1.00
            else:
                mult = 0.75
            active = _round_to_multiple(
                int(round(cfg.sample_ratio * mult * total_tokens)),
                128,
                min_tokens,
                total_tokens,
            )
        else:
            # Static ratio across all sparse steps -> only 2 CUDA Graph buckets (dense + sparse)!
            active = _round_to_multiple(
                int(round(cfg.sample_ratio * total_tokens)),
                64,
                min_tokens,
                total_tokens,
            )
        step_counts.append(active)

    # Distribute across stages (uniform or depth-nonuniform weighted to preserve exact average FLOPs)
    if cfg.stage_ratio_multipliers is None:
        return [[c] * num_stages for c in step_counts]

    mults = cfg.stage_ratio_multipliers
    assert len(mults) == num_stages, "stage_ratio_multipliers must match stage_splits length"
    weighted_mean = sum(s * m for s, m in zip(cfg.stage_splits, mults)) / sum(cfg.stage_splits)
    norm_mults = [m / weighted_mean for m in mults]

    schedule: List[List[int]] = []
    for c in step_counts:
        if c >= total_tokens:
            schedule.append([total_tokens] * num_stages)
        else:
            stage_c = [
                _round_to_multiple(int(round(c * m)), 64, min_tokens, total_tokens)
                for m in norm_mults
            ]
            schedule.append(stage_c)
    return schedule


def schedule_stats(schedule: List[List[int]], stage_splits: Tuple[int, ...], total_tokens: int = 4096) -> dict:
    """Summarize effective FLOP-weighted active token ratio and unique bucket count."""
    total_layers = sum(stage_splits)
    step_weighted = [
        sum(c * s for c, s in zip(row, stage_splits)) / total_layers
        for row in schedule
    ]
    sparse_steps = [w for w in step_weighted if w < total_tokens]
    unique_buckets = sorted({c for row in schedule for c in row})
    return {
        "mean_active_ratio_all_steps": sum(step_weighted) / (len(step_weighted) * total_tokens),
        "mean_active_ratio_sparse_steps": (
            sum(sparse_steps) / (len(sparse_steps) * total_tokens) if sparse_steps else 1.0
        ),
        "num_dense_steps": len(schedule) - len(sparse_steps),
        "num_sparse_steps": len(sparse_steps),
        "unique_token_buckets": unique_buckets,
        "num_unique_buckets": len(unique_buckets),
        "active_tokens_by_step_stage": schedule,
    }
