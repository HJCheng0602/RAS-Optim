"""Unified Algorithmic & Co-Design Controller for Dense, RAS, and Residual Token Caching."""

import types
from contextlib import nullcontext
from typing import Dict, List, Optional, Tuple
import torch
from torch.profiler import record_function
from diffusers.models.modeling_outputs import Transformer2DModelOutput

from .config import AlgoConfig, SystemConfig
from .schedules import build_active_schedule, schedule_stats
from .system_opt import OptimizedLuminaBlock, BucketedStageGraphRunner
from .kernels.triton_ops import HAS_TRITON, prepare_freqs_real


def _build_bayer_2d_order(grid_h: int = 64, grid_w: int = 64) -> List[int]:
    """Build a 2D Bayer / bit-reversed Morton spatial stratification permutation of [0..H*W-1].

    Properties:
      - At 50% active tokens, consecutive steps alternate exact 2D checkerboard (white/black).
      - At 25% active tokens, every 2x2 neighborhood refreshes 1 distinct corner every step.
      - For any ratio rho, a sliding window [cursor, cursor+M) mod N guarantees BOTH
        minimal maximum temporal staleness (ceil(1/rho) - 1) and uniform 2D spatial coverage.
    """
    assert grid_h == grid_w and (grid_h & (grid_h - 1)) == 0, "Expected power-of-2 square grid"
    bits = grid_h.bit_length() - 1
    ranked = []
    for y in range(grid_h):
        for x in range(grid_w):
            v = 0
            xy = x ^ y
            for b in range(bits):
                # Interleave LSBs of (x^y) and y into MSBs of rank (standard Bayer matrix order)
                v = (v << 2) | (((xy >> b) & 1) << 1) | ((y >> b) & 1)
            ranked.append((v, y * grid_w + x))
    ranked.sort()
    return [idx for _, idx in ranked]


class TurboRASController:
    """Unified forward controller for LuminaNextDiT2DModel.

    Supports:
      - Dense baseline with any SystemConfig (S0-S5)
      - Single-stage or multi-stage Temporal Residual Caching (uniform or depth-nonuniform)
      - Controlled scoring ablations:
          * drift_age       (RMS input drift + age bonus + overdue refresh priority)
          * drift_only      (RMS input drift only)
          * age_round_robin (pure age priority)
          * ras_std         (previous-step noise output channel-std score, matching RAS scoring)
      - Built-in audit & profiler annotations (`TRAS|...`) for exact kernel attribution
    """

    def __init__(
        self,
        pipe,
        algo_cfg: AlgoConfig,
        sys_cfg: SystemConfig,
        total_tokens: int = 4096,
    ):
        assert len(pipe.transformer.layers) == 24, "Expected 24-layer Lumina-Next-T2I transformer"
        self.pipe = pipe
        self.algo_cfg = algo_cfg
        self.sys_cfg = sys_cfg
        self.total_tokens = total_tokens

        # Compute stage ranges from stage_splits
        self.stage_ranges: List[Tuple[int, int]] = []
        cursor = 0
        for sz in algo_cfg.stage_splits:
            self.stage_ranges.append((cursor, cursor + sz))
            cursor += sz
        assert cursor == 24

        self.schedule = build_active_schedule(algo_cfg, total_tokens=total_tokens)
        self.use_sparse = algo_cfg.mode == "residual_cache" and algo_cfg.sample_ratio < 1.0

        # Build optimized block wrappers & bucketed CUDA Graph runner
        self.opt_blocks = [
            OptimizedLuminaBlock(blk, sys_cfg, max_img_tokens=total_tokens)
            for blk in pipe.transformer.layers
        ]
        self.runner = BucketedStageGraphRunner(
            self.opt_blocks, self.stage_ranges, sys_cfg
        )

        # Runtime per-generation state
        self.step: int = 0
        self.stage_cache: List[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = [
            None
        ] * len(self.stage_ranges)
        self.prev_output: Optional[torch.Tensor] = None
        self.ras_skip_counts: Optional[torch.Tensor] = None
        self._bayer_order: Optional[torch.Tensor] = None
        self._bayer_cursor: List[int] = [0] * len(self.stage_ranges)
        if algo_cfg.scoring == "bayer_rr":
            side = int(round(total_tokens ** 0.5))
            order = _build_bayer_2d_order(side, side)
            self._bayer_order = torch.tensor(order, dtype=torch.long, device=pipe.device)
        elif algo_cfg.scoring == "contig_rr":
            self._bayer_order = torch.arange(total_tokens, dtype=torch.long, device=pipe.device)
        self._cross_mask_runtime: Optional[torch.Tensor] = None
        self._freqs_real_cache: Dict[Tuple, torch.Tensor] = {}
        self._all_valid_checked: bool = False
        self.profiling: bool = False
        self.audit: bool = False
        self.audit_rows: List[dict] = []

        # Install forward hook cleanly (preserve original for restoration)
        self._orig_forward = pipe.transformer.forward

        def _patched_forward(model, *args, **kwargs):
            return self.forward(model, *args, **kwargs)

        pipe.transformer.forward = types.MethodType(_patched_forward, pipe.transformer)
        self.reset()

    def restore(self):
        self.pipe.transformer.forward = self._orig_forward
        self.runner.clear_graphs()

    def reset(self):
        self.step = 0
        self.stage_cache = [None] * len(self.stage_ranges)
        self.prev_output = None
        self.ras_skip_counts = None
        self._bayer_cursor = [0] * len(self.stage_ranges)
        self._cross_mask_runtime = None
        self.audit_rows = []

    def _region(self, name: str):
        return record_function(f"TRAS|{name}") if self.profiling else nullcontext()

    def _select_tokens(
        self,
        stage_idx: int,
        count: int,
        x_full: torch.Tensor,
        features: torch.Tensor,
        first_stage_idx: Optional[torch.Tensor],
    ) -> torch.Tensor:
        cfg = self.algo_cfg
        if cfg.shared_stage_indices and stage_idx > 0 and first_stage_idx is not None:
            return first_stage_idx

        cached = self.stage_cache[stage_idx]
        assert cached is not None, f"Stage {stage_idx} cache uninitialized before sparse step {self.step}"
        _, old_features, age = cached
        n = x_full.shape[1]

        if cfg.scoring == "drift_age":
            drift = (features.float() - old_features.float()).square().mean(dim=(0, 2)).sqrt()
            score = drift / (drift.mean() + 1e-6) + cfg.age_weight * age.float()
            if cfg.overdue_age > 0:
                score = score + torch.where(age >= cfg.overdue_age, 1e6, 0.0)
            idx = torch.topk(score, count, sorted=False).indices.sort().values
            return idx

        if cfg.scoring == "drift_only":
            drift = (features.float() - old_features.float()).square().mean(dim=(0, 2)).sqrt()
            idx = torch.topk(drift, count, sorted=False).indices.sort().values
            return idx

        if cfg.scoring in ("bayer_rr", "contig_rr"):
            assert self._bayer_order is not None
            cur = self._bayer_cursor[stage_idx]
            end = cur + count
            if end <= n:
                raw = self._bayer_order[cur:end]
            else:
                raw = torch.cat([self._bayer_order[cur:], self._bayer_order[: end - n]], dim=0)
            self._bayer_cursor[stage_idx] = end % n
            return raw if (cfg.scoring == "contig_rr" and end <= n) else raw.sort().values

        if cfg.scoring == "age_round_robin":
            # Deterministic tie-breaking by small index ramp so round-robin stays reproducible
            tie = torch.arange(n, device=x_full.device, dtype=torch.float32) * (1e-5 / n)
            score = age.float() + tie
            idx = torch.topk(score, count, sorted=False).indices.sort().values
            return idx

        if cfg.scoring == "ras_std":
            # Mirror official RAS scoring from previous-step noise output:
            # channel std averaged over each 2x2 patch, keep lowest-std tokens (high_ratio=1.0).
            assert self.prev_output is not None
            # prev_output: [B, C, H, W], take conditional branch (index 0) or mean across CFG
            # Official RAS uses noise_pred std across channel dim (dim=1) averaged per 2x2 patch
            v_std = self.prev_output.float().std(dim=1, keepdim=True)  # [B, 1, H, W]
            patch_score = torch.nn.functional.avg_pool2d(v_std, kernel_size=2, stride=2).mean(dim=0).flatten()
            if self.ras_skip_counts is None:
                self.ras_skip_counts = torch.zeros(n, device=x_full.device, dtype=torch.float32)
            # Use corrected negative exponent so skipped tokens get LOWER score and ARE selected next!
            adj_score = patch_score * torch.exp(-cfg.starvation_scale * self.ras_skip_counts)
            # Keep lowest-score tokens (matching RAS high_ratio=1.0)
            idx = torch.topk(-adj_score, count, sorted=False).indices.sort().values
            skip_mask = torch.ones(n, device=x_full.device, dtype=torch.bool)
            skip_mask[idx] = False
            self.ras_skip_counts = torch.where(skip_mask, self.ras_skip_counts + 1.0, torch.zeros_like(self.ras_skip_counts))
            return idx

        raise ValueError(f"Unknown scoring mode: {cfg.scoring}")

    def forward(
        self,
        model,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_mask: torch.Tensor,
        image_rotary_emb: torch.Tensor,
        cross_attention_kwargs: Optional[Dict] = None,
        return_dict: bool = True,
    ):
        t = self.step
        cfg = self.algo_cfg
        scfg = self.sys_cfg
        assert 0 <= t < cfg.num_steps, f"Step {t} out of range [0, {cfg.num_steps})"

        with self._region("patch_and_condition"):
            x, mask, img_size, rope = model.patch_embedder(hidden_states, image_rotary_emb)
            rope = rope.to(x.device)
            temb = model.time_caption_embed(timestep, encoder_hidden_states, encoder_mask)
            encoder_mask_bool = encoder_mask.bool()
            if scfg.omit_image_mask and not self._all_valid_checked:
                assert mask is not None and bool(mask.bool().all().item()), "Expected all-valid image mask"
                self._all_valid_checked = True

        B, N, D = x.shape
        assert N == self.total_tokens, f"Expected {self.total_tokens} tokens, got {N}"

        # Step 0: precompute static per-prompt caches (cross-attn K/V, additive mask, self-KV buffers)
        if t == 0:
            with self._region("prepare_prompt_cache"):
                self._cross_mask_runtime = self.runner.prepare_prompt(
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_mask=encoder_mask_bool,
                    batch_size=B,
                    total_img_tokens=N,
                    use_self_kv_cache=self.use_sparse,
                )

        cross_mask_arg = self._cross_mask_runtime if scfg.cache_cross_kv else encoder_mask_bool
        enc_arg = None if scfg.cache_cross_kv else encoder_hidden_states
        base_seq_len = (cross_attention_kwargs or {}).get("base_sequence_length", None)

        use_triton_freqs = scfg.triton_fused_ops and HAS_TRITON and x.is_cuda
        freqs_full = prepare_freqs_real(rope) if use_triton_freqs else rope

        # Disable CUDA graphs while PyTorch profiler is recording (so individual kernels show up in trace)
        allow_graph = not self.profiling
        first_stage_idx: Optional[torch.Tensor] = None

        for stage_idx in range(len(self.stage_ranges)):
            count = self.schedule[t][stage_idx] if self.use_sparse else N
            is_sparse_stage = self.use_sparse and count < N
            full_input = x

            if self.use_sparse:
                with self._region("score_and_select"):
                    need_features = cfg.scoring in ("drift_age", "drift_only")
                    features = x[..., :: cfg.feature_stride].contiguous() if need_features else None
                    if is_sparse_stage:
                        idx = self._select_tokens(stage_idx, count, x, features, first_stage_idx)
                        if stage_idx == 0:
                            first_stage_idx = idx
                    else:
                        idx = None
                        if cfg.scoring in ("bayer_rr", "contig_rr"):
                            # Reset cursor on dense/reset steps for clean phase alignment
                            self._bayer_cursor[stage_idx] = 0
                with self._region("gather"):
                    if idx is not None:
                        active_input = x.index_select(1, idx)
                        z = active_input
                        freqs_stage = freqs_full.index_select(1, idx)
                    else:
                        active_input = x
                        z = x
                        freqs_stage = freqs_full
            else:
                idx = None
                active_input = x
                z = x
                freqs_stage = freqs_full

            with self._region(f"stage_{stage_idx}"):
                z = self.runner.run_stage(
                    stage_idx=stage_idx,
                    z=z,
                    temb=temb,
                    freqs_cis_or_real=freqs_stage,
                    encoder_hidden_states=enc_arg,
                    cross_attn_mask=cross_mask_arg,
                    img_attn_mask=None if scfg.omit_image_mask else mask,
                    full_seq_len=N,
                    base_sequence_length=base_seq_len,
                    use_self_kv_cache=self.use_sparse,
                    active_idx=idx,
                    is_triton_freqs=use_triton_freqs,
                    allow_graph=allow_graph,
                )

            if self.use_sparse:
                with self._region("residual_cache_and_restore"):
                    if idx is None:
                        delta = (z - active_input).detach().clone()
                        feat_save = features.detach().clone() if features is not None else torch.empty(0, device=x.device)
                        age = torch.zeros(N, dtype=torch.int32, device=x.device)
                        self.stage_cache[stage_idx] = (delta, feat_save, age)
                        x = z.clone() if scfg.cuda_graphs else z
                    else:
                        delta, old_features, age = self.stage_cache[stage_idx]
                        x = full_input + delta
                        x.index_copy_(1, idx, z)
                        delta.index_copy_(1, idx, z - active_input)
                        if features is not None:
                            old_features.index_copy_(1, idx, features.index_select(1, idx))
                        if cfg.scoring not in ("bayer_rr", "contig_rr") or self.audit:
                            age.add_(1)
                            age.index_fill_(0, idx, 0)
            else:
                x = z

            if self.audit:
                max_age = int(self.stage_cache[stage_idx][2].max().item()) if (self.use_sparse and self.stage_cache[stage_idx] is not None) else 0
                self.audit_rows.append(
                    {
                        "step": t,
                        "stage": stage_idx,
                        "count": count,
                        "max_age": max_age,
                        "finite": bool(torch.isfinite(x).all().item()),
                    }
                )

        with self._region("full_output_head"):
            x = model.norm_out(x, temb)
            h, w = img_size[0]
            p = model.patch_size
            x = x[:, :N].view(B, h // p, w // p, p, p, model.out_channels)
            output = x.permute(0, 5, 1, 3, 2, 4).flatten(4, 5).flatten(2, 3)

        if self.use_sparse and cfg.scoring == "ras_std":
            self.prev_output = output.detach()

        self.step += 1
        return Transformer2DModelOutput(sample=output) if return_dict else (output,)

    def metadata(self) -> dict:
        stage_bytes = sum(
            c[0].numel() * c[0].element_size()
            for c in self.stage_cache
            if c is not None
        )
        return {
            "algo": self.algo_cfg.to_dict(),
            "system": self.sys_cfg.to_dict(),
            "system_tag": self.sys_cfg.tag,
            "schedule": schedule_stats(self.schedule, self.algo_cfg.stage_splits, self.total_tokens),
            "captured_cuda_graphs": self.runner.num_captured_graphs,
            "stage_residual_cache_bytes": stage_bytes,
        }
