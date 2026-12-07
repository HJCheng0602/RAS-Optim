"""Model-agnostic TurboRAS token-sparsity state, schedules, and selection policies.

Supports 2D Image DiTs and 3D Video DiTs, both batched CFG (1 transformer call/step)
and sequential CFG (2 transformer calls/step), with zero-overhead contiguous
round-robin (contig_rr), 2D/3D checkerboard (bayer_rr), and content-based (drift_age)
selection policies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import math
import torch


@dataclass
class CrossAlgoConfig:
    mode: str = "dense"              # "dense" | "sparse"
    scoring: str = "contig_rr"       # "contig_rr" | "bayer_rr" | "drift_age"
    sample_ratio: float = 0.5        # mean active ratio across sparse steps
    num_steps: int = 30
    start_step: int = 4
    reset_steps: Tuple[int, ...] = (12, 22)
    schedule_type: str = "progressive"  # "progressive" | "static"
    bucket_align: int = 64
    cache_cross_kv: bool = True
    use_native_gqa: bool = True
    use_compile: bool = False        # torch.compile(mode="reduce-overhead") / CUDA Graphs
    age_weight: float = 0.25
    overdue_age: int = 3
    feature_stride: int = 64


def _round_align(val: float, align: int, min_val: int, max_val: int) -> int:
    q = int(round(val / align)) * align
    return max(min_val, min(max_val, q))


def build_cross_schedule(cfg: CrossAlgoConfig, total_tokens: int) -> List[int]:
    """Build per-step active visual token counts for any step count and sequence length."""
    if cfg.mode == "dense" or cfg.sample_ratio >= 0.999:
        return [total_tokens] * cfg.num_steps

    reset_set = set(cfg.reset_steps)
    align = cfg.bucket_align
    min_tokens = max(align, int(total_tokens * 0.08) // align * align)
    sparse_steps = [t for t in range(cfg.num_steps) if t >= cfg.start_step and t not in reset_set]

    if not sparse_steps:
        return [total_tokens] * cfg.num_steps

    if cfg.schedule_type == "static":
        k = _round_align(total_tokens * cfg.sample_ratio, align, min_tokens, total_tokens)
        return [k if t in sparse_steps else total_tokens for t in range(cfg.num_steps)]

    # Progressive 4-bucket early-heavy decay: more tokens during structural formation
    # (early sparse steps), fewer during late refinement, matching target mean ratio.
    raw_mults = [1.35, 1.12, 0.96, 0.72]
    n_sp = len(sparse_steps)
    # Partition sparse_steps into 4 buckets
    bucket_assign = {}
    for idx, t in enumerate(sparse_steps):
        frac = idx / max(1, n_sp)
        if frac < 0.20:
            b = 0
        elif frac < 0.40:
            b = 1
        elif frac < 0.70:
            b = 2
        else:
            b = 3
        bucket_assign[t] = b

    counts_per_bucket = [0, 0, 0, 0]
    for b in bucket_assign.values():
        counts_per_bucket[b] += 1
    weighted_mean = sum(counts_per_bucket[b] * raw_mults[b] for b in range(4)) / n_sp
    scale = cfg.sample_ratio / max(1e-6, weighted_mean)
    bucket_tokens = [
        _round_align(total_tokens * raw_mults[b] * scale, align, min_tokens, total_tokens)
        for b in range(4)
    ]

    schedule = []
    for t in range(cfg.num_steps):
        if t in bucket_assign:
            schedule.append(bucket_tokens[bucket_assign[t]])
        else:
            schedule.append(total_tokens)
    return schedule


def build_nd_bayer_order(grid_shape: Tuple[int, ...], device: torch.device) -> torch.Tensor:
    """Build 2D (H, W) or 3D (T, H, W) checkerboard-interleaved token permutation."""
    if len(grid_shape) == 2:
        H, W = grid_shape
        bayer4 = (
            (0, 8, 2, 10),
            (12, 4, 14, 6),
            (3, 11, 1, 9),
            (15, 7, 13, 5),
        )
        # Prioritize exact 2x2 parity first, then 4x4 Bayer sub-order
        buckets: List[List[int]] = [[] for _ in range(16)]
        for y in range(H):
            for x in range(W):
                idx = y * W + x
                # Group by 2x2 parity (4 groups) then 4x4 sub-rank
                parity2 = (y & 1) * 2 + (x & 1)
                rank = parity2 * 4 + (bayer4[y & 3][x & 3] // 4)
                buckets[rank].append(idx)
        order = [i for b in buckets for i in b]
        return torch.tensor(order, dtype=torch.long, device=device)

    elif len(grid_shape) == 3:
        T, H, W = grid_shape
        # Exact 2x2x2 spatiotemporal checkerboard parity (8 interleaved sub-lattices)
        buckets = [[] for _ in range(8)]
        for t in range(T):
            for y in range(H):
                for x in range(W):
                    idx = (t * H + y) * W + x
                    parity = ((t & 1) << 2) | ((y & 1) << 1) | (x & 1)
                    # Interleave parity order so 50% covers opposite 3D corners
                    remap = (0, 7, 3, 4, 5, 2, 6, 1)[parity]
                    buckets[remap].append(idx)
        order = [i for b in buckets for i in b]
        return torch.tensor(order, dtype=torch.long, device=device)

    else:
        n = math.prod(grid_shape)
        return torch.arange(n, dtype=torch.long, device=device)


class CrossModelState:
    """Per-generation runtime state for TurboRAS across any DiT / MMDiT architecture."""

    def __init__(self, cfg: CrossAlgoConfig, calls_per_step: int = 1):
        self.cfg = cfg
        self.calls_per_step = calls_per_step
        self.call_idx: int = 0
        self.total_tokens: int = 0
        self.grid_shape: Tuple[int, ...] = ()
        self.schedule: List[int] = []

        # Selection state
        self.ptr: int = 0
        self.current_active_idx: Optional[torch.Tensor] = None
        self.bayer_order: Optional[torch.Tensor] = None
        self.prev_x: Optional[torch.Tensor] = None
        self.age: Optional[torch.Tensor] = None

        # Per-branch caches (supports calls_per_step = 1 batched or 2 sequential CFG)
        self.residual_caches: Dict[int, torch.Tensor] = {}
        self.kv_caches: Dict[int, Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = {}
        self.cross_kv_caches: Dict[int, Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = {}

    def reset(self) -> None:
        self.call_idx = 0
        self.ptr = 0
        self.current_active_idx = None
        self.prev_x = None
        self.age = None
        self.residual_caches.clear()
        self.kv_caches.clear()
        self.cross_kv_caches.clear()

    def begin_forward(
        self,
        vis_in: torch.Tensor,
        grid_shape: Tuple[int, ...],
    ) -> Tuple[int, int, Optional[torch.Tensor]]:
        """Called at the entry of each transformer forward pass.

        Returns:
            (step_idx, branch_idx, active_idx_or_None)
            active_idx is None on dense steps, or int64 tensor [S] on sparse steps.
        """
        B, N, D = vis_in.shape
        step_idx = self.call_idx // self.calls_per_step
        branch_idx = self.call_idx % self.calls_per_step

        if self.total_tokens != N or self.grid_shape != grid_shape or not self.schedule:
            self.total_tokens = N
            self.grid_shape = grid_shape
            self.schedule = build_cross_schedule(self.cfg, N)
            if self.cfg.scoring == "bayer_rr":
                self.bayer_order = build_nd_bayer_order(grid_shape, vis_in.device)

        if branch_idx == 0:
            active_count = self.schedule[step_idx] if step_idx < len(self.schedule) else N
            if self.cfg.mode == "dense" or active_count >= N:
                self.current_active_idx = None
                self.ptr = 0
                if self.cfg.scoring == "drift_age":
                    self.age = torch.zeros(N, device=vis_in.device, dtype=torch.int32)
                    self.prev_x = vis_in[:, :, ::self.cfg.feature_stride].detach().float()
            else:
                self.current_active_idx = self._select_active_idx(active_count, vis_in)

        return step_idx, branch_idx, self.current_active_idx

    def end_forward(self) -> None:
        self.call_idx += 1

    def _select_active_idx(self, count: int, vis_in: torch.Tensor) -> torch.Tensor:
        N = self.total_tokens
        dev = vis_in.device

        if self.cfg.scoring == "contig_rr":
            start = self.ptr
            end = start + count
            if end <= N:
                idx = torch.arange(start, end, device=dev, dtype=torch.long)
            else:
                idx = torch.cat([
                    torch.arange(start, N, device=dev, dtype=torch.long),
                    torch.arange(0, end - N, device=dev, dtype=torch.long),
                ])
            self.ptr = end % N
            return idx

        elif self.cfg.scoring == "bayer_rr":
            assert self.bayer_order is not None
            start = self.ptr
            end = start + count
            if end <= N:
                idx = self.bayer_order[start:end]
            else:
                idx = torch.cat([self.bayer_order[start:N], self.bayer_order[0:end - N]])
            self.ptr = end % N
            return idx

        elif self.cfg.scoring == "drift_age":
            feat = vis_in[:, :, ::self.cfg.feature_stride].detach().float()
            if self.prev_x is None or self.prev_x.shape != feat.shape:
                drift = feat.std(dim=(0, 2))
            else:
                drift = (feat - self.prev_x).pow(2).mean(dim=(0, 2)).sqrt()
            self.prev_x = feat

            if self.age is None or self.age.numel() != N:
                self.age = torch.zeros(N, device=dev, dtype=torch.int32)
            self.age += 1

            # Normalize drift + age priority + hard overdue boost
            drift_norm = drift / (drift.mean() + 1e-6)
            score = drift_norm + self.cfg.age_weight * self.age.float()
            if self.cfg.overdue_age > 0:
                score = score + (self.age >= self.cfg.overdue_age).float() * 100.0
            _, idx = torch.topk(score, k=count, largest=True, sorted=False)
            self.age[idx] = 0
            return idx

        else:
            raise ValueError(f"Unknown scoring mode: {self.cfg.scoring}")

    def update_residual(
        self,
        branch_idx: int,
        vis_in: torch.Tensor,
        vis_out_active: torch.Tensor,
        active_idx: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Update single-stage residual cache and return full [B, N, D] visual hidden states."""
        if self.cfg.mode == "dense":
            return vis_out_active
        if active_idx is None:
            self.residual_caches[branch_idx] = (vis_out_active - vis_in).detach()
            return vis_out_active

        delta_active = vis_out_active - vis_in[:, active_idx, :]
        res_cache = self.residual_caches[branch_idx]
        res_cache[:, active_idx, :] = delta_active
        return vis_in + res_cache

    def update_kv_cache(
        self,
        branch_idx: int,
        layer_idx: int,
        k_active: torch.Tensor,
        v_active: torch.Tensor,
        active_idx: Optional[torch.Tensor],
        prefix_len: int = 0,
        suffix_len: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update [B, H, prefix_len + N + suffix_len, D_h] full KV cache and return (k_full, v_full).

        Supports:
          - Pure visual self-attention (prefix_len=0, suffix_len=0)
          - Text-before-visual MMDiT joint attention (prefix_len=L_txt, e.g. CogVideoX / FLUX.2)
          - Visual-before-text MMDiT joint attention (suffix_len=L_txt, e.g. Z-Image)
        """
        if self.cfg.mode == "dense":
            return k_active, v_active
        branch_kv = self.kv_caches.setdefault(branch_idx, {})
        if active_idx is None:
            if layer_idx in branch_kv and branch_kv[layer_idx][0].shape == k_active.shape:
                branch_kv[layer_idx][0].copy_(k_active)
                branch_kv[layer_idx][1].copy_(v_active)
            else:
                branch_kv[layer_idx] = (k_active.contiguous(), v_active.contiguous())
            return k_active, v_active

        k_cache, v_cache = branch_kv[layer_idx]
        if prefix_len > 0:
            k_cache[:, :, :prefix_len, :] = k_active[:, :, :prefix_len, :]
            v_cache[:, :, :prefix_len, :] = v_active[:, :, :prefix_len, :]
            k_cache[:, :, prefix_len + active_idx, :] = k_active[:, :, prefix_len:, :]
            v_cache[:, :, prefix_len + active_idx, :] = v_active[:, :, prefix_len:, :]
        elif suffix_len > 0:
            s_vis = active_idx.numel()
            k_cache[:, :, active_idx, :] = k_active[:, :, :s_vis, :]
            v_cache[:, :, active_idx, :] = v_active[:, :, :s_vis, :]
            k_cache[:, :, -suffix_len:, :] = k_active[:, :, s_vis:, :]
            v_cache[:, :, -suffix_len:, :] = v_active[:, :, s_vis:, :]
        else:
            k_cache[:, :, active_idx, :] = k_active
            v_cache[:, :, active_idx, :] = v_active
        return k_cache, v_cache

    def update_kv_cache_blhd(
        self,
        branch_idx: int,
        layer_idx: int,
        k_active: torch.Tensor,
        v_active: torch.Tensor,
        active_idx: Optional[torch.Tensor],
        prefix_len: int = 0,
        suffix_len: int = 0,
        sel_pos: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update [B, L, H, D_h] full KV cache (Diffusers dispatch_attention_fn layout).

        Supports:
          - Pure visual self-attention (prefix_len=0, suffix_len=0, sel_pos=None)
          - Prefix-before-visual (prefix_len=L_txt)
          - Visual-before-suffix (suffix_len=L_txt, e.g. ERNIE-Image)
          - Arbitrary packed row indices (sel_pos, e.g. MiniMax-H3-Image)
        """
        if self.cfg.mode == "dense":
            return k_active, v_active
        branch_kv = self.kv_caches.setdefault(branch_idx, {})
        if active_idx is None:
            if layer_idx in branch_kv and branch_kv[layer_idx][0].shape == k_active.shape:
                branch_kv[layer_idx][0].copy_(k_active)
                branch_kv[layer_idx][1].copy_(v_active)
            else:
                branch_kv[layer_idx] = (k_active.contiguous(), v_active.contiguous())
            return k_active, v_active

        k_cache, v_cache = branch_kv[layer_idx]
        if sel_pos is not None:
            k_cache[:, sel_pos, :, :] = k_active
            v_cache[:, sel_pos, :, :] = v_active
        elif prefix_len > 0:
            k_cache[:, :prefix_len, :, :] = k_active[:, :prefix_len, :, :]
            v_cache[:, :prefix_len, :, :] = v_active[:, :prefix_len, :, :]
            k_cache[:, prefix_len + active_idx, :, :] = k_active[:, prefix_len:, :, :]
            v_cache[:, prefix_len + active_idx, :, :] = v_active[:, prefix_len:, :, :]
        elif suffix_len > 0:
            s_vis = active_idx.numel()
            k_cache[:, active_idx, :, :] = k_active[:, :s_vis, :, :]
            v_cache[:, active_idx, :, :] = v_active[:, :s_vis, :, :]
            k_cache[:, -suffix_len:, :, :] = k_active[:, s_vis:, :, :]
            v_cache[:, -suffix_len:, :, :] = v_active[:, s_vis:, :, :]
        else:
            k_cache[:, active_idx, :, :] = k_active
            v_cache[:, active_idx, :, :] = v_active
        return k_cache, v_cache

    def schedule_summary(self) -> Dict[str, object]:
        if not self.schedule or self.total_tokens == 0:
            return {}
        n = self.total_tokens
        ratios = [s / n for s in self.schedule]
        sparse_ratios = [r for r in ratios if r < 0.999]
        return {
            "total_tokens": n,
            "grid_shape": list(self.grid_shape),
            "num_steps": len(self.schedule),
            "mean_active_ratio_all_steps": sum(ratios) / len(ratios),
            "mean_active_ratio_sparse_steps": (
                sum(sparse_ratios) / len(sparse_ratios) if sparse_ratios else 1.0
            ),
            "unique_token_buckets": sorted(set(self.schedule)),
            "num_unique_buckets": len(set(self.schedule)),
        }
