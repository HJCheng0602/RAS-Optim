"""High-level Lumina-Next-T2I pipeline loader and ExperimentConfig applicator."""

import inspect
import textwrap
import types
from pathlib import Path
from typing import Dict, Optional, Tuple
import torch
from diffusers import LuminaText2ImgPipeline
import diffusers.pipelines.lumina.pipeline_lumina as _lumina_pipe_mod

from .config import ExperimentConfig
from .residual_cache import TurboRASController

LUMINA_MODEL_ID = "Alpha-VLLM/Lumina-Next-SFT-diffusers"
LUMINA_REVISION = "0ee5ec90043acf5cb41fe96274af36eb7fad8d95"

_ORIG_ROPE_FN = _lumina_pipe_mod.get_2d_rotary_pos_embed_lumina
_ROPE_GPU_CACHE: Dict[Tuple, torch.Tensor] = {}


def _install_zero_sync_rope_patch(pipe: LuminaText2ImgPipeline, device: str = "cuda"):
    """Eliminate Diffusers' 30x/image CPU 384x384 RoPE rebuild + 2.55GB PCIe copy + 30x host syncs.

    1. Caches get_2d_rotary_pos_embed_lumina(dim, 384, 384, linear_factor, ntk_factor) on CUDA
       (only 2 distinct tables exist across the entire denoising trajectory!).
    2. Patches pipe.__call__ to check the watershed threshold using pre-fetched CPU timestep
       scalars instead of `if current_timestep[0] < scaling_watershed:` (which triggers 30
       blocking cudaStreamSynchronize calls per image).
    """

    def _cached_rope_fn(embed_dim, crops_coords_top_left, grid_size, linear_factor=1.0, ntk_factor=1.0, **kw):
        key = (int(embed_dim), int(crops_coords_top_left), int(grid_size), float(linear_factor), float(ntk_factor), str(device))
        val = _ROPE_GPU_CACHE.get(key)
        if val is None:
            val = _ORIG_ROPE_FN(
                embed_dim,
                crops_coords_top_left,
                grid_size,
                linear_factor=linear_factor,
                ntk_factor=ntk_factor,
                **kw,
            ).to(device=device)
            _ROPE_GPU_CACHE[key] = val
        return val

    # Patch pipe.__call__ on this instance cleanly without mutating the class globally
    orig_call = LuminaText2ImgPipeline.__call__
    src = textwrap.dedent(inspect.getsource(orig_call))
    target_loop = "    with self.progress_bar(total=num_inference_steps) as progress_bar:\n        for i, t in enumerate(timesteps):"
    repl_loop = (
        "    _timesteps_cpu = timesteps.detach().cpu().tolist()\n"
        "    with self.progress_bar(total=num_inference_steps) as progress_bar:\n"
        "        for i, t in enumerate(timesteps):"
    )
    target_if = "            if current_timestep[0] < scaling_watershed:"
    repl_if = "            if (1.0 - float(_timesteps_cpu[i]) / self.scheduler.config.num_train_timesteps) < scaling_watershed:"
    assert target_loop in src and target_if in src, (
        f"Unexpected Diffusers layout: loop={target_loop in src} if={target_if in src}"
    )
    src = src.replace(target_loop, repl_loop, 1).replace(target_if, repl_if, 1)
    # Remove @torch.no_grad() decorator line if present so exec binds cleanly, then wrap with torch.no_grad
    lines = src.splitlines()
    while lines and lines[0].lstrip().startswith("@"):
        lines.pop(0)
    src = "\n".join(lines)
    glb = dict(inspect.unwrap(orig_call).__globals__)
    glb["get_2d_rotary_pos_embed_lumina"] = _cached_rope_fn
    ns = {}
    exec(compile(src, "<turboras_zero_sync_pipe_call>", "exec"), glb, ns)
    patched_call = torch.no_grad()(ns["__call__"])
    pipe.__dict__["__call__"] = types.MethodType(patched_call, pipe)
    # Note: Python resolves pipe(...) via type(pipe).__call__; subclass dynamically for instance-scoped override
    sub_cls = type(
        "TurboRASLuminaPipeline",
        (type(pipe),),
        {"__call__": patched_call},
    )
    pipe.__class__ = sub_cls


def load_lumina_pipeline(local_files_only: bool = True, device: str = "cuda") -> LuminaText2ImgPipeline:
    """Load exact pinned Lumina-Next-T2I pipeline matching the archived B300/H200 baselines."""
    pipe = LuminaText2ImgPipeline.from_pretrained(
        LUMINA_MODEL_ID,
        revision=LUMINA_REVISION,
        torch_dtype=torch.bfloat16,
        local_files_only=local_files_only,
    ).to(device)
    pipe.transformer.to(memory_format=torch.channels_last)
    pipe.vae.to(memory_format=torch.channels_last)
    pipe.set_progress_bar_config(disable=True)
    return pipe


_ORIG_RAS_SELECTION = None


def _set_ras_starvation_fix(enable: bool):
    """Toggle ONLY the anti-starvation exponent sign in Microsoft RAS scheduler (ablation A1).

    In official RAS (ras_scheduling_flow_match_euler_discrete.py:113), when high_ratio=1.0
    skips indices[-high_bar:] (highest metric), multiplying by exp(+k * drop_cnt) pushes
    skipped tokens even higher so they keep getting skipped. Flipping to exp(-k * drop_cnt)
    lowers skipped tokens' scores so they are actually refreshed.
    """
    global _ORIG_RAS_SELECTION
    from ras.schedulers.ras_scheduling_flow_match_euler_discrete import (
        RASFlowMatchEulerDiscreteScheduler,
    )

    if _ORIG_RAS_SELECTION is None:
        _ORIG_RAS_SELECTION = RASFlowMatchEulerDiscreteScheduler.ras_selection

    if not enable:
        RASFlowMatchEulerDiscreteScheduler.ras_selection = _ORIG_RAS_SELECTION
        return

    src = textwrap.dedent(inspect.getsource(_ORIG_RAS_SELECTION))
    target = "torch.exp(ras_manager.MANAGER.starvation_scale * self.drop_cnt)"
    assert target in src, f"Could not locate starvation exp expression in ras_selection:\n{src[:800]}"
    patched = src.replace(target, "torch.exp(-ras_manager.MANAGER.starvation_scale * self.drop_cnt)", 1)
    ns = {}
    exec(compile(patched, "<ras_starvation_fix>", "exec"), dict(_ORIG_RAS_SELECTION.__globals__), ns)
    RASFlowMatchEulerDiscreteScheduler.ras_selection = ns["ras_selection"]


def _omit_ras_image_mask(pipe):
    """Apply S1 (all-valid image mask removal) to official RAS processor for fair comparison."""
    cls = type(pipe.transformer.layers[0].attn1.processor)
    original = cls.__call__
    if getattr(original, "_turboras_nomask", False):
        return
    src = textwrap.dedent(inspect.getsource(original))
    start = src.index("    attention_mask = attention_mask.bool()")
    end = src.index("    if (not ras_manager.MANAGER.replace_with_flash_attn)", start)
    replacement = (
        "    if key_rotary_emb is not None:\n"
        "        if not getattr(self, '_all_valid_checked', False):\n"
        "            assert attention_mask is not None and bool(attention_mask.bool().all().item())\n"
        "            self._all_valid_checked = True\n"
        "        attention_mask = None\n"
        "    else:\n"
        + textwrap.indent(src[start:end], "    ")
    )
    src = src[:start] + replacement + src[end:]
    ns = {}
    exec(compile(src, "<ras_nomask_proc>", "exec"), dict(original.__globals__), ns)
    cls.__call__ = ns[original.__name__]
    cls.__call__._turboras_nomask = True


class OfficialRASWrapper:
    """Thin adapter exposing reset()/metadata() identically to TurboRASController."""

    def __init__(self, pipe, exp_cfg: ExperimentConfig):
        from ras.utils import ras_manager
        from ras.utils.lumina_next_t2i.update_pipeline_lumina import update_lumina_pipeline

        self.pipe = pipe
        self.exp_cfg = exp_cfg
        self.m = ras_manager.MANAGER
        a = exp_cfg.algo
        self.m.patch_size = 2
        self.m.scheduler_start_step = a.start_step
        self.m.scheduler_end_step = a.end_step
        self.m.metric = "std"
        self.m.error_reset_steps = list(a.reset_steps)
        self.m.sample_ratio = a.sample_ratio
        self.m.starvation_scale = a.starvation_scale
        self.m.high_ratio = a.high_ratio
        self.m.num_steps = a.num_steps
        self.m.skip_num_step = a.skip_num_step
        self.m.skip_num_step_length = a.skip_num_step_length if a.skip_num_step else 0
        self.m.height = 1024
        self.m.weight = 1024
        self.m.replace_with_flash_attn = False
        self.m.enable_index_fusion = False
        self.m.skip_token_num_list = []
        self.m.generate_skip_token_list()

        self.pipe = update_lumina_pipeline(self.pipe)
        _set_ras_starvation_fix(a.mode == "ras_starvation_fix")
        if exp_cfg.system.omit_image_mask:
            _omit_ras_image_mask(self.pipe)
        self.reset()

    def reset(self):
        self.m.reset_cache()

    def metadata(self) -> dict:
        return {
            "algo": self.exp_cfg.algo.to_dict(),
            "system": self.exp_cfg.system.to_dict(),
            "skip_token_num_list": list(self.m.skip_token_num_list),
        }


def build_experiment(
    exp_cfg: ExperimentConfig,
    local_files_only: bool = True,
    device: str = "cuda",
):
    """Load Lumina-Next-T2I and attach the requested algorithm + system stack."""
    pipe = load_lumina_pipeline(local_files_only=local_files_only, device=device)
    if exp_cfg.algo.mode in ("ras_orig", "ras_starvation_fix"):
        ctrl = OfficialRASWrapper(pipe, exp_cfg)
        return ctrl.pipe, ctrl

    if exp_cfg.system.eliminate_host_sync_rope:
        _install_zero_sync_rope_patch(pipe, device=device)

    ctrl = TurboRASController(pipe, exp_cfg.algo, exp_cfg.system)
    if exp_cfg.system.torch_compile and not exp_cfg.system.cuda_graphs:
        pipe.transformer = torch.compile(
            pipe.transformer, mode=exp_cfg.system.torch_compile_mode
        )
    return pipe, ctrl
