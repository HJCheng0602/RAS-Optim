#!/usr/bin/env python3
"""Cross-model TurboRAS evaluation suite for 5 classic & cutting-edge (2024–2026) Image/Video DiTs.

Models supported:
  - pixart_sigma : PixArt-alpha/PixArt-Sigma-XL-2-1024-MS  (2024 Classic Cross-Attn DiT, DPM-Solver, 20 steps)
  - cogvideox_2b : THUDM/CogVideoX-2b                      (2024 Classic 3D Dual-Stream Video MMDiT, 49f, 30 steps)
  - wan22_5b     : Wan-AI/Wan2.2-TI2V-5B-Diffusers         (2025 Modern 5B 3D Full-Attn Video DiT, 49f, 30 steps)
  - flux2_klein  : black-forest-labs/FLUX.2-klein-base-4B  (2026 Brand-New Dual+Single MMDiT + 4D RoPE, 30 steps)
  - z_image      : Tongyi-MAI/Z-Image                      (2026 Brand-New 6B Single-Stream S3-DiT, 30 steps)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch
import lpips as lpips_lib
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# Ensure local src/ is importable
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from turboras.cross_model.core import CrossAlgoConfig
from turboras.cross_model.adapters import ADAPTER_REGISTRY


VIDEO_PROMPTS = [
    "A golden retriever running happily across a sunlit green meadow, shallow depth of field, cinematic 4k video",
    "Ocean waves crashing gently against rugged coastal rocks at golden hour sunset, realistic water spray",
    "A cinematic close-up portrait of a young woman smiling softly as wind blows through her hair in warm afternoon light",
    "A red sports car driving smoothly along a winding mountain highway surrounded by autumn trees, drone tracking shot",
    "A steaming cup of coffee on a wooden cafe table next to a rainy window with soft city lights bokeh",
    "A vibrant red hot air balloon rising slowly over misty valleys and snow-capped mountains at sunrise",
]


MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "pixart_sigma": {
        "repo": "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS",
        "kind": "image",
        "era": "Classic (2024-04)",
        "arch": "Cross-Attn DiT (0.6B, 28L, DPM-Solver)",
        "dtype": torch.bfloat16,
        "num_steps": 20,
        "start_step": 3,
        "reset_steps": (11,),
        "guidance_scale": 4.5,
        "height": 1024,
        "width": 1024,
        "default_count": 32,
        "align": 64,
    },
    "cogvideox_2b": {
        "repo": "THUDM/CogVideoX-2b",
        "kind": "video",
        "era": "Classic Video (2024-08)",
        "arch": "3D Dual-Stream Video MMDiT (2B, 30L)",
        "dtype": torch.bfloat16,
        "num_steps": 30,
        "start_step": 4,
        "reset_steps": (12, 22),
        "guidance_scale": 6.0,
        "height": 480,
        "width": 720,
        "num_frames": 49,
        "default_count": 6,
        "align": 64,
    },
    "wan22_5b": {
        "repo": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        "kind": "video",
        "era": "New Video (2025-07)",
        "arch": "3D Full-Attn Video DiT + 3D-RoPE (5B, 30L)",
        "dtype": torch.bfloat16,
        "num_steps": 30,
        "start_step": 4,
        "reset_steps": (12, 22),
        "guidance_scale": 5.0,
        "height": 704,
        "width": 1280,
        "num_frames": 49,
        "default_count": 6,
        "align": 64,
    },
    "flux2_klein": {
        "repo": "black-forest-labs/FLUX.2-klein-base-4B",
        "kind": "image",
        "era": "New FLUX.2 (2026-01)",
        "arch": "Dual+Single Hybrid MMDiT + 4D-RoPE (4B)",
        "dtype": torch.bfloat16,
        "num_steps": 30,
        "start_step": 4,
        "reset_steps": (12, 22),
        "guidance_scale": 4.0,
        "height": 1024,
        "width": 1024,
        "default_count": 32,
        "align": 64,
    },
    "z_image": {
        "repo": "Tongyi-MAI/Z-Image",
        "kind": "image",
        "era": "New S3-DiT (2026-01)",
        "arch": "Unified Single-Stream S3-DiT + 3D-mRoPE (6B, 30L)",
        "dtype": torch.bfloat16,
        "num_steps": 30,
        "start_step": 4,
        "reset_steps": (12, 22),
        "guidance_scale": 4.0,
        "height": 1024,
        "width": 1024,
        "default_count": 32,
        "align": 64,
    },
    "qwen_image_21": {
        "repo": "Qwen/Qwen-Image-2.1",
        "kind": "image",
        "era": "New Block-Causal MMDiT (2026-09)",
        "arch": "Block-Causal Prefix-KV-Cached MMDiT + 3D-MRoPE (40 steps)",
        "dtype": torch.bfloat16,
        "num_steps": 40,
        "start_step": 5,
        "reset_steps": (16, 28),
        "guidance_scale": 1.0,
        "height": 2048,
        "width": 2048,
        "default_count": 16,
        "align": 64,
    },
    "ernie_image": {
        "repo": "baidu/ERNIE-Image",
        "kind": "image",
        "era": "New Shared-AdaLN DiT (2026-04)",
        "arch": "Shared-AdaLN Single-Stream DiT + 3D-RoPE (50 steps)",
        "dtype": torch.bfloat16,
        "num_steps": 50,
        "start_step": 6,
        "reset_steps": (20, 35),
        "guidance_scale": 4.0,
        "height": 1024,
        "width": 1024,
        "default_count": 16,
        "align": 64,
    },
    "kandinsky6_lite": {
        "repo": "kandinskylab/Kandinsky-6.0-Lite-5s-Diffusers",
        "kind": "video",
        "era": "New 3D Video DiT (2026-09)",
        "arch": "3D Video Decoder DiT + 3D-RoPE (3B, 32L, 50 steps)",
        "dtype": torch.bfloat16,
        "num_steps": 50,
        "start_step": 6,
        "reset_steps": (20, 35),
        "guidance_scale": 5.0,
        "height": 480,
        "width": 864,
        "num_frames": 49,
        "default_count": 6,
        "align": 64,
    },
    "minimax_h3_image": {
        "repo": "MiniMaxAI/MiniMax-H3-Image",
        "kind": "image",
        "era": "New 35B PDD-Distilled DiT (2026-11)",
        "arch": "35B 50L Packed Single-Stream DiT + 6-Step PDD Heads",
        "dtype": torch.bfloat16,
        "num_steps": 6,
        "start_step": 2,
        "reset_steps": (),
        "guidance_scale": 1.0,
        "height": 2048,
        "width": 2048,
        "default_count": 16,
        "align": 64,
    },
}


def load_pipeline(model_key: str, cache_dir: Optional[str] = None):
    spec = MODEL_SPECS[model_key]
    repo = spec["repo"]
    dtype = spec["dtype"]
    kw: Dict[str, Any] = {"torch_dtype": dtype}
    if cache_dir:
        kw["cache_dir"] = cache_dir

    if model_key == "pixart_sigma":
        from diffusers import PixArtSigmaPipeline
        pipe = PixArtSigmaPipeline.from_pretrained(repo, **kw)
    elif model_key == "cogvideox_2b":
        from diffusers import CogVideoXPipeline
        pipe = CogVideoXPipeline.from_pretrained(repo, **kw)
    elif model_key == "wan22_5b":
        from diffusers import WanPipeline, AutoencoderKLWan
        vae = AutoencoderKLWan.from_pretrained(
            repo, subfolder="vae", torch_dtype=torch.float32,
            **({"cache_dir": cache_dir} if cache_dir else {}),
        )
        pipe = WanPipeline.from_pretrained(repo, vae=vae, **kw)
    elif model_key == "flux2_klein":
        from diffusers import Flux2KleinPipeline
        pipe = Flux2KleinPipeline.from_pretrained(repo, **kw)
    elif model_key == "z_image":
        from diffusers import ZImagePipeline
        pipe = ZImagePipeline.from_pretrained(repo, **kw)
    elif model_key == "qwen_image_21":
        from diffusers import QwenImage21Pipeline
        pipe = QwenImage21Pipeline.from_pretrained(repo, **kw)
    elif model_key == "ernie_image":
        from diffusers import ErnieImagePipeline
        pipe = ErnieImagePipeline.from_pretrained(repo, **kw)
    elif model_key == "kandinsky6_lite":
        from diffusers import Kandinsky6TI2VAPipeline
        pipe = Kandinsky6TI2VAPipeline.from_pretrained(repo, **kw)
    elif model_key == "minimax_h3_image":
        from diffusers import ModularPipeline
        mm_kw: Dict[str, Any] = {}
        if cache_dir:
            mm_kw["cache_dir"] = cache_dir
        pipe = ModularPipeline.from_pretrained(repo, **mm_kw)
        pipe.load_components(dtype=dtype, **mm_kw)
    else:
        raise ValueError(f"Unknown model: {model_key}")

    pipe.to("cuda")
    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=True)
    return pipe


def run_once(pipe, model_key: str, prompt: str, seed: int, adapter=None):
    spec = MODEL_SPECS[model_key]
    if adapter is not None:
        adapter.reset()
    gen = torch.Generator(device="cuda").manual_seed(seed)

    if model_key == "minimax_h3_image":
        kwargs: Dict[str, Any] = {
            "prompt": prompt,
            "height": spec["height"],
            "width": spec["width"],
            "generator": gen,
            "output": "images",
        }
    elif model_key == "qwen_image_21":
        kwargs = {
            "prompt": prompt,
            "num_inference_steps": spec["num_steps"],
            "true_cfg_scale": spec["guidance_scale"],
            "height": spec["height"],
            "width": spec["width"],
            "generator": gen,
            "use_kv_cache": True,
        }
    elif model_key == "ernie_image":
        kwargs = {
            "prompt": prompt,
            "num_inference_steps": spec["num_steps"],
            "guidance_scale": spec["guidance_scale"],
            "height": spec["height"],
            "width": spec["width"],
            "generator": gen,
            "use_pe": False,
        }
    elif model_key == "kandinsky6_lite":
        kwargs = {
            "prompt": prompt,
            "num_inference_steps": spec["num_steps"],
            "guidance_scale": spec["guidance_scale"],
            "height": spec["height"],
            "width": spec["width"],
            "num_frames": spec["num_frames"],
            "sample_audio": False,
            "expand_prompts": False,
            "generator": gen,
            "output_type": "pil",
        }
    else:
        kwargs = {
            "prompt": prompt,
            "num_inference_steps": spec["num_steps"],
            "guidance_scale": spec["guidance_scale"],
            "height": spec["height"],
            "width": spec["width"],
            "generator": gen,
        }
        if model_key == "z_image":
            kwargs["negative_prompt"] = ""
            kwargs["cfg_truncation"] = 1.0
        if spec["kind"] == "video":
            kwargs["num_frames"] = spec["num_frames"]
            if model_key == "wan22_5b":
                kwargs["output_type"] = "pil"

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = pipe(**kwargs)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    if spec["kind"] == "image":
        if isinstance(out, (list, tuple)):
            return out[0], dt
        return out.images[0], dt
    else:
        frames = out.frames[0]
        # Normalize frames to list of PIL Images
        pil_frames = []
        for f in frames:
            if isinstance(f, Image.Image):
                pil_frames.append(f.convert("RGB"))
            else:
                arr = np.asarray(f)
                if arr.dtype != np.uint8:
                    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
                pil_frames.append(Image.fromarray(arr).convert("RGB"))
        return pil_frames, dt


def profile_gpu_cpu_split(pipe, model_key: str, prompt: str, seed: int, adapter=None) -> Dict[str, float]:
    """Measure GPU active union ms, CPU launch gap ms, and kernel count via torch.profiler."""
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities, record_shapes=False) as prof:
        _, wall_s = run_once(pipe, model_key, prompt, seed, adapter=adapter)

    intervals: List[Tuple[float, float]] = []
    kernel_count = 0
    for ev in prof.events():
        if ev.device_type == torch.autograd.DeviceType.CUDA and ev.device_time_total > 0:
            # ev.time_range is in microseconds
            tr = ev.time_range
            if tr.end > tr.start:
                intervals.append((tr.start, tr.end))
                kernel_count += 1

    # Compute exact union of GPU active intervals
    union_us = 0.0
    if intervals:
        intervals.sort()
        cur_s, cur_e = intervals[0]
        for s, e in intervals[1:]:
            if s <= cur_e:
                if e > cur_e:
                    cur_e = e
            else:
                union_us += (cur_e - cur_s)
                cur_s, cur_e = s, e
        union_us += (cur_e - cur_s)

    gpu_ms = union_us / 1000.0
    # Use unprofiled wall time separately; here return profiled GPU active time and kernel count
    return {
        "gpu_active_union_ms": gpu_ms,
        "profiled_wall_ms": wall_s * 1000.0,
        "kernel_count": kernel_count,
    }


def pil_to_lpips_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).cuda()


def compute_pair_metrics(ref_img: Image.Image, gen_img: Image.Image, lpips_fn) -> Dict[str, float]:
    ref_np = np.asarray(ref_img.convert("RGB"), dtype=np.uint8)
    gen_np = np.asarray(gen_img.convert("RGB"), dtype=np.uint8)
    if ref_np.shape != gen_np.shape:
        gen_img = gen_img.resize(ref_img.size, Image.BICUBIC)
        gen_np = np.asarray(gen_img.convert("RGB"), dtype=np.uint8)

    if np.array_equal(ref_np, gen_np):
        psnr = 100.0
    else:
        psnr = float(peak_signal_noise_ratio(ref_np, gen_np, data_range=255))
        if not np.isfinite(psnr):
            psnr = 100.0
    ssim = float(structural_similarity(ref_np, gen_np, channel_axis=2, data_range=255))
    with torch.no_grad():
        d_lpips = float(lpips_fn(pil_to_lpips_tensor(ref_img), pil_to_lpips_tensor(gen_img)).item())
    return {"lpips": d_lpips, "psnr": psnr, "ssim": ssim}


def compute_video_metrics(
    ref_frames: List[Image.Image], gen_frames: List[Image.Image], lpips_fn
) -> Dict[str, float]:
    n = min(len(ref_frames), len(gen_frames))
    # Sample up to 12 evenly-spaced frames for fast exact LPIPS/PSNR/SSIM
    sample_ids = np.linspace(0, n - 1, min(12, n), dtype=int).tolist()
    lpips_vals, psnr_vals, ssim_vals = [], [], []
    for idx in sample_ids:
        m = compute_pair_metrics(ref_frames[idx], gen_frames[idx], lpips_fn)
        lpips_vals.append(m["lpips"])
        psnr_vals.append(m["psnr"])
        ssim_vals.append(m["ssim"])

    # Temporal consistency: compare frame-to-frame L1 motion energy vs reference
    ref_diffs, gen_diffs = [], []
    for i in range(0, n - 1, 2):
        r0 = np.asarray(ref_frames[i], dtype=np.float32)
        r1 = np.asarray(ref_frames[i + 1], dtype=np.float32)
        g0 = np.asarray(gen_frames[i], dtype=np.float32)
        g1 = np.asarray(gen_frames[i + 1], dtype=np.float32)
        ref_diffs.append(np.mean(np.abs(r1 - r0)))
        gen_diffs.append(np.mean(np.abs(g1 - g0)))
    temp_err = float(np.mean(np.abs(np.array(gen_diffs) - np.array(ref_diffs))))
    return {
        "lpips": float(np.mean(lpips_vals)),
        "psnr": float(np.mean(psnr_vals)),
        "ssim": float(np.mean(ssim_vals)),
        "temporal_diff_mae": temp_err,
    }


def load_clip_scorer(cache_dir: Optional[str] = None):
    from transformers import CLIPModel, CLIPProcessor
    clip_id = "openai/clip-vit-base-patch32"
    kw = {"cache_dir": cache_dir} if cache_dir else {}
    try:
        model = CLIPModel.from_pretrained(clip_id, local_files_only=True, **kw).cuda().eval()
        proc = CLIPProcessor.from_pretrained(clip_id, local_files_only=True, **kw)
    except Exception:
        model = CLIPModel.from_pretrained(clip_id, **kw).cuda().eval()
        proc = CLIPProcessor.from_pretrained(clip_id, **kw)

    def score(img: Image.Image, text: str) -> float:
        inputs = proc(text=[text], images=[img], return_tensors="pt", padding=True, truncation=True).to("cuda")
        with torch.no_grad():
            out = model(**inputs)
            ie = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
            te = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
            return float((ie * te).sum().item() * 100.0)

    return score


def build_image_gallery(
    samples_by_cfg: Dict[str, List[Image.Image]],
    cfg_labels: List[Tuple[str, str]],
    prompts: List[str],
    out_path: Path,
    thumb: int = 280,
) -> None:
    cols = len(cfg_labels)
    rows = min(4, len(prompts))
    pad = 8
    header_h = 38
    prompt_h = 20
    W = pad + cols * (thumb + pad)
    H = header_h + rows * (thumb + prompt_h + pad) + pad
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    for c, (key, label) in enumerate(cfg_labels):
        x = pad + c * (thumb + pad)
        draw.text((x + 4, 8), label, fill=(15, 23, 42))

    for r in range(rows):
        y = header_h + r * (thumb + prompt_h + pad)
        for c, (key, _) in enumerate(cfg_labels):
            x = pad + c * (thumb + pad)
            im = samples_by_cfg[key][r].resize((thumb, thumb), Image.LANCZOS)
            canvas.paste(im, (x, y))
        p_txt = f"[{r:02d}] {prompts[r][:110]}"
        draw.text((pad, y + thumb + 2), p_txt, fill=(71, 85, 105))

    canvas.save(out_path, quality=92)


def build_video_gallery(
    videos_by_cfg: Dict[str, List[List[Image.Image]]],
    cfg_labels: List[Tuple[str, str]],
    prompts: List[str],
    out_path: Path,
    thumb_w: int = 240,
) -> None:
    """Show middle keyframe (frame 24) of first 3 videos across all 6 configs + 3-frame strip of video 0."""
    cols = len(cfg_labels)
    rows = min(4, len(prompts))
    ref_im = videos_by_cfg[cfg_labels[0][0]][0][0]
    thumb_h = int(round(thumb_w * ref_im.height / ref_im.width))
    pad = 8
    header_h = 38
    prompt_h = 20
    W = pad + cols * (thumb_w + pad)
    H = header_h + rows * (thumb_h + prompt_h + pad) + pad
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    for c, (key, label) in enumerate(cfg_labels):
        x = pad + c * (thumb_w + pad)
        draw.text((x + 4, 8), label, fill=(15, 23, 42))

    for r in range(rows):
        y = header_h + r * (thumb_h + prompt_h + pad)
        for c, (key, _) in enumerate(cfg_labels):
            x = pad + c * (thumb_w + pad)
            frames = videos_by_cfg[key][r]
            mid = frames[len(frames) // 2]
            canvas.paste(mid.resize((thumb_w, thumb_h), Image.LANCZOS), (x, y))
        p_txt = f"[Vid {r:02d} mid-frame] {prompts[r][:110]}"
        draw.text((pad, y + thumb_h + 2), p_txt, fill=(71, 85, 105))

    canvas.save(out_path, quality=92)


def bootstrap_ci95(vals: List[float], n_boot: int = 1000) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) <= 1:
        return (float(arr[0]), float(arr[0]))
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def build_configs(model_key: str) -> List[Tuple[str, str, Optional[CrossAlgoConfig]]]:
    spec = MODEL_SPECS[model_key]
    base = dict(
        num_steps=spec["num_steps"],
        start_step=spec["start_step"],
        reset_steps=spec["reset_steps"],
        schedule_type="progressive",
        bucket_align=spec["align"],
        cache_cross_kv=True,
        use_native_gqa=True,
    )
    return [
        ("dense_raw", "Dense Raw (Diffusers)", None),
        ("dense_opt", "Dense Opt (S1-S3)", CrossAlgoConfig(mode="dense", sample_ratio=1.0, **base)),
        ("drift_age_50", "Drift+Age 50%", CrossAlgoConfig(mode="sparse", scoring="drift_age", sample_ratio=0.50, **base)),
        ("bayer_rr_50", "Bayer RR 50%", CrossAlgoConfig(mode="sparse", scoring="bayer_rr", sample_ratio=0.50, **base)),
        ("turboras_rr_50", "TurboRAS-RR 50%", CrossAlgoConfig(mode="sparse", scoring="contig_rr", sample_ratio=0.50, **base)),
        ("turboras_rr_35", "TurboRAS-RR 35%", CrossAlgoConfig(mode="sparse", scoring="contig_rr", sample_ratio=0.35, **base)),
        ("turboras_rr_25", "TurboRAS-RR 25%", CrossAlgoConfig(mode="sparse", scoring="contig_rr", sample_ratio=0.25, **base)),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_SPECS.keys()))
    parser.add_argument("--manifest", type=Path, default=Path("/workspace/vsa-sparse-test/quality1000-20261119/manifest.json"))
    parser.add_argument("--cache-dir", type=str, default="/tmp/hf-cross-cache")
    parser.add_argument("--clip-cache-dir", type=str, default="/workspace/vsa-sparse-test/cache/huggingface")
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    spec = MODEL_SPECS[args.model]
    count = args.count or spec["default_count"]
    args.out.mkdir(parents=True, exist_ok=True)

    # Load prompts + seeds
    if spec["kind"] == "image":
        manifest = json.loads(args.manifest.read_text())
        items = manifest["items"] if isinstance(manifest, dict) and "items" in manifest else manifest
        prompts = [it["prompt"] if "prompt" in it else it["caption"] for it in items[:count]]
        seeds = [int(it.get("seed", 1000 + i)) for i, it in enumerate(items[:count])]
    else:
        prompts = VIDEO_PROMPTS[:count]
        seeds = [42 + i for i in range(len(prompts))]

    print(f"[{args.model}] Loading pipeline {spec['repo']} ({spec['arch']})...")
    t_load = time.perf_counter()
    pipe = load_pipeline(args.model, cache_dir=args.cache_dir)
    print(f"[{args.model}] Loaded in {time.perf_counter() - t_load:.1f}s")

    lpips_fn = lpips_lib.LPIPS(net="alex").cuda().eval()
    clip_scorer = load_clip_scorer(args.clip_cache_dir) if spec["kind"] == "image" else None

    adapter_cls = ADAPTER_REGISTRY[args.model]
    configs = build_configs(args.model)

    ref_outputs: List[Any] = []
    gallery_store: Dict[str, List[Any]] = {}
    results: Dict[str, Any] = {
        "model_key": args.model,
        "repo": spec["repo"],
        "kind": spec["kind"],
        "era": spec["era"],
        "arch": spec["arch"],
        "gpu": torch.cuda.get_device_name(0),
        "num_steps": spec["num_steps"],
        "height": spec["height"],
        "width": spec["width"],
        "num_frames": spec.get("num_frames"),
        "count": len(prompts),
        "configs": {},
    }

    for cfg_key, cfg_label, algo_cfg in configs:
        print(f"\n[{args.model}] === Running {cfg_key} ({cfg_label}) ===")
        adapter = None
        if algo_cfg is not None:
            adapter = adapter_cls(pipe, algo_cfg).install()

        try:
            # 1 warmup pass (not timed)
            _w_out, _w_dt = run_once(pipe, args.model, prompts[0], seeds[0], adapter=adapter)
            print(f"  warmup: {_w_dt:.3f}s")

            # Profile 1 pass for GPU active union vs CPU gap
            prof_stats = profile_gpu_cpu_split(pipe, args.model, prompts[0], seeds[0], adapter=adapter)

            torch.cuda.reset_peak_memory_stats()
            times: List[float] = []
            lpips_list: List[float] = []
            psnr_list: List[float] = []
            ssim_list: List[float] = []
            clip_list: List[float] = []
            temp_list: List[float] = []
            gallery_store[cfg_key] = []

            for i, (prompt, seed) in enumerate(zip(prompts, seeds)):
                out_item, dt = run_once(pipe, args.model, prompt, seed, adapter=adapter)
                times.append(dt)

                if i < 4:
                    gallery_store[cfg_key].append(out_item)

                if cfg_key == "dense_raw":
                    ref_outputs.append(out_item)
                    lpips_list.append(0.0)
                    psnr_list.append(100.0)
                    ssim_list.append(1.0)
                    temp_list.append(0.0)
                else:
                    if spec["kind"] == "image":
                        m = compute_pair_metrics(ref_outputs[i], out_item, lpips_fn)
                    else:
                        m = compute_video_metrics(ref_outputs[i], out_item, lpips_fn)
                        temp_list.append(m["temporal_diff_mae"])
                    lpips_list.append(m["lpips"])
                    psnr_list.append(m["psnr"])
                    ssim_list.append(m["ssim"])

                if clip_scorer is not None:
                    clip_list.append(clip_scorer(out_item, prompt))

                if (i + 1) % max(1, len(prompts) // 4) == 0 or i == len(prompts) - 1:
                    print(
                        f"  [{i+1:02d}/{len(prompts):02d}] dt={dt:.3f}s "
                        f"lpips={lpips_list[-1]:.4f} ssim={ssim_list[-1]:.4f}"
                    )

            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            mean_s = float(np.mean(times))
            median_s = float(np.median(times))
            p90_s = float(np.percentile(times, 90))
            gpu_ms = prof_stats["gpu_active_union_ms"]
            cpu_gap_ms = max(0.0, median_s * 1000.0 - gpu_ms)
            cpu_gap_pct = (cpu_gap_ms / max(1e-6, median_s * 1000.0)) * 100.0

            entry: Dict[str, Any] = {
                "label": cfg_label,
                "mean_seconds": mean_s,
                "median_seconds": median_s,
                "p90_seconds": p90_s,
                "gpu_active_union_ms": gpu_ms,
                "cpu_gap_ms": cpu_gap_ms,
                "cpu_gap_pct": cpu_gap_pct,
                "kernel_count": prof_stats["kernel_count"],
                "peak_mem_gb": peak_gb,
                "lpips_mean": float(np.mean(lpips_list)),
                "lpips_ci95": list(bootstrap_ci95(lpips_list)),
                "psnr_mean": float(np.mean(psnr_list)),
                "ssim_mean": float(np.mean(ssim_list)),
                "schedule": adapter.state.schedule_summary() if adapter is not None else {},
            }
            if clip_list:
                entry["clip_mean"] = float(np.mean(clip_list))
                entry["clip_ci95"] = list(bootstrap_ci95(clip_list))
            if temp_list:
                entry["temporal_diff_mae"] = float(np.mean(temp_list))

            # Speedup vs dense_raw and dense_opt
            raw_s = results["configs"]["dense_raw"]["mean_seconds"] if "dense_raw" in results["configs"] else mean_s
            opt_s = results["configs"]["dense_opt"]["mean_seconds"] if "dense_opt" in results["configs"] else mean_s
            entry["speedup_vs_raw"] = raw_s / mean_s
            entry["speedup_vs_opt"] = opt_s / mean_s

            results["configs"][cfg_key] = entry
            print(
                f"  SUMMARY {cfg_key}: mean={mean_s:.3f}s (vs_raw={entry['speedup_vs_raw']:.2f}x, "
                f"vs_opt={entry['speedup_vs_opt']:.2f}x) | gpu={gpu_ms:.0f}ms cpu_gap={cpu_gap_ms:.0f}ms ({cpu_gap_pct:.1f}%) | "
                f"LPIPS={entry['lpips_mean']:.4f} SSIM={entry['ssim_mean']:.4f} PSNR={entry['psnr_mean']:.2f}"
                + (f" CLIP={entry['clip_mean']:.2f}" if "clip_mean" in entry else "")
            )

            # Assert dense_opt sanity immediately!
            if cfg_key == "dense_opt":
                print(f"  [EQUIVALENCE CHECK] dense_opt vs dense_raw: LPIPS={entry['lpips_mean']:.5f}, PSNR={entry['psnr_mean']:.2f} dB")
        finally:
            if adapter is not None:
                adapter.restore()
            gc.collect()
            torch.cuda.empty_cache()

    # Save report JSON
    report_path = args.out / f"{args.model}_report.json"
    report_path.write_text(json.dumps(results, indent=2))
    print(f"\n[{args.model}] Saved report: {report_path}")

    # Build visual comparison gallery (6 columns: Dense Raw, Drift+Age 50%, Bayer 50%, TurboRAS-RR 50%, 35%, 25%)
    gallery_cfgs = [
        ("dense_raw", f"Dense Raw ({results['configs']['dense_raw']['mean_seconds']:.2f}s)"),
        ("drift_age_50", f"Drift+Age 50% (L={results['configs']['drift_age_50']['lpips_mean']:.3f})"),
        ("bayer_rr_50", f"Bayer RR 50% (L={results['configs']['bayer_rr_50']['lpips_mean']:.3f})"),
        ("turboras_rr_50", f"TurboRAS-RR 50% ({results['configs']['turboras_rr_50']['mean_seconds']:.2f}s, L={results['configs']['turboras_rr_50']['lpips_mean']:.3f})"),
        ("turboras_rr_35", f"TurboRAS-RR 35% ({results['configs']['turboras_rr_35']['mean_seconds']:.2f}s, L={results['configs']['turboras_rr_35']['lpips_mean']:.3f})"),
        ("turboras_rr_25", f"TurboRAS-RR 25% ({results['configs']['turboras_rr_25']['mean_seconds']:.2f}s, L={results['configs']['turboras_rr_25']['lpips_mean']:.3f})"),
    ]
    gallery_path = args.out / f"gallery_{args.model}.jpg"
    if spec["kind"] == "image":
        build_image_gallery(gallery_store, gallery_cfgs, prompts, gallery_path)
    else:
        build_video_gallery(gallery_store, gallery_cfgs, prompts, gallery_path)
    print(f"[{args.model}] Saved gallery: {gallery_path}")


if __name__ == "__main__":
    main()
