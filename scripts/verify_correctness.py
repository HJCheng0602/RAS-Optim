"""End-to-end numerical correctness & Triton microbenchmark verification for S1-S5.

Checks:
  1. All 6 custom Triton kernels vs PyTorch reference across S in {4096, 2048, 1024}
  2. End-to-end 30-step Lumina-Next-T2I latent & pixel accuracy for Dense S1 -> S2 -> S3 -> S4 -> S5
  3. Exact equivalence between TurboRAS 50% eager (S1) and co-designed S4/S5 (CUDA Graphs)
"""

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from turboras.config import PRESETS
from turboras.kernels.verify_kernels import run_all_kernel_checks
from turboras.pipeline import build_experiment


def _gen(pipe, ctrl, prompt: str, seed: int):
    ctrl.reset()
    latents = pipe(
        prompt=prompt,
        num_inference_steps=30,
        height=1024,
        width=1024,
        generator=torch.Generator("cuda").manual_seed(seed),
        output_type="latent",
    ).images
    ctrl.reset()
    img = pipe(
        prompt=prompt,
        num_inference_steps=30,
        height=1024,
        width=1024,
        generator=torch.Generator("cuda").manual_seed(seed),
        output_type="pil",
    ).images[0]
    return latents.detach().clone(), np.asarray(img.convert("RGB"), dtype=np.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prompt", type=str, default="A red surfboard lying on a sandy beach near ocean waves")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--local-files-only", action="store_true", default=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print("=== 1. Triton Kernel Unit Tests & Microbenchmarks ===", flush=True)
    kernel_report = run_all_kernel_checks(seq_lens=(4096, 2048, 1024))
    (args.out / "kernel_verification.json").write_text(json.dumps(kernel_report, indent=2))
    print(json.dumps(kernel_report, indent=2), flush=True)

    print("\n=== 2. End-to-End Dense S1..S5 Equivalence ===", flush=True)
    e2e = {"prompt": args.prompt, "seed": args.seed, "dense_vs_s1": {}, "sparse_s5_vs_s1": {}}
    with torch.inference_mode():
        pipe, ctrl = build_experiment(PRESETS["dense_s1"], local_files_only=args.local_files_only)
        ref_lat, ref_px = _gen(pipe, ctrl, args.prompt, args.seed)
        del pipe, ctrl
        torch.cuda.empty_cache()

        for name in ("dense_s2", "dense_s3", "dense_s4", "dense_s5"):
            pipe, ctrl = build_experiment(PRESETS[name], local_files_only=args.local_files_only)
            # Run once to capture graphs (if S5), then verify a second clean run
            _gen(pipe, ctrl, args.prompt, args.seed)
            lat, px = _gen(pipe, ctrl, args.prompt, args.seed)
            lat_max = float((lat.float() - ref_lat.float()).abs().max().item())
            lat_mae = float((lat.float() - ref_lat.float()).abs().mean().item())
            px_max = int(np.abs(px - ref_px).max())
            px_mae = float(np.abs(px - ref_px).mean())
            e2e["dense_vs_s1"][name] = {
                "latent_max_abs_err": lat_max,
                "latent_mean_abs_err": lat_mae,
                "pixel_max_abs_err": px_max,
                "pixel_mean_abs_err": px_mae,
                "captured_graphs": ctrl.runner.num_captured_graphs,
            }
            print(f"  {name}: {e2e['dense_vs_s1'][name]}", flush=True)
            del pipe, ctrl
            torch.cuda.empty_cache()

        print("\n=== 3. End-to-End Sparse Residual Cache (S1 vs S4 vs S5) ===", flush=True)
        pipe, ctrl = build_experiment(PRESETS["rc1_50_s1"], local_files_only=args.local_files_only)
        sp_ref_lat, sp_ref_px = _gen(pipe, ctrl, args.prompt, args.seed)
        del pipe, ctrl
        torch.cuda.empty_cache()

        for name in ("turboras_50_s4", "turboras_50_s5"):
            pipe, ctrl = build_experiment(PRESETS[name], local_files_only=args.local_files_only)
            _gen(pipe, ctrl, args.prompt, args.seed)
            lat, px = _gen(pipe, ctrl, args.prompt, args.seed)
            e2e["sparse_s5_vs_s1"][name] = {
                "latent_max_abs_err": float((lat.float() - sp_ref_lat.float()).abs().max().item()),
                "latent_mean_abs_err": float((lat.float() - sp_ref_lat.float()).abs().mean().item()),
                "pixel_max_abs_err": int(np.abs(px - sp_ref_px).max()),
                "pixel_mean_abs_err": float(np.abs(px - sp_ref_px).mean()),
                "captured_graphs": ctrl.runner.num_captured_graphs,
            }
            print(f"  {name}: {e2e['sparse_s5_vs_s1'][name]}", flush=True)
            del pipe, ctrl
            torch.cuda.empty_cache()

    (args.out / "e2e_verification.json").write_text(json.dumps(e2e, indent=2))
    print("\nALL_VERIFICATION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
