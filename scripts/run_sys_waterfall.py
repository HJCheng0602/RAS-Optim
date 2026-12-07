"""System Optimization Waterfall Benchmark (S0 -> S1 -> S2 -> S3 -> S4 -> S5) on Dense & Sparse.

Measures for each configuration:
  - Unprofiled median & mean end-to-end generation time (2 warmups + 5 timed runs)
  - GPU active kernel sum, kernel count, and inferred CPU launch gap (wall - GPU kernel time)
  - Exact model FLOPs & achieved MFU (using hardware BF16 dense peak: B300=2250 TFLOP/s, H200=989 TFLOP/s)
  - Peak GPU allocated memory
"""

import argparse
import gzip
import json
import shutil
import statistics
import time
from pathlib import Path
import torch
from torch.profiler import profile, ProfilerActivity

from turboras.config import PRESETS
from turboras.pipeline import build_experiment


# Verified dense BF16 Tensor Core peak TFLOP/s (non-sparse)
PEAK_BF16_TFLOPS = {
    "B300": 2250.0,
    "B200": 2250.0,
    "H200": 989.0,
    "H100": 989.0,
    "A100": 312.0,
}

# Exact Lumina-Next-T2I 1024x1024 30-step Dense model FLOPs (verified in 2026-11-17 trace)
# Transformer active compute + VAE + text encoder = 954.999 TFLOPs; non-transformer = ~10.66 TFLOPs
DENSE_TOTAL_TFLOPS = 955.00
NON_TRANSFORMER_TFLOPS = 10.66
TRANSFORMER_DENSE_TFLOPS = DENSE_TOTAL_TFLOPS - NON_TRANSFORMER_TFLOPS


def detect_peak_tflops(gpu_name: str) -> float:
    upper = gpu_name.upper()
    for k, v in PEAK_BF16_TFLOPS.items():
        if k in upper:
            return v
    return 989.0


def estimate_effective_tflops(ctrl) -> float:
    """Estimate exact active-token FLOPs from the step/stage schedule."""
    meta = ctrl.metadata()
    sched = meta.get("schedule")
    if sched is None:
        # Official RAS wrapper: derive from skip_token_num_list
        skips = meta.get("skip_token_num_list", [])
        if not skips:
            return DENSE_TOTAL_TFLOPS
        mean_ratio = sum(4096 - s for s in skips) / (len(skips) * 4096.0)
    else:
        mean_ratio = sched["mean_active_ratio_all_steps"]
    # Self-attn Q*K^T scales linearly with Q length M (full K=4096); QKV, Cross-Attn, MLP scale linearly with M
    return NON_TRANSFORMER_TFLOPS + TRANSFORMER_DENSE_TFLOPS * mean_ratio


def analyze_profiler(prof) -> dict:
    """Extract total CUDA kernel time (union & sum) and kernel count from PyTorch profiler."""
    events = prof.events()
    kernel_us = 0.0
    kernel_count = 0
    intervals = []
    for e in events:
        if getattr(e, "device_type", None) == torch.autograd.DeviceType.CUDA:
            dur = float(getattr(e, "device_time_total", 0.0) or getattr(e, "cuda_time_total", 0.0))
            if dur > 0:
                kernel_us += dur
                kernel_count += int(getattr(e, "count", 1))
    # Also inspect raw kineto trace events via exported trace for exact union GPU time
    return {"kernel_sum_ms_approx": kernel_us / 1000.0, "kernel_count_approx": kernel_count}


def analyze_trace_json(trace_path: Path) -> dict:
    d = json.loads(trace_path.read_text())
    events = d.get("traceEvents", [])
    kernels = [e for e in events if e.get("cat") == "kernel" and e.get("ph") == "X"]
    total_us = sum(e.get("dur", 0.0) for e in kernels)
    pairs = sorted((e["ts"], e["ts"] + e.get("dur", 0.0)) for e in kernels)
    union_us = 0.0
    end = -float("inf")
    for lo, hi in pairs:
        if hi > end:
            union_us += hi - max(lo, end)
            end = hi
    return {
        "kernel_count": len(kernels),
        "gpu_kernel_sum_ms": total_us / 1000.0,
        "gpu_kernel_union_ms": union_us / 1000.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--presets",
        nargs="+",
        default=[
            "dense_s0",
            "dense_s1",
            "dense_s2",
            "dense_s3",
            "dense_s4",
            "dense_s5a",
            "dense_s5",
            "ras50_s1",
            "ras12_5_s1",
            "rc1_50_s1",
            "turboras_50_s4",
            "turboras_50_s5a",
            "turboras_50_s5",
            "turboras_35_s5",
            "turboras_25_s5",
            "turboras_15_s5",
        ],
    )
    ap.add_argument("--prompt", type=str, default="A red surfboard lying on a sandy beach near ocean waves")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warmups", type=int, default=2)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--save-traces", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name()
    peak_tflops = detect_peak_tflops(gpu_name)
    rows = []

    with torch.inference_mode():
        for name in args.presets:
            cfg = PRESETS[name]
            print(f"\n=== Benchmarking {name} ({cfg.description}) ===", flush=True)
            pipe, ctrl = build_experiment(cfg, local_files_only=True)

            def _run_once():
                ctrl.reset()
                return pipe(
                    prompt=args.prompt,
                    num_inference_steps=30,
                    height=1024,
                    width=1024,
                    generator=torch.Generator("cuda").manual_seed(args.seed),
                ).images[0]

            # Warmup (also captures CUDA graphs if S5 enabled)
            for _ in range(args.warmups):
                _run_once()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            # Unprofiled wall-clock timing
            times = []
            for _ in range(args.iters):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _run_once()
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)

            peak_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            med_s = statistics.median(times)
            mean_s = statistics.mean(times)
            eff_tflops = estimate_effective_tflops(ctrl)
            overall_mfu = eff_tflops / (med_s * peak_tflops)

            # Profiled single run (for kernel count & GPU active union ms)
            # Note: for S5 CUDA Graphs, run WITH graph active during profiler to capture cudaGraphLaunch!
            tmp_trace = Path("/tmp") / f"turboras_trace_{name}.json"
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                _run_once()
            prof.export_chrome_trace(str(tmp_trace))
            tstats = analyze_trace_json(tmp_trace)
            if args.save_traces:
                with tmp_trace.open("rb") as src, gzip.open(args.out / f"trace_{name}.json.gz", "wb", compresslevel=5) as dst:
                    shutil.copyfileobj(src, dst)
            tmp_trace.unlink(missing_ok=True)

            cpu_gap_ms = max(0.0, med_s * 1000.0 - tstats["gpu_kernel_union_ms"])
            row = {
                "name": name,
                "description": cfg.description,
                "system_tag": cfg.system.tag,
                "algo_mode": cfg.algo.mode,
                "sample_ratio": cfg.algo.sample_ratio,
                "median_s": med_s,
                "mean_s": mean_s,
                "times_s": times,
                "est_tflops": eff_tflops,
                "overall_mfu_pct": overall_mfu * 100.0,
                "peak_mem_gb": peak_mem_gb,
                "gpu_kernel_sum_ms": tstats["gpu_kernel_sum_ms"],
                "gpu_kernel_union_ms": tstats["gpu_kernel_union_ms"],
                "cpu_gap_ms": cpu_gap_ms,
                "cpu_gap_pct": cpu_gap_ms / (med_s * 1000.0) * 100.0,
                "kernel_count": tstats["kernel_count"],
                "captured_graphs": getattr(getattr(ctrl, "runner", None), "num_captured_graphs", 0),
            }
            rows.append(row)
            print(
                f"  wall={med_s*1000:.1f}ms | gpu_union={tstats['gpu_kernel_union_ms']:.1f}ms | "
                f"cpu_gap={cpu_gap_ms:.1f}ms ({row['cpu_gap_pct']:.1f}%) | "
                f"kernels={tstats['kernel_count']} | MFU={row['overall_mfu_pct']:.2f}% | mem={peak_mem_gb:.2f}GB",
                flush=True,
            )

            del pipe, ctrl
            torch.cuda.empty_cache()

    # Add relative speedups vs dense_s0, dense_s1, and dense_s5 (if present)
    by_name = {r["name"]: r for r in rows}
    for r in rows:
        for base_k in ("dense_s0", "dense_s1", "dense_s5"):
            if base_k in by_name:
                r[f"speedup_vs_{base_k}"] = by_name[base_k]["median_s"] / r["median_s"]

    report = {
        "gpu": gpu_name,
        "peak_bf16_dense_tflops": peak_tflops,
        "prompt": args.prompt,
        "seed": args.seed,
        "results": rows,
    }
    (args.out / "waterfall_report.json").write_text(json.dumps(report, indent=2))
    print("\nWATERFALL_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
