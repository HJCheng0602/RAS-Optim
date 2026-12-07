"""Generate publication-quality figures for the TurboRAS capstone report.

Figures produced (when corresponding JSON inputs exist):
  1. fig1_system_waterfall.png     - Stacked GPU active vs CPU launch gap across S0..S5 + MFU curve
  2. fig2_pareto_frontier.png      - Speed-Quality Pareto frontier (Latency vs FID & LPIPS: RAS vs TurboRAS)
  3. fig3_algo_ablation.png        - Controlled algorithmic attribution (A0 RAS -> A1 -> A2 -> A3 -> A4)
  4. fig4_layer_sensitivity.png    - 24-layer x 30-step temporal residual sensitivity heatmap + layer profile
  5. fig5_triton_microbench.png    - Per-kernel Triton speedup over PyTorch baseline
"""

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 9.5,
        "figure.dpi": 180,
        "axes.grid": True,
        "grid.alpha": 0.28,
    }
)


def plot_waterfall(waterfall_path: Path, out_dir: Path):
    d = json.loads(waterfall_path.read_text())
    rows = d["results"]
    names = [r["name"] for r in rows]
    gpu_ms = [r["gpu_kernel_union_ms"] for r in rows]
    cpu_ms = [r["cpu_gap_ms"] for r in rows]
    mfus = [r["overall_mfu_pct"] for r in rows]

    fig, ax1 = plt.subplots(figsize=(max(10, len(names) * 0.85), 5.2))
    x = np.arange(len(names))
    b1 = ax1.bar(x, gpu_ms, width=0.58, label="GPU Active Kernel Time (ms)", color="#2563eb")
    b2 = ax1.bar(x, cpu_ms, width=0.58, bottom=gpu_ms, label="CPU Launch / Stall Gap (ms)", color="#f97316", alpha=0.88)

    for i, (g, c) in enumerate(zip(gpu_ms, cpu_ms)):
        tot = g + c
        ax1.text(i, tot + max(gpu_ms) * 0.015, f"{tot:.0f}ms", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.set_ylabel("End-to-End Latency per 1024×1024 Image (ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=32, ha="right")
    ax1.set_title(f"System Co-Design Waterfall & CPU Launch Gap Elimination ({d['gpu']})")

    ax2 = ax1.twinx()
    ax2.plot(x, mfus, color="#10b981", marker="o", linewidth=2.2, label="Overall MFU (%)")
    ax2.set_ylabel("Overall BF16 Dense MFU (%)", color="#059669")
    ax2.tick_params(axis="y", labelcolor="#059669")
    ax2.grid(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_system_waterfall.png")
    plt.close(fig)


def plot_pareto(quality_path: Path, out_dir: Path):
    d = json.loads(quality_path.read_text())
    groups = d.get("groups", {})
    if not groups:
        return

    ras_pts, ours_pts, dense_pts = [], [], []
    for name, g in groups.items():
        gen = g.get("generation", {})
        lat = gen.get("mean_seconds")
        fid = g.get("FID")
        lp = g.get("LPIPS_vs_dense", {}).get("mean", 0.0)
        if lat is None:
            continue
        pt = (name, lat, fid, lp)
        if name.startswith("dense"):
            dense_pts.append(pt)
        elif name.startswith("ras"):
            ras_pts.append(pt)
        else:
            ours_pts.append(pt)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    for ax, idx, ylabel, title in [
        (axes[0], 2, "FID ↓ (COCO 2017 val, N=1000)", "Latency vs FID Pareto Frontier"),
        (axes[1], 3, "Paired LPIPS vs Dense ↓", "Latency vs LPIPS Pareto Frontier"),
    ]:
        for pts, label, color, marker in [
            (dense_pts, "Dense Baseline", "#111827", "s"),
            (ras_pts, "Microsoft RAS", "#dc2626", "^"),
            (ours_pts, "TurboRAS (Ours)", "#2563eb", "o"),
        ]:
            valid = [p for p in pts if p[idx] is not None]
            if not valid:
                continue
            valid.sort(key=lambda p: p[1])
            xs = [p[1] for p in valid]
            ys = [p[idx] for p in valid]
            ax.plot(xs, ys, color=color, marker=marker, linewidth=2.0, markersize=7, label=label)
            for p in valid:
                ax.annotate(p[0], (p[1], p[idx]), textcoords="offset points", xytext=(5, 5), fontsize=8)
        ax.set_xlabel("Mean Generation Latency (seconds / image) ↓")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_pareto_frontier.png")
    plt.close(fig)


def plot_ablation(ablation_path: Path, out_dir: Path):
    d = json.loads(ablation_path.read_text())
    groups = d.get("groups", {})
    names = list(groups.keys())
    lpips_means = [groups[n]["LPIPS_vs_dense"]["mean"] for n in names]
    lpips_lo = [groups[n]["LPIPS_vs_dense"]["mean"] - groups[n]["LPIPS_vs_dense"]["ci95"][0] for n in names]
    lpips_hi = [groups[n]["LPIPS_vs_dense"]["ci95"][1] - groups[n]["LPIPS_vs_dense"]["mean"] for n in names]

    fig, ax = plt.subplots(figsize=(max(8.5, len(names) * 1.1), 4.6))
    x = np.arange(len(names))
    colors = ["#dc2626" if n.startswith("ras") else "#2563eb" for n in names]
    ax.bar(x, lpips_means, yerr=[lpips_lo, lpips_hi], capsize=4, color=colors, alpha=0.88, width=0.58)
    for i, m in enumerate(lpips_means):
        ax.text(i, m + lpips_hi[i] + 0.004, f"{m:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=24, ha="right")
    ax.set_ylabel("Paired LPIPS vs Dense ↓ (95% Bootstrap CI)")
    ax.set_title(f"Algorithmic Attribution Ablation (N={d.get('count', 64)} COCO Prompts, 50% Active Budget)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_algo_ablation.png")
    plt.close(fig)


def plot_sensitivity(sens_path: Path, out_dir: Path):
    d = json.loads(sens_path.read_text())
    mat = np.asarray(d["matrix_rel_change"], dtype=np.float64)[1:, :]  # steps 1..29
    layer_mean = np.asarray(d["layer_mean_rel_change_steps_4_to_29"], dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5), gridspec_kw={"width_ratios": [1.35, 1.0]})
    im = ax1.imshow(mat, aspect="auto", origin="lower", cmap="viridis")
    ax1.set_xlabel("Transformer Layer Index (0..23)")
    ax1.set_ylabel("Denoising Step (1..29)")
    ax1.set_title("Temporal Residual Relative Change ||Δ(t) − Δ(t−1)|| / ||Δ(t)||")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    ax2.plot(np.arange(len(layer_mean)), layer_mean, marker="o", linewidth=2.0, color="#2563eb")
    ax2.set_xlabel("Transformer Layer Index (0..23)")
    ax2.set_ylabel("Mean Relative Residual Drift (Steps 4–29)")
    ax2.set_title("Layer-Wise Temporal Sensitivity Profile")
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_layer_sensitivity.png")
    plt.close(fig)


def plot_triton_microbench(kernel_path: Path, out_dir: Path):
    d = json.loads(kernel_path.read_text())
    cases = d.get("cases", {})
    if not cases:
        return
    seq_lens = sorted(cases.keys(), key=lambda s: int(s), reverse=True)
    ops = list(cases[seq_lens[0]].keys())

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(ops))
    w = 0.25
    for idx, sl in enumerate(seq_lens):
        sp = [cases[sl][op]["speedup"] for op in ops]
        bars = ax.bar(x + (idx - 1) * w, sp, width=w, label=f"S={sl}")
        for b, val in zip(bars, sp):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.08, f"{val:.1f}×", ha="center", va="bottom", fontsize=8)
    ax.axhline(1.0, color="#6b7280", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(ops, rotation=20, ha="right")
    ax.set_ylabel("Kernel Speedup vs PyTorch Reference (×)")
    ax.set_title(f"Custom Triton Fused Kernel Microbenchmarks ({d.get('gpu', 'GPU')})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_triton_microbench.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--waterfall", type=Path)
    ap.add_argument("--quality", type=Path)
    ap.add_argument("--ablation", type=Path)
    ap.add_argument("--sensitivity", type=Path)
    ap.add_argument("--kernels", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.waterfall and args.waterfall.exists():
        plot_waterfall(args.waterfall, args.out)
    if args.quality and args.quality.exists():
        plot_pareto(args.quality, args.out)
    if args.ablation and args.ablation.exists():
        plot_ablation(args.ablation, args.out)
    if args.sensitivity and args.sensitivity.exists():
        plot_sensitivity(args.sensitivity, args.out)
    if args.kernels and args.kernels.exists():
        plot_triton_microbench(args.kernels, args.out)
    print("FIGURES_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
