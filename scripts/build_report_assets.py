"""Aggregate all archived + new B300 experiments into master JSONs and generate all capstone figures."""

import argparse
import json
import textwrap
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.fontsize": 9.0,
        "figure.dpi": 200,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def build_master_coco1000(ref_dir: Path, lg_dir: Path, full_dir: Path, waterfall_path: Path) -> dict:
    old_q = json.loads((ref_dir / "quality-report.json").read_text())
    lg_q = json.loads((lg_dir / "quality-report.json").read_text())
    new_q = json.loads((full_dir / "quality_report.json").read_text())
    wf = json.loads(waterfall_path.read_text())
    wf_by_name = {r["name"]: r for r in wf["results"]}

    dense_s0_s = wf_by_name["dense_s0"]["median_s"]
    dense_s1_s = old_q["groups"]["dense"]["generation"]["mean_seconds"]
    dense_s5_s = new_q["groups"]["dense_s5"]["generation"]["mean_seconds"]
    dense_fid = old_q["groups"]["dense"]["FID"]

    rows = []

    def add_row(key, label, category, mean_s, fid, sfid, clip, clip_ci, lpips, lpips_ci, mfu=None, mem_gb=None, source=""):
        rows.append(
            {
                "key": key,
                "label": label,
                "category": category,
                "mean_seconds": mean_s,
                "speedup_vs_s0": dense_s0_s / mean_s,
                "speedup_vs_s1": dense_s1_s / mean_s,
                "speedup_vs_s5": dense_s5_s / mean_s,
                "FID": fid,
                "FID_delta_pct": 100.0 * (fid / dense_fid - 1.0),
                "sFID": sfid,
                "CLIP": clip,
                "CLIP_ci95": clip_ci,
                "LPIPS": lpips,
                "LPIPS_ci95": lpips_ci,
                "mfu_pct": mfu,
                "peak_mem_gb": mem_gb,
                "source": source,
            }
        )

    # Dense baselines
    add_row(
        "dense_s0",
        "Diffusers Dense (S0)",
        "dense",
        dense_s0_s,
        dense_fid,
        old_q["groups"]["dense"]["sFID"],
        old_q["groups"]["dense"]["CLIP_cosine_x100"]["mean"],
        old_q["groups"]["dense"]["CLIP_cosine_x100"]["ci95"],
        0.0,
        [0.0, 0.0],
        wf_by_name["dense_s0"]["overall_mfu_pct"],
        wf_by_name["dense_s0"]["peak_mem_gb"],
        "B300 S0 timing + COCO-1000 dense reference",
    )
    add_row(
        "dense_s1",
        "Clean Dense (S1)",
        "dense",
        dense_s1_s,
        dense_fid,
        old_q["groups"]["dense"]["sFID"],
        old_q["groups"]["dense"]["CLIP_cosine_x100"]["mean"],
        old_q["groups"]["dense"]["CLIP_cosine_x100"]["ci95"],
        0.0,
        [0.0, 0.0],
        wf_by_name["dense_s1"]["overall_mfu_pct"],
        wf_by_name["dense_s1"]["peak_mem_gb"],
        "Archived B300 COCO-1000 baseline (2026-11-19)",
    )
    g_d5 = new_q["groups"]["dense_s5"]
    add_row(
        "dense_s5",
        "Systems-Opt Dense (S5)",
        "dense_opt",
        g_d5["generation"]["mean_seconds"],
        g_d5["FID"],
        g_d5["sFID"],
        g_d5["CLIP_cosine_x100"]["mean"],
        g_d5["CLIP_cosine_x100"]["ci95"],
        g_d5["LPIPS_vs_dense"]["mean"],
        g_d5["LPIPS_vs_dense"]["ci95"],
        wf_by_name["dense_s5"]["overall_mfu_pct"],
        g_d5["generation"]["peak_allocated_gb"],
        "New B300 COCO-1000 run (2026-12-07)",
    )

    # Official RAS baselines
    for rkey, label, wkey in [
        ("ras50", "Microsoft RAS 50% (S1)", "ras50_s1"),
        ("ras12_5", "Microsoft RAS 12.5% (S1)", "ras12_5_s1"),
    ]:
        g = old_q["groups"][rkey]
        add_row(
            rkey,
            label,
            "ras",
            g["generation"]["mean_seconds"],
            g["FID"],
            g["sFID"],
            g["CLIP_cosine_x100"]["mean"],
            g["CLIP_cosine_x100"]["ci95"],
            g["LPIPS_vs_dense"]["mean"],
            g["LPIPS_vs_dense"]["ci95"],
            wf_by_name.get(wkey, {}).get("overall_mfu_pct"),
            wf_by_name.get(wkey, {}).get("peak_mem_gb"),
            "Archived B300 COCO-1000 baseline (2026-11-19)",
        )

    # Prior 4-group prototype
    g4 = lg_q["groups"]["group50"]
    add_row(
        "group50_prev",
        "4-Group Drift+Age 50% (S1)",
        "prior_proto",
        g4["generation"]["mean_seconds"],
        g4["FID"],
        g4["sFID"],
        g4["CLIP"]["mean"],
        g4["CLIP"]["ci95"],
        g4["LPIPS_vs_dense"]["mean"],
        g4["LPIPS_vs_dense"]["ci95"],
        None,
        g4["generation"].get("peak_allocated_bytes", 0) / (1024 ** 3),
        "Archived B300 COCO-1000 prototype (2026-11-19)",
    )

    # TurboRAS-RR Co-Design Pareto Curve (S1-S5)
    for pkey, label in [
        ("turboras_rr_50_s5", "TurboRAS-RR 50% (S5)"),
        ("turboras_rr_35_s5", "TurboRAS-RR 35% (S5)"),
        ("turboras_rr_25_s5", "TurboRAS-RR 25% (S5)"),
        ("turboras_rr_15_s5", "TurboRAS-RR 15% (S5)"),
    ]:
        g = new_q["groups"][pkey]
        wrow = wf_by_name.get(pkey, {})
        add_row(
            pkey,
            label,
            "turboras_rr",
            g["generation"]["mean_seconds"],
            g["FID"],
            g["sFID"],
            g["CLIP_cosine_x100"]["mean"],
            g["CLIP_cosine_x100"]["ci95"],
            g["LPIPS_vs_dense"]["mean"],
            g["LPIPS_vs_dense"]["ci95"],
            wrow.get("overall_mfu_pct"),
            g["generation"]["peak_allocated_gb"],
            "New B300 COCO-1000 run (2026-12-07)",
        )

    return {"gpu": wf["gpu"], "sample_count": 1000, "rows": rows}


def build_master_ablation64(ab_dir: Path, bayer_dir: Path, rr_dir: Path) -> dict:
    d1 = json.loads((ab_dir / "quality_report.json").read_text())
    d2 = json.loads((bayer_dir / "quality_report.json").read_text())
    d3 = json.loads((rr_dir / "quality_report.json").read_text())
    merged = {}
    merged.update(d1["groups"])
    merged.update(d2["groups"])
    merged.update(d3["groups"])

    ordered = [
        ("ras50_s1", "A0: Official RAS 50%"),
        ("ras50_starvation_fix_s1", "A1: RAS + Sign Fix (-k*D)"),
        ("rc1_ras_score_50_s1", "A2: +ResCache +FreshHead"),
        ("rc1_drift_only_50_s1", "A3a: +Drift Score Only"),
        ("rc1_50_s1", "A3b: +Drift+Age (1-Stage)"),
        ("rc4_50_s1", "A4a: 4-Stage Uniform (6×4)"),
        ("rc3_nonuniform_50_s1", "A4b: 3-Stage Edge-Heavy"),
        ("rc1_bayer_50_s1", "A5a: 2D Bayer Checkerboard"),
        ("rc1_age_only_50_s1", "A5b: Contig RR (S1)"),
        ("turboras_rr_50_s5", "Ours: TurboRAS-RR 50% (S5)"),
    ]
    rows = []
    for k, label in ordered:
        g = merged[k]
        rows.append(
            {
                "key": k,
                "label": label,
                "mean_seconds": g["generation"]["mean_seconds"],
                "CLIP": g["CLIP_cosine_x100"]["mean"],
                "CLIP_ci95": g["CLIP_cosine_x100"]["ci95"],
                "LPIPS": g["LPIPS_vs_dense"]["mean"],
                "LPIPS_ci95": g["LPIPS_vs_dense"]["ci95"],
                "LPIPS_p95": g["LPIPS_quantiles"]["0.95"],
            }
        )
    return {"count": 64, "dense_reference_CLIP": d1["dense_reference_CLIP"], "rows": rows}


def plot_fig1_waterfall(waterfall_path: Path, out_dir: Path):
    d = json.loads(waterfall_path.read_text())
    by_name = {r["name"]: r for r in d["results"]}
    order = [
        ("dense_s0", "Dense S0\n(Raw Diffusers)"),
        ("dense_s1", "Dense S1\n(No Mask)"),
        ("dense_s2", "Dense S2\n(+Native GQA)"),
        ("dense_s3", "Dense S3\n(+Cross-KV)"),
        ("dense_s4", "Dense S4\n(+6 Triton)"),
        ("dense_s5a", "Dense S5a\n(0-Sync RoPE)"),
        ("dense_s5", "Dense S5\n(CUDA Graph)"),
        ("ras50_s1", "RAS 50%\n(S1)"),
        ("ras12_5_s1", "RAS 12.5%\n(S1)"),
        ("turboras_rr_50_s5", "TurboRAS-RR\n50% (S5)"),
        ("turboras_rr_35_s5", "TurboRAS-RR\n35% (S5)"),
        ("turboras_rr_25_s5", "TurboRAS-RR\n25% (S5)"),
        ("turboras_rr_15_s5", "TurboRAS-RR\n15% (S5)"),
    ]
    rows = [(lbl, by_name[k]) for k, lbl in order if k in by_name]
    labels = [x[0] for x in rows]
    gpu_ms = [x[1]["gpu_kernel_union_ms"] for x in rows]
    cpu_ms = [x[1]["cpu_gap_ms"] for x in rows]
    mfus = [x[1]["overall_mfu_pct"] for x in rows]

    fig, ax1 = plt.subplots(figsize=(13.5, 5.4))
    x = np.arange(len(rows))
    ax1.bar(x, gpu_ms, width=0.58, label="GPU Active Kernel Time (ms)", color="#2563eb", alpha=0.92)
    ax1.bar(x, cpu_ms, width=0.58, bottom=gpu_ms, label="CPU Launch / Host-Sync Gap (ms)", color="#f97316", alpha=0.92)

    for i, (g, c) in enumerate(zip(gpu_ms, cpu_ms)):
        tot = g + c
        ax1.text(i, tot + 65, f"{tot:.0f}ms", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
        if c >= 220 and i not in (7, 8):
            ax1.text(i, g + c / 2, f"CPU\n{c:.0f}ms", ha="center", va="center", fontsize=7.0, color="white", fontweight="bold")
        elif i == 8:
            ax1.text(i, g + c * 0.72, f"CPU {c:.0f}ms", ha="center", va="center", fontsize=7.0, color="white", fontweight="bold")

    ax1.axvline(6.5, color="#9ca3af", linestyle="--", linewidth=1.0)
    ax1.axvline(8.5, color="#9ca3af", linestyle="--", linewidth=1.0)
    ax1.set_ylabel("End-to-End Generation Latency (ms / 1024×1024 image) ↓")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylim(0, max(g + c for g, c in zip(gpu_ms, cpu_ms)) * 1.15)
    ax1.set_title("System Co-Design Waterfall & CPU Launch Wall Elimination (NVIDIA B300 SXM6, 30 Steps)")

    ax2 = ax1.twinx()
    ax2.plot(x, mfus, color="#059669", marker="o", linewidth=2.2, markersize=6, label="Overall BF16 Dense MFU (%)")
    for i, m in enumerate(mfus):
        dy_m = 1.6 if i in (1, 7) else (-2.6 if i == 8 else 1.2)
        va_m = "top" if dy_m < 0 else "bottom"
        ax2.text(i, m + dy_m, f"{m:.1f}%", ha="center", va=va_m, fontsize=7.8, color="#047857", fontweight="bold")
    ax2.set_ylabel("Overall BF16 Dense MFU (%)", color="#047857")
    ax2.set_ylim(0, 44)
    ax2.tick_params(axis="y", labelcolor="#047857")
    ax2.grid(False)
    ax2.spines["top"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_system_waterfall.png")
    plt.close(fig)


def plot_fig2_pareto(master_coco: dict, out_dir: Path):
    rows = master_coco["rows"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    def get_cat(cat):
        return sorted([r for r in rows if r["category"] == cat], key=lambda r: r["mean_seconds"])

    ras = get_cat("ras")
    ours = get_cat("turboras_rr")
    by_k = {r["key"]: r for r in rows}
    d1_row = by_k["dense_s1"]
    d5_row = by_k["dense_s5"]
    dense_ref = [d5_row, d1_row]
    proto = get_cat("prior_proto")

    for ax, metric, ylabel, title, ylim in [
        (ax1, "FID", "FID ↓ (COCO 2017 val, N=1,000)", "A. Latency vs FID Pareto Frontier (B300)", (66.5, 87.2)),
        (ax2, "LPIPS", "Paired AlexNet LPIPS vs Dense ↓", "B. Latency vs Perceptual Divergence (LPIPS)", (-0.02, 0.375)),
    ]:
        # Horizontal Dense reference line
        ax.axhline(d1_row[metric], color="#6b7280", linestyle=":", linewidth=1.3, label=f"Clean Dense Ref ({d1_row[metric]:.2f})")

        # Plot RAS curve
        ax.plot(
            [r["mean_seconds"] for r in ras],
            [r[metric] for r in ras],
            color="#dc2626",
            marker="^",
            markersize=8,
            linewidth=2.2,
            linestyle="--",
            label="Microsoft RAS (S1)",
        )
        # Plot TurboRAS-RR curve
        ax.plot(
            [r["mean_seconds"] for r in ours],
            [r[metric] for r in ours],
            color="#2563eb",
            marker="o",
            markersize=8.5,
            linewidth=2.6,
            label="TurboRAS-RR (Ours, S1–S5)",
        )
        # Plot Systems-Opt Dense S5 & Clean Dense S1 (explicitly matched!)
        ax.scatter([d5_row["mean_seconds"]], [d5_row[metric]], color="#059669", marker="D", s=80, zorder=5, label="Systems-Opt Dense (S5)")
        ax.scatter([d1_row["mean_seconds"]], [d1_row[metric]], color="#111827", marker="s", s=75, zorder=5, label="Clean Dense (S1)")
        # Plot prior 4-group prototype
        if proto:
            p = proto[0]
            ax.scatter([p["mean_seconds"]], [p[metric]], color="#9333ea", marker="P", s=85, zorder=5, label="4-Group Drift+Age 50% (S1)")

        # Annotate points cleanly (distinct offsets per panel for zero overlap)
        offsets_fid = {
            "ras50": (8, 4),
            "ras12_5": (-64, -12),
            "group50_prev": (-4, 9),
            "dense_s1": (-42, 10),
            "dense_s5": (8, 8),
            "turboras_rr_50_s5": (10, -14),
            "turboras_rr_35_s5": (8, 6),
            "turboras_rr_25_s5": (9, 5),
            "turboras_rr_15_s5": (8, 7),
        }
        offsets_lpips = {
            "ras50": (8, 4),
            "ras12_5": (-66, -12),
            "group50_prev": (8, -6),
            "dense_s1": (-45, 10),
            "dense_s5": (8, 8),
            "turboras_rr_50_s5": (9, -8),
            "turboras_rr_35_s5": (9, -4),
            "turboras_rr_25_s5": (9, 2),
            "turboras_rr_15_s5": (8, 6),
        }
        offsets = offsets_fid if metric == "FID" else offsets_lpips
        short_names = {
            "ras50": "RAS 50%\n(1.63s)",
            "ras12_5": "RAS 12.5%\n(1.46s)",
            "group50_prev": "4-Grp 50%",
            "dense_s1": "Dense S1\n(2.21s)",
            "dense_s5": "Dense S5\n(1.19s)",
            "turboras_rr_50_s5": "RR 50%\n(0.81s)",
            "turboras_rr_35_s5": "RR 35%\n(0.67s)",
            "turboras_rr_25_s5": "RR 25%\n(0.59s)",
            "turboras_rr_15_s5": "RR 15%\n(0.52s)",
        }
        for r in ras + ours + dense_ref + proto:
            dx, dy = offsets.get(r["key"], (5, 5))
            ax.annotate(
                short_names.get(r["key"], r["label"]),
                (r["mean_seconds"], r[metric]),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=8.0,
                fontweight="bold" if r["category"] == "turboras_rr" else "normal",
                color="#1d4ed8" if r["category"] == "turboras_rr" else "#374151",
            )

        ax.set_xlabel("Mean Generation Latency (seconds / 1024×1024 image) ↓")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xlim(0.38, 2.42)
        ax.set_ylim(*ylim)
        ax.legend(loc="upper right", fontsize=8.3, frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_pareto_frontier.png")
    plt.close(fig)


def plot_fig3_ablation(master_ab: dict, out_dir: Path):
    rows = master_ab["rows"]
    labels = [r["label"] for r in rows]
    means = [r["LPIPS"] for r in rows]
    lo = [r["LPIPS"] - r["LPIPS_ci95"][0] for r in rows]
    hi = [r["LPIPS_ci95"][1] - r["LPIPS"] for r in rows]

    fig, ax = plt.subplots(figsize=(11.8, 4.9))
    x = np.arange(len(rows))
    colors = []
    for r in rows:
        if r["key"] == "ras50_s1":
            colors.append("#dc2626")
        elif r["key"] == "ras50_starvation_fix_s1":
            colors.append("#f97316")
        elif r["key"] in ("rc1_age_only_50_s1", "turboras_rr_50_s5"):
            colors.append("#059669")
        else:
            colors.append("#2563eb")

    bars = ax.bar(x, means, yerr=[lo, hi], capsize=4, color=colors, alpha=0.90, width=0.60)
    for i, (m, h) in enumerate(zip(means, hi)):
        ax.text(i, m + h + 0.005, f"{m:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.annotate("-32.2%\n(1-char sign fix)", xy=(1, means[1] + hi[1] + 0.015), xytext=(1.35, 0.215),
                arrowprops=dict(arrowstyle="->", color="#ea580c", lw=1.4), fontsize=8.5, color="#c2410c", fontweight="bold")
    ax.annotate("-67.5% vs RAS\n(Spatial Contiguous RR)", xy=(9, means[9] + hi[9] + 0.015), xytext=(6.9, 0.195),
                arrowprops=dict(arrowstyle="->", color="#047857", lw=1.4), fontsize=8.5, color="#047857", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.8)
    ax.set_ylabel("Paired AlexNet LPIPS vs Dense ↓ (95% Bootstrap CI)")
    ax.set_ylim(0, 0.265)
    ax.set_title("Controlled Algorithmic Attribution Ablation (N=64 COCO Prompts, Identical 50% Token Schedule)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_algo_ablation.png")
    plt.close(fig)


def plot_fig4_sensitivity(sens_path: Path, out_dir: Path):
    d = json.loads(sens_path.read_text())
    mat = np.asarray(d["matrix_rel_change"], dtype=np.float64)[1:, :]
    layer_mean = np.asarray(d["layer_mean_rel_change_steps_4_to_29"], dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6), gridspec_kw={"width_ratios": [1.3, 1.0]})
    im = ax1.imshow(mat, aspect="auto", origin="lower", cmap="viridis")
    ax1.set_xlabel("Transformer Layer Index (0..23)")
    ax1.set_ylabel("Denoising Step (1..29)")
    ax1.set_title("A. Spatiotemporal Residual Drift ||Δ(t) − Δ(t−1)|| / ||Δ(t)||")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    xs = np.arange(len(layer_mean))
    ax2.plot(xs, layer_mean, marker="o", linewidth=2.2, color="#2563eb")
    ax2.axvspan(17.5, 23.5, color="#fef3c7", alpha=0.65, label="Late Sensitive Blocks (L18–L23, 5×–8× Drift)")
    ax2.set_xlabel("Transformer Layer Index (0..23)")
    ax2.set_ylabel("Mean Relative Residual Change (Steps 4–29)")
    ax2.set_title("B. Back-Heavy Layer Sensitivity Profile")
    ax2.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_layer_sensitivity.png")
    plt.close(fig)


def plot_fig5_triton(kernel_path: Path, out_dir: Path):
    d = json.loads(kernel_path.read_text())
    cases = d["cases"]
    ops = [
        ("rmsnorm_modulate", "RMSNorm\n+Modulate"),
        ("gated_res_then_rmsnorm_mod", "GatedRes+\nRMSNorm+Mod"),
        ("fp32_swiglu", "FP32\nSwiGLU"),
        ("gated_rmsnorm_residual", "GatedRMSNorm\n+Residual"),
        ("gated_attn_mix", "Gated\nAttnMix"),
        ("rope_kv_scatter", "ComplexRoPE\n+KV Scatter"),
    ]
    fig, ax = plt.subplots(figsize=(11.0, 4.7))
    x = np.arange(len(ops))
    w = 0.25
    colors = ["#1d4ed8", "#3b82f6", "#93c5fd"]
    for idx, sl in enumerate(["4096", "2048", "1024"]):
        sp = [cases[sl][k]["speedup"] for k, _ in ops]
        bars = ax.bar(x + (idx - 1) * w, sp, width=w, color=colors[idx], label=f"S = {sl}")
        for b, val in zip(bars, sp):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.14, f"{val:.1f}×", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.axhline(1.0, color="#6b7280", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in ops], fontsize=9.2)
    ax.set_ylabel("Kernel Speedup over PyTorch Eager Reference (×)")
    ax.set_ylim(0, 12.6)
    ax.set_title(f"Custom Triton Fused Kernel Microbenchmarks ({d['gpu']}, BF16, B=2)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_triton_microbench.png")
    plt.close(fig)


def build_visual_galleries(ref_dir: Path, full_dir: Path, out_dir: Path):
    manifest = json.loads((ref_dir / "manifest.json").read_text())
    cols = [
        ("Dense S1\n(2.21s | Ref)", ref_dir / "dense"),
        ("RAS 50%\n(1.63s | FID 73.9)", ref_dir / "ras50"),
        ("RAS 12.5%\n(1.46s | FID 85.0)", ref_dir / "ras12_5"),
        ("TurboRAS-RR 50%\n(0.81s | FID 69.3)", full_dir / "turboras_rr_50_s5" / "sample16"),
        ("TurboRAS-RR 25%\n(0.59s | FID 71.4)", full_dir / "turboras_rr_25_s5" / "sample16"),
        ("TurboRAS-RR 15%\n(0.52s | FID 73.8)", full_dir / "turboras_rr_15_s5" / "sample16"),
    ]
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
        small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except OSError:
        font = small = ImageFont.load_default()

    # Fig 6: 6 fixed prompts x 6 methods
    tile = 280
    hdr = 52
    row_h = tile + 42
    canvas = Image.new("RGB", (tile * len(cols), hdr + row_h * 6), "white")
    draw = ImageDraw.Draw(canvas)
    for c_idx, (title, _) in enumerate(cols):
        draw.text((c_idx * tile + 10, 8), title, fill="black", font=font)
    for r_idx in range(6):
        y = hdr + r_idx * row_h
        for c_idx, (_, folder) in enumerate(cols):
            with Image.open(folder / f"{r_idx:04d}.png") as im:
                canvas.paste(im.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS), (c_idx * tile, y))
        cap = f"[{r_idx:04d}] {manifest[r_idx]['prompt']}"
        draw.text((10, y + tile + 6), "\n".join(textwrap.wrap(cap, 165)[:2]), fill="#111827", font=small)
    canvas.save(out_dir / "fig6_visual_comparison_gallery.jpg", quality=93)

    # Fig 7: 1:1 native-resolution center/face zoom on prompt 0001 (the portrait from Nov 19 comparison)
    zoom_cols = cols
    ztile = 320
    zcanvas = Image.new("RGB", (ztile * len(zoom_cols), hdr + ztile * 2 + 24), "white")
    zdraw = ImageDraw.Draw(zcanvas)
    for c_idx, (title, _) in enumerate(zoom_cols):
        zdraw.text((c_idx * ztile + 10, 8), title, fill="black", font=font)
    for c_idx, (_, folder) in enumerate(zoom_cols):
        with Image.open(folder / "0001.png") as im:
            rgb = im.convert("RGB")
            zcanvas.paste(rgb.resize((ztile, ztile), Image.Resampling.LANCZOS), (c_idx * ztile, hdr))
            # 1:1 pixel crop of upper-center portrait region [320:640, 180:500]
            crop = rgb.crop((320, 180, 640, 500))
            zcanvas.paste(crop, (c_idx * ztile, hdr + ztile + 12))
    zcanvas.save(out_dir / "fig7_portrait_zoom_1to1.jpg", quality=95)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", type=Path, required=True)
    ap.add_argument("--lg-dir", type=Path, required=True)
    ap.add_argument("--exp-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    master_coco = build_master_coco1000(
        args.ref_dir,
        args.lg_dir,
        args.exp_root / "full1000",
        args.exp_root / "waterfall" / "waterfall_report.json",
    )
    (args.out / "master_coco1000.json").write_text(json.dumps(master_coco, indent=2))

    master_ab = build_master_ablation64(
        args.exp_root / "ablation64_eval",
        args.exp_root / "ablation64_bayer_eval",
        args.exp_root / "ablation64_rr_eval",
    )
    (args.out / "master_ablation64.json").write_text(json.dumps(master_ab, indent=2))

    plot_fig1_waterfall(args.exp_root / "waterfall" / "waterfall_report.json", args.out)
    plot_fig2_pareto(master_coco, args.out)
    plot_fig3_ablation(master_ab, args.out)
    plot_fig4_sensitivity(args.exp_root / "sensitivity" / "sensitivity_report.json", args.out)
    plot_fig5_triton(args.exp_root / "verify" / "kernel_verification.json", args.out)
    build_visual_galleries(args.ref_dir, args.exp_root / "full1000", args.out)
    print("ALL_REPORT_ASSETS_GENERATED_OK", flush=True)


if __name__ == "__main__":
    main()
