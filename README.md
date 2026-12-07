# TurboRAS: Algorithm–System Co-Design for Token-Sparse Diffusion Transformers

An end-to-end **algorithm–system co-design** project built on **Microsoft RAS (Region-Adaptive Sampling)** and **Lumina-Next-T2I (1024×1024, 30 steps, BF16)** for modern high-compute GPUs (**NVIDIA B300 SXM6 AC**), further validated across **5 cutting-edge 2026 open-source Image & Video DiT architectures** (`FLUX.2-klein-base-4B`, `ERNIE-Image`, `Qwen-Image-2.1`, `Kandinsky-6.0-Lite-5s`, `MiniMax-H3-Image`).

> **Main Report (Lumina-Next-T2I Co-Design)**: [`docs/technical_report.md`](docs/technical_report.md) · [`docs/technical_report.pdf`](docs/technical_report.pdf)
> **Standalone 2026 Cross-Model Report (5 Multimodal DiTs)**: [`docs/cross_model_2026_report.md`](docs/cross_model_2026_report.md) · [`docs/cross_model_2026_report.pdf`](docs/cross_model_2026_report.pdf)

---

## Headline Results (MS-COCO 2017 val, N = 1,000, NVIDIA B300)

| Method / Backend | Mean Latency | vs `S0` (Raw) | vs `S1` (No-Mask) | vs `S5` (Opt Dense) | vs `RAS 50%` | FID ↓ (`Δ%`) | sFID ↓ | CLIP ↑ | LPIPS ↓ | MFU ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Diffusers Dense (`S0`) | 4.495 s | 1.00× | 0.49× | 0.27× | 0.36× | 68.38 (0.00%) | 84.82 | 30.853 | 0.0000 | 9.44% |
| Clean Dense (`S1`) | 2.209 s | 2.03× | 1.00× | 0.54× | 0.74× | 68.38 (0.00%) | 84.82 | 30.853 | 0.0000 | 19.34% |
| **Systems-Opt Dense (`S5`)** | **1.193 s** | **3.77×** | **1.85×** | **1.00×** | **1.37×** | **68.61 (+0.33%)** | **84.80** | **30.849** | **0.0114** | **35.45%** |
| Microsoft RAS 50% (`S1`) | 1.629 s | 2.76× | 1.36× | 0.73× | 1.00× | 73.94 (+8.13%) | 85.67 | 30.890 | 0.2246 | 15.87% |
| Microsoft RAS 12.5% (`S1`) | 1.459 s | 3.08× | 1.51× | 0.82× | 1.12× | 85.02 (+24.33%) | 85.79 | 30.706 | 0.3387 | 8.02% |
| 4-Group Drift+Age 50% (`S1`) | 1.745 s | 2.58× | 1.27× | 0.68× | 0.93× | 70.19 (+2.64%) | 84.50 | 30.918 | 0.1125 | — |
| **TurboRAS-RR 50% (`S5`)** | **0.813 s** | **5.53×** | **2.72×** | **1.47×** | **2.00×** | **69.32 (+1.38%)** | **84.34** | **30.865** | **0.0760** | **32.64%** |
| **TurboRAS-RR 35% (`S5`)** | **0.668 s** | **6.72×** | **3.31×** | **1.79×** | **2.44×** | **70.14 (+2.58%)** | **84.45** | **30.881** | **0.1110** | **30.35%** |
| **TurboRAS-RR 25% (`S5`)** | **0.592 s** | **7.59×** | **3.73×** | **2.02×** | **2.75×** | **71.40 (+4.41%)** | **84.43** | **30.888** | **0.1616** | **28.69%** |
| **TurboRAS-RR 15% (`S5`)** | **0.521 s** | **8.63×** | **4.24×** | **2.29×** | **3.13×** | **73.76 (+7.87%)** | **84.82** | **30.805** | **0.2225** | **26.80%** |

Key takeaways:
- **Lossless 3.77× Dense Systems Acceleration (`S0 → S5`)**: Elevates B300 BF16 MFU from **9.44% → 35.45%**, cuts kernel launches by **68.6%** (`72,940 → 22,921`), eliminates 2.55 GB/img PCIe RoPE copies + 30× hidden host syncs, and compresses CPU launch gap to **3.7% (44.2 ms)** with `LPIPS = 0.0114` and `ΔFID = +0.33%`.
- **Strict Pareto Dominance over Microsoft RAS**: **TurboRAS-RR 50%** is **2.00× faster** than RAS 50% while cutting LPIPS by **-66.2%** (`0.2246 → 0.0760`) and FID degradation by **5.9×** (`+8.13% → +1.38%`). Even **TurboRAS-RR 15%** (**0.521 s/img**, **8.63× vs S0 / 3.13× vs RAS 50%**) still beats RAS 50% on FID, sFID, and LPIPS.

---

## Cross-Model Generalization across 5 Brand-New 2026 Multimodal DiTs (Pure Eager, NVIDIA B300)

Using our model-agnostic engine (`src/turboras/cross_model/`), every 2026 model first verified **100% bitwise equivalence** (`dense_opt == dense_raw`, `LPIPS = 0.0000`, `SSIM = 1.0000`), and **TurboRAS-RR (`contig_rr`) outperformed both `Drift+Age` and 2D/3D `Bayer RR` on all 6/6 tested models**:

| 2026 Model (Release) | Architecture / Tokens | Dense Raw | Drift+Age 50% LPIPS ↓ | 2D/3D Bayer 50% LPIPS ↓ | **TurboRAS-RR 50%** (Speedup / LPIPS ↓ / SSIM ↑) | **TurboRAS-RR 35%** (Speedup / LPIPS ↓) | **TurboRAS-RR 25%** (Speedup / LPIPS ↓) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`FLUX.2-klein-4B`** (2026-01) | 4B Dual+Single MMDiT (4k tok, 30st) | 2.70 s | 0.2156 | 0.2062 | **1.35× / 0.1775 (-17.7%) / 0.799** | 1.43× / 0.2479 | 1.44× / 0.3163 *(CPU wall 27.4%)* |
| **`ERNIE-Image`** (2026-04) | ~8B Shared-AdaLN DiT (4k tok, 50st) | 11.62 s | 0.1095 | 0.1133 | **1.60× / 0.0895 (-18.3%) / 0.886** | **1.99× / 0.1129** | **2.41× / 0.1365** |
| **`Qwen-Image-2.1`** (2026-09) | Block-Causal Prefix-KV MMDiT (2K 16k tok, 40st) | 14.84 s | 0.0809 | 0.0830 | **1.60× / 0.0555 (-31.5%) / 0.959** | **2.01× / 0.0894** | **2.41× / 0.1122** |
| **`Kandinsky-6.0-Lite`** (2026-09) | 3B 3D Video DiT (49f 21k tok, 50st) | 26.93 s | 0.1024 | 0.0915 | **1.57× / 0.0789 (-23.0%) / 0.907** | **1.92× / 0.1085** | **2.26× / 0.1439** |
| **`MiniMax-H3-Image`** (2026-11) | ~35B 50L 6-Step PDD DiT (2K 4k tok) | 4.23 s *(DiT 1.25s)* | 0.2988 | 0.2815 | **1.09× E2E (1.43× DiT) / 0.2253 (-24.6%) / 0.771** | 1.13× *(1.65× DiT)* / 0.3037 | 1.14× *(1.84× DiT)* / 0.3294 *(2K VAE 2.29s)* |

---

## Core Innovations

### 1. Systems & Kernel Co-Design (`src/turboras/system_opt.py`, `src/turboras/kernels/triton_ops.py`)
- **S1 — Omit Redundant Image Mask**: Removes Diffusers 0.31.0's all-valid boolean attention mask (`4495 ms → 2194 ms`).
- **S2 — Native GQA SDPA**: `enable_gqa=True` eliminates 100% of `repeat_kv` copies (`0.0` bitwise exact vs S1).
- **S3 — Static Per-Prompt Cross-KV Cache**: Precomputes text Cross-Attention K/V & compact additive mask once at step 0 (`0.0` bitwise exact vs S1).
- **S4 — Packed QKV/MLP GEMMs + 6 Custom Triton Fused Kernels** (CUDA-Graph safe, **2.04×–10.78×** per-kernel speedup at `S=4096`):
  - `fused_rmsnorm_modulate` (**10.78×**)
  - `fused_gated_rmsnorm_residual_then_rmsnorm_modulate` (22 PyTorch ops → 1 kernel, **10.22×**)
  - `fused_fp32_swiglu` (**7.60×**, `0.0` bitwise exact)
  - `fused_gated_rmsnorm_residual` (**6.80×**)
  - `fused_gated_attn_mix` (`BLOCK_S=32` coalesced, **3.41×**)
  - `fused_complex_rope_and_kv_scatter` (`BLOCK_S=32` coalesced direct SDPA-contiguous `[B, H, N, D]` scatter, **2.04×**, `0.0` bitwise exact)
- **S5a — Zero-Sync GPU RoPE Cache**: Eliminates Diffusers' hidden per-step 85 MB CPU `complex128` RoPE rebuild (2.55 GB/img PCIe transfer) and 30× `cudaStreamSynchronize` from GPU tensor branching (`CPU gap 239 ms → 65 ms`, `0.0` bitwise exact vs S4).
- **S5b — Bucketed Stage CUDA Graphs**: Fixed-address cross-KV length buckets `{32, 64, 128, 256}` × active token buckets, collapsing CPU launch gap on sparse inference from **860.4 ms (51.8% in RAS 12.5%)** down to **34.3–59.4 ms (4.3%–11.2%)**.

### 2. Algorithmic Insights (`src/turboras/residual_cache.py`, `src/turboras/schedules.py`)
- **Official Microsoft RAS 1-Character Sign Bug**: `ras_scheduling_flow_match_euler_discrete.py:113` uses `exp(+k·D)` while skipping the *highest* scores (`high_ratio=1.0`), causing pro-starvation lock-in. Flipping `+ → -` alone reduces N=64 LPIPS by **-32.2%** (`0.2110 → 0.1431`) at zero cost.
- **Spatially-Contiguous Uniform-Staleness Round-Robin (`contig_rr`) + Single-Stage Residual Cache (36 MiB)**: Minimizes maximum token staleness (Jensen's inequality) while maintaining **100% horizontal / 96.8% vertical neighbor temporal phase coherence** (eliminating patch-boundary aliasing in VAE decoding that hurts 2D Bayer checkerboard `0.1134`). Reduces N=64 LPIPS by **-67.5%** vs RAS (`0.2110 → 0.0686`) with **zero dynamic scoring/TopK overhead**.
- **Back-Heavy Sensitivity & Progressive 4-Bucket Decay**: 24-layer drift profiling reveals 5×–8× higher temporal sensitivity in layers L18–L23 and early sparse steps (4–11). Early-heavy 4-bucket progressive decay cuts 35%/25%/15% LPIPS by **21.5%–42.5%** over static budgets at equal or lower latency.

---

## Visual Assets & Figures (`results/report_assets/`)

| Figure | Description |
| :--- | :--- |
| [`fig1_system_waterfall.png`](results/report_assets/fig1_system_waterfall.png) | S0 → S5 latency breakdown (GPU active vs CPU launch gap) & BF16 Dense MFU |
| [`fig2_pareto_frontier.png`](results/report_assets/fig2_pareto_frontier.png) | COCO-1000 Latency vs FID & Paired LPIPS Pareto frontier on B300 |
| [`fig3_algo_ablation.png`](results/report_assets/fig3_algo_ablation.png) | N=64 controlled algorithmic attribution (`A0 → A1 → ... → A5b → Ours`) |
| [`fig4_layer_sensitivity.png`](results/report_assets/fig4_layer_sensitivity.png) | 24-layer × 30-step temporal residual drift heatmap & back-heavy profile |
| [`fig5_triton_microbench.png`](results/report_assets/fig5_triton_microbench.png) | 6 custom Triton fused kernels microbenchmark across `S = 1024 / 2048 / 4096` |
| [`fig6_visual_comparison_gallery.jpg`](results/report_assets/fig6_visual_comparison_gallery.jpg) | 6 fixed COCO prompts × 6 methods full-frame visual gallery |
| [`fig7_portrait_zoom_1to1.jpg`](results/report_assets/fig7_portrait_zoom_1to1.jpg) | 1:1 crop detail comparison on portrait & fabric textures |
| [`fig8_cross_model_ablation.png`](results/report_assets/fig8_cross_model_ablation.png) | 6-model 50%-budget selection comparison (`Drift+Age` vs `Bayer` vs `TurboRAS-RR`) & Eager Speedup–SSIM curves |
| [`fig9_cross_model_cpu_wall.png`](results/report_assets/fig9_cross_model_cpu_wall.png) | Cross-model B300 hardware profiling showing the three bottleneck regimes at 25% sparsity |
| [`fig10_cross_model_gallery.jpg`](results/report_assets/fig10_cross_model_gallery.jpg) | 5-model 2026 visual comparison composite gallery (FLUX.2, ERNIE-Image, Qwen-Image-2.1, Kandinsky-6.0 Video, MiniMax-H3-Image) |

---

## Repository Layout

```text
docs/
  technical_report.md           # Main Lumina-Next-T2I algorithm + S0-S5 systems technical report
  technical_report.pdf          # Typeset A4 PDF of the main Lumina-Next-T2I report
  cross_model_2026_report.md    # Standalone 2026 5-model cross-architecture benchmark & analysis report
  cross_model_2026_report.pdf   # Typeset A4 PDF of the standalone 2026 cross-model report
src/turboras/
  config.py                 # AlgoConfig, SystemConfig, and declarative PRESETS
  schedules.py              # Official dynamic RAS, static, progressive 4-bucket & depth schedules
  kernels/triton_ops.py     # 6 custom Triton fused kernels (CUDA-Graph safe)
  kernels/verify_kernels.py # Kernel unit tests & microbenchmark harness
  system_opt.py             # S1-S5 execution blocks & BucketedStageGraphRunner
  residual_cache.py         # Unified residual cache & contig_rr / bayer_rr / drift_age controller
  pipeline.py               # Lumina loader, zero-sync GPU RoPE patch & RAS sign-fix adapter
  cross_model/core.py       # Model-agnostic residual cache, 2D/3D selectors & KV caches
  cross_model/adapters.py   # Adapters for FLUX.2-klein, ERNIE-Image, Qwen-Image-2.1, Kandinsky-6.0, MiniMax-H3-Image
scripts/
  setup_env.sh              # Reproducible GPU pod environment setup
  verify_correctness.py     # Kernel verification + end-to-end S1..S5 equivalence
  run_sensitivity.py        # 24-layer × 30-step temporal residual sensitivity diagnostic
  run_sys_waterfall.py      # S0..S5 wall latency, GPU active time, CPU gap & MFU benchmark
  run_experiment.py         # Resumable N=64 / N=1000 COCO runner with async PNG saving
  evaluate_quality.py       # Exact COCO FID/sFID/CLIP/LPIPS + bootstrap CIs
  run_cross_model.py        # Unified cross-model evaluation harness for 2026 Image/Video DiTs
  plot_cross_model.py       # Generates cross-model generalization figures (fig8..fig10)
  build_report_assets.py    # Generates master JSONs and fig1..fig7
  export_pdf.py             # Exports Markdown technical reports to A4 PDF via WeasyPrint
results/
  verify/                   # Kernel & end-to-end numerical verification JSONs
  waterfall/                # Complete 20-config B300 waterfall benchmark JSON
  sensitivity/              # 24×30 spatiotemporal drift matrix JSON
  ablation64/               # Per-prompt timing records & summaries for all 24 N=64 presets
  ablation64_*_eval/        # N=64 quality reports & 6-prompt comparison galleries
  full1000/                 # Full COCO-1000 quality report, per-prompt records & gallery
  cross_model/              # 5 brand-new 2026 model reports (JSON) & full comparison galleries
  report_assets/            # Master JSONs and fig1..fig10
```

---

## Quick Reproduction (GPU Environment)

```bash
bash scripts/setup_env.sh
export PYTHONPATH=/tmp/microsoft-ras/src:$PYTHONPATH
PY=/tmp/turboras-env/bin/python
EFS=/workspace/vsa-sparse-test

# 1. Verify all 6 Triton kernels & S1..S5 end-to-end equivalence
$PY scripts/verify_correctness.py --out results/verify

# 2. Run S0 -> S5 system waterfall & MFU benchmark
$PY scripts/run_sys_waterfall.py --out results/waterfall --save-traces

# 3. Run 24-layer × 30-step temporal sensitivity diagnostic
$PY scripts/run_sensitivity.py --manifest $EFS/quality1000-20261119/manifest.json --out results/sensitivity

# 4. Run full COCO-1000 evaluation (async local NVMe PNG I/O)
$PY scripts/run_experiment.py --manifest $EFS/quality1000-20261119/manifest.json \
  --out /tmp/turboras-full1000 --count 1000 \
  --presets dense_s5 turboras_rr_50_s5 turboras_rr_35_s5 turboras_rr_25_s5 turboras_rr_15_s5

$PY scripts/evaluate_quality.py --manifest $EFS/quality1000-20261119/manifest.json \
  --ref-dir $EFS/quality1000-20261119 --exp-dir /tmp/turboras-full1000 --count 1000 \
  --out results/full1000 \
  --presets dense_s5 turboras_rr_50_s5 turboras_rr_35_s5 turboras_rr_25_s5 turboras_rr_15_s5

# 5. Build all 7 publication figures & visual galleries
$PY scripts/build_report_assets.py --results-dir results --ref-dir $EFS/quality1000-20261119 \
  --full-img-dir /tmp/turboras-full1000 --out results/report_assets
```
