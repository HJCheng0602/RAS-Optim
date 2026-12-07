"""Run controlled COCO 64/1000-prompt generation for one or more TurboRAS presets.

Resumable, deterministic (same seeds & manifest as archived B300/H200 baselines),
and saves per-image timings plus full experiment metadata.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import statistics
import time
from pathlib import Path
import torch
from diffusers.utils.import_utils import is_bs4_available, is_ftfy_available

from turboras.config import PRESETS
from turboras.pipeline import build_experiment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True, help="Path to COCO manifest.json")
    ap.add_argument("--out", type=Path, required=True, help="Output root directory")
    ap.add_argument("--presets", nargs="+", required=True, choices=sorted(PRESETS.keys()))
    ap.add_argument("--count", type=int, default=64, help="Number of prompts (64 for pilot/ablation, 1000 for full)")
    ap.add_argument("--warmups", type=int, default=2)
    args = ap.parse_args()

    assert is_bs4_available() and is_ftfy_available(), "Install beautifulsoup4 and ftfy for clean_caption parity"
    torch.set_num_threads(8)
    assert torch.cuda.device_count() == 1

    manifest = json.loads(args.manifest.read_text())[: args.count]
    args.out.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for name in args.presets:
            cfg = PRESETS[name]
            run_dir = args.out / name
            img_dir = run_dir / "images"
            img_dir.mkdir(parents=True, exist_ok=True)
            log_path = run_dir / "records.jsonl"

            existing = []
            if log_path.exists():
                existing = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
            done_indices = {r["index"] for r in existing if (img_dir / f"{r['index']:04d}.png").exists()}

            if len(done_indices) >= len(manifest) and (run_dir / "summary.json").exists():
                print(f"[SKIP] {name}: already completed {len(done_indices)}/{len(manifest)}", flush=True)
                continue

            print(f"\n=== Running preset={name} count={len(manifest)} ({cfg.description}) ===", flush=True)
            pipe, ctrl = build_experiment(cfg, local_files_only=True)

            def _gen(rec):
                ctrl.reset()
                return pipe(
                    prompt=rec["prompt"],
                    num_inference_steps=30,
                    height=1024,
                    width=1024,
                    generator=torch.Generator("cuda").manual_seed(rec["seed"]),
                ).images[0]

            # Warmup (also captures bucketed CUDA Graphs on S5)
            for _ in range(args.warmups):
                _gen(manifest[0])
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            records = [r for r in existing if r["index"] in done_indices]
            save_pool = ThreadPoolExecutor(max_workers=4)
            save_futures = []

            def _save_png(pil_img, dst: Path):
                tmp = dst.with_suffix(".partial.png")
                pil_img.save(tmp, compress_level=1)
                tmp.replace(dst)

            with log_path.open("w", buffering=1) as fp:
                for r in records:
                    fp.write(json.dumps(r) + "\n")

                for rec in manifest:
                    idx = rec["index"]
                    img_path = img_dir / f"{idx:04d}.png"
                    if idx in done_indices and img_path.exists():
                        continue
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    img = _gen(rec)
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t0

                    save_futures.append(save_pool.submit(_save_png, img, img_path))
                    if len(save_futures) >= 16:
                        save_futures.pop(0).result()

                    row = {"index": idx, "seed": rec["seed"], "image_id": rec.get("image_id"), "seconds": dt}
                    fp.write(json.dumps(row) + "\n")
                    records.append(row)

                    if len(records) % 25 == 0 or len(records) == 1 or len(records) == len(manifest):
                        mean_s = statistics.mean(x["seconds"] for x in records)
                        status = {
                            "preset": name,
                            "completed": len(records),
                            "total": len(manifest),
                            "mean_seconds": mean_s,
                            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        }
                        (run_dir / "status.json").write_text(json.dumps(status, indent=2))
                        print(f"  PROGRESS {name}: {len(records)}/{len(manifest)} mean={mean_s:.3f}s", flush=True)

            for fut in save_futures:
                fut.result()
            save_pool.shutdown(wait=True)

            summary = {
                "name": name,
                "description": cfg.description,
                "gpu": torch.cuda.get_device_name(),
                "count": len(records),
                "mean_seconds": statistics.mean(x["seconds"] for x in records),
                "median_seconds": statistics.median(x["seconds"] for x in records),
                "p90_seconds": sorted(x["seconds"] for x in records)[int(0.9 * len(records))],
                "peak_allocated_gb": torch.cuda.max_memory_allocated() / (1024 ** 3),
                "metadata": ctrl.metadata(),
            }
            (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
            print(
                f"  COMPLETE {name}: mean={summary['mean_seconds']:.3f}s med={summary['median_seconds']:.3f}s "
                f"mem={summary['peak_allocated_gb']:.2f}GB",
                flush=True,
            )

            del pipe, ctrl
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
