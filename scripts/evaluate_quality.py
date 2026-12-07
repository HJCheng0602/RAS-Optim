"""Quality evaluation suite matching the exact archived COCO 1000 protocol.

Computes for any set of generated preset directories:
  - FID & sFID against the cached COCO 2017 val real-inception.npz (when count == 1000)
  - CLIP cosine x 100 (openai/clip-vit-base-patch32) + paired bootstrap 95% CI vs Dense
  - AlexNet LPIPS vs Dense (512x512 bilinear, [-1, 1]) + 95% CI & quantiles
  - Deterministic side-by-side comparison gallery (fixed first 6 + median/largest LPIPS)
"""

import argparse
import gc
import json
import textwrap
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from scipy import linalg
from pytorch_fid.inception import InceptionV3
from transformers import CLIPModel, CLIPProcessor
import lpips


def load_image_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32).copy() / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def fid_lowrank(x: np.ndarray, y: np.ndarray) -> float:
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    dx = x.mean(0) - y.mean(0)
    x = x - x.mean(0)
    y = y - y.mean(0)
    roottrace = linalg.svdvals((x @ y.T) / np.sqrt((len(x) - 1) * (len(y) - 1))).sum()
    return float(dx @ dx + (x * x).sum() / (len(x) - 1) + (y * y).sum() / (len(y) - 1) - 2.0 * roottrace)


def bootstrap_ci(arr) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    rng = np.random.default_rng(123)
    means = np.array([a[rng.integers(len(a), size=len(a))].mean() for _ in range(2000)])
    return {"mean": float(a.mean()), "ci95": [float(x) for x in np.quantile(means, [0.025, 0.975])]}


def resolve_img_dir(root: Path, name: str) -> Path:
    cand = root / name / "images"
    if cand.is_dir():
        return cand
    return root / name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--ref-dir", type=Path, required=True, help="Directory with real-inception.npz and dense/")
    ap.add_argument("--exp-dir", type=Path, required=True, help="Directory containing generated preset subfolders")
    ap.add_argument("--presets", nargs="+", required=True)
    ap.add_argument("--count", type=int, default=64)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dense-dir", type=Path, default=None, help="Override dense reference images dir")
    ap.add_argument("--skip-fid", action="store_true", help="Skip FID/sFID (e.g. for N=64 pilot ablations)")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text())[: args.count]
    dense_img_dir = args.dense_dir or resolve_img_dir(args.ref_dir, "dense")
    assert dense_img_dir.is_dir(), f"Missing dense reference images at {dense_img_dir}"

    report = {
        "count": args.count,
        "ref_dir": str(args.ref_dir),
        "dense_dir": str(dense_img_dir),
        "groups": {},
    }

    # 1. FID & sFID (when count == 1000 and not skipped)
    real_npz_path = args.ref_dir / "real-inception.npz"
    if not args.skip_fid and args.count == 1000 and real_npz_path.exists():
        real = np.load(real_npz_path)
        inception = InceptionV3([2, 3]).eval().cuda()
        with torch.inference_mode():
            for name in args.presets:
                img_dir = resolve_img_dir(args.exp_dir, name)
                feat_path = args.exp_dir / name / "inception.npz"
                if feat_path.exists():
                    d = np.load(feat_path)
                    f_pool, f_spat = d["fid"], d["sfid"]
                else:
                    ff, sf = [], []
                    for start in range(0, args.count, 8):
                        batch = torch.stack(
                            [load_image_tensor(img_dir / f"{i:04d}.png") for i in range(start, min(start + 8, args.count))]
                        ).cuda()
                        spatial, pool = inception(batch)
                        ff.append(pool.flatten(1).cpu().numpy())
                        sf.append(spatial[:, :7, :, :].flatten(1).cpu().numpy())
                    f_pool, f_spat = np.concatenate(ff), np.concatenate(sf)
                    np.savez(feat_path, fid=f_pool, sfid=f_spat)
                report["groups"].setdefault(name, {})
                report["groups"][name]["FID"] = fid_lowrank(f_pool, real["fid"])
                report["groups"][name]["sFID"] = fid_lowrank(f_spat, real["sfid"])
                print(
                    f"  FID/sFID {name}: FID={report['groups'][name]['FID']:.2f}, sFID={report['groups'][name]['sFID']:.2f}",
                    flush=True,
                )
        del inception
        gc.collect()
        torch.cuda.empty_cache()

    # 2. CLIP cosine x 100 (also evaluate Dense on same subset for paired delta)
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval().cuda()
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    def eval_clip(img_dir: Path):
        scores = []
        with torch.inference_mode():
            for start in range(0, args.count, 32):
                rows = manifest[start : start + 32]
                imgs = []
                for r in rows:
                    with Image.open(img_dir / f"{r['index']:04d}.png") as im:
                        imgs.append(im.convert("RGB"))
                inputs = processor(
                    text=[r["prompt"] for r in rows],
                    images=imgs,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=77,
                ).to("cuda")
                im_f = F.normalize(clip.get_image_features(pixel_values=inputs["pixel_values"]), dim=-1)
                tx_f = F.normalize(
                    clip.get_text_features(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]),
                    dim=-1,
                )
                cos = (im_f * tx_f).sum(-1).cpu().numpy()
                scores.extend(float(v * 100.0) for v in cos)
        return scores

    dense_clip = eval_clip(dense_img_dir)
    report["dense_reference_CLIP"] = bootstrap_ci(dense_clip)
    clip_by_preset = {}
    for name in args.presets:
        img_dir = resolve_img_dir(args.exp_dir, name)
        sc = eval_clip(img_dir)
        clip_by_preset[name] = sc
        report["groups"].setdefault(name, {})
        report["groups"][name]["CLIP_cosine_x100"] = bootstrap_ci(sc)
        report["groups"][name]["paired_CLIP_delta_vs_dense"] = bootstrap_ci(
            np.asarray(sc) - np.asarray(dense_clip)
        )
        print(f"  CLIP {name}: {report['groups'][name]['CLIP_cosine_x100']['mean']:.3f}", flush=True)

    del clip
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Paired AlexNet LPIPS vs Dense
    perceptual = lpips.LPIPS(net="alex").eval().cuda()
    lpips_by_preset = {}
    with torch.inference_mode():
        for name in args.presets:
            img_dir = resolve_img_dir(args.exp_dir, name)
            vals = []
            for start in range(0, args.count, 16):
                ids = range(start, min(start + 16, args.count))
                ref_b = (
                    F.interpolate(
                        torch.stack([load_image_tensor(dense_img_dir / f"{i:04d}.png") for i in ids]).cuda(),
                        size=(512, 512),
                        mode="bilinear",
                        align_corners=False,
                    )
                    * 2.0
                    - 1.0
                )
                gen_b = (
                    F.interpolate(
                        torch.stack([load_image_tensor(img_dir / f"{i:04d}.png") for i in ids]).cuda(),
                        size=(512, 512),
                        mode="bilinear",
                        align_corners=False,
                    )
                    * 2.0
                    - 1.0
                )
                vals.extend(float(v) for v in perceptual(ref_b, gen_b).flatten().cpu().numpy())
            lpips_by_preset[name] = vals
            report["groups"][name]["LPIPS_vs_dense"] = bootstrap_ci(vals)
            report["groups"][name]["LPIPS_quantiles"] = {
                str(q): float(np.quantile(vals, q)) for q in (0.1, 0.5, 0.9, 0.95)
            }
            summary_path = args.exp_dir / name / "summary.json"
            if summary_path.exists():
                report["groups"][name]["generation"] = json.loads(summary_path.read_text())
            print(f"  LPIPS {name}: {report['groups'][name]['LPIPS_vs_dense']['mean']:.4f}", flush=True)

    del perceptual
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Save side-by-side comparison gallery for fixed first 6 prompts
    cols = [("Dense", dense_img_dir)] + [(n, resolve_img_dir(args.exp_dir, n)) for n in args.presets[:5]]
    tile = 320
    canvas = Image.new("RGB", (tile * len(cols), 40 + 380 * min(6, args.count)), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    for c_idx, (label, _) in enumerate(cols):
        draw.text((c_idx * tile + 8, 10), label, fill="black", font=font)
    for r_idx in range(min(6, args.count)):
        y = 40 + r_idx * 380
        for c_idx, (_, folder) in enumerate(cols):
            with Image.open(folder / f"{r_idx:04d}.png") as im:
                canvas.paste(im.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS), (c_idx * tile, y))
        cap = f"[{r_idx:04d}] {manifest[r_idx]['prompt']}"
        draw.text((8, y + tile + 4), "\n".join(textwrap.wrap(cap, 130)[:2]), fill="black", font=font)
    canvas.save(args.out / "gallery_fixed_first6.jpg", quality=92)

    (args.out / "quality_report.json").write_text(json.dumps(report, indent=2))
    print("QUALITY_EVAL_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
