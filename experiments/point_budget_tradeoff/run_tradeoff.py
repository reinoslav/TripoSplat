"""Point-budget tradeoff experiment for TripoSplat.

This script measures how point budget affects decode time and export size.
It runs the denoiser once per image and replays the decoder for each budget.

Usage examples:
    python experiments/point_budget_tradeoff/run_tradeoff.py --dry-run
    python experiments/point_budget_tradeoff/run_tradeoff.py --limit 3 --show-progress --save-exports
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Iterable
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triposplat import TripoSplatPipeline

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def parse_counts(raw: str) -> list[int]:
    vals = []
    for part in raw.split(","):
        p = part.strip()
        if not p:
            continue
        vals.append(int(p))
    if not vals:
        raise ValueError("at least one count is required")
    return vals


def iter_images(input_root: Path) -> Iterable[Path]:
    for p in sorted(input_root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p


def sample_id(input_root: Path, image_path: Path) -> str:
    rel = image_path.relative_to(input_root).with_suffix("")
    return str(rel).replace("/", "__").replace("\\", "__")


def append_csv(csv_path: Path, row: dict) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)


def gaussian_stats(g) -> dict:
    xyz = g.get_xyz.detach().float().cpu().numpy()
    opacity = g.get_opacity.detach().float().cpu().numpy().reshape(-1)
    scaling = g.get_scaling.detach().float().cpu().numpy().reshape(-1)
    bbox_min = xyz.min(axis=0)
    bbox_max = xyz.max(axis=0)
    bbox_diag = float(np.linalg.norm(bbox_max - bbox_min))
    return {
        "actual_points": int(xyz.shape[0]),
        "bbox_diag": bbox_diag,
        "opacity_mean": float(opacity.mean()),
        "opacity_p90": float(np.percentile(opacity, 90)),
        "scale_mean": float(scaling.mean()),
    }


def plot_per_sample(rows: list[dict], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = np.array([int(r["requested_points"]) for r in rows], dtype=np.int64)
    decode_s = np.array([float(r["decode_sec"]) for r in rows], dtype=np.float64)
    ply_mb = np.array([float(r["ply_mb"]) for r in rows], dtype=np.float64)
    splat_mb = np.array([float(r["splat_mb"]) for r in rows], dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(counts, decode_s, marker="o")
    axes[0].set_title("Decode time vs point budget")
    axes[0].set_xlabel("Requested points")
    axes[0].set_ylabel("Decode time (s)")
    axes[0].grid(alpha=0.3)

    axes[1].plot(counts, ply_mb, marker="o", label="PLY size")
    axes[1].plot(counts, splat_mb, marker="o", label="SPLAT size")
    axes[1].set_title("Export size vs point budget")
    axes[1].set_xlabel("Requested points")
    axes[1].set_ylabel("File size (MB)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_aggregate(rows: list[dict], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    budgets = sorted({int(r["requested_points"]) for r in rows})

    mean_decode = []
    std_decode = []
    mean_ply = []
    mean_splat = []

    for b in budgets:
        group = [r for r in rows if int(r["requested_points"]) == b]
        decode_vals = np.array([float(r["decode_sec"]) for r in group], dtype=np.float64)
        ply_vals = np.array([float(r["ply_mb"]) for r in group], dtype=np.float64)
        splat_vals = np.array([float(r["splat_mb"]) for r in group], dtype=np.float64)
        mean_decode.append(float(decode_vals.mean()))
        std_decode.append(float(decode_vals.std()))
        mean_ply.append(float(ply_vals.mean()))
        mean_splat.append(float(splat_vals.mean()))

    budgets_np = np.array(budgets, dtype=np.int64)
    mean_decode_np = np.array(mean_decode, dtype=np.float64)
    std_decode_np = np.array(std_decode, dtype=np.float64)
    mean_ply_np = np.array(mean_ply, dtype=np.float64)
    mean_splat_np = np.array(mean_splat, dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(budgets_np, mean_decode_np, marker="o", label="mean decode")
    axes[0].fill_between(
        budgets_np,
        mean_decode_np - std_decode_np,
        mean_decode_np + std_decode_np,
        alpha=0.2,
        label="std",
    )
    axes[0].set_title("Mean decode time vs point budget")
    axes[0].set_xlabel("Requested points")
    axes[0].set_ylabel("Decode time (s)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(budgets_np, mean_ply_np, marker="o", label="PLY")
    axes[1].plot(budgets_np, mean_splat_np, marker="o", label="SPLAT")
    axes[1].set_title("Mean export size vs point budget")
    axes[1].set_xlabel("Requested points")
    axes[1].set_ylabel("File size (MB)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run point-budget tradeoff experiment for TripoSplat.")
    p.add_argument("--input-root", default="static/example_inputs", help="Root folder containing input images.")
    p.add_argument("--out-dir", default="experiments/point_budget_tradeoff/results", help="Where outputs are written.")
    p.add_argument("--counts", default="32768,65536,131072,262144", help="Comma-separated point budgets.")
    p.add_argument("--limit", type=int, default=0, help="Max images to process. 0 means all images.")
    p.add_argument("--device", default="cuda", help="Torch device, e.g. cuda or cpu.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--guidance-scale", type=float, default=3.0)
    p.add_argument("--shift", type=float, default=3.0)
    p.add_argument("--erode-radius", type=int, default=1)
    p.add_argument("--show-progress", action="store_true")
    p.add_argument("--save-exports", action="store_true", help="Save PLY and SPLAT for each budget.")
    p.add_argument("--dry-run", action="store_true", help="Print discovered images and exit.")
    return p


def main() -> None:
    args = build_parser().parse_args()

    input_root = Path(args.input_root)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    counts = parse_counts(args.counts)
    images = list(iter_images(input_root))
    if args.limit > 0:
        images = images[:args.limit]

    if not images:
        raise RuntimeError(f"no images found under {input_root}")

    if args.dry_run:
        print("Dry run: discovered images")
        for idx, p in enumerate(images, start=1):
            print(f"  [{idx}] {p}")
        print(f"Counts: {counts}")
        return

    pipe = TripoSplatPipeline(
        ckpt_path="ckpts/diffusion_models/triposplat_fp16.safetensors",
        decoder_path="ckpts/vae/triposplat_vae_decoder_fp16.safetensors",
        dinov3_path="ckpts/clip_vision/dino_v3_vit_h.safetensors",
        flux2_vae_encoder_path="ckpts/vae/flux2-vae.safetensors",
        rmbg_path="ckpts/background_removal/birefnet.safetensors",
        device=args.device,
    )

    csv_path = out_root / "tradeoff_metrics.csv"
    all_rows: list[dict] = []

    for i, image_path in enumerate(images, start=1):
        sid = sample_id(input_root, image_path)
        sample_dir = out_root / sid
        sample_dir.mkdir(parents=True, exist_ok=True)

        print(f"[{i}/{len(images)}] {image_path}")
        gen = torch.Generator(device=pipe._device).manual_seed(args.seed)

        t0 = time.perf_counter()
        prepared = pipe.preprocess_image(image_path, erode_radius=args.erode_radius)
        preprocess_sec = time.perf_counter() - t0

        t0 = time.perf_counter()
        cond = pipe.encode_image(prepared, generator=gen)
        encode_sec = time.perf_counter() - t0

        t0 = time.perf_counter()
        out = pipe.sample_latent(
            cond,
            steps=args.steps,
            guidance_scale=args.guidance_scale,
            shift=args.shift,
            generator=gen,
            show_progress=args.show_progress,
        )
        sample_sec = time.perf_counter() - t0

        prepared.save(sample_dir / "preprocessed_image.webp")

        sample_rows = []
        for count in counts:
            t0 = time.perf_counter()
            g = pipe.decode_latent(out["latent"], num_gaussians=count)
            decode_sec = time.perf_counter() - t0

            ply_path = sample_dir / f"output_{count}.ply"
            splat_path = sample_dir / f"output_{count}.splat"

            if args.save_exports:
                g.save_ply(ply_path)
                g.save_splat(splat_path)
                ply_mb = ply_path.stat().st_size / (1024.0 * 1024.0)
                splat_mb = splat_path.stat().st_size / (1024.0 * 1024.0)
            else:
                ply_mb = 0.0
                splat_mb = 0.0

            row = {
                "sample_id": sid,
                "input_path": str(image_path),
                "requested_points": int(count),
                "preprocess_sec": round(preprocess_sec, 5),
                "encode_sec": round(encode_sec, 5),
                "sample_sec": round(sample_sec, 5),
                "decode_sec": round(decode_sec, 5),
                "ply_mb": round(float(ply_mb), 5),
                "splat_mb": round(float(splat_mb), 5),
            }
            row.update(gaussian_stats(g))
            append_csv(csv_path, row)
            sample_rows.append(row)
            all_rows.append(row)

        plot_per_sample(sample_rows, sample_dir / "tradeoff_curve.png")

    plot_aggregate(all_rows, out_root / "aggregate_tradeoff.png")

    summary = {
        "images": len(images),
        "counts": counts,
        "csv": str(csv_path),
        "aggregate_plot": str(out_root / "aggregate_tradeoff.png"),
        "save_exports": bool(args.save_exports),
    }
    with (out_root / "summary.json").open("w", encoding="utf-8") as f:
        import json
        json.dump(summary, f, indent=2)

    print("Done.")
    print(f"Metrics: {csv_path}")
    print(f"Aggregate plot: {out_root / 'aggregate_tradeoff.png'}")


if __name__ == "__main__":
    main()

