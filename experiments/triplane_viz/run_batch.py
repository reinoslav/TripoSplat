"""Batch latent-map export for TripoSplat.

Usage:
    python experiments/triplane_viz/run_batch.py --limit 4
"""

import argparse
import csv
import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triposplat import TripoSplatPipeline


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _iter_images(input_root: Path):
    for p in sorted(input_root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p


def _sample_id(input_root: Path, p: Path) -> str:
    rel = p.relative_to(input_root)
    return str(rel.with_suffix("")).replace("/", "__").replace("\\", "__")


def append_run_row(csv_path: Path, row: dict) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run TripoSplat and save latent feature-map visualizations.")
    p.add_argument("--input-root", default="static/example_inputs", help="Root folder containing input images.")
    p.add_argument("--out-dir", default="experiments/triplane_viz/results", help="Output root for artifacts.")
    p.add_argument("--device", default="cuda", help="Torch device, e.g. cuda or cpu.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--guidance-scale", type=float, default=3.0)
    p.add_argument("--shift", type=float, default=3.0)
    p.add_argument("--num-gaussians", type=int, default=32768)
    p.add_argument("--erode-radius", type=int, default=1)
    p.add_argument("--limit", type=int, default=0, help="Max number of images to process (0 means all).")
    p.add_argument("--show-progress", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()

    input_root = Path(args.input_root)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    images = list(_iter_images(input_root))
    if args.limit > 0:
        images = images[:args.limit]
    if not images:
        raise RuntimeError(f"no images found under {input_root}")

    pipe = TripoSplatPipeline(
        ckpt_path="ckpts/diffusion_models/triposplat_fp16.safetensors",
        decoder_path="ckpts/vae/triposplat_vae_decoder_fp16.safetensors",
        dinov3_path="ckpts/clip_vision/dino_v3_vit_h.safetensors",
        flux2_vae_encoder_path="ckpts/vae/flux2-vae.safetensors",
        rmbg_path="ckpts/background_removal/birefnet.safetensors",
        device=args.device,
    )

    metrics_csv = out_root / "run_metrics.csv"

    for i, image_path in enumerate(images, start=1):
        sid = _sample_id(input_root, image_path)
        sample_dir = out_root / sid
        sample_dir.mkdir(parents=True, exist_ok=True)

        print(f"[{i}/{len(images)}] processing {image_path}")
        t0 = time.perf_counter()
        gaussian, prepared = pipe.run(
            image=image_path,
            seed=args.seed,
            steps=args.steps,
            guidance_scale=args.guidance_scale,
            shift=args.shift,
            num_gaussians=args.num_gaussians,
            erode_radius=args.erode_radius,
            show_progress=args.show_progress,
            save_latent_debug=True,
            latent_debug_dir=str(out_root),
            sample_id=sid,
        )
        elapsed = time.perf_counter() - t0

        prepared_path = sample_dir / "preprocessed_image.webp"
        ply_path = sample_dir / f"output_{args.num_gaussians}.ply"
        splat_path = sample_dir / f"output_{args.num_gaussians}.splat"

        prepared.save(prepared_path)
        gaussian.save_ply(ply_path)
        gaussian.save_splat(splat_path)

        row = {
            "sample_id": sid,
            "input_path": str(image_path),
            "runtime_sec": round(elapsed, 4),
            "num_gaussians": args.num_gaussians,
            "steps": args.steps,
            "guidance_scale": args.guidance_scale,
            "shift": args.shift,
            "ply_bytes": ply_path.stat().st_size,
            "splat_bytes": splat_path.stat().st_size,
        }
        append_run_row(metrics_csv, row)


if __name__ == "__main__":
    main()


