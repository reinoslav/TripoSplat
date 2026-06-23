import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def _normalize_01(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = x.astype(np.float32)
    mn = float(x.min())
    mx = float(x.max())
    return (x - mn) / (mx - mn + eps)


def _to_uint8_image(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return (x * 255.0).round().astype(np.uint8)


def _latent_tokens(latent: torch.Tensor) -> torch.Tensor:
    if latent.ndim == 3:
        if latent.shape[0] != 1:
            raise ValueError(f"expected B=1 for latent with shape [B,T,C], got {tuple(latent.shape)}")
        return latent[0]
    if latent.ndim == 2:
        return latent
    raise ValueError(f"expected latent shape [1,T,C] or [T,C], got {tuple(latent.shape)}")


def _project_planes(latent: torch.Tensor) -> tuple[dict, dict]:
    tokens = _latent_tokens(latent).detach().float().cpu()
    t, c = tokens.shape
    side = math.ceil(t ** (1.0 / 3.0))
    total = side ** 3
    if total != t:
        padded = torch.zeros((total, c), dtype=tokens.dtype)
        padded[:t] = tokens
    else:
        padded = tokens
    grid = padded.reshape(side, side, side, c)
    planes = {
        "xy": grid.mean(dim=2).permute(2, 0, 1),
        "xz": grid.mean(dim=1).permute(2, 0, 1),
        "yz": grid.mean(dim=0).permute(2, 0, 1),
    }
    meta = {
        "token_count": int(t),
        "channels": int(c),
        "cube_side": int(side),
        "padded_tokens": int(total - t),
    }
    return planes, meta


def energy_map(plane_chw: torch.Tensor) -> np.ndarray:
    e = torch.linalg.norm(plane_chw, dim=0)
    return _normalize_01(e.numpy())


def pca_rgb(plane_chw: torch.Tensor) -> np.ndarray:
    c, h, w = plane_chw.shape
    x = plane_chw.reshape(c, h * w).T
    x = x - x.mean(0, keepdim=True)
    q = min(3, min(x.shape))
    if q == 0:
        return np.zeros((h, w, 3), dtype=np.float32)
    _, _, v = torch.pca_lowrank(x, q=q)
    y = x @ v[:, :q]
    if q < 3:
        y = torch.cat([y, torch.zeros((y.shape[0], 3 - q), dtype=y.dtype)], dim=1)
    y = y.reshape(h, w, 3).permute(2, 0, 1).numpy()
    y = _normalize_01(y).transpose(1, 2, 0)
    return y


def channel_grid(plane_chw: torch.Tensor, k: int = 16) -> np.ndarray:
    c, h, w = plane_chw.shape
    k = max(1, min(k, c))
    channels = plane_chw[:k].numpy()
    channels = np.stack([_normalize_01(ch) for ch in channels], axis=0)
    cols = int(math.ceil(math.sqrt(k)))
    rows = int(math.ceil(k / cols))
    canvas = np.zeros((rows * h, cols * w), dtype=np.float32)
    for i in range(k):
        r, col = divmod(i, cols)
        canvas[r * h:(r + 1) * h, col * w:(col + 1) * w] = channels[i]
    return canvas


def _hist_entropy(x: np.ndarray, bins: int = 64, eps: float = 1e-12) -> float:
    hist, _ = np.histogram(x.reshape(-1), bins=bins, range=(0.0, 1.0), density=False)
    p = hist.astype(np.float64)
    p = p / max(float(p.sum()), eps)
    p = p[p > 0]
    return float(-(p * np.log2(p + eps)).sum())


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a1 = a.reshape(-1).astype(np.float64)
    b1 = b.reshape(-1).astype(np.float64)
    if np.std(a1) < 1e-12 or np.std(b1) < 1e-12:
        return 0.0
    return float(np.corrcoef(a1, b1)[0, 1])


def compute_triplane_stats(latent: torch.Tensor) -> dict:
    planes, meta = _project_planes(latent)
    energies = {k: energy_map(v) for k, v in planes.items()}
    tok = _latent_tokens(latent).detach().float().cpu().numpy()
    stats = {
        "token_count": meta["token_count"],
        "channels": meta["channels"],
        "cube_side": meta["cube_side"],
        "padded_tokens": meta["padded_tokens"],
        "mean_abs": float(np.mean(np.abs(tok))),
        "sparsity_tau_1e2": float(np.mean(np.abs(tok) < 1e-2)),
        "plane_entropy_xy": _hist_entropy(energies["xy"]),
        "plane_entropy_xz": _hist_entropy(energies["xz"]),
        "plane_entropy_yz": _hist_entropy(energies["yz"]),
        "corr_xy_xz": _corr(energies["xy"], energies["xz"]),
        "corr_xy_yz": _corr(energies["xy"], energies["yz"]),
        "corr_xz_yz": _corr(energies["xz"], energies["yz"]),
    }
    return stats


def append_csv_row(csv_path: Path, row_dict: dict) -> None:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row_dict.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row_dict)


def _save_rgb(path: Path, x: np.ndarray) -> None:
    Image.fromarray(_to_uint8_image(x), mode="RGB").save(path)


def _save_gray(path: Path, x: np.ndarray) -> None:
    Image.fromarray(_to_uint8_image(x), mode="L").save(path)


def save_latent_debug_artifacts(latent: torch.Tensor, out_dir: Path, sample_id: str, channel_grid_k: int = 16) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    planes, meta = _project_planes(latent)
    stats = compute_triplane_stats(latent)

    for name, plane in planes.items():
        _save_gray(out_dir / f"{name}_energy.png", energy_map(plane))
        _save_rgb(out_dir / f"{name}_pca.png", pca_rgb(plane))
        _save_gray(out_dir / f"{name}_channels_k{channel_grid_k}.png", channel_grid(plane, k=channel_grid_k))

    with (out_dir / "latent_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    with (out_dir / "triplane_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    row = {"sample_id": sample_id}
    row.update(stats)
    append_csv_row(out_dir.parent / "triplane_stats.csv", row)

    return stats

