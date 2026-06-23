"""
Latent feature-map visualization utilities for TripoSplat.

The latent tensor has shape [1, T, C] where:
  T = 8192 tokens  (the learned 3D representation)
  C = 16 channels  (per-token feature dimension)

Visualizations
--------------
1. token_energy_sorted  - token L2 norms sorted descending.
                          Shows how many tokens carry signal vs are near-zero.
2. pca_scatter          - 2-D PCA scatter of all T tokens, coloured by energy.
                          Clusters = groups of tokens with similar features.
3. channel_correlation  - 16x16 Pearson correlation heatmap between channels.
4. channel_histograms   - one histogram per channel (value distribution).
5. summary.png          - all four panels combined in one figure.
"""

import csv
import json
import math
from pathlib import Path

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tokens(latent: torch.Tensor) -> np.ndarray:
    """Return float32 numpy [T, C] from a [1,T,C] or [T,C] tensor."""
    t = latent.detach().float().cpu()
    if t.ndim == 3:
        t = t[0]
    return t.numpy()


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def compute_latent_stats(tokens: np.ndarray) -> dict:
    energy = np.linalg.norm(tokens, axis=-1)
    corr = np.corrcoef(tokens.T)
    triu_idx = np.triu_indices(corr.shape[0], k=1)
    off_diag = corr[triu_idx]
    p_hist, _ = np.histogram(energy / (energy.max() + 1e-8), bins=64)
    p = p_hist.astype(np.float64)
    p = p / max(p.sum(), 1e-12)
    p = p[p > 0]
    entropy = float(-(p * np.log2(p + 1e-12)).sum())
    return {
        "token_count": int(tokens.shape[0]),
        "channels": int(tokens.shape[1]),
        "mean_abs": float(np.mean(np.abs(tokens))),
        "std": float(np.std(tokens)),
        "sparsity_tau_1e2": float(np.mean(np.abs(tokens) < 1e-2)),
        "energy_median": float(np.median(energy)),
        "energy_p90": float(np.percentile(energy, 90)),
        "energy_entropy": entropy,
        "channel_corr_mean_abs": float(np.mean(np.abs(off_diag))),
        "channel_corr_max_abs": float(np.max(np.abs(off_diag))),
    }


# ---------------------------------------------------------------------------
# CSV helper
# ---------------------------------------------------------------------------

def append_csv_row(csv_path: Path, row_dict: dict) -> None:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row_dict.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row_dict)


# ---------------------------------------------------------------------------
# Summary figure (all panels in one PNG)
# ---------------------------------------------------------------------------

def plot_summary_figure(tokens: np.ndarray, sample_id: str):
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    T, C = tokens.shape
    energy = np.linalg.norm(tokens, axis=-1)

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle(
        f"Latent token analysis  —  {sample_id}  [{T} tokens × {C} channels]",
        fontsize=13,
    )
    gs = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

    # Panel 1 — token energy sorted
    ax1 = fig.add_subplot(gs[0, 0])
    energy_sorted = np.sort(energy)[::-1]
    ax1.fill_between(np.arange(len(energy_sorted)), energy_sorted,
                     alpha=0.75, color="steelblue")
    ax1.axhline(float(np.median(energy)), color="tomato", linewidth=1.3,
                linestyle="--", label=f"median = {np.median(energy):.2f}")
    ax1.set_xlabel("Token rank (sorted by energy)")
    ax1.set_ylabel("L2 norm")
    ax1.set_title("Token energy (sorted)")
    ax1.legend(fontsize=8)

    # Panel 2 — PCA scatter
    ax2 = fig.add_subplot(gs[0, 1])
    x_t = torch.from_numpy(tokens)
    x_t = x_t - x_t.mean(0, keepdim=True)
    _, _, v = torch.pca_lowrank(x_t, q=min(3, min(x_t.shape)))
    proj = (x_t @ v[:, :2]).numpy()
    energy_norm = (energy - energy.min()) / (energy.max() - energy.min() + 1e-8)
    sc = ax2.scatter(proj[:, 0], proj[:, 1], c=energy_norm, cmap="viridis",
                     s=1.2, alpha=0.55, linewidths=0)
    plt.colorbar(sc, ax=ax2, label="token L2 norm (scaled)")
    ax2.set_xlabel("PC 1")
    ax2.set_ylabel("PC 2")
    ax2.set_title("Token PCA scatter (8 192 tokens)")

    # Panel 3 — channel correlation heatmap
    ax3 = fig.add_subplot(gs[0, 2])
    corr = np.corrcoef(tokens.T)
    im = ax3.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
    plt.colorbar(im, ax=ax3, label="Pearson r")
    ax3.set_xlabel("Channel")
    ax3.set_ylabel("Channel")
    ax3.set_xticks(range(C))
    ax3.set_yticks(range(C))
    ax3.tick_params(labelsize=7)
    ax3.set_title("Channel correlation matrix")

    # Panel 4 — per-channel histograms (spans full bottom row)
    cols_h = 8
    rows_h = math.ceil(C / cols_h)
    inner_gs = gs[1, :].subgridspec(rows_h, cols_h, hspace=0.65, wspace=0.45)
    for i in range(C):
        r, c_ = divmod(i, cols_h)
        ax = fig.add_subplot(inner_gs[r, c_])
        ax.hist(tokens[:, i], bins=35, color="mediumslateblue",
                edgecolor="none", alpha=0.85)
        ax.set_title(f"ch {i}", fontsize=7)
        ax.tick_params(labelsize=6)

    return fig


# ---------------------------------------------------------------------------
# Main entry point called by TripoSplatPipeline
# ---------------------------------------------------------------------------

def save_latent_debug_artifacts(latent: torch.Tensor, out_dir: Path,
                                sample_id: str, dpi: int = 130) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokens = _tokens(latent)
    stats = compute_latent_stats(tokens)

    fig = plot_summary_figure(tokens, sample_id)
    fig.savefig(out_dir / "summary.png", dpi=dpi)
    plt.close(fig)

    with (out_dir / "latent_meta.json").open("w", encoding="utf-8") as f:
        json.dump({"token_count": stats["token_count"],
                   "channels": stats["channels"]}, f, indent=2)
    with (out_dir / "triplane_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    row = {"sample_id": sample_id}
    row.update(stats)
    append_csv_row(out_dir.parent / "triplane_stats.csv", row)

    return stats