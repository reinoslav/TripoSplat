# Triplane Feature-Map Visualization

This experiment exports latent feature maps from `TripoSplatPipeline.run()` and saves:

- raw latent tensor (`latent.pt`)
- projected plane energy maps (`xy_energy.png`, `xz_energy.png`, `yz_energy.png`)
- PCA-RGB maps (`xy_pca.png`, `xz_pca.png`, `yz_pca.png`)
- channel grids (`*_channels_k16.png`)
- per-sample stats (`triplane_stats.json`)
- aggregate CSV (`triplane_stats.csv`, `run_metrics.csv`)

## Quick run

```bash
python experiments/triplane_viz/run_batch.py --limit 4 --show-progress
```

## Output layout

`experiments/triplane_viz/results/<sample_id>/`

Example files:

- `latent.pt`
- `latent_meta.json`
- `triplane_stats.json`
- `xy_energy.png`
- `xy_pca.png`
- `xy_channels_k16.png`
- `output_32768.ply`
- `output_32768.splat`

## Notes

- The latent tensor in this codebase is token-based (`[1, T, C]`), not an explicit stored triplane.
- Visualization uses a deterministic cube reshape + orthogonal mean projection to produce XY/XZ/YZ maps for analysis.
- Default settings match `run_example.py` checkpoint paths.

