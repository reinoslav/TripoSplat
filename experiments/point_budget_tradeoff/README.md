# Point-Budget Tradeoff Experiment

This experiment measures the practical tradeoff between Gaussian point budget and:

- decode runtime
- export file size (`.ply` / `.splat`)
- simple geometric/statistical proxies (`bbox_diag`, opacity/scale summaries)

It runs the denoiser once per image, then replays the decoder at multiple budgets.

## Run

```bash
python experiments/point_budget_tradeoff/run_tradeoff.py --limit 3 --show-progress --save-exports
```

## Useful flags

- `--counts 32768,65536,131072,262144`
- `--input-root static/example_inputs`
- `--out-dir experiments/point_budget_tradeoff/results`
- `--device cuda` (or `cpu`)
- `--dry-run` to preview image discovery without model execution

## Outputs

Under `experiments/point_budget_tradeoff/results/`:

- `tradeoff_metrics.csv` : one row per image and budget
- `aggregate_tradeoff.png` : average trend plots across images
- `summary.json` : run summary metadata
- `<sample_id>/tradeoff_curve.png` : per-image curve
- `<sample_id>/preprocessed_image.webp`
- `<sample_id>/output_<budget>.ply` and `.splat` (when `--save-exports` is enabled)

## Why this is meaningful

You get directly actionable curves for selecting a budget:

- where decode time starts scaling sharply
- where file-size growth becomes expensive
- where higher budgets stop changing geometry proxies much

