# Launch Scripts

Minimal launch helpers for hyperparameter configs under `scripts/hyperparams`.

Typical local workflow:

```bash
uv run python scripts/write_jobs.py scripts/hyperparams/key-door
bash scripts/launch/onager_launch.sh
uv run python scripts/best_hyperparams_batch.py results/key-door
MPLCONFIGDIR=/tmp/mpl uv run python scripts/plot/plot_env_best_hyperparams.py results/key-door
```

GCP helpers mirror the layout used by `po_exploration`:

```text
results/gcp/<maze>/<experiment>/<launch_id>/<experiment>/
```

Use `--dry-run` before creating TPU resources:

```bash
bash scripts/launch/launch_gcp_experiment.sh --dry-run scripts/hyperparams/key-door
```
