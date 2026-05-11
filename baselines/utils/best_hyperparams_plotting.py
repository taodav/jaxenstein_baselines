from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


ALGORITHM_LABELS = {
    "ppo_rnn": "PPO",
    "ppo": "PPO",
    "ppo_rnd": "PPO + RND",
    "ppo_icm": "PPO + ICM",
}
ALGORITHM_COLORS = {
    "ppo_rnn": "#4C78A8",
    "ppo": "#4C78A8",
    "ppo_rnd": "#54A24B",
    "ppo_icm": "#F58518",
}
ALGORITHM_ORDER = ["ppo_rnn", "ppo", "ppo_rnd", "ppo_icm"]
SELECTION_KEYS = {"undiscounted": "best_undiscounted", "discounted": "best_discounted"}
METRIC_KEYS = {"undiscounted": "returns", "discounted": "discounted_returns"}


def load_best_payload(path: Path) -> dict[str, Any]:
    payload = np.load(path, allow_pickle=True)
    if isinstance(payload, np.ndarray) and payload.shape == ():
        payload = payload.item()
    if not isinstance(payload, dict):
        raise ValueError(f"{path} did not contain a saved best-hyperparams payload.")
    return payload


def algorithm_key(run: dict[str, Any]) -> str:
    value = run.get("algorithm") or run.get("hparams", {}).get("algorithm")
    return str(value or "unknown")


def algorithm_label(key: str) -> str:
    return ALGORITHM_LABELS.get(key, key.replace("_", " ").upper())


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or values.size == 0:
        return values
    finite = np.asarray(values, dtype=np.float64)
    out = finite.copy()
    for idx in range(values.size):
        lo = max(0, idx - window + 1)
        out[idx] = np.nanmean(finite[lo : idx + 1])
    return out


def build_series_entry(
    path: Path,
    *,
    selection: str,
    metric_name: str,
) -> dict[str, Any]:
    payload = load_best_payload(path)
    run = payload[SELECTION_KEYS[selection]]
    key = algorithm_key(run)
    metric_key = METRIC_KEYS[metric_name]
    values = np.asarray(run.get(metric_key, []), dtype=np.float64)
    run_values_key = "return_runs" if metric_key == "returns" else "discounted_return_runs"
    return {
        "path": path,
        "algorithm_key": key,
        "label": algorithm_label(key),
        "timesteps": np.asarray(run.get("timesteps", []), dtype=np.float64),
        "values": values,
        "run_values": np.asarray(run.get(run_values_key, []), dtype=np.float64),
        "all_runs": payload.get("runs", []),
        "selection": selection,
        "metric": metric_name,
        "hparams": run.get("hparams", {}),
    }


def plot_series_entries(
    entries: list[dict[str, Any]],
    *,
    metric_name: str,
    title: str | None = None,
    individual_runs: bool = False,
    smoothing_window: int = 1,
):
    fig, ax = plt.subplots(figsize=(8.5, 5.25), constrained_layout=True)
    for entry in entries:
        key = str(entry["algorithm_key"])
        color = ALGORITHM_COLORS.get(key, "#777777")
        x = np.asarray(entry["timesteps"], dtype=np.float64)
        y = moving_average(np.asarray(entry["values"], dtype=np.float64), smoothing_window)
        ax.plot(x, y, label=str(entry["label"]), color=color, linewidth=2.0)
        if individual_runs:
            run_values = np.asarray(entry.get("run_values", []), dtype=np.float64)
            if run_values.ndim == 2:
                for run_y in run_values:
                    ax.plot(x, moving_average(run_y, smoothing_window), color=color, alpha=0.18, linewidth=1.0)
            else:
                for run in entry.get("all_runs", []):
                    rx = np.asarray(run.get("timesteps", []), dtype=np.float64)
                    ry = moving_average(np.asarray(run.get(METRIC_KEYS[metric_name], []), dtype=np.float64), smoothing_window)
                    ax.plot(rx, ry, color=color, alpha=0.18, linewidth=1.0)

    ax.set_xlabel("Timesteps per seed")
    ax.set_ylabel("Episode return")
    if title:
        ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    return fig, ax
