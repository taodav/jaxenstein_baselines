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
ERROR_BANDS = {"none", "ci95", "sem", "std"}
TWO_SIDED_T_95_CRITICAL = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
    30: 2.042,
}


def load_best_payload(path: Path) -> dict[str, Any]:
    payload = np.load(path, allow_pickle=True)
    if isinstance(payload, np.ndarray) and payload.shape == ():
        payload = payload.item()
    if not isinstance(payload, dict):
        raise ValueError(f"{path} did not contain a saved best-hyperparams payload.")
    return payload


def algorithm_key(run: dict[str, Any]) -> str:
    hparams = run.get("hparams")
    if not isinstance(hparams, dict):
        hparams = run.get("hyperparams", {})
    value = run.get("algorithm") or hparams.get("algorithm")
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


def _smoothed_runs(run_values: np.ndarray, window: int) -> np.ndarray:
    return np.stack([moving_average(run_y, window) for run_y in run_values])


def _run_mean(run_values: np.ndarray) -> np.ndarray:
    counts = np.sum(np.isfinite(run_values), axis=0)
    sums = np.nansum(run_values, axis=0)
    return np.divide(sums, counts, out=np.full_like(sums, np.nan, dtype=np.float64), where=counts > 0)


def _t_critical_95(counts: np.ndarray) -> np.ndarray:
    critical = np.full_like(counts, np.nan, dtype=np.float64)
    for count in np.unique(counts[counts > 1]):
        df = int(count) - 1
        critical[counts == count] = TWO_SIDED_T_95_CRITICAL.get(df, 1.96)
    return critical


def _run_spread(run_values: np.ndarray, mode: str) -> np.ndarray:
    counts = np.sum(np.isfinite(run_values), axis=0)
    mean = _run_mean(run_values)
    squared_error = np.where(np.isfinite(run_values), np.square(run_values - mean), 0.0)
    variance = np.divide(
        np.sum(squared_error, axis=0),
        np.maximum(counts - 1, 1),
        out=np.full_like(mean, np.nan, dtype=np.float64),
        where=counts > 1,
    )
    std = np.sqrt(variance)
    if mode == "std":
        return std
    sem = np.divide(
        std,
        np.sqrt(counts),
        out=np.full_like(std, np.nan, dtype=np.float64),
        where=counts > 1,
    )
    if mode == "ci95":
        return sem * _t_critical_95(counts)
    return sem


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
        "hparams": run.get("hparams", run.get("hyperparams", {})),
    }


def plot_series_entries(
    entries: list[dict[str, Any]],
    *,
    metric_name: str,
    title: str | None = None,
    individual_runs: bool = False,
    smoothing_window: int = 1,
    error_band: str = "ci95",
):
    if error_band not in ERROR_BANDS:
        raise ValueError(f"error_band must be one of {sorted(ERROR_BANDS)}.")

    fig, ax = plt.subplots(figsize=(8.5, 5.25), constrained_layout=True)
    for entry in entries:
        key = str(entry["algorithm_key"])
        color = ALGORITHM_COLORS.get(key, "#777777")
        x = np.asarray(entry["timesteps"], dtype=np.float64)
        run_values = np.asarray(entry.get("run_values", []), dtype=np.float64)
        smoothed_run_values = None
        if run_values.ndim == 2 and run_values.shape[1] == x.size:
            smoothed_run_values = _smoothed_runs(run_values, smoothing_window)
            y = _run_mean(smoothed_run_values)
        else:
            y = moving_average(np.asarray(entry["values"], dtype=np.float64), smoothing_window)
        ax.plot(x, y, label=str(entry["label"]), color=color, linewidth=2.0)
        if error_band != "none" and smoothed_run_values is not None and smoothed_run_values.shape[0] > 1:
            spread = _run_spread(smoothed_run_values, error_band)
            ax.fill_between(x, y - spread, y + spread, color=color, alpha=0.16, linewidth=0)
        if individual_runs:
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
