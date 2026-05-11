from __future__ import annotations

from pathlib import Path
from typing import Any
import json

import numpy as np


EXCLUDED_HPARAM_KEYS = {
    "debug",
    "num_seeds",
    "progress_log_freq",
    "results_path",
    "run_dir",
    "run_tag",
    "seed",
    "steps_log_freq",
    "study_name",
    "update_log_freq",
}
REQUIRED_METRIC_KEYS = (
    "returned_episode",
    "returned_episode_returns",
    "returned_discounted_episode_returns",
)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} did not contain a JSON object.")
    return payload


def _load_npy(path: Path) -> dict[str, Any]:
    payload = np.load(path, allow_pickle=True)
    if isinstance(payload, np.ndarray) and payload.shape == ():
        payload = payload.item()
    if not isinstance(payload, dict):
        raise ValueError(f"{path} did not contain a saved result dictionary.")
    return payload


def _load_result(path: Path) -> dict[str, Any]:
    if path.suffix == ".npy":
        return _load_npy(path)
    return _load_json(path)


def result_paths(directory: Path) -> list[Path]:
    direct_npy = directory / "results.npy"
    if direct_npy.is_file():
        return [direct_npy]
    direct_json = directory / "results.json"
    if direct_json.is_file():
        return [direct_json]
    npy_paths = sorted(directory.glob("run_*/results.npy"))
    if npy_paths:
        return npy_paths
    return sorted(directory.glob("run_*/results.json"))


def normalize_hparams(payload: dict[str, Any]) -> dict[str, Any]:
    args = payload.get("args", {})
    if not isinstance(args, dict):
        args = {}
    hparams = {
        key: value
        for key, value in sorted(args.items())
        if key not in EXCLUDED_HPARAM_KEYS and (isinstance(value, (bool, int, float, str)) or value is None)
    }
    if isinstance(payload.get("algorithm"), str):
        hparams.setdefault("algorithm", payload["algorithm"])
    return hparams


def _finite_log_values(logs: list[dict[str, Any]], key: str) -> np.ndarray:
    values = []
    for row in logs:
        value = row.get(key)
        values.append(np.nan if value is None else float(value))
    return np.asarray(values, dtype=np.float64)


def _last_fraction(values: np.ndarray, fraction: float = 0.1) -> np.ndarray:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return finite
    count = max(1, int(np.ceil(finite.size * fraction)))
    return finite[-count:]


def _mean_or_nan(values: np.ndarray) -> float:
    return float(np.nan) if values.size == 0 else float(np.nanmean(values))


def _logged_update_values(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 0:
        return values.reshape(1)
    if values.ndim == 1:
        return values
    if values.ndim == 2:
        return values.mean(axis=1)
    return values.mean(axis=(-2, -1))


def _logged_metric_runs(metric: np.ndarray) -> np.ndarray:
    metric = np.asarray(metric, dtype=np.float64)
    if metric.ndim < 2:
        raise ValueError("Expected metric with a leading run axis and at least one logged axis.")
    return np.stack([_logged_update_values(metric[run_idx]) for run_idx in range(metric.shape[0])])


def _logged_update_numbers(num_updates: int, update_log_freq: int) -> np.ndarray:
    starts = np.arange(0, num_updates, update_log_freq, dtype=np.int64)
    return np.minimum(starts + update_log_freq - 1, num_updates - 1) + 1


def _timesteps_from_metrics(metrics: dict[str, Any], values: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    num_points = values.shape[1]
    num_updates = int(config.get("NUM_UPDATES", config.get("num_updates", 0)) or 0)
    update_log_freq = int(config.get("UPDATE_LOG_FREQ", config.get("update_log_freq", 1)) or 1)
    num_steps = int(config.get("NUM_STEPS", config.get("num_steps", 1)) or 1)
    num_envs = int(config.get("NUM_ENVS", config.get("num_envs", 1)) or 1)
    if num_updates > 0 and update_log_freq > 0:
        updates = _logged_update_numbers(num_updates, update_log_freq)
        if updates.shape[0] == num_points:
            return updates.astype(np.float64) * num_steps * num_envs

    if "timestep" not in metrics:
        return np.arange(num_points, dtype=np.float64)
    timestep = np.asarray(metrics["timestep"], dtype=np.float64)
    if timestep.ndim < 2:
        return np.arange(num_points, dtype=np.float64)
    x_runs = _logged_metric_runs(timestep)
    x = x_runs[0]
    if x.shape[0] == num_points:
        return x * num_envs
    return np.arange(num_points, dtype=np.float64)


def _completed_episode_values(values: np.ndarray, done: np.ndarray) -> np.ndarray:
    return np.asarray(values)[np.asarray(done, dtype=bool)].astype(np.float64, copy=False)


def _sidecar_run_summary(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    metrics = payload.get("metrics")
    summary = payload.get("summary")
    config = payload.get("config", {})
    if not isinstance(metrics, dict) or not isinstance(summary, dict) or not isinstance(config, dict):
        raise ValueError(f"{path} did not contain a po_exploration-style result payload.")
    for key in REQUIRED_METRIC_KEYS:
        if key not in metrics:
            raise ValueError(f"{path} is missing required metric {key!r}.")

    returns_runs = _logged_metric_runs(metrics["returned_episode_returns"])
    discounted_runs = _logged_metric_runs(metrics["returned_discounted_episode_returns"])
    timesteps = _timesteps_from_metrics(metrics, returns_runs, config)
    returns = np.nanmean(returns_runs, axis=0)
    discounted_returns = np.nanmean(discounted_runs, axis=0)
    score = _mean_or_nan(_last_fraction(returns))
    discounted_score = _mean_or_nan(_last_fraction(discounted_returns))

    runs = summary.get("runs", [])
    hparams = runs[0].get("hparams", {}) if runs and isinstance(runs[0], dict) else {}
    if not isinstance(hparams, dict):
        hparams = {}
    if isinstance(payload.get("algorithm"), str):
        hparams.setdefault("algorithm", payload["algorithm"])
    elif isinstance(config.get("algorithm"), str):
        hparams.setdefault("algorithm", config["algorithm"])
    hparams = normalize_hparams({"args": hparams, "algorithm": hparams.get("algorithm")})

    done = np.asarray(metrics["returned_episode"], dtype=bool)
    completed_returns = [
        _completed_episode_values(np.asarray(metrics["returned_episode_returns"])[run_idx], done[run_idx])
        for run_idx in range(done.shape[0])
    ]
    flat_completed = np.concatenate([values for values in completed_returns if values.size]) if any(
        values.size for values in completed_returns
    ) else np.asarray([], dtype=np.float64)

    return {
        "path": str(path),
        "algorithm": hparams.get("algorithm", config.get("algorithm")),
        "hparams": hparams,
        "hyperparams": hparams,
        "timesteps": timesteps,
        "returns": returns,
        "discounted_returns": discounted_returns,
        "return_runs": returns_runs,
        "discounted_return_runs": discounted_runs,
        "episode_lengths": _logged_metric_runs(metrics["returned_episode_lengths"]),
        "score": score,
        "discounted_score": discounted_score,
        "mean_return": _mean_or_nan(flat_completed),
        "max_return": float(np.nanmax(flat_completed)) if flat_completed.size else float(np.nan),
        "final_return": float(returns[np.isfinite(returns)][-1]) if np.isfinite(returns).any() else float(np.nan),
    }


def _json_run_summary(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    logs = payload.get("logs", [])
    if not isinstance(logs, list):
        logs = []
    returns = _finite_log_values(logs, "ep_rew_mean")
    discounted_returns = _finite_log_values(logs, "ep_discounted_rew_mean")
    if not np.isfinite(discounted_returns).any():
        discounted_returns = returns.copy()
    lengths = _finite_log_values(logs, "ep_len_mean")
    timesteps = np.asarray([row.get("timesteps_per_seed", idx + 1) for idx, row in enumerate(logs)], dtype=np.float64)
    score_values = _last_fraction(returns)
    score = _mean_or_nan(score_values)
    discounted_score = _mean_or_nan(_last_fraction(discounted_returns))
    hparams = normalize_hparams(payload)
    return {
        "path": str(path),
        "algorithm": payload.get("algorithm"),
        "hparams": hparams,
        "hyperparams": hparams,
        "timesteps": timesteps,
        "returns": returns,
        "discounted_returns": discounted_returns,
        "episode_lengths": lengths,
        "score": score,
        "discounted_score": discounted_score,
        "mean_return": _mean_or_nan(returns[np.isfinite(returns)]),
        "max_return": float(np.nanmax(returns)) if np.isfinite(returns).any() else float(np.nan),
        "final_return": float(returns[np.isfinite(returns)][-1]) if np.isfinite(returns).any() else float(np.nan),
    }


def run_summary(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    if isinstance(payload.get("metrics"), dict) and isinstance(payload.get("summary"), dict):
        return _sidecar_run_summary(path, payload)
    return _json_run_summary(path, payload)


def select_best(runs: list[dict[str, Any]], score_key: str) -> dict[str, Any]:
    finite_runs = [run for run in runs if np.isfinite(run[score_key])]
    if finite_runs:
        return max(finite_runs, key=lambda run: run[score_key])
    return runs[0]


def build_best_hyperparams(directory: Path) -> dict[str, Any]:
    paths = result_paths(directory)
    if not paths:
        raise ValueError(f"No results.json files found in {directory}.")
    runs = [run_summary(path, _load_result(path)) for path in paths]
    return {
        "artifact_dir": str(directory),
        "runs": runs,
        "best_undiscounted": select_best(runs, "score"),
        "best_discounted": select_best(runs, "discounted_score"),
    }


def save_best_hyperparams(directory: Path, output_name: str = "best_hyperparams.npy") -> tuple[Path, dict[str, Any]]:
    directory = directory.expanduser().resolve()
    payload = build_best_hyperparams(directory)
    output_path = directory / output_name
    np.save(output_path, payload, allow_pickle=True)
    return output_path, payload
