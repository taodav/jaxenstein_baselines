from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import shlex
from typing import Any

import numpy as np

from baselines.utils.file_system import PROJECT_ROOT_DIR, import_module_to_var


HYPERPARAMS_DIR = PROJECT_ROOT_DIR / "scripts" / "hyperparams"
BOOL_FALSE_FLAGS: set[str] = set()


@dataclass(frozen=True)
class CommandSpec:
    run_args: dict[str, Any]
    arg_tokens: list[str]
    command_tokens: list[str]
    notes: list[str]
    source_run_index: int
    expanded_run_index: int
    expanded_run_count: int


def load_hparams(hparam_path: Path) -> dict[str, Any]:
    return import_module_to_var(hparam_path, "hparams")


def _default_results_dir_for_hparam_path(hparam_path: Path) -> Path:
    resolved_path = hparam_path.resolve()
    try:
        relative_parent = resolved_path.parent.relative_to(HYPERPARAMS_DIR)
    except ValueError:
        relative_parent = Path(".")

    results_dir = Path("results")
    if relative_parent != Path("."):
        results_dir /= relative_parent
    return results_dir


def _normalized_study_name(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return str(value)


def _sequence_sweep_values(value: Any) -> list[Any] | None:
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return None
        values = value.tolist()
    elif isinstance(value, (list, tuple)):
        values = list(value)
    else:
        return None
    if not values:
        raise ValueError("Empty sweeps are not supported.")
    if any(isinstance(item, (list, tuple, np.ndarray)) for item in values):
        raise ValueError("Nested sweeps are not supported.")
    return values


def expand_run_args(run_args: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    fixed_items: list[tuple[str, Any]] = []
    sweep_items: list[tuple[str, list[Any]]] = []
    for key, value in run_args.items():
        sweep_values = _sequence_sweep_values(value)
        if sweep_values is None:
            fixed_items.append((key, value))
        else:
            sweep_items.append((key, sweep_values))

    if not sweep_items:
        return [dict(fixed_items)], []

    expanded = []
    sweep_keys = [key for key, _ in sweep_items]
    for combination in product(*(values for _, values in sweep_items)):
        run = dict(fixed_items)
        run.update(dict(zip(sweep_keys, combination)))
        expanded.append(run)
    return expanded, [
        "expanded Python-list sweep over "
        + ", ".join(sweep_keys)
        + f" into {len(expanded)} command(s)"
    ]


def _serialize_value(value: Any) -> list[str]:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []
    return [str(value)]


def serialize_cli_arg(key: str, value: Any) -> list[str]:
    if value is None:
        return []
    flag = "--" + key.replace("_", "-")
    if isinstance(value, bool):
        if value:
            return [flag]
        return [f"--no-{key.replace('_', '-')}"] if key in BOOL_FALSE_FLAGS else []
    serialized = _serialize_value(value)
    return [flag, *serialized] if serialized else []


def build_command_tokens(base_command: str, run_args: dict[str, Any]) -> tuple[list[str], list[str]]:
    arg_tokens: list[str] = []
    for key, value in run_args.items():
        arg_tokens.extend(serialize_cli_arg(key, value))
    return arg_tokens, [*shlex.split(base_command), *arg_tokens]


def _resolve_experiment_name(command_specs: list[CommandSpec], default_name: str) -> str:
    study_names = {
        study_name
        for spec in command_specs
        if (study_name := _normalized_study_name(spec.run_args.get("study_name"))) is not None
    }
    if not study_names:
        return default_name
    if len(study_names) != 1:
        raise ValueError("Expected one shared study_name, got: " + ", ".join(sorted(study_names)))
    return next(iter(study_names))


def build_command_specs(hparam_path: Path) -> tuple[list[CommandSpec], str, str, dict[str, Any]]:
    hparam_path = Path(hparam_path).expanduser().resolve()
    hparams = load_hparams(hparam_path)
    default_experiment_name = hparams.get("experiment_name", hparam_path.stem)
    default_results_dir = Path(hparams.get("results_dir", _default_results_dir_for_hparam_path(hparam_path)))
    base_command = hparams.get("command", ".venv/bin/python main.py")
    run_dicts = hparams.get("args")
    if not isinstance(run_dicts, list) or not run_dicts:
        raise ValueError("Expected hparams['args'] to be a non-empty list of dictionaries.")

    preexpanded: list[tuple[int, dict[str, Any], list[str], int, int]] = []
    for source_run_index, run_args in enumerate(run_dicts, start=1):
        if not isinstance(run_args, dict):
            raise ValueError("Each hparams['args'] entry must be a dictionary.")
        expanded_runs, expansion_notes = expand_run_args(run_args)
        for expanded_run_index, expanded_run_args in enumerate(expanded_runs, start=1):
            preexpanded.append(
                (
                    source_run_index,
                    dict(expanded_run_args),
                    list(expansion_notes),
                    expanded_run_index,
                    len(expanded_runs),
                )
            )

    total_runs = len(preexpanded)
    command_specs: list[CommandSpec] = []
    for run_number, (source_run_index, run_args, notes, expanded_run_index, expanded_run_count) in enumerate(preexpanded, start=1):
        effective_args = dict(run_args)
        effective_args.setdefault("study_name", default_experiment_name)
        effective_args.setdefault("run_dir", str(default_results_dir / default_experiment_name))
        if "results_path" not in effective_args:
            artifact_dir = default_results_dir / default_experiment_name
            results_path = artifact_dir / (f"run_{run_number:03d}" if total_runs > 1 else "") / "results.json"
            effective_args["results_path"] = str(results_path)
        arg_tokens, command_tokens = build_command_tokens(base_command, effective_args)
        if total_runs > 1:
            notes = [*notes, f"command {run_number}/{total_runs}"]
        command_specs.append(
            CommandSpec(
                run_args=effective_args,
                arg_tokens=arg_tokens,
                command_tokens=command_tokens,
                notes=notes,
                source_run_index=source_run_index,
                expanded_run_index=expanded_run_index,
                expanded_run_count=expanded_run_count,
            )
        )

    experiment_name = _resolve_experiment_name(command_specs, str(default_experiment_name))
    return command_specs, experiment_name, base_command, hparams
