from __future__ import annotations

from pathlib import Path


IGNORED_HPARAM_DIR_NAMES = {"old", "testing", "__pycache__"}


def is_hparam_helper_path(path: Path) -> bool:
    return path.name == "base.py" or path.name.startswith("_")


def is_hparam_config_path(path: Path) -> bool:
    return path.is_file() and path.suffix == ".py" and not is_hparam_helper_path(path)


def resolve_hparam_paths(hparam_path: str | Path) -> list[Path]:
    path = Path(hparam_path).expanduser().resolve()
    if path.is_dir():
        hparam_paths = sorted(
            child
            for child in path.iterdir()
            if child.name not in IGNORED_HPARAM_DIR_NAMES and is_hparam_config_path(child)
        )
        if not hparam_paths:
            raise ValueError(f"No runnable .py hyperparameter configs found in {path}")
        return hparam_paths
    if is_hparam_helper_path(path):
        raise ValueError(f"{path} is a helper file, not a runnable hyperparameter config.")
    return [path]
