from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any


PROJECT_ROOT_DIR = Path(__file__).resolve().parents[2]


def import_module_from_path(path: str | Path) -> ModuleType:
    path = Path(path).expanduser().resolve()
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def import_module_to_var(path: str | Path, name: str) -> Any:
    module = import_module_from_path(path)
    if not hasattr(module, name):
        raise AttributeError(f"{path} does not define {name!r}")
    return getattr(module, name)
