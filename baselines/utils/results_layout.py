from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


LAUNCH_ID_RE = re.compile(r"^\d{8}T\d{6}Z$")


@dataclass(frozen=True)
class ParsedResultsObject:
    env_name: str | None
    experiment_name: str
    launch_id: str
    tail_parts: tuple[str, ...]


def is_launch_id(value: str) -> bool:
    return bool(LAUNCH_ID_RE.fullmatch(value))


def is_direct_artifact_dir(path: Path) -> bool:
    return (
        (path / "results.npy").is_file()
        or (path / "results.json").is_file()
        or any(path.glob("run_*/results.npy"))
        or any(path.glob("run_*/results.json"))
    )


def latest_launch_dir(experiment_dir: Path) -> Path | None:
    launch_dirs = [child for child in experiment_dir.iterdir() if child.is_dir() and is_launch_id(child.name)]
    return max(launch_dirs, key=lambda path: path.name) if launch_dirs else None


def latest_artifact_dir(experiment_dir: Path) -> Path | None:
    if is_direct_artifact_dir(experiment_dir):
        return experiment_dir
    launch_dir = latest_launch_dir(experiment_dir)
    if launch_dir is None:
        return None
    nested_artifact_dir = launch_dir / experiment_dir.name
    if is_direct_artifact_dir(nested_artifact_dir):
        return nested_artifact_dir
    if is_direct_artifact_dir(launch_dir):
        return launch_dir
    return None


def iter_latest_artifact_dirs(env_results_dir: Path) -> list[Path]:
    return [
        artifact_dir
        for experiment_dir in sorted(child for child in env_results_dir.iterdir() if child.is_dir())
        if (artifact_dir := latest_artifact_dir(experiment_dir)) is not None
    ]


def parse_results_object_uri(gcs_root: str, uri: str) -> ParsedResultsObject | None:
    prefix = gcs_root.rstrip("/") + "/"
    if not uri.startswith(prefix):
        return None

    parts = tuple(part for part in uri[len(prefix):].split("/") if part)
    if len(parts) < 3:
        return None
    launch_index = next((idx for idx, part in enumerate(parts) if is_launch_id(part)), None)
    if launch_index is None or launch_index < 1:
        return None
    if launch_index == 1:
        return ParsedResultsObject(None, parts[0], parts[1], parts[2:])
    return ParsedResultsObject(
        env_name="/".join(parts[: launch_index - 1]),
        experiment_name=parts[launch_index - 1],
        launch_id=parts[launch_index],
        tail_parts=parts[launch_index + 1 :],
    )
