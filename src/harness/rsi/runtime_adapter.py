"""Read a single task from a standalone Agentic evaluation."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..shared.artifacts import iter_episodes


@dataclass(frozen=True)
class TaskRun:
    task: str
    config: dict[str, Any]
    episodes: list[dict[str, Any]]


def load_task_run(run_dir: Path, task: str) -> TaskRun:
    """Use the exact per-run config, without re-running Init or following a shared cache."""
    if not task.isidentifier():
        raise ValueError(f"Invalid task name: {task!r}")
    path = run_dir / "task_configs" / f"{task}.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    episodes = [item for item in iter_episodes(run_dir / "episodes.jsonl") if item["task"] == task]
    if not episodes:
        raise ValueError(f"No episodes for {task} in {run_dir}")
    keys = {(item["repeat_id"], item["episode_id"]) for item in episodes}
    if len(keys) != len(episodes):
        raise ValueError(f"Duplicate episode in {task} evaluation")
    return TaskRun(task, config, episodes)
