"""Batch scheduling for standalone and repeated RoboMME evaluations."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..shared.artifacts import iter_episodes


EpisodeKey = tuple[int, str, int]


def resume_episodes(path: Path, *, overwrite: bool) -> tuple[list[dict[str, Any]], set[EpisodeKey]]:
    """Keep prior records but retry episodes that ended in an execution error."""
    records = list(iter_episodes(path)) if path.exists() and not overwrite else []
    completed = {
        (record["repeat_id"], record["task"], record["episode_id"])
        for record in records
        if record.get("status") != "error"
    }
    return records, completed


def episode_requests(
    tasks: Sequence[str], episode_ids: Sequence[int], num_repeats: int,
) -> dict[str, list[EpisodeKey]]:
    return {
        task: [
            (repeat_id, task, episode_id)
            for repeat_id in range(1, num_repeats + 1)
            for episode_id in episode_ids
        ]
        for task in tasks
    }
