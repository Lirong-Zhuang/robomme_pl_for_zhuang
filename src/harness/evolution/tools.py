"""Read-only evidence selection for a single task."""

from typing import Any


def episode_trace(
    episodes: list[dict[str, Any]], *, repeat_id: int, episode_id: int,
) -> dict[str, Any]:
    for record in episodes:
        if (record["repeat_id"], record["episode_id"]) == (repeat_id, episode_id):
            return record
    raise ValueError(f"No episode {episode_id} in repeat {repeat_id}")
