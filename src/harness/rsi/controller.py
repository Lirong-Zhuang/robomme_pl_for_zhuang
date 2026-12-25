"""Prepare a task review independently of the live evaluation process."""

from pathlib import Path

from ..eval_metrics import summarize_episode_success
from ..evolution.agent import build_review_messages
from ..evolution.tools import episode_trace
from .runtime_adapter import load_task_run


def preview_review(
    run_dir: Path, task: str, *, episode_id: int | None = None, repeat_id: int = 1,
) -> list[dict[str, str]]:
    run = load_task_run(run_dir, task)
    context = {
        "task": run.task,
        "task_config": run.config,
        "summary": summarize_episode_success(run.episodes),
        "episodes": [
            {key: item.get(key) for key in ("repeat_id", "episode_id", "status", "termination_reason")}
            for item in run.episodes
        ],
    }
    if episode_id is not None:
        context["trace"] = episode_trace(run.episodes, repeat_id=repeat_id, episode_id=episode_id)
    return build_review_messages(context)
