"""Render model inputs and ordered image attachments."""

from __future__ import annotations

import json
import os
import string
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..shared.artifacts import jsonable


def render_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(jsonable(value), ensure_ascii=False, indent=2)


def render_image_input(value: Any, *, run_dir: Path) -> tuple[str, list[str]]:
    """Render run-relative image paths and resolve the ordered attachments for vLLM."""
    if isinstance(value, str):
        return value, []

    rendered = jsonable(value)
    relative_paths: list[str] = []

    def shorten_paths(item: Any) -> None:
        if isinstance(item, dict):
            if item.get("image") == "<image>":
                image_path = item.get("image_path")
                if not isinstance(image_path, str):
                    raise ValueError("an <image> object is missing image_path")
                absolute_path = (run_dir / Path(image_path).expanduser()).resolve()
                relative_path = os.path.relpath(absolute_path, run_dir)
                item["image_path"] = relative_path
                relative_paths.append(relative_path)
            for key, child in item.items():
                if key not in {"image", "image_path"}:
                    shorten_paths(child)
        elif isinstance(item, list):
            for child in item:
                shorten_paths(child)

    shorten_paths(rendered)
    return (
        json.dumps(rendered, ensure_ascii=False, indent=2),
        [str(run_dir / path) for path in relative_paths],
    )


def render_prompt_inputs(
    template: str, inputs: Mapping[str, Any], run_dir: Path,
) -> tuple[str, list[str]]:
    rendered: dict[str, str] = {}
    image_paths: list[str] = []
    formatter = string.Formatter()
    retained_keyframes = inputs.get("retained_keyframes")
    for _, field_name, _, _ in formatter.parse(template):
        if field_name is None:
            continue
        if field_name not in inputs:
            raise ValueError(f"planner input is missing {field_name!r}")
        if field_name in {"acceptance_criteria", "verification_result", "execution_context",
                          "planning_policy", "task_memory"}:
            # Text from a model cannot introduce extra vision tokens.
            rendered[field_name] = json.dumps(
                inputs[field_name], ensure_ascii=False, separators=(",", ":")
            ).replace("<image>", r"\u003cimage>")
            continue
        rendered[field_name], paths = render_image_input(inputs[field_name], run_dir=run_dir)
        image_paths.extend(paths)
        if field_name == "saved_keyframe" and retained_keyframes:
            evidence, paths = render_image_input(retained_keyframes, run_dir=run_dir)
            rendered[field_name] += "\n\nSaved evidence from other keyframe policies\n" + evidence
            image_paths.extend(paths)
    user_prompt = template.format_map(rendered)
    placeholder_count = user_prompt.count("<image>")
    if placeholder_count != len(image_paths):
        raise ValueError(
            f"planner prompt has {placeholder_count} image placeholders but "
            f"{len(image_paths)} paths"
        )
    return user_prompt, image_paths
