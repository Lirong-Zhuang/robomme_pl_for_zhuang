"""Build the verification request for a completed action."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..prompts.verification import verification_prompt
from ..prompts.verification import verification_sections
from ..task_memory import uses_text_keyframes
from .rendering import render_prompt_inputs


def build_verification_messages(
    task_config: Mapping[str, Any], inputs: Mapping[str, Any], run_dir: Path,
    *, memory_only: bool = False,
) -> tuple[list[dict[str, str]], list[str]]:
    write_memory = uses_text_keyframes(task_config) and inputs["keyframe_policy"]["capture_available"]
    mode = inputs["keyframe_policy"]["capture_mode"] if write_memory else None
    template = "\n\n".join(verification_sections(
        uses_keyframes=bool(task_config.get("keyframes")), write_memory=write_memory, memory_only=memory_only,
    ))
    user, paths = render_prompt_inputs(template, inputs, run_dir)
    return [
        {"role": "system", "content": verification_prompt(capture_mode=mode, memory_only=memory_only)},
        {"role": "user", "content": user},
    ], paths
