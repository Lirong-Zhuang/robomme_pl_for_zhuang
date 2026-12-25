"""Build initial and follow-up planning requests."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..grounding import GroundingContractRegistry
from ..grounding_prompt import render_followup_output
from ..grounding_prompt import render_grounding_prompt
from ..grounding_prompt import render_subgoal_arguments
from ..prompts.verification import capture_prompt
from ..task_memory import SubgoalResolver
from ..task_memory import uses_text_keyframes
from .rendering import render_prompt_inputs


def build_planner_messages(
    task_config: Mapping[str, Any],
    *,
    run_dir: Path,
    prompt_name: str,
    inputs: Mapping[str, Any],
    point_coordinate_space: str,
    contracts: GroundingContractRegistry,
    resolver: SubgoalResolver,
) -> tuple[list[dict[str, str]], list[str]]:
    prompt = task_config["vlm_prompts"][prompt_name]
    template = prompt["user_prompt_template"]
    system_prompt = prompt["system_prompt"]
    first_plan = prompt_name == "first_planning"
    policy = {k: task_config["planning"][k] for k in ("ordering_rules", "stop_condition")}
    user_prompt, image_paths = render_prompt_inputs(template, {**inputs, "planning_policy": policy}, run_dir)
    system_prompt = render_grounding_prompt(
        system_prompt, task_config["subgoals"], contracts.contract, point_coordinate_space,
        use_instance_ids=not first_plan,
    )
    system_prompt += "\n\n" + render_subgoal_arguments(resolver, first_plan=first_plan)
    text_memory = uses_text_keyframes(task_config)
    if text_memory:
        if first_plan:
            system_prompt += "\n\n" + capture_prompt(inputs["keyframe_policy"]["capture_mode"])
        else:
            system_prompt += (
                "\n\nUse the supplied environment descriptions for identity, including transient cues "
                "that disappeared. Resolve motion in order. Ground only on the current view. "
                "Do not select frames or write memory."
            )
    elif "keyframe_policy" in inputs:
        system_prompt += (
            "\n\nUse the labeled keyframes from all supplied policies for planning. "
            "Each label identifies when that image was captured relative to execution. "
            "A transient cue shown in an earlier keyframe still counts as observed "
            "after it disappears from the current view. "
            "Apply keyframe_save only to the current keyframe_policy. "
            "Set keyframe_save to one supplied observation ID string or JSON null. "
            "Return keyframe_save=null when capture_available is false."
        )
    if first_plan:
        video_config = task_config.get("planning", {}).get("video_subgoal_list")
        if isinstance(video_config, Mapping) and video_config.get("description_instruction"):
            system_prompt += (
                "\n\nEvidence to retain in the ordered video-derived list\n"
                + video_config["description_instruction"]
            )
    else:
        system_prompt += "\n\n" + render_followup_output(
            uses_keyframes=bool(task_config.get("keyframes")) and not text_memory,
        )
    return (
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        image_paths,
    )
