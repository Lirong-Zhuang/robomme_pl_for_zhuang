"""Render the model-facing grasp contract from the trusted action catalog."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from typing import Any

from .acceptance import acceptance_templates
from .grounding.color_hints import RGB_PROTOTYPES
from .task_memory import SubgoalResolver


def coordinate_instruction(space: str) -> str:
    if space == "normalized_1000":
        return "Use [x,y] normalized to 0–1000 on current_front, with the origin at top left."
    if space == "pixel":
        return "Use [x,y] in original 256×256 pixels on current_front, with the origin at top left."
    raise ValueError(f"unsupported VLM point coordinate space: {space!r}")


def grasp_requirements(contract: Mapping[str, Any]) -> str:
    roles = []
    for target in contract["targets"]:
        colors = target.get("allowed_colors")
        if colors:
            color = "/".join(colors)
        elif target["color_hint"] == "required":
            color = "/".join(sorted(RGB_PROTOTYPES))
        else:
            color = "null"
        roles.append(f"{target['role']}: {target['point_semantics']}; color_hint={color}")
    return " | ".join(roles)


def render_grounding_prompt(
    system_prompt: str,
    subgoals: list[dict[str, Any]],
    contract_for: Callable[[str], Mapping[str, Any]],
    coordinate_space: str,
) -> str:
    grasps = []
    for subgoal in subgoals:
        contract = contract_for(subgoal["action_name"])
        if contract["mode"] == "vlm_points":
            grasps.append((subgoal["subgoal_key"], contract))

    lines = [
        "VLM grounding",
        'For other keys and STOP, use {"status":"not_required","image_ref":null,"targets":{}}.'
        if grasps else
        'For every key, use {"status":"not_required","image_ref":null,"targets":{}}.',
    ]
    if grasps:
        lines.insert(1, "Ground the selected next_subgoal_key. Only these keys require a point:")
        lines[2:2] = [f"- {key}: {grasp_requirements(contract)}" for key, contract in grasps]
        key, contract = grasps[0]
        targets = {
            target["role"]: {
                "point_xy": ["x", "y"],
                "color_hint": (
                    (target.get("allowed_colors") or ["green"])[0]
                    if target["color_hint"] == "required" else None
                ),
            }
            for target in contract["targets"]
        }
        example = json.dumps({
            "next_subgoal_key": key,
            "grounding": {"status": "ok", "image_ref": "current_front", "targets": targets},
        }, separators=(",", ":")).replace('["x","y"]', '[x,y]')
        lines.extend((
            coordinate_instruction(coordinate_space),
            f"Field example (replace x,y with numbers and use the selected target's color): {example}",
            'If unclear, use {"status":"ambiguous","image_ref":"current_front","targets":{}}.',
        ))

    block = "\n".join(lines)
    # Replace prose from existing task configs too, including stale coordinate rules.
    heading = r"(?im)^\s*(?:#{1,6}[ \t]+)?VLM grounding[ \t]*:?\s*\n"
    output_heading = r"(?im)^(?:#{1,6}[ \t]+)?Output(?: format)?[ \t]*:?[ \t]*$"
    section = re.search(heading, system_prompt)
    if section is None:
        output = re.search(output_heading, system_prompt)
        if output is not None:
            return f"{system_prompt[:output.start()].rstrip()}\n\n{block}\n\n{system_prompt[output.start():]}"
        return f"{system_prompt.rstrip()}\n\n{block}"
    following = system_prompt[section.end():]
    output = re.search(output_heading, following)
    if output is None:
        # Keep the phase instructions of a legacy prompt with a nonstandard heading.
        return f"{system_prompt.rstrip()}\n\n{block}\nUse this grounding block for the response."
    return f"{system_prompt[:section.start()].rstrip()}\n\n{block}\n\n{following[output.start():]}"


def render_subgoal_arguments(resolver: SubgoalResolver, *, first_plan: bool) -> str:
    lines = [
        "Subgoal arguments",
        'Use exactly the listed keys in each "arguments" object. Use {} for an empty list.',
        "Infer semantic values from the supplied evidence. Put current-image coordinates in grounding.",
    ]
    if first_plan:
        lines.append("Apply this to every subgoal_sequence entry and to its selected first entry.")
    else:
        lines.append("Apply this to the selected next subgoal. For STOP use arguments={}.")
    for key in resolver.keys:
        lines.append(f"- {key}: {json.dumps(resolver.argument_names(key))}")
    return "\n".join(lines)


def normalize_followup_field_order(template: str) -> str:
    """Keep the field list in saved v1.1 prompts consistent with the live example."""
    return re.sub(r"\bstatus,\s*failure_id,\s*description\b", "description, status, failure_id", template)


def render_followup_output(
    subgoals: list[dict[str, Any]],
    contract_for: Callable[[str], Mapping[str, Any]],
    *,
    uses_keyframes: bool,
) -> str:
    lines = [
        "Verify the current subgoal, choose the next action, then ground it.",
        "Compare baseline, process and final views in order. Check each success condition and "
        "failure case independently. Use visual_guidance only as hints. Later occlusion preserves "
        "a proven event, but a required final state must still hold. Missing evidence alone proves "
        "neither success nor failure.",
        "Write description first. Briefly state the visible outcome and decisive evidence.",
        'Then set top-level status to "completed", "in_progress", or "failed" based on that evidence.',
        "completed: all success conditions supported and no unresolved failure. Only then count "
        "the step and advance per task policy.",
        "failed: clear unresolved failure or violated necessary condition. Retry or restore missing "
        "preconditions with a listed action. If empty-handed, recover the grasp before placing.",
        "in_progress: neither verdict is supported, including unresolved conflicting views. "
        "Keep the same key, text, arguments, target identity and repetition. Never repeat an uncertain release.",
        'For failed, set failure_id to the matching current failure_cases id or "other" if unlisted. '
        "Otherwise use JSON null.",
        "Only when finished or unrecoverable, set next_subgoal_key and next_subgoal to STOP with arguments={}.",
        "If a point is required, locate only the selected target at its current position.",
        'Use "ok", "ambiguous", and "not_required" only in grounding.status for the next action.',
    ]
    if uses_keyframes:
        lines.append("Evaluate keyframe saving independently of status.")
    for subgoal in subgoals:
        if contract_for(subgoal["action_name"])["mode"] == "vlm_points":
            continue
        template = subgoal["template"]
        checks = subgoal.get("acceptance")
        if "{" in template or (checks and any("{" in text for text in acceptance_templates(checks))):
            continue
        example = {
            "description": "<visible evidence for the executed action>",
            "status": "completed",
            "failure_id": None,
            "next_subgoal_key": subgoal["subgoal_key"],
            "next_subgoal": template,
            "arguments": {},
            "grounding": {"status": "not_required", "image_ref": None, "targets": {}},
        }
        if uses_keyframes:
            example["keyframe_save"] = None
        lines.extend((
            "Example only. Choose the actual status and next action from the observations.",
            json.dumps(example, ensure_ascii=False, separators=(",", ":")),
        ))
        break
    return "\n".join(lines)
