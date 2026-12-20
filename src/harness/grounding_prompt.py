"""Render the model-facing grasp contract from the trusted action catalog."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from typing import Any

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
    *,
    use_instance_ids: bool = False,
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
        lines.insert(1, "Only these subgoal keys require a point:")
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
            **({"next_subgoal_id": "<selected instance ID>"} if use_instance_ids else {"next_subgoal_key": key}),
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
        lines.append("Only NEW needs arguments. Existing IDs retain their stored arguments.")
    for key in resolver.keys:
        lines.append(f"- {key}: {json.dumps(resolver.argument_names(key))}")
    if first_plan:
        lines.extend([
            "",
            "When the goal explicitly repeats an operation, identify one complete ordered cycle.",
            'Build subgoal_sequence cycle by cycle ("first", "second", "third", ...), up to the requested count.',
            "Give every step in the same cycle the same ordinal. Advance it only after the last step.",
            "Use arguments.ordinal for cycle numbers only where the template declares a cycle ordinal. "
            "Otherwise count internally. Preserve object and target identities and use only the listed fields.",
            "Before adding finishing steps, check that each requested cycle, including the final one, "
            "contains the full ordered set of steps. Keep one-time steps outside the cycles.",
        ])
    return "\n".join(lines)


def render_followup_output(*, uses_keyframes: bool) -> str:
    lines = [
        "Use the supplied verification_result as final. Do not reassess or return the verdict.",
        "Follow planning_policy.ordering_rules and stop_condition from Init. Use these rules over examples.",
        "task_memory.last_executed_id identifies the action just evaluated. Its status already includes "
        "this verdict. completed_order lists completed IDs in execution order. recent_failures contains "
        "only prior failures. Never count the current action twice.",
        "Read subgoal_sequence by instance_id. Equal texts at different IDs are different steps. "
        "After completion normally choose the next pending step in plan order. Check for unfinished "
        "requirements before a final action. Adapt if the plan is incomplete or invalidated by new evidence.",
        "For an existing step return next_subgoal_id and grounding. Select a pending or failed ID. "
        "Never select completed or superseded IDs. If in_progress, keep the same active ID. "
        "Ground each grasp in the current image. An empty hand cannot transfer or release an object.",
        'For a missing or recovery step use next_subgoal_id="NEW" and supply next_subgoal_key, '
        "next_subgoal and arguments. To replace obsolete pending or failed steps include their IDs "
        "in supersede_ids. Omit this field otherwise. Never output the sequence or edit statuses.",
        'Use next_subgoal_id="STOP" only when finished or unrecoverable.',
        'Use "ok", "ambiguous", and "not_required" only in grounding.status for the next action.',
    ]
    if uses_keyframes:
        lines.append("Decide keyframe_save independently of status. If saving, include "
                     "keyframe_description following description_instruction. Otherwise use null.")
    return "\n".join(lines)
