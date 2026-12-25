"""Select and validate keyframe evidence for the current episode."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..task_memory import TaskMemory
from ..task_memory import sequence_closed


CAPTURE_FIELDS = {"keyframe_save", "keyframe_description", "keyframe_stop_reached"}


def active_keyframe_policy(memory: TaskMemory) -> int:
    if not memory.uses_keyframes:
        return 0
    state = memory.load_state()
    for index, policy in enumerate(memory.keyframe_policies):
        value: Any = state if state else {}
        for part in str(policy["task_state_field"]).split("."):
            value = value.get(part) if isinstance(value, Mapping) else None
        if value is None:
            return index
        if policy["capture_mode"] == "sequence" and not sequence_closed(policy, value):
            return index
    return len(memory.keyframe_policies) - 1


def observation_path_map(values: list[dict[str, Any]]) -> dict[str, str]:
    return {
        item["observation_id"]: item["overall"]["image_path"]
        for item in values
        if "overall" in item
    }


def keyframe_capture_context(
    observation_id: str | None,
    *,
    planning_call: int,
    executed_subgoal_key: str | None = None,
) -> str | None:
    if observation_id is None:
        return None
    if executed_subgoal_key is None:
        when = (
            "at the start of execution, before any action"
            if observation_id == "current_front" else "during the demonstration"
        )
    elif observation_id == "subgoal_start_front":
        when = f"before execution of subgoal {executed_subgoal_key}"
    elif observation_id == "current_front":
        when = f"at the end of subgoal execution {executed_subgoal_key}"
    else:
        when = f"during execution of subgoal {executed_subgoal_key}"
    return f"{when} (selected in planning call {planning_call})"


def text_capture(
    reply: Mapping[str, Any], policy: Mapping[str, Any], paths: Mapping[str, str],
) -> dict[str, Any]:
    """Validate before either the verdict or the plan can advance state."""
    fields = {"keyframe_save", "keyframe_description"}
    if policy["capture_mode"] == "sequence":
        fields.add("keyframe_stop_reached")
    if CAPTURE_FIELDS.intersection(reply) != fields:
        raise ValueError(f"Expected capture fields: {sorted(fields)}")
    selected = reply["keyframe_save"]
    description = reply["keyframe_description"]
    stop = reply.get("keyframe_stop_reached", False)
    if type(stop) is not bool:
        raise ValueError("keyframe_stop_reached must be boolean")
    if selected is None:
        if description is not None or stop:
            raise ValueError("Without a frame, use null keyframe_description and no terminal event")
        return {}
    if not isinstance(selected, str) or selected not in paths or not policy["capture_available"]:
        raise ValueError(f"keyframe_save must be a supplied overall ID from {list(paths)} or null")
    if not isinstance(description, str) or not description.strip() or "<image>" in description:
        raise ValueError("keyframe_description must be nonempty plain text")
    return {"observation_id": selected, "description": description.strip(), "stop_reached": stop}


def planner_environment_history(
    inputs: Mapping[str, Any], capture: Mapping[str, Any],
) -> list[dict[str, Any]] | None:
    """Present earlier policies first, without writer instructions or image references."""
    history = []
    for saved in [*inputs.get("retained_keyframes", []), inputs["saved_keyframe"]]:
        if not saved:
            continue
        for item in saved.get("observations", [saved]):
            history.append({
                "cue": saved["task_state_ref"].rsplit(".", 1)[-1],
                "when": item.get("capture_context", "earlier"),
                "description": item["description"],
            })
        if saved.get("stop_reached"):
            history[-1]["stop_reached"] = True
    if capture:
        history.append({
            "cue": inputs["keyframe_policy"]["task_state_field"].rsplit(".", 1)[-1],
            "when": "latest attempt", "description": capture["description"],
            **({"stop_reached": True} if capture["stop_reached"] else {}),
        })
    return history or None


def validate_keyframe_candidate(
    output: Mapping[str, Any],
    policy: Mapping[str, Any],
    observation_paths: Mapping[str, str],
) -> None:
    selected = output.get("keyframe_save")
    if (
        isinstance(selected, str)
        and policy.get("capture_available")
        and selected not in observation_paths
    ):
        raise ValueError(
            f"keyframe_save must be one of {list(observation_paths)} or null; got {selected!r}"
        )
