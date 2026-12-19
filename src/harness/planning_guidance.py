"""Read-only planning hints derived from task goals and verified executions."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from typing import Any

from .acceptance import NON_REPEATABLE_RELEASE_ACTIONS
from .actions.semantic_arguments import lateral_side_from_subgoal


_NUMBERS = "zero one two three four five six seven eight nine ten".split()
_ORDINALS = "zeroth first second third fourth fifth sixth seventh eighth ninth tenth".split()
_GRASPS = {"solve_pickup", "solve_pickup_bin", "grasp_and_lift_peg", "grasp_and_lift_peg_side"}
_SWING = "solve_swingonto_whenhold"
_LOST = {"empty_transfer", "missed_destination", "empty_grasp", "slip", "displacement"}
Step = Mapping[str, Any]


def _number(word: str) -> int | None:
    if word.isdecimal():
        return int(word)
    return _NUMBERS.index(word) if word in _NUMBERS else None


def _requirements(task: str, goal: str) -> tuple[int | None, dict[str, int]]:
    """Only use explicit benchmark goal forms. A partial plan is never a quota."""
    goal = goal.casefold()
    if task == "BinFill":
        counts: Counter[str] = Counter()
        pairs = re.findall(r"\b(\w+) (red|green|blue) cubes?\b", goal)
        if len(pairs) != len(re.findall(r"\bcubes?\b", goal)):
            return None, {}
        for word, color in pairs:
            count = _number(word)
            if not count:
                return None, {}
            counts[color] += count
        return sum(counts.values()) or None, dict(counts)
    if task in {"PickXtimes", "SwingXtimes"}:
        match = re.search(r"\b(\w+) times?\b", goal)
        if match:
            return _number(match[1]) or None, {}
        single = {
            "PickXtimes": "and place it on the target, then press the button to stop",
            "SwingXtimes": "move it to the right-side target and then put down the cube on the left-side target and press the button to stop",
        }
        if goal.startswith("pick up the ") and goal.rstrip(".").endswith(single[task]):
            return 1, {}
    return None, {}


def _semantic(step: Step | None) -> dict[str, Any] | None:
    if not step:
        return None
    return {k: step[k] for k in ("subgoal_key", "subgoal", "arguments")}


def _completed(state: Step) -> list[Step]:
    steps = {s["instance_id"]: s for s in state["plan"]["sequence"]}
    return [steps[key] for key in state["progress"]["completed_subgoal_ids"]]


def execution_context(state: Step, config: Step) -> dict[str, Any]:
    """Identity evidence for the verifier, without proposed or future steps."""
    grasps = {s["subgoal_key"] for s in config["subgoals"] if s["action_name"] in _GRASPS}
    last = state["last_verification"]
    pickup = next((s for s in reversed(_completed(state)) if s["subgoal_key"] in grasps), None)
    previous = None
    if last:
        step = next(s for s in state["plan"]["sequence"] if s["instance_id"] == last["subgoal_id"])
        previous = {"subgoal": step["subgoal"], "status": last["status"], "failure_id": last["failure_id"]}
    return {
        "current_arguments": state["current_subgoal"]["arguments"],
        "previous_attempt": previous,
        "last_completed_grasp": _semantic(pickup),
        "object_roles": config.get("object_roles", []),
    }


def _cycles(task: str, done: list[Step], actions: dict[str, str], goal: str) -> dict[str, Any]:
    required, colors = _requirements(task, goal)
    if required is None:
        return {}
    count = 0
    side = "right"
    placed: Counter[str] = Counter()
    held_color = None
    for step in done:
        action = actions[step["subgoal_key"]]
        if task == "SwingXtimes" and action == _SWING:
            if lateral_side_from_subgoal(step["subgoal"]) == side:
                count += int(side == "left")
                side = "left" if side == "right" else "right"
        elif task == "PickXtimes" and action == "solve_putonto_target":
            count += 1
        elif task == "BinFill":
            if action == "solve_pickup":
                held_color = step["arguments"].get("color")
                if not held_color:
                    match = re.search(r"\b(red|green|blue)\b", step["subgoal"].lower())
                    held_color = match[1] if match else None
            if action == "solve_put_into_bin":
                count += 1
                if isinstance(held_color, str):
                    placed[held_color.lower()] += 1
                held_color = None
    result: dict[str, Any] = {
        "required_cycles": required, "completed_cycles": count,
        "remaining_cycles": max(0, required - count),
    }
    if task == "SwingXtimes":
        result["next_swing_side"] = side if count < required else None
    if colors and sum(placed.values()) == count and placed.keys() <= {"red", "green", "blue"}:
        result["remaining_by_color"] = {k: max(0, n - placed[k]) for k, n in colors.items()}
        result["remaining_cycles"] = sum(result["remaining_by_color"].values())
        result["completed_cycles"] = required - result["remaining_cycles"]
    return result


def planning_guidance(task: str, state: Step, config: Step, verdict: Step) -> dict[str, Any]:
    """Project this verdict once, before the joint verification/plan commit."""
    actions = {s["subgoal_key"]: s["action_name"] for s in config["subgoals"]}
    plan = state["plan"]
    index = plan["current_index"]
    sequence = plan["sequence"]
    current = sequence[index]
    action = actions[current["subgoal_key"]]
    done = _completed(state)
    status, failure = verdict["status"], verdict["failure_id"]
    suggestion = None
    if status == "completed":
        done.append(current)
        suggestion = sequence[index + 1] if index + 1 < len(sequence) else None
        mode = "ADVANCE" if suggestion else "REPLAN"
    elif status == "in_progress":
        mode, suggestion = "CONTINUE", current
    elif failure in _LOST and action not in _GRASPS:
        mode = "RECOVER"
        suggestion = next((s for s in reversed(done) if actions[s["subgoal_key"]] in _GRASPS), None)
    elif current["attempt"] >= 2 or failure in {"other", "wrong_object"}:
        mode = "REPLAN"
    else:
        mode, suggestion = "RETRY", current

    progress = {
        "current_step": index + 1, "total_steps": len(sequence),
        "current_instance_id": current["instance_id"], "attempt": current["attempt"],
        "completed_steps": len(done), **_cycles(task, done, actions, state["task_goal"]),
    }
    if status == "completed" and action == "solve_button" and progress.get("remaining_cycles") == 0:
        mode = "ADVANCE"
    guidance = {"planning_mode": mode, "plan_progress": progress,
                "expected_successor": _semantic(suggestion)}
    if mode == "ADVANCE" and suggestion:
        try:
            validate_plan_choice(task, guidance, verdict, action, actions[suggestion["subgoal_key"]], suggestion)
        except ValueError as error:
            # Even a complete-looking initial plan can omit a required half-cycle.
            progress["plan_conflict"] = str(error)
            guidance.update(planning_mode="REPLAN", expected_successor=None)
    return guidance


def validate_plan_choice(
    task: str, guidance: Step, verdict: Step, current_action: str, next_action: str, choice: Step,
) -> None:
    """Reject explicit contradictions only. The suggested successor is advisory."""
    progress = guidance["plan_progress"]
    if verdict["status"] == "in_progress":
        return  # TaskMemory already retains the current instance.
    released = current_action in NON_REPEATABLE_RELEASE_ACTIONS and verdict["status"] == "completed"
    if (released or verdict["failure_id"] in _LOST) and next_action in NON_REPEATABLE_RELEASE_ACTIONS | {_SWING}:
        raise ValueError("No verified held object. Restore the grasp before a transfer or release.")
    remaining = progress.get("remaining_cycles")
    if remaining is None:
        return
    if next_action in {"solve_button", "STOP"} and remaining:
        raise ValueError(f"Remaining cycles: {remaining}. Continue the unfinished goal before stopping.")
    if task == "SwingXtimes":
        side = progress["next_swing_side"]
        if next_action == "solve_putdown" and side:
            raise ValueError(f"Swing to the {side} target before putting down.")
        if next_action == _SWING and lateral_side_from_subgoal(choice["subgoal"]) != side:
            raise ValueError(f"Next required swing side is {side or 'none, swings complete'}.")
    if task == "PickXtimes" and next_action == "solve_pickup":
        ordinal = str(choice["arguments"].get("ordinal", "")).lower()
        number = _ORDINALS.index(ordinal) if ordinal in _ORDINALS else _number(ordinal)
        expected = progress["completed_cycles"] + 1
        if number is not None and number != expected:
            raise ValueError(f"Resume pickup for cycle {expected}, without skipping or repeating cycles.")
