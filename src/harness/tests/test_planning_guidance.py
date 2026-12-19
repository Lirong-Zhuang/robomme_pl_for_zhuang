"""Progress is projected from accepted events, independently of the plan cursor."""

from copy import deepcopy

import pytest

from harness.planning_guidance import execution_context, planning_guidance, validate_plan_choice


ACTIONS = {
    "pickup": "solve_pickup", "place": "solve_putonto_target", "bin": "solve_put_into_bin",
    "right": "solve_swingonto_whenhold", "left": "solve_swingonto_whenhold",
    "putdown": "solve_putdown", "button": "solve_button",
}
CONFIG = {"subgoals": [{"subgoal_key": k, "action_name": a} for k, a in ACTIONS.items()]}
DONE = {"status": "completed", "failure_id": None}


def make_state(goal, keys, index):
    sequence = [
        dict(subgoal_key=k, subgoal=k, arguments={}, instance_id=str(i), attempt=1)
        for i, k in enumerate(keys.split())
    ]
    return {
        "task_goal": goal, "current_subgoal": sequence[index], "last_verification": None,
        "plan": {"sequence": sequence, "current_index": index},
        "progress": {"completed_subgoal_ids": [str(i) for i in range(index)]},
    }


def check(task, guidance, current, proposed, verdict=DONE, **arguments):
    validate_plan_choice(task, guidance, verdict, ACTIONS[current], ACTIONS.get(proposed, proposed),
                         {"subgoal": proposed, "arguments": arguments})


def test_project_once_and_allow_live_pickup():
    task = "PickXtimes"
    state = make_state("Repeat this action five times", "pickup place " * 5 + "button", 1)
    before = deepcopy(state)
    guide = planning_guidance(task, state, CONFIG, DONE)
    assert guide == planning_guidance(task, state, CONFIG, DONE) and state == before
    assert guide["planning_mode"] == "ADVANCE"
    assert guide["expected_successor"]["subgoal_key"] == "pickup"
    progress = guide["plan_progress"]
    assert (progress["current_step"], progress["total_steps"], progress["completed_steps"]) == (2, 11, 2)
    assert (progress["completed_cycles"], progress["remaining_cycles"]) == (1, 4)
    for stop in ("button", "STOP"):
        with pytest.raises(ValueError, match="Remaining cycles"):
            check(task, guide, "place", stop)
    with pytest.raises(ValueError, match="cycle 2"):
        check(task, guide, "place", "pickup", ordinal="fourth")
    check(task, guide, "place", "pickup", ordinal="second")
    state = make_state("Repeat 5 times", "pickup place " * 5 + "button", 9)
    check(task, planning_guidance(task, state, CONFIG, DONE), "place", "button")


def test_swing_missing_last_left_in_initial_plan():
    state = make_state("Repeat three times", "pickup right left right left right putdown button", 5)
    guide = planning_guidance("SwingXtimes", state, CONFIG, DONE)
    assert guide["planning_mode"] == "REPLAN" and guide["expected_successor"] is None
    progress = guide["plan_progress"]
    assert "left" in progress["plan_conflict"] and progress["next_swing_side"] == "left"
    assert progress["completed_cycles"] == 2 and progress["remaining_cycles"] == 1
    for proposed in ("right", "putdown"):
        with pytest.raises(ValueError, match="left"):
            check("SwingXtimes", guide, "right", proposed)
    check("SwingXtimes", guide, "right", "left")


def test_failed_transfer_preserves_quota_and_allows_different_live_target():
    state = make_state("Put one red cube and one blue cube into the bin", "pickup bin pickup bin button", 1)
    state["plan"]["sequence"][0]["arguments"] = {"color": "red"}
    state["last_verification"] = dict(DONE, subgoal_id="0")
    context = execution_context(state, CONFIG)
    assert context["previous_attempt"]["status"] == "completed"
    assert context["last_completed_grasp"]["arguments"] == {"color": "red"}
    verdict = {"status": "failed", "failure_id": "empty_transfer"}
    guide = planning_guidance("BinFill", state, CONFIG, verdict)
    assert guide["planning_mode"] == "RECOVER"
    assert guide["expected_successor"] == context["last_completed_grasp"]
    assert guide["plan_progress"]["remaining_by_color"] == {"red": 1, "blue": 1}
    with pytest.raises(ValueError, match="grasp"):
        check("BinFill", guide, "bin", "bin", verdict)
    check("BinFill", guide, "bin", "pickup", verdict, color="blue")
    after = planning_guidance("BinFill", state, CONFIG, DONE)
    assert after["plan_progress"]["remaining_by_color"] == {"red": 0, "blue": 1}
    with pytest.raises(ValueError, match="grasp"):
        check("BinFill", after, "bin", "bin")


def test_same_color_twice_does_not_finish_mixed_goal():
    state = make_state("Put one red cube and one blue cube into the bin", "pickup bin pickup bin button", 3)
    for index in (0, 2):
        state["plan"]["sequence"][index]["arguments"] = {"color": "red"}
    guide = planning_guidance("BinFill", state, CONFIG, DONE)
    assert guide["plan_progress"]["remaining_cycles"] == 1
    assert guide["planning_mode"] == "REPLAN"
    with pytest.raises(ValueError, match="Remaining cycles"):
        check("BinFill", guide, "bin", "button")


def test_retry_continue_and_missing_quota():
    state = make_state("Use the demonstration", "pickup", 0)
    verdict = {"status": "failed", "failure_id": "empty_grasp"}
    retry = planning_guidance("PickXtimes", state, CONFIG, verdict)
    assert retry["planning_mode"] == "RETRY"
    assert retry["plan_progress"]["completed_steps"] == 0
    assert "required_cycles" not in retry["plan_progress"]
    with pytest.raises(ValueError, match="grasp"):
        check("PickXtimes", retry, "pickup", "place", verdict)
    wrong = dict(verdict, failure_id="wrong_object")
    assert planning_guidance("PickXtimes", state, CONFIG, wrong)["planning_mode"] == "REPLAN"
    state["current_subgoal"]["attempt"] = 2
    assert planning_guidance("PickXtimes", state, CONFIG, verdict)["planning_mode"] == "REPLAN"
    uncertain = {"status": "in_progress", "failure_id": None}
    assert planning_guidance("Other", state, CONFIG, uncertain)["planning_mode"] == "CONTINUE"
    assert planning_guidance("Other", state, CONFIG, DONE)["planning_mode"] == "REPLAN"
