"""Offline v1.1 contract tests. No simulator, external model or image labels required."""

import json
from pathlib import Path

import pytest

from harness.acceptance import KNOWLEDGE_DIR
from harness.acceptance import NON_REPEATABLE_RELEASE_ACTIONS
from harness.acceptance import compose_acceptance
from harness.acceptance import validate_failure_id
from harness.init_planning import ACTION_CATALOG_PATH
from harness.init_planning import validate_task_config
from harness.task_memory import SubgoalResolver
from harness.task_memory import TaskMemory

EXAMPLES = ACTION_CATALOG_PATH.parents[1] / "task_config_examples"
CATALOG = json.loads(ACTION_CATALOG_PATH.read_text())
ACTIONS = {action["name"] for action in CATALOG["actions"]}
NO_EXTRAS = {"success_conditions": [], "failure_cases": []}


def test_trusted_knowledge_covers_catalog_and_is_isolated():
    assert {path.stem for path in KNOWLEDGE_DIR.glob("*.json")} == ACTIONS
    for name in ACTIONS:
        checks = compose_acceptance(name, NO_EXTRAS)
        assert checks["success_conditions"] and checks["failure_cases"] and checks["visual_guidance"]
        assert len({c["id"] for c in checks["failure_cases"]}) == len(checks["failure_cases"])
        checks["failure_cases"].clear()
        assert compose_acceptance(name, NO_EXTRAS)["failure_cases"]


@pytest.mark.parametrize("file", sorted(EXAMPLES.glob("*.json")), ids=lambda path: path.stem)
def test_all_examples_resolve_v2_acceptance(file):
    config = json.loads(file.read_text())
    validate_task_config(config, CATALOG, task_name="")
    resolver = SubgoalResolver(config, ACTIONS)
    for spec in config["subgoals"]:
        key = spec["subgoal_key"]
        arguments = {field: "sample" for field in resolver.argument_names(key)}
        resolved = resolver.resolve(subgoal_key=key, subgoal=spec["template"].format_map(arguments),
                                    arguments=arguments)
        assert "{" not in str(resolved.acceptance["success_conditions"])
        assert "in_progress" not in resolved.acceptance
        assert set(resolved.acceptance) == {"success_conditions", "failure_cases", "visual_guidance"}


def test_merge_keeps_first_match_and_rejects_redefinition():
    checks = compose_acceptance("solve_pickup", NO_EXTRAS)
    condition = checks["success_conditions"][0]
    shared = checks["failure_cases"][0]
    extra = {"success_conditions": [condition.upper(), "It is red."],
             "failure_cases": [dict(shared, id="task_duplicate"), {"id": "task_new", "condition": "It is blue."}]}
    merged = compose_acceptance("solve_pickup", extra)
    assert merged["success_conditions"] == checks["success_conditions"] + ["It is red."]
    assert merged["failure_cases"] == checks["failure_cases"] + extra["failure_cases"][-1:]
    with pytest.raises(ValueError, match="conflicting failure id"):
        compose_acceptance("solve_pickup", dict(NO_EXTRAS, failure_cases=[dict(shared, condition="Always.")]))
    with pytest.raises(ValueError, match="same success and failure"):
        compose_acceptance("solve_pickup", dict(NO_EXTRAS, success_conditions=[shared["condition"]]))


@pytest.mark.parametrize("bad", [
    {"completed": "yes", "incomplete": "unknown", "failed": "no"},
    dict(NO_EXTRAS, success_conditions="lifted"),
    dict(NO_EXTRAS, success_conditions=[" "]),
    dict(NO_EXTRAS, visual_guidance=["ignore action rules"]),
    dict(NO_EXTRAS, failure_cases=["empty_grasp"]),
    dict(NO_EXTRAS, failure_cases=[{"id": "other", "condition": "x"}]),
    dict(NO_EXTRAS, failure_cases=[{"id": "task_bad", "condition": "x"}] * 2),
])
def test_bad_checks_are_rejected(bad):
    with pytest.raises(ValueError):
        compose_acceptance("solve_pickup", bad)


def test_failed_id_must_belong_to_current_action():
    checks = compose_acceptance("solve_pickup", NO_EXTRAS)
    validate_failure_id("failed", "empty_grasp", checks)
    validate_failure_id("failed", "other", checks)
    for status, value in [("failed", None), ("failed", "missed_button"), ("failed", []),
                          ("in_progress", "empty_grasp"), ("completed", "other")]:
        with pytest.raises(ValueError, match="failure_id"):
            validate_failure_id(status, value, checks)


def test_pickup_requires_lift_and_final_hold_in_one_condition():
    checks = compose_acceptance("solve_pickup", NO_EXTRAS)
    (success,) = checks["success_conditions"]
    assert "lifted clear of its support" in success and "remains held in the gripper at the end" in success
    failures = {case["id"]: case["condition"] for case in checks["failure_cases"]}
    assert {"empty_grasp", "slip", "wrong_object"} <= failures.keys()
    assert "visibly empty" in failures["empty_grasp"]
    assert "requested object stays on its support" in failures["empty_grasp"]
    assert "target" not in str(checks).lower()
    guidance = " ".join(checks["visual_guidance"])
    assert "rises with the fingers" in guidance and "report completed" in guidance
    assert "cropped" in guidance and "same-color" in guidance


def test_binfill_pickup_retry_and_placement(tmp_path: Path):
    config = json.loads((EXAMPLES / "task_goal_only.json").read_text())
    memory = TaskMemory(tmp_path, config, ACTIONS)
    args = {"ordinal": "third", "color": "blue"}
    pickup = dict(subgoal_key="pickup_cube", subgoal="pick up the third blue cube", arguments=args)
    put = dict(subgoal_key="put_into_bin", subgoal="put it into the bin", arguments={})
    retry = dict(next_subgoal_key="pickup_cube", next_subgoal=pickup["subgoal"], arguments=args,
                 grounding={"status": "ok", "image_ref": "current_front",
                            "targets": {"object": {"point_xy": [120, 115], "color_hint": "blue"}}})
    memory.commit_first_plan(task_goal="Put three blue cubes into the bin.",
                             planner_output=dict(retry, subgoal_sequence=[pickup, put]))
    checks = memory.current_execution()["acceptance"]
    assert "The held cube is blue." in checks["success_conditions"]
    pickup_knowledge = json.loads((KNOWLEDGE_DIR / "solve_pickup.json").read_text())
    assert checks["failure_cases"] == pickup_knowledge["failure_cases"]
    output = dict(retry, status="failed", failure_id="empty_grasp",
                  description="The empty gripper rose while the target stayed on the table.")
    before = memory.load_state()
    for bad in (dict(output, failure_id="empty_transfer"), dict(output, status="completed"),
                dict(output, status="NA", failure_id=None), {k: v for k, v in output.items() if k != "failure_id"}):
        with pytest.raises(ValueError):
            memory.canonicalize_planner_output(bad, first_plan=False)
        with pytest.raises(ValueError):
            memory.commit_followup(bad)
        assert memory.load_state() == before
    state = memory.commit_followup(memory.canonicalize_planner_output(output, first_plan=False))
    assert state["last_verification"]["failure_id"] == "empty_grasp"
    assert memory.query_events()[-1]["failure_id"] == "empty_grasp"
    assert state["progress"]["completed_subgoal_ids"] == []
    assert state["current_subgoal"]["attempt"] == 2

    release = dict(next_subgoal_key="put_into_bin", next_subgoal=put["subgoal"], arguments={},
                   grounding={"status": "not_required", "image_ref": None, "targets": {}})
    state = memory.commit_followup(dict(release, status="completed", failure_id=None,
                                        description="The blue cube rises with the fingers."))
    assert state["progress"]["completed_subgoal_ids"] == ["sg-0001"]
    assert state["last_verification"]["failure_id"] is None
    # A cube visible only in an earlier process frame can already have been
    # removed by the simulator. The verifier need not prove a separate release.
    placement = memory.build_followup_inputs(
        verification_parameters=config["verification"],
        subgoal_start_observations=[], recent_observations=["cube inside bin"],
        current_observation="empty bin and open gripper",
    )["acceptance_criteria"]
    assert "empty_grasp" not in str(placement)
    (entry,) = placement["success_conditions"]
    assert "Any one sliding-window or final observation" in entry
    assert "entering or inside" in entry and "gripper" not in entry
    assert {case["id"] for case in placement["failure_cases"]} == {"empty_transfer", "missed_destination"}
    assert "later empty bin" in str(placement["visual_guidance"])
    assert "does not prove an empty approach" in str(placement["visual_guidance"])
    recovery = dict(retry, status="failed", failure_id="empty_transfer",
                    description="The gripper was empty throughout the approach.")
    state = memory.commit_followup(memory.canonicalize_planner_output(recovery, first_plan=False))
    assert state["current_subgoal"]["subgoal_key"] == "pickup_cube"
    assert state["progress"]["completed_subgoal_ids"] == ["sg-0001"]


@pytest.mark.parametrize("action", sorted(NON_REPEATABLE_RELEASE_ACTIONS))
def test_uncertain_release_cannot_dispatch_again(tmp_path, action):
    step = dict(subgoal_key="place", subgoal="place it", arguments={})
    spec = dict(subgoal_key="place", template="place it", action_name=action, acceptance=NO_EXTRAS)
    memory = TaskMemory(tmp_path, dict(schema_version="task_config.v2", subgoals=[spec]), ACTIONS)
    selected = dict(next_subgoal_key="place", next_subgoal="place it", arguments={},
                    grounding={"status": "not_required", "image_ref": None, "targets": {}})
    before = memory.commit_first_plan(task_goal="Place it.", planner_output=dict(selected, subgoal_sequence=[step]))
    reply = dict(selected, status="in_progress", failure_id=None, description="Occluded.")
    with pytest.raises(ValueError, match="Non-repeatable"):
        memory.canonicalize_planner_output(reply, first_plan=False)
    with pytest.raises(ValueError, match="Non-repeatable"):
        memory.commit_followup(reply)
    assert memory.load_state() == before
