from __future__ import annotations

import json
from pathlib import Path

import pytest

from harness.task_memory import SubgoalResolver
from harness.task_memory import TaskMemory


ALLOWED_ACTIONS = {"solve_pickup", "solve_put_into_bin", "solve_button"}


def _task_config() -> dict:
    return {
        "schema_version": "task_config.v2",
        "subgoals": [
            {
                "subgoal_key": "pickup_cube",
                "template": "pick up the {ordinal} {color} cube",
                "action_name": "solve_pickup",
                "acceptance": {"success_conditions": ["The held object is a {color} cube."], "failure_cases": []},
            },
            {
                "subgoal_key": "put_into_bin",
                "template": "put it into the bin",
                "action_name": "solve_put_into_bin",
                "acceptance": {"success_conditions": [], "failure_cases": []},
            },
            {
                "subgoal_key": "press_button",
                "template": "press the button",
                "action_name": "solve_button",
                "acceptance": {"success_conditions": [], "failure_cases": []},
            },
        ],
    }


def _pickup_payload() -> dict:
    return {
        "subgoal_key": "pickup_cube",
        "subgoal": "pick up the first red cube",
        "arguments": {"ordinal": "first", "color": "red"},
    }


def _put_payload() -> dict:
    return {
        "subgoal_key": "put_into_bin",
        "subgoal": "put it into the bin",
        "arguments": {},
    }


def _point_grounding(
    role: str,
    *,
    point_xy: tuple[float, float] = (120.0, 90.0),
    color_hint: str | None = None,
) -> dict:
    return {
        "status": "ok",
        "image_ref": "current_front",
        "targets": {
            role: {
                "point_xy": list(point_xy),
                "color_hint": color_hint,
            }
        },
    }


def _no_grounding() -> dict:
    return {"status": "not_required", "image_ref": None, "targets": {}}


def _first_plan_output() -> dict:
    return {
        "subgoal_sequence": [_pickup_payload(), _put_payload()],
        "next_subgoal_key": "pickup_cube",
        "next_subgoal": "pick up the first red cube",
        "arguments": {"ordinal": "first", "color": "red"},
        "grounding": _point_grounding("object", color_hint="red"),
    }


def _memory(tmp_path: Path) -> TaskMemory:
    return TaskMemory(tmp_path / "episode", _task_config(), ALLOWED_ACTIONS)


def _keyframe_memory(tmp_path: Path) -> TaskMemory:
    config = _task_config()
    config["keyframes"] = [
        {
            "views": ["overall"],
            "save_when": "The transient highlight is visible.",
            "capture_mode": "single",
            "frame_count": 1,
            "interval": 16,
            "interval_unit": "frame",
            "save_description": True,
            "description_instruction": "Describe the highlighted cubes.",
            "task_state_field": "persistent_facts.keyframes.highlight_reveal",
        }
    ]
    return TaskMemory(tmp_path / "episode", config, ALLOWED_ACTIONS)


def _sequence_keyframe_memory(tmp_path: Path) -> TaskMemory:
    config = _task_config()
    config["keyframes"] = [
        {
            "views": ["overall"],
            "save_when": "The tracked containers are moving or settling.",
            "stop_when": "All tracked containers have settled.",
            "capture_mode": "sequence",
            "frame_count": 2,
            "interval": 16,
            "interval_unit": "frame",
            "save_description": True,
            "description_instruction": "Describe the tracked container positions.",
            "task_state_field": "persistent_facts.keyframes.container_tracking",
        }
    ]
    return TaskMemory(tmp_path / "episode", config, ALLOWED_ACTIONS)


def test_resolver_maps_key_to_action_and_instantiated_acceptance() -> None:
    resolver = SubgoalResolver(_task_config(), ALLOWED_ACTIONS)

    resolved = resolver.resolve_planner_payload(_pickup_payload())

    assert resolved.action_name == "solve_pickup"
    assert resolved.acceptance["success_conditions"][-1] == (
        "The held object is a red cube."
    )
    assert resolved.planner_payload() == _pickup_payload()


def test_resolver_canonicalizes_vlm_display_text_from_key_and_arguments() -> None:
    resolver = SubgoalResolver(_task_config(), ALLOWED_ACTIONS)
    payload = {
        "subgoal_key": "pickup_cube",
        "subgoal": "pickup_cube(first, red)",
        "arguments": {"ordinal": "first", "color": "red"},
    }

    resolved = resolver.canonicalize_planner_payload(payload)

    assert resolved.planner_payload() == _pickup_payload()


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (
            {
                "subgoal_key": "unknown",
                "subgoal": "pick up the first red cube",
                "arguments": {},
            },
            "unknown subgoal_key",
        ),
        (
            {
                "subgoal_key": "pickup_cube",
                "subgoal": "pick up the blue cube",
                "arguments": {"ordinal": "first", "color": "red"},
            },
            "does not match",
        ),
        (
            {
                "subgoal_key": "pickup_cube",
                "subgoal": "pick up the first red cube",
                "arguments": {"color": "red"},
            },
            "missing argument",
        ),
    ],
)
def test_resolver_rejects_invalid_planner_payload(
    payload: dict,
    message: str,
) -> None:
    resolver = SubgoalResolver(_task_config(), ALLOWED_ACTIONS)

    with pytest.raises(ValueError, match=message):
        resolver.resolve_planner_payload(payload)


def test_resolver_rejects_vlm_supplied_action_name() -> None:
    resolver = SubgoalResolver(_task_config(), ALLOWED_ACTIONS)
    payload = {**_pickup_payload(), "action_name": "solve_pickup"}

    with pytest.raises(ValueError, match="must contain exactly"):
        resolver.resolve_planner_payload(payload)


def test_resolver_rejects_duplicate_key_and_untrusted_action() -> None:
    duplicate = _task_config()
    duplicate["subgoals"][1]["subgoal_key"] = "pickup_cube"
    with pytest.raises(ValueError, match="duplicate subgoal_key"):
        SubgoalResolver(duplicate, ALLOWED_ACTIONS)

    untrusted = _task_config()
    untrusted["subgoals"][0]["action_name"] = "arbitrary_python"
    with pytest.raises(ValueError, match="untrusted action"):
        SubgoalResolver(untrusted, ALLOWED_ACTIONS)


def test_first_output_canonicalization_projects_schema_and_trusts_sequence(
    tmp_path: Path,
) -> None:
    memory = _memory(tmp_path)
    output = memory.canonicalize_planner_output(
        {
            "subgoal_sequence": [
                {
                    "subgoal_key": "Pickup-Cube",
                    "subgoal": "pickup_cube(first, red)",
                    "arguments": {"ordinal": "first", "color": "red"},
                    "action_name": "untrusted_action",
                },
                {
                    "subgoal_key": "put into bin",
                    "subgoal": "put_into_bin",
                    "arguments": None,
                },
            ],
            "next_subgoal_key": "press_button",
            "next_subgoal": "wrong duplicate field",
            "arguments": {},
            "grounding": _point_grounding("object", color_hint="red"),
            "action_name": "untrusted_action",
            "reasoning": "not part of the execution contract",
        },
        first_plan=True,
    )

    assert set(output) == {
        "subgoal_sequence",
        "next_subgoal_key",
        "next_subgoal",
        "arguments",
        "grounding",
    }
    assert output["subgoal_sequence"] == [_pickup_payload(), _put_payload()]
    assert output["next_subgoal_key"] == "pickup_cube"
    assert output["next_subgoal"] == "pick up the first red cube"
    assert output["arguments"] == {"ordinal": "first", "color": "red"}


def test_in_progress_output_canonicalization_retains_current_subgoal(
    tmp_path: Path,
) -> None:
    memory = _memory(tmp_path)
    memory.commit_first_plan(
        task_goal="Put one red cube into the bin.",
        planner_output=_first_plan_output(),
    )

    output = memory.canonicalize_planner_output(
        {
            "status": "ambiguous",
            "failure_id": None,
            "description": "The cube remains on the table.",
            "next_subgoal_key": "STOP",
            "next_subgoal": "STOP",
            "arguments": None,
            "grounding": _point_grounding("object", color_hint="red"),
            "subgoal_sequence": [],
        },
        first_plan=False,
    )

    assert output["status"] == "in_progress"
    assert output["next_subgoal_key"] == "pickup_cube"
    assert output["next_subgoal"] == "pick up the first red cube"
    assert output["arguments"] == {"ordinal": "first", "color": "red"}
    assert "subgoal_sequence" not in output


def test_followup_rejects_grounding_ok_as_verification_status(tmp_path: Path) -> None:
    memory = _memory(tmp_path)
    memory.commit_first_plan(task_goal="Put one red cube into the bin.", planner_output=_first_plan_output())
    output = {
        "status": "ok",
        "failure_id": None,
        "description": "The gripper visibly holds the red cube above the table.",
        "next_subgoal_key": "put_into_bin",
        "next_subgoal": "put it into the bin",
        "arguments": {},
        "grounding": _no_grounding(),
    }

    with pytest.raises(ValueError, match="top-level status must be completed, in_progress, or failed"):
        memory.canonicalize_planner_output(output, first_plan=False)
    assert memory.current_execution()["subgoal_key"] == "pickup_cube"

    output["status"] = "completed"
    memory.commit_followup(memory.canonicalize_planner_output(output, first_plan=False))
    assert memory.current_execution()["subgoal_key"] == "put_into_bin"


def test_stop_output_canonicalization_fixes_text_arguments_and_grounding_key(
    tmp_path: Path,
) -> None:
    memory = _memory(tmp_path)
    memory.commit_first_plan(
        task_goal="Put one red cube into the bin.",
        planner_output=_first_plan_output(),
    )

    output = memory.canonicalize_planner_output(
        {
            "status": "done",
            "failure_id": None,
            "description": "The task is visibly complete.",
            "next_subgoal_key": "stop",
            "next_subgoal": "finished",
            "arguments": {"unexpected": True},
            "grounding": _no_grounding(),
        },
        first_plan=False,
    )

    assert output["status"] == "completed"
    assert output["next_subgoal_key"] == "STOP"
    assert output["next_subgoal"] == "STOP"
    assert output["arguments"] == {}


def test_first_plan_creates_state_and_append_only_event(tmp_path: Path) -> None:
    memory = _memory(tmp_path)

    state = memory.commit_first_plan(
        task_goal="Put one red cube into the bin.",
        planner_output=_first_plan_output(),
    )

    assert state["current_subgoal"]["subgoal_key"] == "pickup_cube"
    assert state["current_subgoal"]["instance_id"] == "sg-0001"
    assert state["plan"]["sequence"][1]["subgoal_key"] == "put_into_bin"
    assert state["event_cursor"] == 1

    execution = memory.current_execution()
    assert execution is not None
    assert execution["action_name"] == "solve_pickup"
    assert execution["grounding"] == _point_grounding(
        "object", color_hint="red"
    )
    assert execution["acceptance"]["success_conditions"][-1] == (
        "The held object is a red cube."
    )

    events = memory.query_events()
    assert [event["type"] for event in events] == ["plan_created"]
    assert json.loads((memory.episode_dir / "task_state.json").read_text()) == state


def test_first_plan_rejects_vlm_supplied_3d_geometry(tmp_path: Path) -> None:
    memory = _memory(tmp_path)
    planner_output = _first_plan_output()
    planner_output["grounding"]["targets"]["object"]["pose"] = [0, 0, 0]

    with pytest.raises(ValueError, match="point_xy and color_hint"):
        memory.commit_first_plan(
            task_goal="Put one red cube into the bin.",
            planner_output=planner_output,
        )


def test_current_key_resolves_trusted_action_callable(tmp_path: Path) -> None:
    memory = _memory(tmp_path)
    memory.commit_first_plan(
        task_goal="Put one red cube into the bin.",
        planner_output=_first_plan_output(),
    )

    def pickup() -> str:
        return "picked"

    action = memory.resolve_current_action({"solve_pickup": pickup})

    assert action is pickup
    assert action() == "picked"


def test_action_events_do_not_mark_subgoal_completed(tmp_path: Path) -> None:
    memory = _memory(tmp_path)
    memory.commit_first_plan(
        task_goal="Put one red cube into the bin.",
        planner_output=_first_plan_output(),
    )

    started = memory.record_action_started(request_id="request-1")
    finished = memory.record_action_finished(
        runtime_status="returned",
        artifact_refs=["observations/0001.json"],
    )

    state = memory.load_state()
    assert state["progress"]["completed_subgoal_ids"] == []
    assert state["current_subgoal"]["subgoal_key"] == "pickup_cube"
    assert started["action_name"] == "solve_pickup"
    assert finished["runtime_status"] == "returned"


def test_followup_inputs_include_only_completed_subgoal_history_and_acceptance(
    tmp_path: Path,
) -> None:
    memory = _memory(tmp_path)
    memory.commit_first_plan(
        task_goal="Put one red cube into the bin.",
        planner_output=_first_plan_output(),
    )

    inputs = memory.build_followup_inputs(
        verification_parameters={"k": 3},
        subgoal_start_observations=["start"],
        recent_observations=["recent"],
    )

    assert inputs["current_subgoal_key"] == "pickup_cube"
    assert inputs["acceptance_criteria"]["success_conditions"][-1] == (
        "The held object is a red cube."
    )
    assert inputs["task_state"] == []
    assert "robot_state" not in inputs
    assert "action_name" not in inputs
    assert "keyframe_policy" not in inputs


def test_keyframe_task_selects_trusted_observation_id_and_saves_path(
    tmp_path: Path,
) -> None:
    memory = _keyframe_memory(tmp_path)
    first_inputs = memory.build_first_planning_inputs(
        task_goal="Pick the highlighted cube.",
        current_observations=["initial_overall"],
    )
    assert first_inputs["keyframe_policy"]["task_config_ref"] == (
        "task_config.keyframes[0]"
    )
    assert first_inputs["keyframe_policy"]["save_when"] == (
        "The transient highlight is visible."
    )
    assert first_inputs["saved_keyframe"] is None
    first_output = {**_first_plan_output(), "keyframe_save": None}
    memory.commit_first_plan(
        task_goal="Pick the highlighted cube.",
        planner_output=first_output,
    )

    with pytest.raises(ValueError, match="current_observation"):
        memory.build_followup_inputs(
            verification_parameters={"k": 3},
            subgoal_start_observations=["start"],
            recent_observations=["sliding_1_overall"],
        )

    inputs = memory.build_followup_inputs(
        verification_parameters={"k": 3},
        subgoal_start_observations=["start"],
        recent_observations=["sliding_1_overall"],
        current_observation="current_overall",
    )
    assert inputs["current_observation"] == "current_overall"
    assert inputs["keyframe_policy"]["task_config_ref"] == (
        "task_config.keyframes[0]"
    )
    assert inputs["keyframe_policy"]["save_when"] == (
        "The transient highlight is visible."
    )
    assert inputs["saved_keyframe"] is None

    memory.commit_followup(
        {
            "status": "completed",
            "failure_id": None,
            "description": "The highlight is visible on the red cube at left.",
            "next_subgoal_key": "put_into_bin",
            "next_subgoal": "put it into the bin",
            "arguments": {},
            "grounding": _point_grounding("container"),
            "keyframe_save": "current_overall",
        }
    )
    state = memory.save_keyframe_selection(
        keyframe_save="current_overall",
        observation_paths={
            "sliding_1_overall": "/episode/frames/0001.png",
            "current_overall": "/episode/frames/0002.png",
        },
        description="The highlight is visible on the red cube at left.",
    )

    saved = state["persistent_facts"]["keyframes"]["highlight_reveal"]
    assert saved == {
        "observation_id": "current_overall",
        "image_path": "/episode/frames/0002.png",
        "description": "The highlight is visible on the red cube at left.",
        "policy_index": 0,
    }
    events = memory.query_events(event_type="task_state_field_updated")
    assert events[-1]["source"] == "keyframe_observation:current_overall"

    later_inputs = memory.build_followup_inputs(
        verification_parameters={"k": 3},
        subgoal_start_observations=["start"],
        recent_observations=["sliding_2_overall"],
        current_observation="current_overall_later",
    )
    assert later_inputs["saved_keyframe"] == {
        "task_config_ref": "task_config.keyframes[0]",
        "task_state_ref": "persistent_facts.keyframes.highlight_reveal",
        "observation_id": "current_overall",
        "image": "<image>",
        "image_path": "/episode/frames/0002.png",
        "description": "The highlight is visible on the red cube at left.",
    }


def test_keyframe_output_canonicalization_strips_selected_id(
    tmp_path: Path,
) -> None:
    memory = _keyframe_memory(tmp_path)
    output = memory.canonicalize_planner_output(
        {
            **_first_plan_output(),
            "keyframe_save": "  current_front  ",
        },
        first_plan=True,
    )

    assert output["keyframe_save"] == "current_front"


def test_video_subgoal_list_is_an_explicit_followup_input(tmp_path: Path) -> None:
    config = _task_config()
    config["planning"] = {
        "information_sources": ["task_goal", "video_subgoal_list"]
    }
    memory = TaskMemory(tmp_path / "episode", config, ALLOWED_ACTIONS)
    memory.commit_first_plan(
        task_goal="Move the cube as demonstrated.",
        planner_output=_first_plan_output(),
    )

    inputs = memory.build_followup_inputs(
        verification_parameters={"k": 3},
        subgoal_start_observations=["start"],
        recent_observations=["recent"],
    )

    assert inputs["video_subgoal_list"] == [
        {
            "subgoal_key": "pickup_cube",
            "subgoal": "pick up the first red cube",
            "arguments": {"ordinal": "first", "color": "red"},
        },
        {
            "subgoal_key": "put_into_bin",
            "subgoal": "put it into the bin",
            "arguments": {},
        },
    ]


def test_keyframe_selection_rejects_missing_or_untrusted_ids(tmp_path: Path) -> None:
    memory = _keyframe_memory(tmp_path)
    with pytest.raises(ValueError, match="keyframe_save"):
        memory.commit_first_plan(
            task_goal="Pick the highlighted cube.",
            planner_output=_first_plan_output(),
        )

    memory.commit_first_plan(
        task_goal="Pick the highlighted cube.",
        planner_output={**_first_plan_output(), "keyframe_save": None},
    )
    with pytest.raises(ValueError, match="not a supplied observation ID"):
        memory.save_keyframe_selection(
            keyframe_save="invented_frame",
            observation_paths={"current_overall": "/episode/frames/0002.png"},
        )


def test_full_single_policy_ignores_reused_window_id_at_a_new_path(tmp_path: Path) -> None:
    memory = _keyframe_memory(tmp_path)
    memory.commit_first_plan(
        task_goal="Pick the highlighted cube.",
        planner_output={**_first_plan_output(), "keyframe_save": "current_front"},
    )
    memory.save_keyframe_selection(
        keyframe_save="current_front",
        observation_paths={"current_front": "/episode/call_0/current_front.png"},
        description="The red cube is visible.",
    )

    state = memory.save_keyframe_selection(
        keyframe_save="current_front",
        observation_paths={"current_front": "/episode/call_1/current_front.png"},
        description="The red cube is covered.",
    )

    events = memory.query_events(event_type="keyframe_save_ignored")
    assert len(events) == 1
    assert events[0]["reason"] == "single_keyframe_already_saved"
    assert events[0]["observation_id"] == "current_front"
    assert state["event_cursor"] == events[0]["event_id"]
    inputs = memory.build_followup_inputs(
        verification_parameters={"k": 3},
        subgoal_start_observations=["start"],
        recent_observations=["recent"],
        current_observation="current_front",
    )
    assert inputs["saved_keyframe"]["image_path"] == "/episode/call_0/current_front.png"
    assert inputs["saved_keyframe"]["description"] == "The red cube is visible."


def test_sequence_keyframe_appends_until_frame_count(tmp_path: Path) -> None:
    memory = _sequence_keyframe_memory(tmp_path)
    memory.commit_first_plan(
        task_goal="Track the containers.",
        planner_output={**_first_plan_output(), "keyframe_save": None},
    )

    state = memory.save_keyframe_selection(
        keyframe_save="overall_1",
        observation_paths={"overall_1": "/episode/frames/0001.png"},
        description="The tracked container is moving from left toward center.",
    )
    assert len(state["persistent_facts"]["keyframes"]["container_tracking"]) == 1

    state = memory.save_keyframe_selection(
        keyframe_save="overall_2",
        observation_paths={"overall_2": "/episode/frames/0002.png"},
        description="The tracked container has settled at center-right.",
        capture_context="during execution of subgoal press_second_button (selected in planning call 2)",
    )
    saved = state["persistent_facts"]["keyframes"]["container_tracking"]
    assert [item["observation_id"] for item in saved] == ["overall_1", "overall_2"]

    inputs = memory.build_followup_inputs(
        verification_parameters={"k": 3},
        subgoal_start_observations=["start"],
        recent_observations=["recent"],
        current_observation="current_overall",
    )
    assert inputs["saved_keyframe"] == {
        "task_config_ref": "task_config.keyframes[0]",
        "task_state_ref": "persistent_facts.keyframes.container_tracking",
        "capture_mode": "sequence",
        "saved_count": 2,
        "frame_count_upper_bound": 2,
        "capacity_reached": True,
        "stop_when": "All tracked containers have settled.",
        "observations": [
            {
                "observation_id": "overall_1",
                "image": "<image>",
                "image_path": "/episode/frames/0001.png",
                "description": (
                    "The tracked container is moving from left toward center."
                ),
            },
            {
                "reference": (
                    "Use keyframe container_tracking[1] as earlier visual evidence. "
                    "This frame was captured during execution of subgoal press_second_button "
                    "(selected in planning call 2)."
                ),
                "observation_id": "overall_2",
                "image": "<image>",
                "image_path": "/episode/frames/0002.png",
                "description": "The tracked container has settled at center-right.",
            },
        ],
    }

    assert inputs["keyframe_policy"]["capture_available"] is False
    unchanged = memory.save_keyframe_selection(
        keyframe_save="overall_3",
        observation_paths={"overall_3": "/episode/frames/0003.png"},
        description="Another later observation.",
    )
    assert unchanged["persistent_facts"] == state["persistent_facts"]
    assert memory.query_events(event_type="keyframe_save_ignored")[-1]["reason"] == (
        "keyframe_sequence_at_capacity"
    )


def test_saved_evidence_remains_available_when_capture_switches_policy(tmp_path: Path) -> None:
    first = _keyframe_memory(tmp_path).keyframe_policies[0]
    second = _sequence_keyframe_memory(tmp_path).keyframe_policies[0]
    config = {**_task_config(), "keyframes": [first, second]}
    memory = TaskMemory(tmp_path / "episode", config, ALLOWED_ACTIONS)
    memory.commit_first_plan(
        task_goal="Track the object across the observed events.",
        planner_output={**_first_plan_output(), "keyframe_save": "initial"},
    )
    memory.save_keyframe_selection(
        keyframe_save="initial",
        observation_paths={"initial": "/episode/initial.png"},
        description="The visible initial target.",
        capture_context="at the start of execution, before any action (selected in planning call 0)",
    )

    inputs = memory.build_followup_inputs(
        verification_parameters={"k": 3},
        subgoal_start_observations=["start"],
        recent_observations=["recent"],
        current_observation="current_front",
        keyframe_policy_index=1,
    )
    assert inputs["keyframe_policy"]["capture_available"] is True
    assert inputs["saved_keyframe"] is None
    assert inputs["retained_keyframes"][0]["image_path"] == "/episode/initial.png"
    assert inputs["retained_keyframes"][0]["task_config_ref"] == "task_config.keyframes[0]"
    assert inputs["retained_keyframes"][0]["reference"] == (
        "Use keyframe highlight_reveal as earlier visual evidence. "
        "This frame was captured at the start of execution, before any action "
        "(selected in planning call 0)."
    )


def test_keyframe_selection_normalizes_observation_id_and_ignores_model_caption(tmp_path: Path) -> None:
    memory = _keyframe_memory(tmp_path)
    output = memory.canonicalize_planner_output(
        {
            **_first_plan_output(),
            "keyframe_save": {"observation_id": "initial", "description": "Candidate caption."},
        },
        first_plan=True,
    )
    assert output["keyframe_save"] == "initial"


def test_keyframe_description_is_required_by_policy(tmp_path: Path) -> None:
    memory = _sequence_keyframe_memory(tmp_path)
    memory.commit_first_plan(
        task_goal="Track the containers.",
        planner_output={**_first_plan_output(), "keyframe_save": None},
    )

    with pytest.raises(ValueError, match="description is required"):
        memory.save_keyframe_selection(
            keyframe_save="overall_1",
            observation_paths={"overall_1": "/episode/frames/0001.png"},
        )


def test_sequence_keyframe_allows_reused_window_id_at_a_new_path(
    tmp_path: Path,
) -> None:
    memory = _sequence_keyframe_memory(tmp_path)
    memory.commit_first_plan(
        task_goal="Track the containers.",
        planner_output={**_first_plan_output(), "keyframe_save": None},
    )

    memory.save_keyframe_selection(
        keyframe_save="current_front",
        observation_paths={"current_front": "/episode/call_1/current.png"},
        description="The containers begin moving.",
    )
    state = memory.save_keyframe_selection(
        keyframe_save="current_front",
        observation_paths={"current_front": "/episode/call_2/current.png"},
        description="The containers settle in new positions.",
    )

    saved = state["persistent_facts"]["keyframes"]["container_tracking"]
    assert [item["image_path"] for item in saved] == [
        "/episode/call_1/current.png",
        "/episode/call_2/current.png",
    ]


def test_in_progress_retains_current_subgoal_and_increments_attempt(
    tmp_path: Path,
) -> None:
    memory = _memory(tmp_path)
    memory.commit_first_plan(
        task_goal="Put one red cube into the bin.",
        planner_output=_first_plan_output(),
    )

    state = memory.commit_followup(
        {
            "status": "in_progress",
            "failure_id": None,
            "description": "The cube remains on the table.",
            "next_subgoal_key": "pickup_cube",
            "next_subgoal": "pick up the first red cube",
            "arguments": {"ordinal": "first", "color": "red"},
            "grounding": _point_grounding("object", color_hint="red"),
        }
    )

    assert state["current_subgoal"]["instance_id"] == "sg-0001"
    assert state["current_subgoal"]["attempt"] == 2
    assert state["progress"]["completed_subgoal_ids"] == []
    inputs = memory.build_followup_inputs(
        verification_parameters={"k": 3},
        subgoal_start_observations=["start"],
        recent_observations=["recent"],
    )
    assert inputs["task_state"] == []


def test_completed_advances_and_resolves_next_action(tmp_path: Path) -> None:
    memory = _memory(tmp_path)
    memory.commit_first_plan(
        task_goal="Put one red cube into the bin.",
        planner_output=_first_plan_output(),
    )

    state = memory.commit_followup(
        {
            "status": "completed",
            "failure_id": None,
            "description": "The red cube is visibly held above the table.",
            "next_subgoal_key": "put_into_bin",
            "next_subgoal": "put it into the bin",
            "arguments": {},
            "grounding": _point_grounding("container"),
        }
    )

    assert state["progress"]["completed_subgoal_ids"] == ["sg-0001"]
    assert state["current_subgoal"]["instance_id"] == "sg-0002"
    execution = memory.current_execution()
    assert execution is not None
    assert execution["action_name"] == "solve_put_into_bin"
    inputs = memory.build_followup_inputs(
        verification_parameters={"k": 3},
        subgoal_start_observations=["start"],
        recent_observations=["recent"],
    )
    assert inputs["task_state"] == ["pick up the first red cube"]
    assert inputs["execution_context"]["last_completed_grasp"] == _pickup_payload()
    assert inputs["execution_context"]["previous_attempt"]["status"] == "completed"


def test_followup_history_collects_multiple_completed_subgoals_in_order(
    tmp_path: Path,
) -> None:
    memory = _memory(tmp_path)
    memory.commit_first_plan(
        task_goal="Put one red cube into the bin, then press the button.",
        planner_output=_first_plan_output(),
    )
    memory.commit_followup(
        {
            "status": "completed",
            "failure_id": None,
            "description": "The red cube is visibly held above the table.",
            "next_subgoal_key": "put_into_bin",
            "next_subgoal": "put it into the bin",
            "arguments": {},
            "grounding": _point_grounding("container"),
        }
    )
    memory.commit_followup(
        {
            "status": "completed",
            "failure_id": None,
            "description": "The cube is released into the bin.",
            "next_subgoal_key": "press_button",
            "next_subgoal": "press the button",
            "arguments": {},
            "grounding": _point_grounding("button"),
        }
    )

    inputs = memory.build_followup_inputs(
        verification_parameters={"k": 3},
        subgoal_start_observations=["start"],
        recent_observations=["recent"],
    )

    assert inputs["task_state"] == [
        "pick up the first red cube",
        "put it into the bin",
    ]


def test_completed_stop_has_no_current_action(tmp_path: Path) -> None:
    memory = _memory(tmp_path)
    memory.commit_first_plan(
        task_goal="Put one red cube into the bin.",
        planner_output=_first_plan_output(),
    )
    memory.commit_followup(
        {
            "status": "completed",
            "failure_id": None,
            "description": "The red cube is held.",
            "next_subgoal_key": "put_into_bin",
            "next_subgoal": "put it into the bin",
            "arguments": {},
            "grounding": _point_grounding("container"),
        }
    )

    state = memory.commit_followup(
        {
            "status": "completed",
            "failure_id": None,
            "description": "The cube is released into the bin.",
            "next_subgoal_key": "STOP",
            "next_subgoal": "STOP",
            "arguments": {},
            "grounding": _no_grounding(),
        }
    )

    assert state["current_subgoal"] is None
    assert state["progress"]["completed_subgoal_ids"] == ["sg-0001", "sg-0002"]
    assert memory.current_execution() is None


def test_failed_retry_does_not_mark_completion(tmp_path: Path) -> None:
    memory = _memory(tmp_path)
    memory.commit_first_plan(
        task_goal="Put one red cube into the bin.",
        planner_output=_first_plan_output(),
    )

    state = memory.commit_followup(
        {
            "status": "failed",
            "failure_id": "slip",
            "description": "The cube was dropped but remains reachable.",
            "next_subgoal_key": "pickup_cube",
            "next_subgoal": "pick up the first red cube",
            "arguments": {"ordinal": "first", "color": "red"},
            "grounding": _point_grounding("object", color_hint="red"),
        }
    )

    assert state["progress"]["completed_subgoal_ids"] == []
    assert state["current_subgoal"]["instance_id"] == "sg-0001"
    assert state["current_subgoal"]["attempt"] == 2
    inputs = memory.build_followup_inputs(
        verification_parameters={"k": 3},
        subgoal_start_observations=["start"],
        recent_observations=["recent"],
    )
    assert inputs["task_state"] == []


def test_recent_failures_survive_reload_and_only_keep_last_three_attempts(tmp_path: Path) -> None:
    memory = _memory(tmp_path)
    memory.commit_first_plan(task_goal="Put one red cube into the bin.", planner_output=_first_plan_output())
    retry = {
        "status": "failed", "failure_id": "empty_grasp", "next_subgoal_key": "pickup_cube",
        "next_subgoal": "pick up the first red cube", "arguments": {"ordinal": "first", "color": "red"},
        "grounding": _point_grounding("object", color_hint="red"),
    }
    for i in range(1, 5):
        memory.commit_followup(dict(retry, description=f"Miss {i}"))
    memory = _memory(tmp_path)
    memory.commit_followup(dict(retry, description="View unclear", status="in_progress", failure_id=None))
    memory.commit_followup({
        "status": "completed", "failure_id": None, "description": "Red cube lifted.",
        "next_subgoal_key": "put_into_bin", "next_subgoal": "put it into the bin",
        "arguments": {}, "grounding": _no_grounding(),
    })
    inputs = memory.build_followup_inputs(
        verification_parameters={"k": 3}, subgoal_start_observations=["start"], recent_observations=["recent"],
    )
    assert inputs["task_state"] == [retry["next_subgoal"]]
    assert inputs["recent_failures"] == [
        {"instance_id": "sg-0001", "subgoal_key": "pickup_cube", "subgoal": retry["next_subgoal"],
         "attempt": i, "failure_id": "empty_grasp", "description": f"Miss {i}"}
        for i in (2, 3, 4)
    ]


def test_dynamic_followup_subgoal_is_appended_to_prefix_plan(tmp_path: Path) -> None:
    memory = _memory(tmp_path)
    first = {
        "subgoal_sequence": [
            {
                "subgoal_key": "press_button",
                "subgoal": "press the button",
                "arguments": {},
            }
        ],
        "next_subgoal_key": "press_button",
        "next_subgoal": "press the button",
        "arguments": {},
        "grounding": _point_grounding("button"),
    }
    memory.commit_first_plan(task_goal="Reveal the target.", planner_output=first)

    state = memory.commit_followup(
        {
            "status": "completed",
            "failure_id": None,
            "description": "The button completed a press cycle.",
            "next_subgoal_key": "pickup_cube",
            "next_subgoal": "pick up the first red cube",
            "arguments": {"ordinal": "first", "color": "red"},
            "grounding": _point_grounding("object", color_hint="red"),
        }
    )

    assert len(state["plan"]["sequence"]) == 2
    assert state["current_subgoal"]["instance_id"] == "sg-0002"
    assert state["current_subgoal"]["subgoal_key"] == "pickup_cube"


def test_event_query_filters_by_type_and_subgoal(tmp_path: Path) -> None:
    memory = _memory(tmp_path)
    memory.commit_first_plan(
        task_goal="Put one red cube into the bin.",
        planner_output=_first_plan_output(),
    )
    memory.record_action_started()
    memory.record_action_finished(runtime_status="returned")

    events = memory.query_events(
        event_type="action_finished",
        subgoal_id="sg-0001",
    )

    assert len(events) == 1
    assert events[0]["action_name"] == "solve_pickup"


def test_configured_task_state_field_updates_state_and_event_log(
    tmp_path: Path,
) -> None:
    memory = _memory(tmp_path)
    memory.commit_first_plan(
        task_goal="Put one red cube into the bin.",
        planner_output=_first_plan_output(),
    )

    state = memory.set_task_state_field(
        "persistent_facts.keyframes.highlight_reveal",
        {"targets": ["red cube at back left"]},
        source="keyframe-0001",
    )

    assert state["persistent_facts"]["keyframes"]["highlight_reveal"] == {
        "targets": ["red cube at back left"]
    }
    events = memory.query_events(event_type="task_state_field_updated")
    assert events[0]["field_path"] == (
        "persistent_facts.keyframes.highlight_reveal"
    )


def test_task_state_is_rejected_with_different_config(tmp_path: Path) -> None:
    episode_dir = tmp_path / "episode"
    memory = TaskMemory(episode_dir, _task_config(), ALLOWED_ACTIONS)
    memory.commit_first_plan(
        task_goal="Put one red cube into the bin.",
        planner_output=_first_plan_output(),
    )

    changed = _task_config()
    changed["subgoals"][0]["acceptance"]["success_conditions"] = ["Different criterion."]
    reopened = TaskMemory(episode_dir, changed, ALLOWED_ACTIONS)

    with pytest.raises(RuntimeError, match="different task config"):
        reopened.current_execution()



def _choose(memory, verdict, selected, **fields):
    reply = {**verdict, "next_subgoal_id": selected, "grounding": _no_grounding(), **fields}
    return memory.commit_followup(memory.canonicalize_planner_output(reply, first_plan=False))


def test_repeated_steps_are_selected_by_id_and_preserve_unexecuted_instances(tmp_path):
    memory = _memory(tmp_path)
    plan = _first_plan_output()
    plan["subgoal_sequence"] *= 2
    memory.commit_first_plan(task_goal="Repeat.", planner_output=plan)
    done = dict(status="completed", failure_id=None, description="Done.")
    before = memory.load_state()
    preview = memory.planner_memory(memory.current_execution(), done)
    assert memory.load_state() == before
    assert preview["completed_order"] == ["sg-0001"]
    assert [s["status"] for s in preview["subgoal_sequence"]] == ["completed", "pending", "pending", "pending"]
    for invalid in ("sg-0001", "sg-9999"):
        with pytest.raises(ValueError, match="closed"):
            _choose(memory, done, invalid)
    with pytest.raises(ValueError, match="conflicts"):
        _choose(memory, done, "sg-0004", next_subgoal_key="press_button")
    with pytest.raises(ValueError, match="Cannot supersede"):
        _choose(memory, done, "sg-0004", supersede_ids=["sg-0001"])
    assert memory.load_state() == before
    state = _choose(memory, done, "sg-0004")
    assert [s["status"] for s in state["plan"]["sequence"]] == ["completed", "pending", "pending", "active"]
    _choose(memory, done, "sg-0003", grounding=plan["grounding"])
    state = _choose(memory, done, "sg-0002")
    assert state["progress"]["completed_subgoal_ids"] == ["sg-0001", "sg-0004", "sg-0003"]
    state = _choose(memory, done, "STOP")
    assert [s["status"] for s in state["plan"]["sequence"]] == ["completed"] * 4


def test_retries_and_new_steps_preserve_history_and_return_to_original_plan(tmp_path):
    memory = _memory(tmp_path)
    plan = _first_plan_output()
    memory.commit_first_plan(task_goal="Recover.", planner_output=plan)
    miss = dict(status="failed", failure_id="empty_grasp", description="Miss.")
    original = memory.current_execution()
    preview = memory.planner_memory(original, miss)
    assert preview["subgoal_sequence"][0]["status"] == "failed"
    assert preview["recent_failures"] == []
    state = _choose(memory, miss, "sg-0001", grounding=plan["grounding"])
    assert state["current_subgoal"]["attempt"] == 2
    assert state["recent_failures"][0]["attempt"] == 1
    with pytest.raises(RuntimeError, match="different attempt"):
        memory.planner_memory(original, miss)
    state = _choose(memory, miss, "NEW", supersede_ids=["sg-0001"], next_subgoal_key="pickup_cube",
                    next_subgoal="pick up the second red cube", arguments={"ordinal": "second", "color": "red"},
                    grounding=plan["grounding"])
    assert [s["status"] for s in state["plan"]["sequence"]] == ["superseded", "pending", "active"]
    assert state["current_subgoal"]["instance_id"] == "sg-0003"
    assert [f["attempt"] for f in state["recent_failures"]] == [1, 2]
    done = dict(status="completed", failure_id=None, description="Recovered.")
    with pytest.raises(ValueError, match="closed"):
        _choose(memory, done, "sg-0001")
    state = _choose(memory, done, "sg-0002")
    assert state["progress"]["completed_subgoal_ids"] == ["sg-0003"]
    assert state["current_subgoal"]["instance_id"] == "sg-0002"
