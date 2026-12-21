"""Exercise the evaluator and serialized vLLM request without a simulator or GPU."""

import json
from pathlib import Path
import sys
import time
from unittest import mock

import imageio.v3 as iio
import numpy as np
import pytest

from harness.init_planning import ACTION_CATALOG_PATH
from harness.vlm_client import AgenticVLMClient


EXAMPLES = ACTION_CATALOG_PATH.parents[1] / "task_config_examples"


@pytest.fixture(scope="module")
def evaluator():
    # Keep the actual memory, prompt, catalog and HTTP code.
    dependencies = (
        "harness.actions", "harness.grounding.f2g_client", "harness.grounding.grounder",
        "harness.grounding.visualization", "tqdm", "utils", "robomme", "robomme.env_record_wrapper",
    )
    with mock.patch.dict(sys.modules, {name: mock.MagicMock() for name in dependencies}):
        from examples.robomme import eval_agentic
    return eval_agentic


def _args(tmp_path, group, *overrides, shared=True):
    root = tmp_path / "test"
    return [
        "eval_agentic.py", "--vlm-port", "8000", "--vlm-model", "test", "--vlm-model-path", "test",
        "--pre-eval-gpu-snapshot", str(tmp_path / "gpu.json"), "--save-dir", str(root),
        "--run-name", group, "--num-episodes", "1",
        *(["--shared-init-dir", str(root)] if shared else []), *overrides,
    ]


def _base_config(evaluator):
    path = evaluator.ACTION_CATALOG_PATH.parents[1] / "task_config_examples/task_goal_only.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def mock_run(evaluator, tmp_path, monkeypatch):
    ev = evaluator
    ev._write_json(tmp_path / "gpu.json", {})
    base = _base_config(ev)
    init = mock.Mock(return_value=base)
    monkeypatch.setattr(ev, "run_init_planning", init)
    client = mock.Mock(server_metadata={"protocol": "agentic_vllm_openai_v1"})
    client.init_retry_max_tokens = client.model_context_limit = 8192
    client.metrics.return_value = {}
    monkeypatch.setattr(ev, "AgenticVLMClient", mock.Mock(return_value=client))
    # Other test modules may already have imported the real lazy F2G client.
    monkeypatch.setattr(ev, "F2GClient", mock.Mock())
    ev.F2GClient.return_value.health.return_value = {}
    episode = mock.Mock(return_value={"task": "BinFill", "status": "success", "repeat_id": 1, "episode_id": 0})
    monkeypatch.setattr(ev, "run_episode", episode)
    return base, init, episode


def test_eval_keeps_episode_errors_and_retries_only_those_on_resume(evaluator, tmp_path, monkeypatch, mock_run):
    _, _, episode = mock_run
    args = _args(tmp_path, "0")
    args[args.index("--num-episodes") + 1] = "2"
    monkeypatch.setattr(sys, "argv", args)
    success = episode.return_value
    episode.side_effect = [
        {**success, "status": "error", "error": "invalid release"},
        {**success, "episode_id": 1},
        success,
    ]
    with pytest.raises(SystemExit) as exc:
        evaluator.main()
    assert exc.value.code == 1
    summary = tmp_path / "test/0/summary.json"
    result = json.loads(summary.read_text())
    assert result["status_counts"] == {"error": 1, "success": 1}
    assert result["success_rate"] == 0.5

    evaluator.main()
    assert [call.kwargs["episode_id"] for call in episode.call_args_list] == [0, 1, 0]
    assert json.loads(summary.read_text())["status_counts"] == {"success": 2}


def test_shared_init_failure_still_stops(evaluator, tmp_path, monkeypatch, mock_run):
    _, init, episode = mock_run
    init.side_effect = ValueError("invalid task config")
    monkeypatch.setattr(sys, "argv", _args(tmp_path, "0"))
    with pytest.raises(SystemExit) as exc:
        evaluator.main()
    assert exc.value.code == 1
    episode.assert_not_called()


def test_standalone_episode_error_still_fails(evaluator, tmp_path, monkeypatch, mock_run):
    _, _, episode = mock_run
    episode.return_value["status"] = "error"
    monkeypatch.setattr(sys, "argv", _args(tmp_path, "single", shared=False))
    with pytest.raises(SystemExit) as exc:
        evaluator.main()
    assert exc.value.code == 1


def test_baseline_matches_standalone_and_all_groups_share_the_plan(evaluator, tmp_path, monkeypatch, mock_run):
    base, init, episode = mock_run
    root = tmp_path / "test"

    def run(group, *opts, shared=True):
        monkeypatch.setattr(sys, "argv", _args(tmp_path, group, *opts, shared=shared))
        evaluator.main()
        kwargs = episode.call_args.kwargs
        assert kwargs["task_config"] == base
        assert json.loads((root / group / "task_configs/BinFill.json").read_text()) == base
        settings = json.loads((root / group / "verification/BinFill.json").read_text())
        assert settings == kwargs["verification"]
        return settings

    standalone = run("single", shared=False)
    assert run("0") == standalone
    assert (standalone["init_overall"], standalone["init_wrist"]) == (1, 0)
    assert (standalone["k_overall"], standalone["k_wrist"]) == (3, 3)
    assert run("d1", "--init-wrist", "1") == {**standalone, "init_wrist": 1}
    assert run("b1", "--k-wrist", "2") == {**standalone, "k_wrist": 2}
    assert run("c3", "--k-overall", "0")["separate_grasp_grounding"]
    assert init.call_count == 2  # one standalone Init and one shared Init
    assert json.loads((root / "base_BinFill.json").read_text()) == base
    plan = json.loads((root / "experiment_config.json").read_text())
    assert set(plan["groups"]) == {"0", "d1", "b1", "c3"}
    run("c3", "--k-overall", "0")
    assert episode.call_count == 5
    with pytest.raises(RuntimeError, match="experiment_config.json"):
        run("d1", "--init-wrist", "0")
    with pytest.raises(RuntimeError, match="experiment_config.json"):
        run("new", "--history-stride", "8")
    (root / "base_BinFill.json").write_text("{}")
    with pytest.raises(RuntimeError, match="shared Init plan for BinFill changed"):
        run("d2", "--init-overall", "0", "--init-wrist", "1")
    assert episode.call_count == 5


def test_pre_action_cameras_only_change_baseline_and_flags(evaluator, tmp_path):
    ev = evaluator
    config = _base_config(ev)
    memory = ev.TaskMemory(tmp_path / "memory", config, {s["action_name"] for s in config["subgoals"]})
    contracts = ev.GroundingContractRegistry.from_catalog(ev.ACTION_CATALOG_PATH)
    memory.commit_first_plan(task_goal="Fill the bin", planner_output={
        "subgoal_sequence": [{"subgoal_key": "press_button", "subgoal": "press the button", "arguments": {}}],
        "next_subgoal_key": "press_button", "next_subgoal": "press the button", "arguments": {},
        "grounding": {"status": "not_required", "image_ref": None, "targets": {}},
    })
    pair = (np.zeros((4, 4, 3), np.uint8), np.ones((4, 4, 3), np.uint8))
    reference = None
    for overall, wrist in [(1, 0), (1, 1), (0, 1), (0, 0)]:
        params = ev.followup_verification_parameters(
            config["verification"], init_overall=overall, init_wrist=wrist,
        )
        samples = ev.deque([(32, pair), (48, pair), (64, pair)], maxlen=3)
        start, recent, current = ev._save_followup_observations(tmp_path, params, pair, samples, pair, 64)
        assert [item["action_step"] for item in recent] == [32, 48]
        assert "action_step" not in current
        inputs = memory.build_followup_inputs(
            verification_parameters=params, subgoal_start_observations=start,
            recent_observations=recent, current_observation=current,
        )
        messages, images = ev._build_verification_messages(config, inputs, tmp_path)
        assert len(images) == 6 + overall + wrist
        ev._check_followup_images(images, inputs, 64)
        user = messages[1]["content"]
        label = "Pre-action baseline observations\n"
        rendered, _ = ev._render_image_input(start, run_dir=tmp_path)
        assert label + rendered in user
        user = user.replace(label + rendered, label + "{subgoal_start_observations}", 1)
        comparable = (messages[0], user, images[overall + wrist:],
                      {k: v for k, v in params.items() if not k.startswith("init_")})
        if reference is None:
            reference = comparable
        assert comparable == reference


def test_init_defaults_are_not_forced_to_dual_view(evaluator):
    plan = {"k": 5, "views": ["overall"], "interval": 8, "interval_unit": "frame"}
    params = evaluator.followup_verification_parameters(plan, init_wrist=1)
    assert params["k_overall"] == 5 and params["k_wrist"] == 0
    assert params["views"] == ["overall"] and params["interval"] == 8
    assert params["init_wrist"] == 1
    assert plan["views"] == ["overall"]


@pytest.mark.parametrize("counts,steps,expected", [
    ((3, 3, 1, 0), 64, [0, 32, 132, 48, 148, 64, 164]),
    ((3, 3, 1, 1), 65, [0, 100, 48, 148, 64, 164, 65, 165]),
    ((3, 3, 1, 1), 64, [0, 100, 32, 132, 48, 148, 64, 164]),
    ((1, 1, 0, 0), 64, [64, 164]),
    ((0, 0, 0, 0), 64, []),
    ((0, 0, 1, 1), 65, [0, 100]),
    ((0, 1, 0, 0), 65, [165]),
    ((0, 2, 1, 1), 65, [0, 100, 164, 165]),
    ((2, 0, 1, 1), 64, [0, 100, 48, 64]),
    ((2, 1, 1, 0), 64, [0, 48, 64, 164]),
    ((1, 2, 0, 1), 65, [100, 164, 65, 165]),
    ((3, 1, 1, 1), 65, [0, 100, 48, 64, 65, 165]),
    ((1, 3, 0, 0), 64, [132, 148, 64, 164]),
    ((2, 2, 1, 1), 65, [0, 100, 64, 164, 65, 165]),
    ((2, 2, 1, 1), 17, [0, 100, 16, 116, 17, 117]),
    ((4, 4, 1, 1), 16, [0, 100, 16, 116]),
])
def test_camera_pixels_in_http_request(evaluator, tmp_path, monkeypatch, counts, steps, expected):
    ev = evaluator
    opts = ["--k-overall", str(counts[0]), "--k-wrist", str(counts[1]),
            "--init-overall", str(counts[2]), "--init-wrist", str(counts[3])]
    monkeypatch.setattr(sys, "argv", _args(tmp_path, "case", *opts, shared=False))
    config = _base_config(ev)
    params = ev.followup_verification_parameters(config["verification"], **ev._camera_options(ev.parse_args()))

    def pair(step):
        return tuple(np.full((4, 4, 3), step + offset, np.uint8) for offset in (0, 100))

    catalog = json.loads(ev.ACTION_CATALOG_PATH.read_text(encoding="utf-8"))
    ev.validate_task_config(config, catalog, task_name="BinFill")
    samples = ev.deque(((t, pair(t)) for t in range(16, steps + 1, 16)), maxlen=params["k"])
    start, recent, final = ev._save_followup_observations(tmp_path, params, pair(0), samples, pair(steps), steps)
    paths = ev._observation_path_map([*start, *recent, final])
    assert len(paths) == counts[2] + min(counts[0], (steps - 1) // 16 + 1)
    memory = ev.TaskMemory(tmp_path / "memory", config, {s["action_name"] for s in config["subgoals"]})
    memory.commit_first_plan(task_goal="Fill the bin", planner_output={
        "subgoal_sequence": [{"subgoal_key": "press_button", "subgoal": "press the button", "arguments": {}}],
        "next_subgoal_key": "press_button", "next_subgoal": "press the button", "arguments": {},
        "grounding": {"status": "not_required", "image_ref": None, "targets": {}},
    })
    inputs = memory.build_followup_inputs(
        verification_parameters=params, subgoal_start_observations=start,
        recent_observations=recent, current_observation=final,
    )
    messages, images = ev._build_verification_messages(config, inputs, tmp_path)
    actual = ev._check_followup_images(images, inputs, steps)
    assert [r["action_step"] for r in recent] == [int(pair[0][0, 0, 0]) for _, pair in list(samples)[:-1]]
    assert "action_step" not in final
    assert "Observation availability overrides generic camera requirements" in messages[0]["content"]
    assert "failure_id" in messages[0]["content"]
    assert "missed_button" in messages[1]["content"]
    assert "task_early_stop" in messages[1]["content"]
    assert "empty_grasp" not in messages[1]["content"]
    assert sum(actual[f"{kind}_{view}"] for view in ("overall", "wrist") for kind in ("init", "k")) == len(expected)
    for view, k in zip(("overall", "wrist"), counts[:2]):
        assert actual[f"k_{view}"] == min(k, (steps - 1) // 16 + 1)
        assert actual[f"sliding_{view}"] == actual[f"k_{view}"] - actual[f"current_{view}"]
    if images:
        with pytest.raises(RuntimeError, match="attachment mismatch"):
            ev._check_followup_images(images[:-1], inputs, steps)
    with mock.patch("harness.vlm_client.urllib.request.urlopen") as send:
        response = send.return_value.__enter__.return_value
        response.read.return_value = b'{"data":[{"id":"test"}]}'
        client = AgenticVLMClient("localhost", 8000, model_name="test", model_path="test", max_tokens=1024)
        response.read.return_value = b'{"choices":[{"message":{"content":"{}"}}]}'
        client.infer_json(messages=messages, images=images, planning_phase="verification")
        payload = json.loads(send.call_args.args[0].data)
    system = payload["messages"][0]["content"]
    assert "Write description first." in system
    assert list(json.loads(system.splitlines()[-1]))[:3] == ["description", "status", "failure_id"]
    assert "Pre-action camera roles" not in system
    assert "Initial wrist view:" not in system
    parts = payload["messages"][-1]["content"]
    if not expected:
        assert isinstance(parts, str) and "<image>" not in parts
        assert images == []
        return
    urls = [part["image_url"]["url"] for part in parts if part["type"] == "image_url"]
    assert urls == [Path(path).as_uri() for path in images]
    assert [int(iio.imread(path)[0, 0, 0]) for path in images] == expected


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.json")), ids=lambda path: path.stem)
def test_initial_plan_keeps_only_required_views(evaluator, tmp_path, path):
    ev = evaluator
    config = json.loads(path.read_text())
    config["verification"]["views"] = ["overall", "wrist"]
    memory = ev.TaskMemory(tmp_path, config, {s["action_name"] for s in config["subgoals"]})
    pairs = [(np.full((4, 4, 3), i, np.uint8), np.full((4, 4, 3), i + 100, np.uint8))
             for i in range(3)]
    initial = ev._save_initial_planner_views(tmp_path, pairs=pairs, memory=memory, maximum=2)
    inputs = memory.build_first_planning_inputs(task_goal="Sample goal", current_observations=initial)
    messages, images = ev._build_planner_messages(
        config, run_dir=tmp_path, prompt_name="first_planning", inputs=inputs,
        point_coordinate_space="pixel", contracts=ev.GroundingContractRegistry.from_catalog(ev.ACTION_CATALOG_PATH),
        resolver=memory.resolver,
    )
    system = messages[0]["content"]
    assert 'cycle by cycle ("first", "second", "third", ...)' in system
    assert "including the final one" in system
    assert "Otherwise count internally" in system
    policy = json.JSONDecoder().raw_decode(messages[1]["content"].split("Planning policy from Init\n")[1])[0]
    assert policy == {k: config["planning"][k] for k in ("ordering_rules", "stop_condition")}
    expected = [2] if memory.information_sources == ("task_goal",) else [0, 100, 2, 102]
    assert [int(iio.imread(image)[0, 0, 0]) for image in images] == expected


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.json")), ids=lambda path: path.stem)
def test_followup_renders_each_source_once(evaluator, tmp_path, path):
    ev = evaluator
    config = json.loads(path.read_text())
    memory = ev.TaskMemory(tmp_path, config, {s["action_name"] for s in config["subgoals"]})

    def frame(name):
        return {"image": "<image>", "image_path": name + ".png"}

    inputs = {
        "task_goal": "sample goal", "task_state": ["completed step"],
        "execution_context": {"current_arguments": {"color": "blue"}},
        "task_memory": {"subgoal_sequence": ["completed step", "sequence entry"],
                        "recent_failures": [{"description": "Previous miss <image>", "failure_id": "empty_grasp"}]},
        "current_subgoal_key": "sample_key", "current_subgoal": "current step",
        "acceptance_criteria": {"success_conditions": ["sample condition"], "failure_cases": []},
        "verification_parameters": config["verification"],
        "subgoal_start_observations": [frame("start")], "recent_observations": [frame("recent")],
        "current_observation": frame("final"),
    }
    expected = ["final"]
    if memory.uses_video_subgoal_list:
        inputs["video_subgoal_list"] = [{"arguments": {"identity": "locked identity"}}]
    visual_reference = memory.uses_keyframes and memory.uses_video_subgoal_list
    if memory.uses_keyframes:
        inputs["keyframe_policy"] = {"save_when": "sample cue", "capture_available": True, "capture_mode": "single"}
        inputs["saved_keyframe"] = {"description": "saved identity"} if memory.text_keyframes else frame("saved")
        if visual_reference:
            expected = ["saved", "start", "recent", "final"]
    verify, evidence = ev._build_verification_messages(config, inputs, tmp_path)
    assert [Path(p).stem for p in evidence] == (["saved"] if visual_reference else []) + [
        "start", "recent", "final",
    ]
    text = verify[1]["content"]
    assert text.count("sample condition") == 1
    assert "completed step" in text and "sequence entry" not in text
    assert "sample goal" in text and "blue" in text
    assert ("keyframe_description" in verify[0]["content"]) == memory.text_keyframes
    assert "next_subgoal" not in verify[0]["content"]
    assert text.count("sample cue") == int(memory.text_keyframes)
    assert "Previous miss" not in text
    inputs["verification_result"] = {"description": "Object lifted.", "status": "completed", "failure_id": None}
    messages, paths = ev._build_planner_messages(
        config, run_dir=tmp_path, prompt_name="followup_planning", inputs=inputs,
        point_coordinate_space="pixel", contracts=ev.GroundingContractRegistry.from_catalog(ev.ACTION_CATALOG_PATH),
        resolver=memory.resolver,
    )
    system, user = (message["content"] for message in messages)
    assert "Use the supplied verification_result as final" in system
    assert "Build subgoal_sequence cycle by cycle" not in system
    assert "keep the same active ID" in system
    assert "next_subgoal_id" in system and "next_subgoal_id" in user
    policy = json.JSONDecoder().raw_decode(user.split("Planning policy from Init\n")[1])[0]
    assert policy == {k: config["planning"][k] for k in ("ordering_rules", "stop_condition")}
    assert ("keyframe_save" in system) == visual_reference
    assert "description, status, failure_id, next_subgoal_key" not in system
    assert "sample condition" not in user and user.count("Object lifted.") == 1
    assert user.count("completed step") == user.count("sequence entry") == 1
    assert user.count("Previous miss") == 1 and user.count("<image>") == len(paths)
    for field in ("plan_progress", "expected_successor", "planning_mode", "remaining_by_color", "next_swing_side"):
        assert field not in system + user
    assert user.count("locked identity") == int(memory.uses_video_subgoal_list)
    assert user.count("sample cue") == int(visual_reference)
    assert user.count("saved identity") == int(memory.text_keyframes)
    assert [Path(p).stem for p in paths] == expected


def test_combined_followup_contract_rejected(evaluator):
    config = _base_config(evaluator)
    prompt = config["vlm_prompts"]["followup_planning"]
    prompt["system_prompt"] += " Return description, status, failure_id, next_subgoal_key."
    catalog = json.loads(evaluator.ACTION_CATALOG_PATH.read_text())
    with pytest.raises(ValueError, match="only planning fields"):
        evaluator.validate_task_config(config, catalog, task_name="BinFill")


@pytest.mark.parametrize("changed", ["none", "key", "arguments", "text", "both"])
def test_in_progress_grounding_stays_with_its_target(evaluator, tmp_path, changed):
    ev = evaluator
    config = _base_config(ev)
    memory = ev.TaskMemory(tmp_path / "memory", config, {s["action_name"] for s in config["subgoals"]})
    contracts = ev.GroundingContractRegistry.from_catalog(ev.ACTION_CATALOG_PATH)

    def pickup(ordinal):
        return {"subgoal_key": "pickup_cube", "subgoal": f"pick up the {ordinal} blue cube",
                "arguments": {"ordinal": ordinal, "color": "blue"}}

    def point(x):
        return {"status": "ok", "image_ref": "current_front",
                "targets": {"object": {"point_xy": [x, 63], "color_hint": "blue"}}}

    first, second = pickup("first"), pickup("second")
    put = {"subgoal_key": "put_into_bin", "subgoal": "put it into the bin", "arguments": {}}
    goal = "Put two blue cubes into the bin."
    memory.commit_first_plan(task_goal=goal, planner_output={
        "subgoal_sequence": [first, put, second, put], "next_subgoal_key": first["subgoal_key"],
        "next_subgoal": first["subgoal"], "arguments": first["arguments"], "grounding": point(40),
    })
    output = {
        "status": "in_progress", "failure_id": None, "description": "Grasp is occluded.",
        "next_subgoal_key": "STOP" if changed == "key" else first["subgoal_key"],
        "next_subgoal": second["subgoal"] if changed in ("text", "both") else first["subgoal"],
        "arguments": second["arguments"] if changed in ("arguments", "both") else first["arguments"],
        "grounding": point(195),
    }
    frame = np.zeros((256, 256, 3), np.uint8)
    current = ev._save_observation(tmp_path, observation_id="current_front", pair=(frame, frame), include_wrist=False)
    client = mock.Mock()
    client.infer_json.return_value = ({"point_xy": [75, 63], "color_hint": "blue"}, "", 1, 1)
    repair = ev._grasp_request(client, {"task_goal": goal, "current_observation": current},
                               "pixel", time.monotonic() + 30, mock.Mock(), run_dir=tmp_path)
    ev._canonicalize_planner_subgoals(memory, output, first_plan=False)
    ev._validate_next_grounding(memory, contracts, output, (256, 256), "pixel", repair=repair)
    state = memory.commit_followup(output)
    active = memory.current_execution()
    assert state["plan"]["current_index"] == 0 and not state["progress"]["completed_subgoal_ids"]
    assert active["arguments"] == first["arguments"] and active["attempt"] == 2
    assert active["grounding"] == point(195 if changed == "none" else 75)
    if changed == "none":
        client.infer_json.assert_not_called()
    else:
        client.infer_json.assert_called_once()
        request = client.infer_json.call_args.kwargs
        assert first["subgoal"] in request["messages"][1]["content"]
        assert '"ordinal": "first"' in request["messages"][1]["content"]
        assert "second" not in request["messages"][1]["content"]
        assert [Path(path) for path in request["images"]] == [tmp_path / "current_front_overall.png"]


@pytest.mark.parametrize("with_reference", [False, True])
def test_separate_grounding_only_for_grasps(evaluator, tmp_path, with_reference):
    ev = evaluator
    contracts = ev.GroundingContractRegistry.from_catalog(ev.ACTION_CATALOG_PATH)
    if with_reference:
        config = json.loads((EXAMPLES / "task_goal_plus_video_subgoal_list.json").read_text())
        goal = "Move the cube as demonstrated."
        arguments = {"grasp_reference": {
            "image_ref": "execution_start_overall", "coordinate_space": "normalized_1000",
            "targets": {"object": {"point_xy": [430, 610], "color_hint": "red"}},
        }}
        other = ("push_cube_to_target", "close the gripper and push the cube to the target")
    else:
        config = _base_config(ev)
        goal = "Fill the bin"
        arguments = {"ordinal": "first", "color": "red"}
        other = ("press_button", "press the button")
    memory = ev.TaskMemory(tmp_path / "memory", config, {s["action_name"] for s in config["subgoals"]})
    final = (np.full((256, 256, 3), 40, np.uint8), np.full((256, 256, 3), 140, np.uint8))
    calls = []

    def front():
        return ev._save_observation(
            tmp_path / "grasp_grounding", observation_id="current_front", pair=final, include_wrist=False,
        )

    with mock.patch("harness.vlm_client.urllib.request.urlopen") as send:
        response = send.return_value.__enter__.return_value
        response.read.return_value = b'{"data":[{"id":"test"}]}'
        client = AgenticVLMClient("localhost", 8000, model_name="test", model_path="test", max_tokens=1024)
        response.read.return_value = json.dumps({
            "choices": [{"message": {"content": json.dumps({"point_xy": [72, 83], "color_hint": "red"})}}],
        }).encode()
        request = ev._grasp_request(
            client, {"task_goal": goal}, "pixel", time.monotonic() + 30, calls.append,
            run_dir=tmp_path, separate_front=front,
        )
        for key, text in [other, ("STOP", "STOP")]:
            output = {"next_subgoal_key": key, "next_subgoal": text, "arguments": {}}
            ev._validate_next_grounding(memory, contracts, output, (256, 256), "pixel", separate_grasp=request)
            assert output["grounding"]["status"] == "not_required"
        assert not calls and not (tmp_path / "grasp_grounding").exists()
        pickup = {
            "next_subgoal_key": "pickup_cube",
            "next_subgoal": "pick up the cube" if with_reference else "pick up the first red cube",
            "arguments": arguments,
            "grounding": {"status": "ok", "image_ref": "current_front",
                          "targets": {"object": {"point_xy": [1, 2], "color_hint": "red"}}},
        }
        ev._validate_next_grounding(memory, contracts, pickup, (256, 256), "pixel", separate_grasp=request)
        assert pickup["grounding"]["targets"]["object"]["point_xy"] == [72, 83]
        assert len(calls) == 1 and calls[0]["phase"] == "grasp_grounding"
        assert calls[0]["image_inputs"]["selected_arguments"] == arguments
        assert send.call_count == 2  # model discovery and one grounding request
        payload = json.loads(send.call_args.args[0].data)
        assert ("execution_start_overall" in json.dumps(payload["messages"][-1])) == with_reference
        urls = [p["image_url"]["url"] for p in payload["messages"][-1]["content"] if p["type"] == "image_url"]
        path = tmp_path / "grasp_grounding/current_front_overall.png"
        assert urls == [path.as_uri()]
        np.testing.assert_array_equal(iio.imread(path), final[0])


def test_resume_requires_same_acceptance_library(evaluator, tmp_path, monkeypatch, mock_run):
    monkeypatch.setattr(sys, "argv", _args(tmp_path, "same", shared=False))
    evaluator.main()
    path = tmp_path / "test" / "same"
    for filename in ("run_config.json", "summary.json"):
        record = json.loads((path / filename).read_text())
        assert record["agentic_version"] == "v2.0.0"
        assert record["recent_failure_limit"] == 3
        assert record["pickup_gripper_gate"]["closed_threshold_m"] == 0.002
        assert record["bin_transfer_gripper_gate"] == {"sample_phase": "before_release", "closed_threshold_m": .002}
        assert record["acceptance_knowledge_sha256"] == evaluator.knowledge_sha256()
    monkeypatch.setattr(evaluator, "knowledge_sha256", lambda: "changed")
    with pytest.raises(RuntimeError, match="resume configuration differs"):
        evaluator.main()


@pytest.mark.parametrize("task", ["BinFill", "PickXtimes"])
def test_compact_segmentation_config_is_task_independent(evaluator, tmp_path, monkeypatch, mock_run, task):
    _, _, episode = mock_run
    episode.return_value["task"] = task
    monkeypatch.setattr(sys, "argv", _args(tmp_path, "depth", "--tasks", task, shared=False))
    evaluator.main()
    for filename in ("run_config.json", "summary.json"):
        record = json.loads((tmp_path / "test" / "depth" / filename).read_text())
        assert record["tasks"] == [task]
        assert "binfill_segmentation" not in record
        assert record["compact_colored_segmentation"] == {
            "method": "color_depth_flood_fill", "max_depth_jump_m": .015,
        }


def test_developer_log_records_executed_failure_and_next_selection(evaluator):
    prediction = evaluator._prediction_log({
        "status": "failed", "failure_id": "empty_grasp", "next_subgoal": "pick up the blue cube"
    }, current_subgoal="pick up the blue cube")
    assert prediction == {
        "current_subgoal": "pick up the blue cube",
        "status": "failed", "failure_id": "empty_grasp", "next_subgoal": "pick up the blue cube"
    }


def test_developer_log_uses_current_subgoal_from_request(evaluator, tmp_path):
    log = tmp_path / "BinFill_ep_11.json"
    calls = []
    put = "put it into the bin"
    pickup = "pick up the first green cube"
    evaluator._append_vlm_developer_call(
        log, calls, simulator_frame=0, planner_inputs={},
        attempt={"output": {"next_subgoal": "pick up the first red cube"}},
    )
    inputs = {"task_state": ["pick up the first blue cube"], "current_subgoal": put}
    for status, next_step, error in [
        ("completed", put, None),
        ("in_progress", put, "Non-repeatable release"),
        ("failed", pickup, None),
    ]:
        evaluator._append_vlm_developer_call(
            log, calls, simulator_frame=100, planner_inputs=inputs,
            attempt={"output": {"status": status, "next_subgoal": next_step,
                                "failure_id": "empty_transfer" if status == "failed" else None},
                     "validation_error": error},
        )
    first, repeated, rejected, recovery = json.loads(log.read_text()).values()
    assert first["prediction"]["current_subgoal"] is None
    assert repeated["prediction"]["current_subgoal"] == repeated["prediction"]["next_subgoal"] == put
    assert rejected["prediction"]["current_subgoal"] == put
    assert recovery["completed_subgoals"] == inputs["task_state"]
    assert recovery["prediction"]["current_subgoal"] == put
    assert recovery["prediction"]["next_subgoal"] == pickup


def test_pickup_verifier_uses_cube_identity_and_keeps_destination_separate(evaluator, tmp_path):
    ev = evaluator
    config = _base_config(ev)
    config["object_roles"] = [
        {"role": "manipulated_object", "identity": "the requested cube"},
        {"role": "destination", "identity": "the purple circular disk"},
    ]
    memory = ev.TaskMemory(tmp_path, config, {s["action_name"] for s in config["subgoals"]})
    args = {"color": "blue", "ordinal": "first"}
    pickup = dict(subgoal_key="pickup_cube", subgoal="pick up the first blue cube", arguments=args)
    memory.commit_first_plan(task_goal="Pick up the blue cube and place it on the disk.", planner_output={
        "subgoal_sequence": [pickup], "next_subgoal_key": pickup["subgoal_key"],
        "next_subgoal": pickup["subgoal"], "arguments": args,
        "grounding": {"status": "ok", "image_ref": "current_front",
                      "targets": {"object": {"point_xy": [120, 115], "color_hint": "blue"}}},
    })
    inputs = memory.build_followup_inputs(
        verification_parameters=config["verification"], subgoal_start_observations=[],
        recent_observations=[], current_observation={},
    )
    messages, _ = ev._build_verification_messages(config, inputs, tmp_path)
    prompt = "\n".join(m["content"] for m in messages)
    assert "The held cube is blue." in prompt and "purple circular disk" in prompt
    assert "The requested object is lifted" in prompt and "The target is lifted" not in prompt
    assert "empty_transfer" not in prompt and "inserted cubes" not in prompt


@pytest.fixture
def split_followup(evaluator, tmp_path, request):
    """Run real phase validation and TaskMemory against a scripted VLM client."""
    ev = evaluator
    variant = getattr(request, "param", "task_goal_only.json")
    visual_release = variant == "visual_release"
    config = json.loads((EXAMPLES / ("task_goal_only.json" if visual_release else variant)).read_text())
    if visual_release:
        # A non-bin release still exercises the full visual verification protocol.
        put = next(s for s in config["subgoals"] if s["action_name"] == "solve_put_into_bin")
        put["action_name"] = "solve_putonto_target"
    memory = ev.TaskMemory(tmp_path / "memory", config, {s["action_name"] for s in config["subgoals"]})
    contracts = ev.GroundingContractRegistry.from_catalog(ev.ACTION_CATALOG_PATH)
    current = (dict(subgoal_key="press_button", subgoal="press the button", arguments={})
               if memory.uses_keyframes else
               dict(subgoal_key="put_into_bin", subgoal="put it into the bin", arguments={}))
    if variant == "task_goal_plus_keyframes.json":
        current = dict(subgoal_key="press_first_button", subgoal="press the first button", arguments={})
    no_point = {"status": "not_required", "image_ref": None, "targets": {}}
    is_bin = not visual_release and not memory.uses_keyframes
    sequence = [current]
    if is_bin:
        sequence.append(dict(subgoal_key="press_button", subgoal="press the button", arguments={}))
    memory.commit_first_plan(task_goal="Put one green cube into the bin." if is_bin else "Complete the task.", planner_output={
        "subgoal_sequence": sequence, "next_subgoal_key": current["subgoal_key"],
        "next_subgoal": current["subgoal"], "arguments": {}, "grounding": no_point,
        **({"keyframe_save": None} if memory.uses_keyframes else {}),
    })
    params = ev.followup_verification_parameters(config["verification"])
    pair = (np.zeros((4, 4, 3), np.uint8), np.ones((4, 4, 3), np.uint8))
    start, recent, final = ev._save_followup_observations(tmp_path, params, pair, ev.deque([(16, pair)], maxlen=params["k"]), pair, 17)
    client = mock.Mock(max_tokens=1024)
    attempts = []

    def run(*replies, fingers=None, pre_release=None, commit=None):
        policy_index = ev._active_keyframe_policy(memory)
        inputs = memory.build_followup_inputs(
            keyframe_policy_index=policy_index,
            verification_parameters=params, subgoal_start_observations=start, recent_observations=recent,
            current_observation=final,
        )
        client.infer_json.side_effect = [(reply, json.dumps(reply), 20, 25) for reply in replies]
        return ev._infer_followup(
            client=client, memory=memory, task_config=config, inputs=inputs, run_dir=tmp_path,
            contracts=contracts, point_coordinate_space="pixel", attempts=2, native_step=17,
            episode_deadline=time.monotonic() + 30, record_attempt=attempts.append,
            commit=lambda output, _: (commit or memory.commit_followup)(output),
            decision_index=1, policy_index=policy_index, finger_positions=fingers, pre_release_finger_positions=pre_release,
        )

    plan = {"next_subgoal_id": "sg-0001" if memory.uses_keyframes else ("sg-0002" if is_bin else "NEW"),
            "next_subgoal_key": "press_button", "next_subgoal": "press the button",
            "arguments": {}, "grounding": no_point}
    if memory.uses_keyframes:
        plan.update(next_subgoal_key=current["subgoal_key"], next_subgoal=current["subgoal"])
    return run, memory, attempts, plan


@pytest.mark.parametrize("split_followup", ["visual_release"], indirect=True)
def test_split_verifier_then_planner(split_followup):
    run, memory, attempts, plan = split_followup
    verdict = dict(description="Entry visible in sliding frame, fingers open.", status="completed", failure_id=None)
    result = run(verdict, plan, fingers=[0, 0])
    assert "gripper_gate" not in result["verification"]
    assert [a["phase"] for a in attempts] == ["verification", "followup_planning"]
    verify, planner = attempts
    assert len(verify["images"]) == 5 and planner["images"] == verify["images"][-2:-1]
    assert Path(planner["images"][0]).name == "current_front_overall.png"
    assert "wrist" in verify["image_inputs"]["current_observation"]
    assert "wrist" not in planner["image_inputs"]["current_observation"]
    assert list(planner["image_inputs"]) == ["current_observation"]
    assert "empty_transfer" in verify["messages"][1]["content"]
    assert "empty_transfer" not in planner["messages"][1]["content"]
    assert verdict["description"] in planner["messages"][1]["content"]
    assert result["output"] == {**verdict, **plan}
    assert result["verification"]["output"] == verdict and result["planning"]["output"] == plan
    assert result["vlm_latency_ms"] == 40 and result["request_to_json_ms"] == 50
    assert memory.current_execution()["subgoal_key"] == "press_button"
    assert len(memory.load_state()["progress"]["completed_subgoal_ids"]) == 1


@pytest.fixture
def pickup_followup(split_followup):
    run, memory, attempts, _ = split_followup
    pickup = dict(next_subgoal_id="NEW", next_subgoal_key="pickup_cube", next_subgoal="pick up the first green cube",
                  arguments={"ordinal": "first", "color": "green"},
                  grounding={"status": "ok", "image_ref": "current_front",
                             "targets": {"object": {"point_xy": [120, 115], "color_hint": "green"}}})
    run(pickup, pre_release=[0, 0])
    pickup["next_subgoal_id"] = memory.current_execution()["instance_id"]
    attempts.clear()
    return run, memory, attempts, pickup


def test_closed_pickup_skips_verifier_and_regrounds_each_retry(evaluator, pickup_followup, tmp_path):
    run, memory, attempts, pickup = pickup_followup
    original = memory.current_execution()
    for n, point in enumerate(([100, 92], [57, 31]), start=1):
        batch = {"gripper_state_list": [np.array([.019, .019]), np.array([-.0001, .002])]}
        fingers = evaluator._latest_observation(batch)["gripper_state_list"]
        evaluator._release_columnar_observation(batch)
        pickup["grounding"]["targets"]["object"]["point_xy"] = point
        result = run(pickup, fingers=fingers)
        check = result["verification"]
        assert check["source"] == "gripper_gate" and check["raw_response"] is None
        assert check["attempts"] == check["vlm_latency_ms"] == check["request_to_json_ms"] == 0
        assert check["output"]["status"] == "failed" and check["output"]["failure_id"] == "empty_grasp"
        assert check["gripper_gate"]["finger_positions_m"] == pytest.approx(fingers.tolist())
        assert check["gripper_gate"]["fully_closed"] is True
        assert not any(result["view_counts"].values())
        assert not {"plan_progress", "planning_mode", "expected_successor"} & result.keys()
        assert [f["failure_id"] for f in result["recent_failures"]] == ["empty_transfer"] + ["empty_grasp"] * (n - 1)
        assert [f["attempt"] for f in result["recent_failures"][1:]] == list(range(1, n))
        assert attempts[-1]["messages"][1]["content"].count("empty_grasp") == n
        assert result["vlm_latency_ms"] == 20
        assert len(attempts) == n and attempts[-1]["phase"] == "followup_planning"
        assert "empty_grasp" in attempts[-1]["messages"][1]["content"]
        assert Path(attempts[-1]["images"][0]).name == "current_front_overall.png"
        current = memory.current_execution()
        assert current["attempt"] == n + 1 and current["instance_id"] == original["instance_id"]
        assert current["grounding"]["targets"]["object"]["point_xy"] == point
        assert not memory.load_state()["progress"]["completed_subgoal_ids"]
        assert memory.load_state()["last_verification"]["failure_id"] == "empty_grasp"
    calls = []
    evaluator._append_vlm_developer_call(tmp_path / "log.json", calls, simulator_frame=17,
                                         planner_inputs={"recent_failures": result["recent_failures"]},
                                         attempt=attempts[-1])
    assert calls[0]["recent_failures"] == result["recent_failures"]
    assert calls[0]["gripper_gate"] == check["gripper_gate"]
    assert calls[0]["gate_verdict"] == check["output"]


def test_closed_pickup_repairs_missing_grounding_on_current_frame(evaluator, pickup_followup, tmp_path):
    ev = evaluator
    run, memory, _, pickup = pickup_followup
    contracts = ev.GroundingContractRegistry.from_catalog(ev.ACTION_CATALOG_PATH)
    front = np.zeros((256, 256, 3), np.uint8)
    current = ev._save_observation(tmp_path, observation_id="current_front", pair=(front, front), include_wrist=False)
    client = mock.Mock()
    client.infer_json.return_value = ({"point_xy": [56, 70], "color_hint": "green"}, "", 1, 1)
    repair = ev._grasp_request(client, {"current_observation": current}, "pixel",
                               time.monotonic() + 30, mock.Mock(), run_dir=tmp_path)

    def commit(output):
        ev._validate_next_grounding(memory, contracts, output, (256, 256), "pixel", repair=repair)
        memory.commit_followup(output)

    pickup["grounding"] = {"status": "ambiguous", "image_ref": "current_front", "targets": {}}
    run(pickup, fingers=[0, 0], commit=commit)
    client.infer_json.assert_called_once()
    assert client.infer_json.call_args.kwargs["images"] == [str(tmp_path / "current_front_overall.png")]
    assert memory.current_execution()["grounding"]["targets"]["object"]["point_xy"] == [56, 70]


def test_planner_can_switch_target_after_empty_grasp(pickup_followup):
    run, memory, attempts, pickup = pickup_followup
    other = dict(pickup, next_subgoal_id="NEW", next_subgoal="pick up the second green cube",
                 arguments={"ordinal": "second", "color": "green"})
    result = run(other, fingers=[0, 0])
    assert result["verification"]["output"]["failure_id"] == "empty_grasp"
    assert memory.current_execution()["arguments"] == other["arguments"]
    assert memory.load_state()["recent_failures"][-1]["subgoal"] == pickup["next_subgoal"]
    assert [a["phase"] for a in attempts] == ["followup_planning"]


def test_planner_can_stop_after_failed_transfer_without_quota_override(split_followup):
    run, memory, attempts, plan = split_followup
    stop = dict(plan, next_subgoal_id="STOP", next_subgoal_key="STOP", next_subgoal="STOP")
    result = run(stop, pre_release=[0, 0])
    assert result["verification"]["output"]["failure_id"] == "empty_transfer"
    assert result["recent_failures"] == []
    assert memory.current_execution() is None
    assert len(attempts) == 1


def test_invalid_replies_do_not_record_phantom_failures(pickup_followup):
    run, memory, attempts, pickup = pickup_followup
    before = memory.load_state()
    invalid = dict(pickup, status="completed")
    with pytest.raises(ValueError, match="Omit description"):
        run(invalid, invalid, fingers=[0, 0])
    assert len(attempts) == 2
    assert memory.load_state() == before


@pytest.mark.parametrize("fingers,closed", [
    ([.018, .018], False), ([0, .018], False), ([.04, .04], False),
    (None, None), ([0], None), ([float("nan"), 0], None),
])
def test_only_confirmed_closure_overrides_pickup(pickup_followup, fingers, closed):
    run, memory, attempts, _ = pickup_followup
    verdict = dict(description="Cube lifted.", status="completed", failure_id=None)
    put = dict(next_subgoal_id="sg-0001", next_subgoal_key="put_into_bin", next_subgoal="put it into the bin", arguments={},
               grounding={"status": "not_required", "image_ref": None, "targets": {}})
    result = run(verdict, put, fingers=fingers)
    assert [a["phase"] for a in attempts] == ["verification", "followup_planning"]
    check = result["verification"]
    assert check["source"] == "vlm" and check["gripper_gate"]["fully_closed"] is closed
    assert check["output"] == verdict and check["attempts"] == 1
    assert memory.current_execution()["action_name"] == "solve_put_into_bin"
    json.dumps(check, allow_nan=False)


def test_bin_release_advances_without_visual_verification(split_followup):
    run, memory, attempts, plan = split_followup
    result = run(plan, fingers=[0, 0], pre_release=[.017, .018])
    assert [a["phase"] for a in attempts] == ["followup_planning"]
    check = result["verification"]
    assert check["source"] == "gripper_gate" and check["raw_response"] is None
    assert check["attempts"] == check["vlm_latency_ms"] == check["request_to_json_ms"] == 0
    assert check["gripper_gate"]["finger_positions_m"] == pytest.approx([.017, .018])
    assert check["gripper_gate"]["sample_phase"] == "before_release"
    assert check["output"]["status"] == "completed" and check["output"]["failure_id"] is None
    assert attempts[0]["gate_verdict"] == check["output"]
    assert not any(result["view_counts"].values())
    assert result["recent_failures"] == []
    assert memory.load_state()["progress"]["completed_subgoal_ids"] == ["sg-0001"]
    assert memory.current_execution()["action_name"] == "solve_button"


@pytest.mark.parametrize("reading", [None, [], [.02], [float("nan"), .02], [-.1, .02], [.1, .1]])
def test_bin_release_invalid_sample_never_uses_final_frame_or_counts(split_followup, reading):
    run, memory, attempts, plan = split_followup
    before = memory.load_state()
    with pytest.raises(RuntimeError, match="pre-release finger positions"):
        run(plan, fingers=[.04, .04], pre_release=reading)
    assert not attempts and memory.load_state() == before


def test_recovery_rejects_another_empty_release_before_commit(split_followup):
    run, memory, attempts, plan = split_followup
    release = dict(plan, next_subgoal_id="sg-0001", next_subgoal_key="put_into_bin", next_subgoal="put it into the bin")
    pickup = dict(next_subgoal_id="NEW", next_subgoal_key="pickup_cube", next_subgoal="pick up the first green cube",
                  arguments={"ordinal": "first", "color": "green"},
                  grounding={"status": "ok", "image_ref": "current_front",
                             "targets": {"object": {"point_xy": [120, 115], "color_hint": "green"}}})
    result = run(release, pickup, fingers=[.04, .04], pre_release=[0, .002])
    assert [a["phase"] for a in attempts] == ["followup_planning", "followup_planning"]
    assert "Restore the grasp" in attempts[0]["validation_error"]
    assert "RECOVER" not in attempts[0]["messages"][1]["content"]
    assert "Example only. Choose the next action" not in attempts[0]["messages"][0]["content"]
    assert result["verification"]["attempts"] == 0
    assert result["output"]["failure_id"] == "empty_transfer"
    assert result["recent_failures"] == []
    assert len(memory.load_state()["recent_failures"]) == 1
    assert attempts[0]["messages"][1]["content"].count("empty_transfer") == 1
    assert attempts[1]["messages"][1]["content"].count("empty_transfer") == 1
    assert memory.current_execution()["arguments"]["color"] == "green"
    assert not memory.load_state()["progress"]["completed_subgoal_ids"]


@pytest.mark.parametrize("split_followup", ["visual_release"], indirect=True)
def test_split_recheck_then_recover_and_plan_retry(split_followup):
    run, memory, attempts, _ = split_followup
    uncertain = dict(description="Occluded.", status="in_progress", failure_id=None)
    failed = dict(description="Empty throughout.", status="failed", failure_id="empty_transfer")
    recover = dict(next_subgoal_id="NEW", next_subgoal_key="pickup_cube", next_subgoal="pick up the first red cube",
                   arguments={"ordinal": "first", "color": "red"},
                   grounding={"status": "ok", "image_ref": "current_front",
                              "targets": {"object": {"point_xy": [120, 115], "color_hint": "red"}}})
    result = run(uncertain, failed, dict(recover, status="completed"), recover)
    assert [a["phase"] for a in attempts] == ["verification"] * 2 + ["followup_planning"] * 2
    assert attempts[0]["images"] == attempts[1]["images"]
    assert "Non-repeatable release" in attempts[0]["validation_error"]
    assert "Omit description" in attempts[2]["validation_error"]
    assert result["verification"]["attempts"] == result["planning"]["attempts"] == 2
    assert result["vlm_latency_ms"] == 80
    assert result["output"]["failure_id"] == "empty_transfer"
    assert memory.current_execution()["subgoal_key"] == "pickup_cube"
    state = memory.load_state()
    assert state["last_verification"]["status"] == "failed"
    assert [f["description"] for f in state["recent_failures"]] == [failed["description"]]
    assert not state["progress"]["completed_subgoal_ids"]


@pytest.mark.parametrize("stage", ["verification", "planning"])
@pytest.mark.parametrize("split_followup", ["visual_release"], indirect=True)
def test_split_failed_stage_never_commits_partial_state(split_followup, stage):
    run, memory, attempts, plan = split_followup
    before = memory.load_state()
    verdict = dict(description="Released.", status="completed", failure_id=None)
    bad = dict(verdict, **plan)
    with pytest.raises(ValueError):
        run(*([verdict] if stage == "planning" else []), bad, bad)
    assert memory.load_state() == before
    assert len(attempts) == (3 if stage == "planning" else 2)
    if stage == "verification":
        assert all(a["phase"] == "verification" for a in attempts)


@pytest.mark.parametrize("split_followup", ["task_goal_plus_keyframes_single_reference.json"], indirect=True)
def test_in_progress_keeps_capture_evidence_separate_from_verdict(split_followup):
    run, memory, attempts, plan = split_followup
    verdict = dict(description="Withdrawal not visible.", status="in_progress", failure_id=None)
    captured = "The white disk marks a red cube at the left."
    update = dict(verdict, keyframe_save="recent_0_front", keyframe_description=captured)
    with mock.patch.object(memory, "save_keyframe_selection", wraps=memory.save_keyframe_selection) as save:
        result = run(update, dict(plan, keyframe_save="current_front"), plan)
    save.assert_called_once()
    assert "Omit all keyframe fields" in attempts[1]["validation_error"]
    assert len(attempts) == 3 and result["verification"]["attempts"] == 1
    assert len(attempts[0]["images"]) == 5
    for attempt in attempts[1:]:
        assert attempt["images"] == attempts[0]["images"][-2:-1]
        assert captured in attempt["messages"][1]["content"]
    assert memory.current_execution()["attempt"] == 2
    assert memory.load_state()["last_verification"]["description"] == verdict["description"]
    assert result["verification"]["output"] == verdict
    assert result["planning"]["output"] == plan
    assert result["output"]["keyframe_save"] == "recent_0_front"
    saved = memory.load_state()["persistent_facts"]["keyframes"]["highlight_reveal"]
    assert saved["description"] == captured and saved["image_path"].endswith("recent_0_front_overall.png")
    assert not (memory.episode_dir / "task_events.jsonl").exists()

    attempts.clear()
    run(verdict, plan)
    assert [len(a["images"]) for a in attempts] == [5, 1]
    for attempt in attempts:
        assert captured in attempt["messages"][1]["content"]
        assert "keyframe_save" not in attempt["messages"][0]["content"]


@pytest.mark.parametrize("split_followup", ["task_goal_plus_keyframes_single_reference.json"], indirect=True)
def test_text_capture_validation_retries_only_verifier(split_followup):
    run, memory, attempts, plan = split_followup
    verdict = dict(description="Waiting for withdrawal.", status="in_progress", failure_id=None)
    bad = dict(verdict, keyframe_save="invented", keyframe_description="Untrusted fact")
    result = run(bad, dict(verdict, keyframe_save=None, keyframe_description=None), plan)
    assert "supplied overall ID" in attempts[0]["validation_error"]
    assert result["environment_update"] is None
    assert "Untrusted fact" not in attempts[-1]["messages"][1]["content"]
    assert not memory.load_state()["persistent_facts"]


def test_planner_retries_use_the_same_post_verdict_memory_and_commit_once(split_followup):
    run, memory, attempts, plan = split_followup
    valid = {"next_subgoal_id": "sg-0002", "grounding": plan["grounding"]}
    result = run(dict(valid, next_subgoal_id="sg-0001"), valid, pre_release=[.017, .018])
    assert len(attempts) == 2 and "closed" in attempts[0]["validation_error"]
    for attempt in attempts:
        text = attempt["messages"][1]["content"]
        preview = json.JSONDecoder().raw_decode(text.split("Task memory after this attempt\n")[1])[0]
        assert preview == result["task_memory"]
        assert preview["last_executed_id"] == "sg-0001"
        assert preview["completed_order"] == ["sg-0001"]
        assert [s["status"] for s in preview["subgoal_sequence"]] == ["completed", "pending"]
    assert set(result["planning"]["output"]) == {"next_subgoal_id", "grounding"}
    assert result["output"]["next_subgoal"] == attempts[-1]["output"]["next_subgoal"] == "press the button"
    assert memory.load_state()["progress"]["completed_subgoal_ids"] == ["sg-0001"]
    assert memory.current_execution()["instance_id"] == "sg-0002"


def test_reset_text_capture_needs_one_request(evaluator, tmp_path, monkeypatch):
    ev = evaluator
    config = json.loads((EXAMPLES / "task_goal_plus_keyframes_single_reference.json").read_text())
    monkeypatch.setattr(sys, "argv", _args(tmp_path, "reset"))
    args = ev.parse_args()
    args.max_decisions = 0  # Exercise real reset, first plan, evidence export and log writes only.
    runtime = mock.MagicMock()
    frame = np.zeros((256, 256, 3), np.uint8)
    runtime.reset.return_value = ({"front_rgb_list": [frame], "wrist_rgb_list": [frame]}, {"task_goal": "Pick."})
    runtime.env.unwrapped.evaluate.return_value = {}
    monkeypatch.setattr(ev, "OraclePlusPlannerRuntime", mock.Mock(return_value=runtime))
    monkeypatch.setattr(ev, "_make_env_with_grounding_camera", mock.Mock())
    monkeypatch.setattr(ev, "build_action_registry", lambda: {s["action_name"] for s in config["subgoals"]})
    monkeypatch.setattr(ev, "GroundingPipeline", mock.Mock())
    monkeypatch.setattr(ev, "F2GClient", mock.Mock())
    monkeypatch.setattr(ev, "RolloutRecorder", mock.Mock(return_value=mock.Mock(
        frame_count=0, fps=30, has_frames=False, stream_error=None,
    )))
    press = dict(subgoal_key="press_button", subgoal="press the button", arguments={})
    caption = "The white disk marks the green cube left of the button."
    reply = dict(subgoal_sequence=[press], next_subgoal_key="press_button", next_subgoal="press the button",
                 arguments={}, grounding={"status": "not_required", "image_ref": None, "targets": {}},
                 keyframe_save="current_front", keyframe_description=caption)
    client = mock.Mock(max_tokens=1024)
    client.infer_json.return_value = (reply, json.dumps(reply), 20, 25)
    record = ev.run_episode(
        task="PickHighlight", episode_id=0, repeat_id=1, args=args, task_config=config,
        verification=ev.followup_verification_parameters(config["verification"]), client=client, run_dir=tmp_path,
    )
    assert record["termination_reason"] == "planner_decision_limit", record.get("traceback")
    client.infer_json.assert_called_once()
    source = Path(record["artifacts"]["information_sources_dir"]) / "keyframes.json"
    saved = json.loads(source.read_text())["persistent_facts"]["keyframes"]["highlight_reveal"]
    assert saved["description"] == caption and Path(saved["image_path"]).is_file()
    assert record["decisions"][0]["environment_update"]["description"] == caption


@pytest.mark.parametrize("split_followup", ["task_goal_plus_keyframes.json"], indirect=True)
def test_text_sequence_retains_identity_and_closes_at_first_settled_view(split_followup):
    run, memory, attempts, plan = split_followup
    initial = "Red at the left, blue at the right."
    memory.save_keyframe_selection(keyframe_save="initial", observation_paths={"initial": "/evidence/reset.png"},
                                   description=initial)
    verdict = dict(description="Waiting for withdrawal.", status="in_progress", failure_id=None)
    motion = "The cover from the left is moving behind the right cover."
    event = dict(verdict, keyframe_save="recent_0_front", keyframe_description=motion, keyframe_stop_reached=False)
    run(event, plan)
    assert run(event, plan)["environment_update"] is None
    final = "Swap settled. Red is under the right cover, blue under the left."
    run(dict(event, keyframe_save="current_front", keyframe_description=final, keyframe_stop_reached=True), plan)
    run(verdict, plan)
    saved = memory.load_state()["persistent_facts"]["keyframes"]["container_swap_sequence"]
    assert [s["description"] for s in saved] == [motion, final]
    assert saved[-1]["stop_reached"] is True
    assert "keyframe_save" not in attempts[-2]["messages"][0]["content"]
    for attempt in attempts[-4:]:
        text = attempt["messages"][1]["content"]
        assert initial in text and motion in text and "/evidence/reset.png" not in text
        if attempt["phase"] == "followup_planning":
            assert text.index(initial) < text.index(motion) < text.index(final)
            assert "stop_when" not in text and len(attempt["images"]) == 1
            assert '"stop_reached": true' in text


@pytest.mark.parametrize("split_followup", ["task_goal_plus_keyframes_single_reference.json"], indirect=True)
def test_pending_text_capture_cannot_override_empty_grasp(split_followup):
    run, memory, attempts, _ = split_followup
    pickup = dict(next_subgoal_id="NEW", next_subgoal_key="pickup_highlighted_cube",
                  next_subgoal="pick up the first highlighted cube described as the red cube",
                  arguments={"ordinal": "first", "identity": "the red cube"},
                  grounding={"status": "ok", "image_ref": "current_front",
                             "targets": {"object": {"point_xy": [120, 115], "color_hint": "red"}}})
    run(dict(description="Press visible.", status="completed", failure_id=None,
             keyframe_save=None, keyframe_description=None), pickup)
    attempts.clear()
    pickup["next_subgoal_id"] = memory.current_execution()["instance_id"]
    update = dict(keyframe_save="current_front", keyframe_description="White disk under red cube.")
    result = run(update, pickup, fingers=[0, 0])
    assert result["verification"]["source"] == "gripper_gate"
    assert result["verification"]["output"]["failure_id"] == "empty_grasp"
    assert "Return only the keyframe fields" in attempts[0]["messages"][0]["content"]
    assert update["keyframe_description"] in attempts[1]["messages"][1]["content"]
    attempts.clear()
    run(pickup, fingers=[0, 0])
    assert [a["phase"] for a in attempts] == ["followup_planning"]
