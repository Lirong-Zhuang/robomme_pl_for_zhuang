"""Exercise the evaluator and serialized vLLM request without a simulator or GPU."""

import json
from pathlib import Path
import sys
import time
from unittest import mock

import imageio.v3 as iio
import numpy as np
import pytest

from harness.vlm_client import AgenticVLMClient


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


def _args(tmp_path, group, counts):
    return [
        "eval_agentic.py", "--vlm-port", "8000", "--vlm-model", "test", "--vlm-model-path", "test",
        "--pre-eval-gpu-snapshot", str(tmp_path / "gpu.json"), "--save-dir", str(tmp_path),
        "--run-name", group, "--num-episodes", "1", "--view-sweep", "test",
        "--k-overall", str(counts[0]), "--k-wrist", str(counts[1]),
        "--init-overall", str(counts[2]), "--init-wrist", str(counts[3]),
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
    ev.F2GClient.return_value.health.return_value = {}
    episode = mock.Mock(return_value={"task": "BinFill", "status": "success", "repeat_id": 1, "episode_id": 0})
    monkeypatch.setattr(ev, "run_episode", episode)
    monkeypatch.delenv("VIEW_PLAN", raising=False)
    return base, init, episode


def test_sweep_keeps_episode_errors_and_retries_only_those_on_resume(evaluator, tmp_path, monkeypatch, mock_run):
    _, _, episode = mock_run
    args = _args(tmp_path, "0", (3, 3, 1, 1))
    args[args.index("--num-episodes") + 1] = "2"
    monkeypatch.setattr(sys, "argv", args)
    success = episode.return_value
    episode.side_effect = [
        {**success, "status": "error", "error": "invalid release"},
        {**success, "episode_id": 1},
        success,
    ]
    evaluator.main()
    summary = tmp_path / "test/0/summary.json"
    result = json.loads(summary.read_text())
    assert result["status_counts"] == {"error": 1, "success": 1}
    assert result["success_rate"] == 0.5

    evaluator.main()
    assert [call.kwargs["episode_id"] for call in episode.call_args_list] == [0, 1, 0]
    assert json.loads(summary.read_text())["status_counts"] == {"success": 2}


def test_sweep_init_failure_still_stops(evaluator, tmp_path, monkeypatch, mock_run):
    _, init, episode = mock_run
    init.side_effect = ValueError("invalid task config")
    monkeypatch.setattr(sys, "argv", _args(tmp_path, "0", (3, 3, 1, 1)))
    with pytest.raises(SystemExit) as exc:
        evaluator.main()
    assert exc.value.code == 1
    episode.assert_not_called()


def test_standalone_episode_error_still_fails(evaluator, tmp_path, monkeypatch, mock_run):
    _, _, episode = mock_run
    episode.return_value["status"] = "error"
    args = _args(tmp_path, "single", (3, 3, 1, 1))
    monkeypatch.setattr(sys, "argv", args[:args.index("--view-sweep")])
    with pytest.raises(SystemExit) as exc:
        evaluator.main()
    assert exc.value.code == 1


@pytest.mark.parametrize("explicit", [False, True])
def test_sweep_reuses_one_plan_and_saves_effective_configs(evaluator, tmp_path, monkeypatch, mock_run, explicit):
    ev = evaluator
    base, init, episode = mock_run
    root = tmp_path / "test"
    flags = ["--explicit-init-roles"] if explicit else []
    monkeypatch.setenv("VIEW_PLAN", "a0 2 2 1 1\na1 2 0 1 1\na2 0 2 1 1\n")
    for group, counts in [("A0", (2, 2, 1, 1)), ("a1", (2, 0, 1, 1)), ("a2", (0, 2, 1, 1))]:
        monkeypatch.setattr(sys, "argv", _args(tmp_path, group, counts) + flags)
        ev.main()
        plan = json.loads((root / "experiment_config.json").read_text(encoding="utf-8"))
        assert plan["groups"] == {
            "a0": {"k_overall": 2, "k_wrist": 2, "init_overall": 1, "init_wrist": 1},
            "a1": {"k_overall": 2, "k_wrist": 0, "init_overall": 1, "init_wrist": 1},
            "a2": {"k_overall": 0, "k_wrist": 2, "init_overall": 1, "init_wrist": 1},
        }
        monkeypatch.delenv("VIEW_PLAN", raising=False)
        stored = json.loads((root / group.lower() / "task_configs/BinFill.json").read_text(encoding="utf-8"))
        assert stored == episode.call_args.kwargs["task_config"]
        assert plan["explicit_init_roles"] is explicit
        assert stored["vlm_prompts"]["first_planning"] == base["vlm_prompts"]["first_planning"]
        if explicit:
            assert "Initial wrist view" in stored["vlm_prompts"]["followup_planning"]["system_prompt"]
        else:
            assert stored["vlm_prompts"] == base["vlm_prompts"]
        params = stored["verification"]
        assert tuple(params[key] for key in ("k_overall", "k_wrist", "init_overall", "init_wrist")) == counts
        assert params["k"] == max(counts[:2])
        assert params["k_includes_current"] is plan["k_includes_current"] is True
        assert params["separate_grasp_grounding"] == (counts[0] == 0)
    assert init.call_count == 1
    assert init.call_args.kwargs["explicit_init_roles"] is explicit
    assert {p.name for p in root.iterdir() if p.is_dir()} == {"a0", "a1", "a2"}
    assert json.loads((root / "base_BinFill.json").read_text(encoding="utf-8")) == base
    ev.main()
    assert episode.call_count == 3  # matching resume skips completed episodes
    opposite = [] if explicit else ["--explicit-init-roles"]
    monkeypatch.setattr(sys, "argv", _args(tmp_path, "a1", (2, 0, 1, 1)) + opposite)
    with pytest.raises(RuntimeError, match="experiment_config.json"):
        ev.main()
    monkeypatch.setattr(sys, "argv", _args(tmp_path, "a1", (1, 3, 0, 1)) + flags)
    with pytest.raises(RuntimeError, match="resume configuration"):
        ev.main()
    plan.pop("k_includes_current")
    ev._write_json(root / "experiment_config.json", plan)
    monkeypatch.setattr(sys, "argv", _args(tmp_path, "a1", (2, 0, 1, 1)) + flags)
    monkeypatch.setattr(sys, "argv", _args(tmp_path, "a0", (2, 2, 1, 1)))
    with pytest.raises(RuntimeError, match="experiment_config.json"):
        ev.main()


def test_init_role_exemplar_is_selected_and_specialized(evaluator, tmp_path):
    ev = evaluator
    requested = []

    def infer(messages, validate):
        if not requested:
            requested.append("task_goal_only")
            validate({"read_example": {"ids": requested}}, 1)
        else:
            result = messages[-1]["content"].split("\n", 1)[1].split("\n\n", 1)[0]
            validate(json.loads(result)["task_goal_only"], 1)

    base = ev.run_init_planning(
        task_name="BinFill", output_path=tmp_path / "base.json", use_examples=True,
        example_mode="on_demand", explicit_init_roles=True, verification_k=3,
        verification_interval=16, infer_round=infer,
    )
    expected = _base_config(ev)
    expected["vlm_prompts"]["followup_planning"]["system_prompt"] += "\n\n" + ev._init_observation_roles(
        {"init_overall": 1, "init_wrist": 1}
    )
    assert base == expected
    single = ev._sweep_task_config(base, {
        "explicit_init_roles": True, "verification": {"init_overall": 1, "init_wrist": 0},
    })
    prompt = single["vlm_prompts"]["followup_planning"]["system_prompt"]
    assert prompt.count("Initial overall view:") == 1
    assert "Initial wrist view:" not in prompt
    assert base == expected


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("counts,steps,expected", [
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
def test_camera_pixels_in_http_request(evaluator, tmp_path, monkeypatch, counts, steps, expected, explicit):
    ev = evaluator
    monkeypatch.setattr(sys, "argv", _args(tmp_path, "case", counts))
    config = _base_config(ev)
    params = ev._sweep_verification(ev.parse_args())
    config = ev._sweep_task_config(config, {"verification": params, "explicit_init_roles": explicit})

    def pair(step):
        return tuple(np.full((4, 4, 3), step + offset, np.uint8) for offset in (0, 100))

    catalog = json.loads(ev.ACTION_CATALOG_PATH.read_text(encoding="utf-8"))
    ev.validate_task_config(config, catalog, task_name="BinFill")
    samples = list(ev.deque((pair(t) for t in range(16, steps + 1, 16)), maxlen=params["k"]))
    start, recent, final = ev._save_sweep_observations(tmp_path, params, pair(0), samples, pair(steps), steps)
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
    messages, images = ev._build_planner_messages(
        config, run_dir=tmp_path, prompt_name="followup_planning", inputs=inputs,
        point_coordinate_space="pixel", contracts=ev.GroundingContractRegistry.from_catalog(ev.ACTION_CATALOG_PATH),
        resolver=memory.resolver,
    )
    actual = ev._check_sweep_images(images, inputs, steps)
    assert ("A separate call will locate" in messages[0]["content"]) == (counts[0] == 0)
    assert sum(actual[f"{kind}_{view}"] for view in ("overall", "wrist") for kind in ("init", "k")) == len(expected)
    for view, k in zip(("overall", "wrist"), counts[:2]):
        assert actual[f"k_{view}"] == min(k, (steps - 1) // 16 + 1)
        assert actual[f"sliding_{view}"] == actual[f"k_{view}"] - actual[f"current_{view}"]
    if images:
        with pytest.raises(RuntimeError, match="attachment mismatch"):
            ev._check_sweep_images(images[:-1], inputs, steps)
    with mock.patch("harness.vlm_client.urllib.request.urlopen") as send:
        response = send.return_value.__enter__.return_value
        response.read.return_value = b'{"data":[{"id":"test"}]}'
        client = AgenticVLMClient("localhost", 8000, model_name="test", model_path="test", max_tokens=1024)
        response.read.return_value = b'{"choices":[{"message":{"content":"{}"}}]}'
        client.infer_json(messages=messages, images=images, planning_phase="in_task_planning")
        payload = json.loads(send.call_args.args[0].data)
    system = payload["messages"][0]["content"]
    assert ("Initial overall view:" in system) == (explicit and bool(counts[2]))
    assert ("Initial wrist view:" in system) == (explicit and bool(counts[3]))
    assert ("No pre-action image is supplied" in system) == (explicit and not any(counts[2:]))
    parts = payload["messages"][-1]["content"]
    if not expected:
        assert isinstance(parts, str) and "<image>" not in parts
        assert images == []
        return
    urls = [part["image_url"]["url"] for part in parts if part["type"] == "image_url"]
    assert urls == [Path(path).as_uri() for path in images]
    assert [int(iio.imread(path)[0, 0, 0]) for path in images] == expected


def test_separate_grounding_only_for_grasps(evaluator, tmp_path):
    ev = evaluator
    contracts = ev.GroundingContractRegistry.from_catalog(ev.ACTION_CATALOG_PATH)
    config = _base_config(ev)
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
            client, {"task_goal": "Fill the bin"}, "pixel", time.monotonic() + 30, calls.append,
            run_dir=tmp_path, separate_front=front,
        )
        for key, text in [("press_button", "press the button"), ("STOP", "STOP")]:
            output = {"next_subgoal_key": key, "next_subgoal": text, "arguments": {}}
            ev._validate_next_grounding(memory, contracts, output, (256, 256), "pixel", separate_grasp=request)
            assert output["grounding"]["status"] == "not_required"
        assert not calls and not (tmp_path / "grasp_grounding").exists()
        pickup = {
            "next_subgoal_key": "pickup_cube", "next_subgoal": "pick up the first red cube",
            "arguments": {"ordinal": "first", "color": "red"},
            "grounding": {"status": "ok", "image_ref": "current_front",
                          "targets": {"object": {"point_xy": [1, 2], "color_hint": "red"}}},
        }
        ev._validate_next_grounding(memory, contracts, pickup, (256, 256), "pixel", separate_grasp=request)
        assert pickup["grounding"]["targets"]["object"]["point_xy"] == [72, 83]
        assert len(calls) == 1 and calls[0]["phase"] == "grasp_grounding"
        assert send.call_count == 2  # model discovery and one grounding request
        payload = json.loads(send.call_args.args[0].data)
        urls = [p["image_url"]["url"] for p in payload["messages"][-1]["content"] if p["type"] == "image_url"]
        path = tmp_path / "grasp_grounding/current_front_overall.png"
        assert urls == [path.as_uri()]
        np.testing.assert_array_equal(iio.imread(path), final[0])
