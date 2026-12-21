from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from harness.grounding_prompt import render_followup_output
from harness.grounding_prompt import render_grounding_prompt
from harness.grounding_prompt import render_subgoal_arguments
from harness.init_planning import build_init_planning_messages
from harness.init_planning import prepare_generated_task_config
from harness.init_planning import run_init_planning
from harness.init_planning import validate_task_config
from harness.prompts import build_task_init_messages
from harness.prompts.init_prompt import DIRECT_INIT_PROMPT_VERSION
from harness.task_memory import SubgoalResolver
from harness.task_memory import TaskMemory


class DirectInitPlanningPromptTests(unittest.TestCase):
    def test_missing_grounding_heading_is_rendered_from_catalog_at_runtime(self) -> None:
        resources = Path(__file__).resolve().parents[1] / "resources"
        catalog = json.loads((resources / "action_candidates" / "action_catalog.json").read_text())
        config = json.loads((resources / "task_config_examples" / "task_goal_only.json").read_text())
        contracts = {action["name"]: action["perception"] for action in catalog["actions"]}
        for phase in ("first_planning", "followup_planning"):
            prompt = config["vlm_prompts"][phase]
            before, _, grounding = prompt["system_prompt"].partition("\n\nVLM grounding\n")
            _, _, output = grounding.partition("\n\nOutput\n")
            prompt["system_prompt"] = f"{before}\n\nOutput\n{output}"

        validated = prepare_generated_task_config(config, catalog, task_name="BinFill")
        for phase in ("first_planning", "followup_planning"):
            prompt = validated["vlm_prompts"][phase]
            with self.subTest(phase=phase):
                original = prompt["system_prompt"]
                self.assertNotIn("VLM grounding", original)
                rendered = render_grounding_prompt(
                    original, validated["subgoals"], contracts.__getitem__, "normalized_1000"
                )
                self.assertEqual(rendered.count("\nVLM grounding\n"), 1)
                self.assertIn("pickup_cube: object:", rendered)
                self.assertIn("normalized to 0–1000 on current_front", rendered)
                self.assertIn("not_required", rendered)
                self.assertLess(rendered.index("\nVLM grounding\n"), rendered.index("\nOutput\n"))

        config["vlm_prompts"]["first_planning"]["system_prompt"] = config["vlm_prompts"]["first_planning"][
            "system_prompt"
        ].replace("solve_pickup", "unknown_action")
        with self.assertRaisesRegex(ValueError, "action mappings are inconsistent"):
            prepare_generated_task_config(config, catalog, task_name="BinFill")

    def test_compact_init_can_omit_all_user_templates(self) -> None:
        resources = Path(__file__).resolve().parents[1] / "resources"
        catalog = json.loads((resources / "action_candidates" / "action_catalog.json").read_text())
        config = json.loads((resources / "task_config_examples" / "task_goal_plus_keyframes.json").read_text())
        for section in config["vlm_prompts"].values():
            del section["user_prompt_template"]
        restored = prepare_generated_task_config(config, catalog, task_name="ButtonUnmaskSwap")
        first = restored["vlm_prompts"]["first_planning"]["user_prompt_template"]
        followup = restored["vlm_prompts"]["followup_planning"]["user_prompt_template"]
        self.assertIn("next_subgoal_key, next_subgoal, arguments, and grounding", first)
        self.assertIn("{task_memory}", followup)
        self.assertIn("{verification_result}", followup)
        self.assertIn("{planning_policy}", followup)
        self.assertIn("{planning_policy}", first)
        self.assertNotIn("{task_state}", followup)
        for key in ("plan_progress", "expected_successor", "planning_mode"):
            self.assertNotIn(key, followup)
        self.assertEqual(set(restored["vlm_prompts"]), {"first_planning", "followup_planning"})
        self.assertNotIn("{acceptance_criteria}", followup)
        self.assertIn("plus keyframe_save and keyframe_description", first)
        self.assertIn("{keyframe_policy}", first)
        self.assertNotIn("keyframe_save", followup)
        self.assertNotIn("{keyframe_policy}", followup)

    def test_init_cannot_replace_verifier_or_reintroduce_release_checks(self) -> None:
        resources = Path(__file__).resolve().parents[1] / "resources"
        catalog = json.loads((resources / "action_candidates" / "action_catalog.json").read_text())
        config = json.loads((resources / "task_config_examples" / "task_goal_only.json").read_text())
        config["vlm_prompts"]["verification"] = {"system_prompt": "Check release and disappearance."}
        with self.assertRaisesRegex(ValueError, "harness builds the verifier"):
            prepare_generated_task_config(config, catalog, task_name="BinFill")
        del config["vlm_prompts"]["verification"]
        put = next(s for s in config["subgoals"] if s["action_name"] == "solve_put_into_bin")
        put["acceptance"]["success_conditions"] = ["The final gripper is visibly empty."]
        with self.assertRaisesRegex(ValueError, "acceptance arrays empty"):
            prepare_generated_task_config(config, catalog, task_name="BinFill")

    def test_followup_preserves_verdict_and_does_not_preselect_an_action(self) -> None:
        rendered = render_followup_output(uses_keyframes=False)
        self.assertIn("Use the supplied verification_result as final", rendered)
        self.assertIn('Use "ok", "ambiguous", and "not_required" only in grounding.status', rendered)
        self.assertIn("recent_failures", rendered)
        self.assertNotIn("put_into_bin", rendered)
        self.assertNotIn("keyframe_save", rendered)
        self.assertIn("keyframe_save", render_followup_output(uses_keyframes=True))

    def test_runtime_replaces_old_points_and_only_lists_grasp_keys(self) -> None:
        resources = Path(__file__).resolve().parents[1] / "resources"
        catalog = json.loads((resources / "action_candidates" / "action_catalog.json").read_text())
        contracts = {action["name"]: action["perception"] for action in catalog["actions"]}
        subgoals = [
            {"subgoal_key": "hold_end", "action_name": "grasp_and_lift_peg_side"},
            {"subgoal_key": "insert", "action_name": "insert_peg"},
        ]
        old = "Verify and advance.\n\nVLM grounding\nUse 256 pixels for insert.\n\nOutput\nReturn JSON only."
        rendered = render_grounding_prompt(old, subgoals, contracts.__getitem__, "normalized_1000")
        self.assertIn("hold_end: peg:", rendered)
        self.assertIn("black/white", rendered)
        self.assertIn("not_required", rendered)
        self.assertIn("0–1000", rendered)
        self.assertIn("Return JSON only.", rendered)
        self.assertNotIn("256", rendered)
        self.assertNotIn("insert", rendered)

    def test_runtime_omits_coordinate_instructions_for_path_only_task(self) -> None:
        rendered = render_grounding_prompt(
            "VLM grounding\nOld grid rule.\n\nOutput\nReturn JSON only.",
            [{"subgoal_key": "route", "action_name": "solve_swingonto_with_direction"}],
            lambda _: {"mode": "none", "targets": []},
            "pixel",
        )
        self.assertIn("For every key", rendered)
        self.assertNotIn("point_xy", rendered)
        self.assertNotIn("Old grid rule", rendered)

    def test_runtime_lists_argument_names_in_both_planning_phases(self) -> None:
        resources = Path(__file__).resolve().parents[1] / "resources"
        path = resources / "task_config_examples" / "task_goal_plus_video_subgoal_list.json"
        config = json.loads(path.read_text())
        resolver = SubgoalResolver(config, {item["action_name"] for item in config["subgoals"]})

        for first_plan in (True, False):
            prompt = render_subgoal_arguments(resolver, first_plan=first_plan)
            self.assertIn('- pickup_cube: ["grasp_reference"]', prompt)
            self.assertIn('- pickup_peg: ["grasp_reference"]', prompt)
            self.assertIn("- place_cube_on_target: []", prompt)

    def test_cycle_ordinals_apply_to_each_step_and_leave_one_time_steps_unchanged(self) -> None:
        messages, _ = build_init_planning_messages(task_name="SwingXtimes", output_path=Path("unused.json"))
        self.assertIn("for the {ordinal} time", messages[0]["content"])
        self.assertIn("All steps in a cycle share the same ordinal", messages[0]["content"])
        config = {"schema_version": "task_config.v2", "subgoals": [
            {"subgoal_key": f"move_{side}", "action_name": "solve_swingonto_whenhold",
             "template": f"move to the {side} target for the {{ordinal}} time",
             "acceptance": {"success_conditions": [], "failure_cases": []}}
            for side in ("right", "left")
        ]}
        config["subgoals"].append({
            "subgoal_key": "release", "action_name": "solve_putdown", "template": "put down the cube",
            "acceptance": {"success_conditions": [], "failure_cases": []},
        })
        resolver = SubgoalResolver(config, {"solve_swingonto_whenhold", "solve_putdown"})
        first = render_subgoal_arguments(resolver, first_plan=True)
        for side in ("right", "left"):
            key = f"move_{side}"
            self.assertIn(f'- {key}: ["ordinal"]', first)
            for ordinal in ("first", "second", "third"):
                step = resolver.resolve_from_key(subgoal_key=key, arguments={"ordinal": ordinal})
                self.assertEqual(step.subgoal, f"move to the {side} target for the {ordinal} time")
        self.assertIn("- release: []", first)
        with self.assertRaisesRegex(ValueError, "unexpected arguments"):
            resolver.resolve_from_key(subgoal_key="release", arguments={"ordinal": "third"})

    def test_buttonunmaskswap_example_uses_fixed_button_subgoals(self) -> None:
        resources = (
            Path(__file__).resolve().parents[1] / "resources"
        )
        catalog = json.loads(
            (resources / "action_candidates" / "action_catalog.json").read_text()
        )
        config = json.loads(
            (
                resources
                / "task_config_examples"
                / "task_goal_plus_keyframes.json"
            ).read_text()
        )

        validated = validate_task_config(
            config,
            catalog,
            task_name="ButtonUnmaskSwap",
        )
        button_subgoals = [
            item
            for item in validated["subgoals"]
            if item["action_name"] == "solve_button"
        ]
        self.assertEqual(
            [item["subgoal_key"] for item in button_subgoals],
            ["press_first_button", "press_second_button"],
        )
        self.assertTrue(all("{" not in item["template"] for item in button_subgoals))

    def test_direct_prompt_has_no_tool_transport_instructions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            messages, _ = build_init_planning_messages(
                task_name="BinFill",
                output_path=Path(directory) / "BinFill.json",
                example_mode="embedded",
            )

        system = messages[0]["content"]
        user = messages[1]["content"]
        self.assertNotIn("Use the provided read tool", system)
        self.assertNotIn("call the provided write tool", system)
        self.assertNotIn("Available tools:", user)
        self.assertIn("Return the complete task_config.v2 JSON", system)
        self.assertIn("No filesystem write tool is available", system)

    def test_direct_prompt_embeds_all_required_resources(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            messages, _ = build_init_planning_messages(
                task_name="ButtonUnmask",
                output_path=Path(directory) / "ButtonUnmask.json",
                example_mode="embedded",
            )

        user = messages[1]["content"]
        self.assertEqual(user.count("<read_result path="), 5)
        self.assertIn("action_catalog.v2", user)
        self.assertIn("task_goal_only.json", user)
        self.assertIn("task_goal_plus_video_subgoal_list.json", user)
        self.assertNotIn('task_goal_plus_keyframes.json">', user)
        self.assertIn("task_goal_plus_keyframes_single_reference.json", user)
        self.assertNotIn("task_goal_plus_video_subgoal_list_and_keyframe.json", user)
        final_check = user.rsplit("</read_result>", 1)[1]
        self.assertIn("explicit later scene transition", final_check)
        self.assertIn("capture_mode=single and frame_count=1", final_check)
        self.assertIn("must be empty or contain exactly one policy", final_check)
        self.assertIn("the colored cubes are visible; the containers then return", final_check)
        self.assertIn("each of vlm_prompts.first_planning and vlm_prompts.followup_planning", final_check)
        self.assertIn("arguments.grasp_reference", messages[0]["content"])

    def test_direct_prompt_includes_multi_keyframe_example_with_source_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            messages, _ = build_init_planning_messages(
                task_name="ButtonUnmaskSwap",
                output_path=Path(directory) / "ButtonUnmaskSwap.json",
                example_mode="embedded",
            )

        user = messages[1]["content"]
        self.assertEqual(user.count("<read_result path="), 6)
        self.assertIn('task_goal_plus_keyframes.json">', user)
        self.assertIn('"some containers swap positions"', user.rsplit("</read_result>", 1)[1])

    def test_init_validation_requires_evidence_for_both_forms_of_multi_capture(self) -> None:
        resources = Path(__file__).resolve().parents[1] / "resources"
        catalog = json.loads((resources / "action_candidates" / "action_catalog.json").read_text())
        examples = resources / "task_config_examples"
        config = json.loads((examples / "task_goal_plus_keyframes.json").read_text())
        validate_task_config(
            config, catalog, task_name="ButtonUnmaskSwap", enforce_keyframe_scene_evidence=True
        )
        sequence = next(policy for policy in config["keyframes"] if policy["capture_mode"] == "sequence")
        single = next(policy for policy in config["keyframes"] if policy["capture_mode"] == "single")
        for policies in ([sequence], [single, dict(single, task_state_field="persistent_facts.keyframes.other")]):
            with self.subTest(policies=policies), self.assertRaisesRegex(ValueError, "no explicit later scene change"):
                validate_task_config(
                    dict(config, keyframes=policies), catalog,
                    task_name="ButtonUnmask", enforce_keyframe_scene_evidence=True,
                )

    def test_planner_policy_must_be_renderable(self) -> None:
        resources = Path(__file__).resolve().parents[1] / "resources"
        catalog = json.loads((resources / "action_candidates" / "action_catalog.json").read_text())
        config = json.loads((resources / "task_config_examples" / "task_goal_only.json").read_text())
        for key, value in (("ordering_rules", "rule"), ("ordering_rules", [" "]), ("stop_condition", "")):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                validate_task_config(dict(config, planning={**config["planning"], key: value}), catalog)

    def test_generated_config_can_restore_a_missing_followup_input_template(self) -> None:
        resources = Path(__file__).resolve().parents[1] / "resources"
        catalog = json.loads((resources / "action_candidates" / "action_catalog.json").read_text())
        config = json.loads((resources / "task_config_examples" / "task_goal_plus_keyframes_single_reference.json").read_text())
        original = prepare_generated_task_config(config, catalog, task_name="PickHighlight")
        self.assertEqual(original, config)
        del config["vlm_prompts"]["followup_planning"]["user_prompt_template"]

        repaired = prepare_generated_task_config(config, catalog, task_name="PickHighlight")
        template = repaired["vlm_prompts"]["followup_planning"]["user_prompt_template"]
        self.assertNotIn("{keyframe_policy}", template)
        self.assertIn("{saved_keyframe}", template)
        self.assertNotIn("{video_subgoal_list}", template)
        self.assertEqual(repaired["keyframes"], original["keyframes"])

    def test_video_list_preserves_grasp_reference_separately_from_live_grounding(self) -> None:
        resources = Path(__file__).resolve().parents[1] / "resources"
        catalog = json.loads((resources / "action_candidates" / "action_catalog.json").read_text())
        path = resources / "task_config_examples" / "task_goal_plus_video_subgoal_list.json"
        config = validate_task_config(json.loads(path.read_text()), catalog, task_name="MoveCube")
        reference = {
            "image_ref": "execution_start_overall",
            "coordinate_space": "normalized_1000",
            "targets": {"object": {"point_xy": [430, 610], "color_hint": "green"}},
        }
        pickup = {
            "subgoal_key": "pickup_cube",
            "subgoal": "pick up the cube",
            "arguments": {"grasp_reference": reference},
        }
        placement = {
            "subgoal_key": "place_cube_on_target",
            "subgoal": "place the cube onto the target",
            "arguments": {},
        }
        with tempfile.TemporaryDirectory() as directory:
            memory = TaskMemory(Path(directory), config, {item["name"] for item in catalog["actions"]})
            memory.commit_first_plan(
                task_goal="Move the cube as shown in the demonstration.",
                planner_output={
                    "subgoal_sequence": [pickup, placement],
                    "next_subgoal_key": pickup["subgoal_key"],
                    "next_subgoal": pickup["subgoal"],
                    "arguments": pickup["arguments"],
                    "grounding": {
                        "status": "ok",
                        "image_ref": "current_front",
                        "targets": {"object": {"point_xy": [110, 156], "color_hint": "green"}},
                    },
                },
            )
            inputs = memory.build_followup_inputs(
                verification_parameters=config["verification"],
                subgoal_start_observations=["start"],
                recent_observations=["recent"],
                current_observation="current",
            )
        self.assertEqual(inputs["video_subgoal_list"], [pickup, placement])

    def test_single_keyframe_reference_matches_runtime_contract(self) -> None:
        resources = Path(__file__).resolve().parents[1] / "resources"
        catalog = json.loads((resources / "action_candidates" / "action_catalog.json").read_text())
        path = resources / "task_config_examples" / "task_goal_plus_keyframes_single_reference.json"
        config = validate_task_config(json.loads(path.read_text()), catalog, task_name="PickHighlight")

        self.assertEqual(config["planning"]["information_sources"], ["task_goal", "keyframes"])
        self.assertEqual(len(config["keyframes"]), 1)
        policy = config["keyframes"][0]
        self.assertEqual(policy["capture_mode"], "single")
        self.assertEqual(policy["frame_count"], 1)
        self.assertIsNone(policy["stop_when"])
        press = next(item for item in config["subgoals"] if item["subgoal_key"] == "press_button")
        resolver = SubgoalResolver(config, {action["name"] for action in catalog["actions"]})
        resolved = resolver.resolve(subgoal_key=press["subgoal_key"], subgoal=press["template"], arguments={})
        criteria = " ".join(resolved.acceptance["success_conditions"]).casefold()
        self.assertIn("visible press cycle", criteria)
        self.assertIn("gripper withdraws", criteria)
        self.assertNotIn("highlight", criteria)
        self.assertNotIn("disk", criteria)
        followup = config["vlm_prompts"]["followup_planning"]
        self.assertNotIn("{recent_observations}", followup["user_prompt_template"])
        self.assertNotIn("keyframe_description", followup["system_prompt"])
        self.assertIn("withdrawal", " ".join(resolved.acceptance["visual_guidance"]))

    def test_direct_prompt_version_is_distinct(self) -> None:
        self.assertTrue(DIRECT_INIT_PROMPT_VERSION.endswith("_direct_json_v1"))

    def test_video_repick_example_retains_both_followup_sources(self) -> None:
        resources = Path(__file__).resolve().parents[1] / "resources"
        catalog = json.loads((resources / "action_candidates" / "action_catalog.json").read_text())
        path = resources / "task_config_examples" / "task_goal_plus_video_subgoal_list_and_keyframe.json"
        config = validate_task_config(json.loads(path.read_text()), catalog, task_name="VideoRepick")
        sequence = [
            {
                "subgoal_key": item["subgoal_key"],
                "subgoal": item["example"],
                "arguments": arguments,
            }
            for item, arguments in zip(
                config["subgoals"],
                (
                    {"identity": "the leftmost cube in the saved reference frame", "ordinal": "first"},
                    {"ordinal": "first"},
                    {},
                ),
                strict=True,
            )
        ]
        with tempfile.TemporaryDirectory() as directory:
            memory = TaskMemory(Path(directory), config, {item["name"] for item in catalog["actions"]})
            memory.commit_first_plan(
                task_goal="Pick up the demonstrated cube once, then press the stop button.",
                planner_output={
                    "subgoal_sequence": sequence,
                    "next_subgoal_key": sequence[0]["subgoal_key"],
                    "next_subgoal": sequence[0]["subgoal"],
                    "arguments": sequence[0]["arguments"],
                    "grounding": {
                        "status": "ok",
                        "image_ref": "current_front",
                        "targets": {"object": {"point_xy": [80, 120], "color_hint": "green"}},
                    },
                    "keyframe_save": "current_front",
                },
            )
            image_path = "/episode/call_0/current_front_overall.png"
            memory.save_keyframe_selection(
                keyframe_save="current_front",
                observation_paths={"current_front": image_path},
                description="Three green cubes in a row.",
            )
            inputs = memory.build_followup_inputs(
                verification_parameters=config["verification"],
                subgoal_start_observations=["start"],
                recent_observations=["recent"],
                current_observation="current",
            )
        self.assertEqual(inputs["video_subgoal_list"], sequence)
        self.assertEqual(inputs["keyframe_policy"]["capture_mode"], "single")
        self.assertEqual(inputs["saved_keyframe"]["image_path"], image_path)
        self.assertEqual(inputs["saved_keyframe"]["description"], "Three green cubes in a row.")

    def test_init_prompt_allows_complementary_structural_examples(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            direct, _ = build_init_planning_messages(
                task_name="VideoUnmask",
                output_path=Path(directory) / "VideoUnmask.json",
                example_mode="embedded",
            )
        tool = build_task_init_messages(
            task_name="VideoUnmask",
            action_candidates_path="/resources/action_catalog.json",
            task_config_examples_index_path="/resources/README.md",
            task_config_output_path="/output/VideoUnmask.json",
        )

        for messages in (direct, tool):
            self.assertIn("consult multiple structural examples as needed", messages[0]["content"])
            self.assertIn("Use both only if omitting either leaves a gap", messages[0]["content"])
        self.assertIn("use complementary structure from multiple examples", direct[1]["content"])

    def test_on_demand_first_request_only_lists_example_ids(self) -> None:
        messages, _ = build_init_planning_messages(
            task_name="ButtonUnmaskSwap", output_path=Path("unused.json"),
        )
        system, user = (message["content"] for message in messages)
        self.assertIn('"read_example":{"ids":["id_from_index"]}', system)
        self.assertIn("Task Configuration Exemplar Selection Index", user)
        self.assertIn("`keyframe_sequence`", user)
        self.assertIn("not a task, action or destination", system)
        self.assertIn("Apply the pattern to the current task", user)
        self.assertIn("Your first reply must be a single read request", system)
        self.assertIn("before generating task_config.v2", user)
        self.assertNotIn("README.md", user)
        self.assertNotIn("task_goal_plus_keyframes.json", user)
        self.assertNotIn('"schema_version":"task_config.v2"', user)

    def test_on_demand_reads_only_requested_examples_and_validates_final_config(self) -> None:
        from harness import init_planning

        example_dir = init_planning.EXAMPLE_SELECTION_INDEX_PATH.parent
        fixture = json.loads((example_dir / "task_goal_only.json").read_text(encoding="utf-8"))
        generated = json.loads(json.dumps(fixture))
        for prompt in generated["vlm_prompts"].values():
            prompt["system_prompt"] += "\nFor the active color, finish its requested count before advancing."
        requests = []

        def infer_round(messages, validate):
            requests.append(messages)
            if len(requests) == 1:
                for bad_ids in ([], ["../task_goal_only.json"], ["video_list", "video_list"]):
                    with self.assertRaises(ValueError):
                        validate({"read_example": {"ids": bad_ids}}, 1)
                validate({"read_example": {"ids": ["video_list", "keyframe_single"]}}, 2)
            elif len(requests) == 2:
                with self.assertRaisesRegex(ValueError, "unread"):
                    validate({"read_example": {"ids": ["video_list"]}}, 1)
                validate({"read_example": {"ids": ["task_goal_only"]}}, 2)
            else:
                validate(generated, 1)

        with mock.patch.object(init_planning, "_load_json", wraps=init_planning._load_json) as load:
            result = run_init_planning(
                task_name="BinFill", output_path=Path("unused.json"), use_examples=True,
                example_mode="on_demand", verification_k=3, verification_interval=16,
                infer_round=infer_round,
            )

        self.assertEqual(result, generated)
        self.assertEqual(len(requests), 3)
        self.assertEqual(
            [call.args[0].name for call in load.call_args_list],
            ["action_catalog.json", "task_goal_plus_video_subgoal_list.json",
             "task_goal_plus_keyframes_single_reference.json", "task_goal_only.json"],
        )
        first_result, first_reminder = requests[1][-1]["content"].split("\n", 1)[1].split("\n\n", 1)
        self.assertEqual(set(json.loads(first_result)), {"video_list", "keyframe_single"})
        self.assertIn("Check each destination", first_reminder)
        self.assertIn("{ordinal}", first_reminder)
        self.assertIn("arguments.ordinal", first_reminder)
        second_result = requests[2][-1]["content"].split("\n", 1)[1].split("\n\n", 1)[0]
        self.assertEqual(set(json.loads(second_result)), {"task_goal_only"})

    def test_on_demand_accepts_matching_exemplar_when_valid_for_current_task(self) -> None:
        from harness import init_planning

        fixture = json.loads(
            (init_planning.EXAMPLE_SELECTION_INDEX_PATH.parent / "task_goal_only.json").read_text(encoding="utf-8")
        )
        replies = iter(({"read_example": {"ids": ["task_goal_only"]}}, fixture))

        def infer_round(_messages, validate):
            validate(next(replies), 1)

        result = run_init_planning(
            task_name="BinFill", output_path=Path("unused.json"), use_examples=True,
            example_mode="on_demand", verification_k=3, verification_interval=16,
            infer_round=infer_round,
        )
        self.assertEqual(result, fixture)

    def test_init_selects_from_full_catalog_across_tasks(self) -> None:
        from harness import init_planning

        catalog = json.loads(init_planning.ACTION_CATALOG_PATH.read_text(encoding="utf-8"))
        for task in ("BinFill", "PickXtimes", "SwingXtimes", "PickHighlight", "ButtonUnmask", "ButtonUnmaskSwap"):
            with self.subTest(task=task):
                messages, supplied = build_init_planning_messages(task_name=task, output_path=Path("unused.json"))
                system, user = (message["content"] for message in messages)
                self.assertEqual(supplied, catalog)
                self.assertIn(json.dumps(catalog, ensure_ascii=False, indent=2), user)
                self.assertNotIn("Executable actions for the current simulator task", user)
                self.assertIn("Select actions from the action catalog", system)
                self.assertIn("current task description", system)

    def test_action_validation_uses_catalog_membership_independent_of_task(self) -> None:
        from harness import init_planning

        resources = init_planning.EXAMPLE_SELECTION_INDEX_PATH.parent
        config = json.loads((resources / "task_goal_only.json").read_text(encoding="utf-8"))
        catalog = json.loads(init_planning.ACTION_CATALOG_PATH.read_text(encoding="utf-8"))
        # Reuse a structurally valid mapping outside the old task-specific sets.
        for task in ("PickXtimes", "SwingXtimes"):
            with self.subTest(task=task):
                result = prepare_generated_task_config(config, catalog, task_name=task)
                self.assertEqual(result["subgoals"], config["subgoals"])
        config["subgoals"][0]["action_name"] = "unknown_action"
        with self.assertRaisesRegex(ValueError, "untrusted action 'unknown_action'"):
            prepare_generated_task_config(config, catalog, task_name="PickXtimes")

    def test_preflight_repairs_invalid_templates_and_rejects_invalid_runtime_settings(self) -> None:
        from harness import init_planning

        resources = init_planning.EXAMPLE_SELECTION_INDEX_PATH.parent
        catalog = json.loads(init_planning.ACTION_CATALOG_PATH.read_text(encoding="utf-8"))
        config = json.loads((resources / "task_goal_plus_keyframes.json").read_text(encoding="utf-8"))
        first = config["vlm_prompts"]["first_planning"]
        followup = config["vlm_prompts"]["followup_planning"]
        first["user_prompt_template"] += '\nReturn {"grounding": null}.'
        del followup["user_prompt_template"]
        repaired = prepare_generated_task_config(config, catalog, task_name="ButtonUnmaskSwap")
        for phase in ("first_planning", "followup_planning"):
            template = repaired["vlm_prompts"][phase]["user_prompt_template"]
            self.assertEqual("{keyframe_policy}" in template, phase == "first_planning")
            self.assertNotIn('{"grounding": null}', template)
        self.assertIn("{task_memory}", repaired["vlm_prompts"]["followup_planning"]["user_prompt_template"])

        config["verification"]["interval"] = 0
        with self.assertRaisesRegex(ValueError, "verification.interval must be a positive integer"):
            prepare_generated_task_config(config, catalog, task_name="ButtonUnmaskSwap")
        config["verification"]["interval"] = 16
        config["keyframes"][1]["stop_when"] = None
        with self.assertRaisesRegex(ValueError, "sequence requires a stop_when"):
            prepare_generated_task_config(config, catalog, task_name="ButtonUnmaskSwap")

    def test_on_demand_rejects_config_until_an_example_has_been_read(self) -> None:
        from harness import init_planning

        fixture = json.loads(
            (init_planning.EXAMPLE_SELECTION_INDEX_PATH.parent / "task_goal_only.json").read_text(encoding="utf-8")
        )
        def infer_round(messages, validate):
            if len(messages) == 2:
                with self.assertRaisesRegex(ValueError, "read at least one exemplar"):
                    validate(fixture, 1)
                validate({"read_example": {"ids": ["task_goal_only"]}}, 2)
            else:
                self.assertIn("read_example results", messages[-1]["content"])
                validate(fixture, 1)

        result = run_init_planning(
            task_name="BinFill", output_path=Path("unused.json"), use_examples=True,
            example_mode="on_demand", verification_k=3, verification_interval=16,
            infer_round=infer_round,
        )
        self.assertEqual(result, fixture)

    def test_explicit_no_examples_mode_can_submit_a_config_directly(self) -> None:
        from harness import init_planning

        fixture = json.loads(
            (init_planning.EXAMPLE_SELECTION_INDEX_PATH.parent / "task_goal_only.json").read_text(encoding="utf-8")
        )

        def infer_round(messages, validate):
            self.assertEqual(len(messages), 2)
            self.assertNotIn("read_example", messages[0]["content"])
            with self.assertRaisesRegex(ValueError, "unavailable"):
                validate({"read_example": {"ids": ["task_goal_only"]}}, 1)
            validate(fixture, 2)

        with mock.patch.object(init_planning, "_load_json", wraps=init_planning._load_json) as load:
            result = run_init_planning(
                task_name="BinFill", output_path=Path("unused.json"), use_examples=False,
                example_mode="on_demand", verification_k=3, verification_interval=16,
                infer_round=infer_round,
            )
        self.assertEqual(result, fixture)
        self.assertEqual([call.args[0].name for call in load.call_args_list], ["action_catalog.json"])

    def test_tool_prompt_transport_remains_available(self) -> None:
        messages = build_task_init_messages(
            task_name="BinFill",
            action_candidates_path="/resources/action_catalog.json",
            task_config_examples_index_path="/resources/README.md",
            task_config_output_path="/output/BinFill.json",
        )

        self.assertIn("Use the provided read tool", messages[0]["content"])
        self.assertIn("write tool exactly once", messages[0]["content"])
        self.assertIn("Available tools:", messages[1]["content"])


if __name__ == "__main__":
    unittest.main()
