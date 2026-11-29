from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from harness.grounding_prompt import render_followup_output
from harness.grounding_prompt import render_grounding_prompt
from harness.grounding_prompt import render_subgoal_arguments
from harness.init_planning import build_init_planning_messages
from harness.init_planning import prepare_generated_task_config
from harness.init_planning import validate_task_config
from harness.prompts import build_task_init_messages
from harness.prompts.init_prompt import DIRECT_INIT_PROMPT_VERSION
from harness.task_memory import SubgoalResolver
from harness.task_memory import TaskMemory


class DirectInitPlanningPromptTests(unittest.TestCase):
    def test_binfill_followup_separates_verification_from_grounding(self) -> None:
        resources = Path(__file__).resolve().parents[1] / "resources"
        catalog = json.loads((resources / "action_candidates" / "action_catalog.json").read_text())
        config = json.loads((resources / "task_config_examples" / "task_goal_only.json").read_text())
        contracts = {action["name"]: action["perception"] for action in catalog["actions"]}
        rendered = render_followup_output(config["subgoals"], contracts.__getitem__, uses_keyframes=False)

        self.assertIn('top-level status to "completed", "incomplete", or "failed"', rendered)
        self.assertIn('Use "ok", "ambiguous", and "not_required" only in grounding.status', rendered)
        example = json.loads(rendered.splitlines()[-1])
        self.assertEqual(example["next_subgoal_key"], "put_into_bin")
        self.assertEqual(example["status"], "completed")
        self.assertEqual(example["grounding"], {"status": "not_required", "image_ref": None, "targets": {}})

    def test_followup_example_keeps_keyframe_field(self) -> None:
        rendered = render_followup_output(
            [{"subgoal_key": "press", "template": "press the first button", "action_name": "solve_button"}],
            lambda _: {"mode": "none"},
            uses_keyframes=True,
        )
        self.assertIsNone(json.loads(rendered.splitlines()[-1])["keyframe_save"])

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
            )

        system = messages[0]["content"]
        user = messages[1]["content"]
        self.assertNotIn("Use the provided read tool", system)
        self.assertNotIn("call the provided write tool", system)
        self.assertNotIn("Available tools:", user)
        self.assertIn("Return the complete task_config.v1 JSON", system)
        self.assertIn("No filesystem write tool is available", system)

    def test_direct_prompt_embeds_all_required_resources(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            messages, _ = build_init_planning_messages(
                task_name="ButtonUnmask",
                output_path=Path(directory) / "ButtonUnmask.json",
            )

        user = messages[1]["content"]
        self.assertEqual(user.count("<read_result path="), 5)
        self.assertIn("action_catalog.v2", user)
        self.assertIn("task_goal_only.json", user)
        self.assertIn("task_goal_plus_video_subgoal_list.json", user)
        self.assertIn('task_goal_plus_keyframes.json">', user)
        self.assertNotIn("task_goal_plus_keyframes_single_reference.json", user)
        self.assertNotIn("task_goal_plus_video_subgoal_list_and_keyframe.json", user)
        final_check = user.rsplit("</read_result>", 1)[1]
        self.assertIn("exactly one of the three information-source profiles", final_check)
        self.assertIn("highlight appearance/disappearance", final_check)
        self.assertIn("unmask/remask transitions", final_check)
        self.assertIn("unmasks the colored cubes", final_check)
        self.assertIn("each of vlm_prompts.first_planning and vlm_prompts.followup_planning", final_check)
        self.assertIn("arguments.grasp_reference", messages[0]["content"])

    def test_direct_prompt_includes_multi_keyframe_example_with_source_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            messages, _ = build_init_planning_messages(
                task_name="ButtonUnmaskSwap",
                output_path=Path(directory) / "ButtonUnmaskSwap.json",
            )

        user = messages[1]["content"]
        self.assertEqual(user.count("<read_result path="), 5)
        self.assertIn('task_goal_plus_keyframes.json">', user)
        self.assertIn("After unmasking, the colored cubes are clearly visible", user.rsplit("</read_result>", 1)[1])

    def test_init_validation_accepts_only_three_source_profiles(self) -> None:
        resources = Path(__file__).resolve().parents[1] / "resources"
        catalog = json.loads((resources / "action_candidates" / "action_catalog.json").read_text())
        examples = resources / "task_config_examples"
        config = json.loads((examples / "task_goal_plus_keyframes.json").read_text())
        validated = validate_task_config(
            config, catalog, task_name="ButtonUnmaskSwap", enforce_keyframe_scene_evidence=True
        )
        self.assertEqual(len(validated["keyframes"]), 3)
        self.assertIn("After unmasking", validated["keyframes"][1]["save_when"])

        combined = json.loads(
            (examples / "task_goal_plus_video_subgoal_list_and_keyframe.json").read_text()
        )
        with self.assertRaisesRegex(ValueError, "exactly one supported profile"):
            validate_task_config(combined, catalog, task_name="VideoRepick")

    def test_generated_config_can_restore_a_missing_followup_input_template(self) -> None:
        resources = Path(__file__).resolve().parents[1] / "resources"
        catalog = json.loads((resources / "action_candidates" / "action_catalog.json").read_text())
        config = json.loads((resources / "task_config_examples" / "task_goal_plus_keyframes.json").read_text())
        original = prepare_generated_task_config(config, catalog, task_name="ButtonUnmaskSwap")
        self.assertEqual(original, config)
        del config["vlm_prompts"]["followup_planning"]["user_prompt_template"]

        repaired = prepare_generated_task_config(config, catalog, task_name="ButtonUnmaskSwap")
        template = repaired["vlm_prompts"]["followup_planning"]["user_prompt_template"]
        self.assertIn("{keyframe_policy}", template)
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

    def test_keyframe_profile_brackets_unmask_and_tracks_swap(self) -> None:
        resources = Path(__file__).resolve().parents[1] / "resources"
        catalog = json.loads((resources / "action_candidates" / "action_catalog.json").read_text())
        path = resources / "task_config_examples" / "task_goal_plus_keyframes.json"
        config = validate_task_config(json.loads(path.read_text()), catalog, task_name="ButtonUnmaskSwap")

        self.assertEqual(config["planning"]["information_sources"], ["task_goal", "keyframes"])
        self.assertEqual(
            [policy["capture_mode"] for policy in config["keyframes"]],
            ["single", "single", "sequence"],
        )
        self.assertIn("Before unmasking", config["keyframes"][0]["save_when"])
        self.assertIn("After unmasking", config["keyframes"][1]["save_when"])
        self.assertIn("changing positions", config["keyframes"][2]["save_when"])

    def test_direct_prompt_version_is_distinct(self) -> None:
        self.assertTrue(DIRECT_INIT_PROMPT_VERSION.endswith("_direct_json_v1"))

    def test_combined_video_and_keyframe_profile_is_rejected(self) -> None:
        resources = Path(__file__).resolve().parents[1] / "resources"
        catalog = json.loads((resources / "action_candidates" / "action_catalog.json").read_text())
        path = resources / "task_config_examples" / "task_goal_plus_video_subgoal_list_and_keyframe.json"
        with self.assertRaisesRegex(ValueError, "exactly one supported profile"):
            validate_task_config(json.loads(path.read_text()), catalog, task_name="VideoRepick")

    def test_init_prompt_requires_one_information_source_profile(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            direct, _ = build_init_planning_messages(
                task_name="VideoUnmask",
                output_path=Path(directory) / "VideoUnmask.json",
            )
        tool = build_task_init_messages(
            task_name="VideoUnmask",
            action_candidates_path="/resources/action_catalog.json",
            task_config_examples_index_path="/resources/README.md",
            task_config_output_path="/output/VideoUnmask.json",
        )

        for messages in (direct, tool):
            self.assertIn("consult multiple structural examples as needed", messages[0]["content"])
            self.assertIn("Select exactly one of these three source profiles", messages[0]["content"])
            self.assertIn("Do not combine keyframes and", messages[0]["content"])
        self.assertIn("Choose exactly one of the three information-source profiles", direct[1]["content"])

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
