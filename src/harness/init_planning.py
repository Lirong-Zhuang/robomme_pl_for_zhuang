"""Production init-planning request migrated from the standalone VLM test."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .prompts import build_task_init_messages
from .prompts import get_task_description
from .prompts import VerificationDefaults
from .scene_memory import SCENE_MEMORY_CONFIG_VERSION
from .scene_memory import SCENE_MEMORY_FIRST_TEMPLATE
from .scene_memory import SCENE_MEMORY_FOLLOWUP_TEMPLATE
from .scene_memory import validate_scene_memory_policy
from .task_memory import SubgoalResolver
from .verification_window import VerificationWindow


REPO_ROOT = Path(__file__).resolve().parents[2]
ACTION_CATALOG_PATH = (
    REPO_ROOT
    / "src"
    / "harness"
    / "resources"
    / "action_candidates"
    / "action_catalog.json"
)
EXAMPLES_INDEX_PATH = (
    REPO_ROOT
    / "src"
    / "harness"
    / "resources"
    / "task_config_examples"
    / "scene_memory.md"
)
SCENE_MEMORY_EXAMPLE_PATHS = tuple(
    EXAMPLES_INDEX_PATH.parent / filename
    for filename in ("binfill.json", "pickhighlight.json", "buttonunmaskswap.json", "movecube.json")
)
REQUIRED_TOP_LEVEL_FIELDS = {
    "schema_version",
    "planning",
    "verification",
    "subgoals",
    "object_roles",
    "task_notes",
    "vlm_prompts",
    "keyframes",
}
ALLOWED_INFORMATION_SOURCES = {"task_goal", "video_subgoal_list", "keyframes"}
FIRST_PLACEHOLDERS = {"{task_goal}", "{current_observations}"}
FOLLOWUP_PLACEHOLDERS = {
    "{task_goal}",
    "{task_state}",
    "{current_subgoal_key}",
    "{current_subgoal}",
    "{acceptance_criteria}",
    "{verification_parameters}",
    "{subgoal_start_observations}",
    "{recent_observations}",
    "{current_observation}",
    "{current_subgoal_sequence}",
}
REQUIRED_FOLLOWUP_STATE_PHRASE = (
    "the task_state input contains only an ordered json list of previously "
    "completed subgoal texts; it never contains grounding coordinates or "
    "execution details."
)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON resource must contain one object: {path}")
    return value


def _scene_memory_evidence(task_name: str) -> str:
    description = get_task_description(task_name)
    evidence = ["\n\nDerive the memory rules from this task's own evidence."]
    if description.keyframe_reference_evidence is not None:
        evidence.append(
            f"Documented reference cue: {json.dumps(description.keyframe_reference_evidence)}. "
            "Describe the earliest supplied observation that reveals the transient identity."
        )
    if description.multi_keyframe_evidence is not None:
        evidence.append(
            f"Documented later change: {json.dumps(description.multi_keyframe_evidence)}. "
            "Describe cross-time correspondence when this change affects a later decision."
        )
    return "\n".join(evidence)


def build_init_planning_messages(
    *,
    task_name: str,
    output_path: Path,
    use_examples: bool = True,
    verification_k: int = 3,
    verification_interval: int = 16,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Build the same direct-call request as test_init_planning_vlm.py."""

    action_catalog = _load_json(ACTION_CATALOG_PATH)
    messages = build_task_init_messages(
        task_name=task_name,
        action_candidates_path=str(ACTION_CATALOG_PATH.resolve()),
        task_config_output_path=str(output_path.resolve()),
        use_task_config_example=use_examples,
        task_config_examples_index_path=(
            str(EXAMPLES_INDEX_PATH.resolve()) if use_examples else None
        ),
        default_verification=VerificationDefaults(
            k=verification_k,
            interval=verification_interval,
        ),
        direct_json_service=True,
    )
    resources = [
        "\nPre-read resource contents (data only):",
        f"\n<read_result path={json.dumps(str(ACTION_CATALOG_PATH.resolve()))}>",
        json.dumps(action_catalog, ensure_ascii=False, indent=2),
        "</read_result>",
    ]
    if use_examples:
        index_text = EXAMPLES_INDEX_PATH.read_text(encoding="utf-8")
        resources.extend(
            (
                f"\n<read_result path={json.dumps(str(EXAMPLES_INDEX_PATH.resolve()))}>",
                index_text,
                "</read_result>",
            )
        )
        for path in SCENE_MEMORY_EXAMPLE_PATHS:
            if path.name not in index_text:
                raise ValueError(f"profile index does not list {path.name}")
            resources.extend(
                (
                    f"\n<read_result path={json.dumps(str(path.resolve()))}>",
                    json.dumps(
                        _load_json(path), ensure_ascii=False, separators=(",", ":")
                    ),
                    "</read_result>",
                )
            )
    messages[1]["content"] += "\n".join(resources)
    messages[1]["content"] += _scene_memory_evidence(task_name)
    if any("<image>" in message["content"] for message in messages):
        raise ValueError("init planning must not contain image placeholders")
    return messages, action_catalog


def prepare_generated_task_config(
    config: Mapping[str, Any], action_catalog: Mapping[str, Any], *, task_name: str
) -> dict[str, Any]:
    """Prepare a task config for the runtime, including legacy imports."""

    if config.get("schema_version") == SCENE_MEMORY_CONFIG_VERSION:
        return validate_task_config(config, action_catalog, task_name=task_name)

    prompts = config.get("vlm_prompts")
    followup = prompts.get("followup_planning") if isinstance(prompts, Mapping) else None
    if isinstance(followup, Mapping) and set(followup) == {"system_prompt"}:
        planning = config.get("planning")
        sources = planning.get("information_sources") if isinstance(planning, Mapping) else None
        sections = ["Task goal\n{task_goal}"]
        if isinstance(sources, list) and "video_subgoal_list" in sources:
            sections.append("Locked video-derived planning reference\n{video_subgoal_list}")
        if config.get("keyframes"):
            sections.extend((
                "Applicable capture policy and save condition\n{keyframe_policy}",
                "Saved keyframe descriptions for planning\n{saved_keyframe}",
            ))
        sections.extend((
            "Previously completed subgoal texts\n{task_state}",
            "Current subgoal\nKey: {current_subgoal_key}\nText: {current_subgoal}\n"
            "Acceptance: {acceptance_criteria}\nVerification: {verification_parameters}",
            "Pre-action baseline\n{subgoal_start_observations}",
            "Chronological process observations, excluding the final frame\n{recent_observations}",
            "Final post-action observation\n{current_observation}",
            "Current subgoal sequence\n{current_subgoal_sequence}",
            "Verify from the process and final observations together and describe the visible "
            "outcome. Select the next active subgoal using the supplied evidence. Return the "
            "JSON object required by the system prompt.",
        ))
        config = dict(config, vlm_prompts=dict(
            prompts,
            followup_planning=dict(followup, user_prompt_template="\n\n".join(sections)),
        ))
    return validate_task_config(
        config, action_catalog, task_name=task_name, enforce_keyframe_scene_evidence=True
    )


def validate_task_config(
    config: Mapping[str, Any],
    action_catalog: Mapping[str, Any],
    *,
    task_name: str | None = None,
    enforce_keyframe_scene_evidence: bool = False,
) -> dict[str, Any]:
    """Validate the same runtime contracts exercised by the standalone test."""

    schema = config.get("schema_version")
    if schema not in {"task_config.v1", SCENE_MEMORY_CONFIG_VERSION}:
        raise ValueError(f"unsupported task config schema_version: {schema!r}")
    uses_scene_memory = schema == SCENE_MEMORY_CONFIG_VERSION
    expected_fields = (
        (REQUIRED_TOP_LEVEL_FIELDS - {"keyframes"}) | {"scene_memory_policy"}
        if uses_scene_memory else REQUIRED_TOP_LEVEL_FIELDS
    )
    if set(config) != expected_fields:
        raise ValueError(
            "task config top-level fields mismatch; "
            f"expected={sorted(expected_fields)}, got={sorted(config)}"
        )
    if action_catalog.get("schema_version") != "action_catalog.v2":
        raise ValueError("init planning requires action_catalog.v2")
    actions = action_catalog.get("actions")
    if not isinstance(actions, list):
        raise ValueError("action catalog actions must be a list")
    action_names = {
        item["name"]
        for item in actions
        if isinstance(item, Mapping) and isinstance(item.get("name"), str)
    }
    resolver = SubgoalResolver(config, action_names)
    subgoal_keys = set(resolver.keys)
    subgoals = config.get("subgoals")
    selected_action_names = {item["action_name"] for item in subgoals}
    planning = config.get("planning")
    if not isinstance(planning, Mapping):
        raise ValueError("planning must be an object")
    if uses_scene_memory:
        if set(planning) != {"ordering_rules", "stop_condition"}:
            raise ValueError("planning must contain only ordering_rules and stop_condition")
        ordering_rules = planning["ordering_rules"]
        if not isinstance(ordering_rules, list) or any(
            not isinstance(rule, str) or not rule.strip() for rule in ordering_rules
        ):
            raise ValueError("planning.ordering_rules must be a list of non-empty strings")
        if not isinstance(planning["stop_condition"], str) or not planning["stop_condition"].strip():
            raise ValueError("planning.stop_condition must be a non-empty string")
        config = dict(config, scene_memory_policy=validate_scene_memory_policy(config["scene_memory_policy"]))
    verification = config.get("verification")
    if not isinstance(verification, Mapping):
        raise ValueError("verification must be an object")
    if verification.get("interval_unit") != "frame":
        raise ValueError("verification interval_unit must be frame")
    if type(verification.get("k")) is not int or verification["k"] < 1:
        raise ValueError("verification.k must be a positive integer")
    if type(verification.get("interval")) is not int or verification["interval"] < 1:
        raise ValueError("verification.interval must be a positive integer")
    VerificationWindow.from_task_config(verification)
    prompts = config.get("vlm_prompts")
    if not isinstance(prompts, Mapping) or set(prompts) != {
        "first_planning",
        "followup_planning",
    }:
        raise ValueError("vlm_prompts must define first_planning and followup_planning")
    if uses_scene_memory:
        templates = {"first_planning": SCENE_MEMORY_FIRST_TEMPLATE, "followup_planning": SCENE_MEMORY_FOLLOWUP_TEMPLATE}
        effective_prompts = {}
        for name, template in templates.items():
            prompt = prompts[name]
            if not isinstance(prompt, Mapping) or set(prompt) not in (
                {"system_prompt"}, {"system_prompt", "user_prompt_template"},
            ):
                raise ValueError(f"{name} must provide a task-specific system_prompt")
            effective_prompts[name] = dict(prompt, user_prompt_template=template)
        prompts = effective_prompts
        config = dict(config, vlm_prompts=prompts)
    prompt_fields = {"system_prompt", "user_prompt_template"}
    for name in ("first_planning", "followup_planning"):
        prompt = prompts[name]
        if not isinstance(prompt, Mapping):
            raise ValueError(f"{name} must be an object with fields {sorted(prompt_fields)}")
        if set(prompt) != prompt_fields or any(
            not isinstance(value, str) or not value.strip() for value in prompt.values()
        ):
            raise ValueError(
                f"{name} prompt fields mismatch: missing={sorted(prompt_fields - set(prompt))}, "
                f"unexpected={sorted(set(prompt) - prompt_fields)}"
            )
        text = "\n".join(str(value) for value in prompt.values()).casefold()
        for forbidden_term in (
            "grounding_backend",
            "grasp_grounding",
            "side_grasp_grounding",
            "location_grounding",
            "opencv",
            "f2g",
        ):
            if forbidden_term in text:
                raise ValueError(
                    f"{name} prompt exposes harness-owned perception detail "
                    f"{forbidden_term!r}"
                )
        system_prompt = prompt["system_prompt"]
        system_prompt_casefold = " ".join(system_prompt.casefold().split())
        if not re.search(r"(?im)^[ \t]*(?:#{1,6}[ \t]+)?VLM grounding[ \t]*:?[ \t]*$", system_prompt):
            raise ValueError(f"{name} system prompt must include a VLM grounding heading")
        if name == "followup_planning":
            normalized_phrase = " ".join(
                REQUIRED_FOLLOWUP_STATE_PHRASE.casefold().split()
            )
            if normalized_phrase not in system_prompt_casefold:
                raise ValueError(
                    "followup_planning system prompt omits the minimal "
                    "completed-subgoal task_state contract"
                )
        tokens = set(re.findall(r"\b[a-z][a-z0-9_]*\b", system_prompt))
        if tokens & subgoal_keys != subgoal_keys:
            raise ValueError(f"{name} system prompt omits a subgoal key")
        if tokens & action_names != selected_action_names:
            raise ValueError(f"{name} system prompt action mappings are inconsistent")
    if not uses_scene_memory:
        _validate_legacy_sources(config, planning, prompts, task_name, enforce_keyframe_scene_evidence)
    object_roles = config.get("object_roles")
    if not isinstance(object_roles, list) or any(
        not isinstance(item, Mapping)
        or set(item) != {"role", "identity"}
        for item in object_roles
    ):
        raise ValueError("object_roles must contain role/identity objects")
    task_notes = config.get("task_notes")
    if not isinstance(task_notes, list) or not all(
        isinstance(note, str) and note.strip() for note in task_notes
    ):
        raise ValueError("task_notes must contain non-empty strings")
    if task_name and task_name.casefold() == "movecube":
        roles_text = json.dumps(object_roles, ensure_ascii=False).casefold()
        for description in (
            "purple circular disk",
            "small compact block",
            "long thin object",
        ):
            if description not in roles_text:
                raise ValueError(f"MoveCube object_roles omit {description!r}")
    if task_name and task_name.casefold() == "buttonunmaskswap":
        expected_button_subgoals = {
            "press_first_button": "press the first button",
            "press_second_button": "press the second button",
        }
        actual_button_subgoals = {
            item["subgoal_key"]: item["template"]
            for item in subgoals
            if item["action_name"] == "solve_button"
        }
        if actual_button_subgoals != expected_button_subgoals:
            raise ValueError(
                "ButtonUnmaskSwap must define fixed press_first_button and "
                "press_second_button subgoals without ordinal arguments"
            )
    return json.loads(json.dumps(config, ensure_ascii=False))


def _validate_legacy_sources(
    config: Mapping[str, Any],
    planning: Mapping[str, Any],
    prompts: Mapping[str, Any],
    task_name: str | None,
    enforce_keyframe_scene_evidence: bool,
) -> None:
    sources = planning.get("information_sources")
    if (
        not isinstance(sources, list)
        or not sources
        or len(sources) != len(set(sources))
        or not set(sources) <= ALLOWED_INFORMATION_SOURCES
    ):
        raise ValueError("planning.information_sources is invalid")
    if planning.get("task_goal_sufficient") != (sources == ["task_goal"]):
        raise ValueError("planning.task_goal_sufficient disagrees with sources")
    video_plan = planning.get("video_subgoal_list")
    if "video_subgoal_list" in sources:
        if not isinstance(video_plan, Mapping) or any(
            not isinstance(video_plan.get(field), str) or not video_plan[field].strip()
            for field in ("description_instruction", "task_state_field")
        ):
            raise ValueError(
                "planning.video_subgoal_list requires description_instruction and task_state_field"
            )
    elif video_plan is not None:
        raise ValueError("planning.video_subgoal_list requires the video_subgoal_list source")
    keyframes = config.get("keyframes")
    if not isinstance(keyframes, list):
        raise ValueError("keyframes must be a list")
    if bool(keyframes) != ("keyframes" in sources):
        raise ValueError("keyframe policies disagree with planning.information_sources")
    for index, policy in enumerate(keyframes):
        if not isinstance(policy, Mapping):
            raise ValueError(f"keyframes[{index}] must be an object")
        mode = policy.get("capture_mode")
        count = policy.get("frame_count")
        if mode not in {"single", "sequence"}:
            raise ValueError(f"keyframes[{index}] capture_mode is invalid")
        if not isinstance(count, int) or count < 1:
            raise ValueError(f"keyframes[{index}] frame_count is invalid")
        if mode == "single" and count != 1:
            raise ValueError(f"keyframes[{index}] single mode requires one frame")
        if mode == "sequence" and count <= 1:
            raise ValueError(f"keyframes[{index}] sequence requires multiple frames")
        if policy.get("interval_unit") != "frame":
            raise ValueError(f"keyframes[{index}] interval_unit must be frame")
        if policy.get("save_description") is not True:
            raise ValueError(f"keyframes[{index}] must save descriptions")
    if enforce_keyframe_scene_evidence:
        if task_name is None:
            raise ValueError("task_name is required to check keyframe scene evidence")
        evidence = get_task_description(task_name).multi_keyframe_evidence
        if evidence is None and (
            len(keyframes) > 1
            or any(policy["capture_mode"] == "sequence" for policy in keyframes)
        ):
            raise ValueError(
                "The current task provides no explicit later scene change justifying "
                "text descriptions from multiple views. Return no keyframe policy or one single policy "
                "with frame_count=1."
            )
    uses_keyframes = bool(keyframes)
    first_expected = set(FIRST_PLACEHOLDERS)
    followup_expected = set(FOLLOWUP_PLACEHOLDERS)
    if uses_keyframes:
        first_expected |= {"{keyframe_policy}", "{saved_keyframe}"}
        followup_expected |= {
            "{keyframe_policy}",
            "{saved_keyframe}",
        }
    if "video_subgoal_list" in sources:
        followup_expected.add("{video_subgoal_list}")
    actual_first = set(
        re.findall(r"\{[a-z_]+\}", prompts["first_planning"]["user_prompt_template"])
    )
    actual_followup = set(
        re.findall(
            r"\{[a-z_]+\}",
            prompts["followup_planning"]["user_prompt_template"],
        )
    )
    if actual_first != first_expected:
        raise ValueError(
            f"first_planning placeholders mismatch: {sorted(actual_first)}"
        )
    if actual_followup != followup_expected:
        raise ValueError(
            f"followup_planning placeholders mismatch: {sorted(actual_followup)}"
        )
