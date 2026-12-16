"""Production init-planning request migrated from the standalone VLM test."""

from __future__ import annotations

import json
import re
import string
from collections.abc import Callable
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .prompts import build_task_init_messages
from .prompts import get_task_description
from .prompts import VerificationDefaults
from .prompts.init_prompt import DIRECT_INIT_PROMPT_VERSION
from .prompts.init_prompt import ON_DEMAND_INIT_PROMPT_VERSION
from .task_memory import SubgoalResolver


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
    / "README.md"
)
EXAMPLE_SELECTION_INDEX_PATH = EXAMPLES_INDEX_PATH.with_name("task_config_exemplar_index.md")
INIT_ROLES_EXAMPLE = "task_goal_only_init_roles.json"
EXAMPLE_FILENAMES = {
    "task_goal_only": "task_goal_only.json",
    "video_list": "task_goal_plus_video_subgoal_list.json",
    "keyframe_single": "task_goal_plus_keyframes_single_reference.json",
    "keyframe_sequence": "task_goal_plus_keyframes.json",
}
EXAMPLE_MODES = ("on_demand", "embedded")
# These stock tasks have audited simulator targets and action adapters. This is
# an execution capability check, separate from the model's exemplar choice.
TASK_ACTIONS = {
    "binfill": {"solve_pickup", "solve_put_into_bin", "solve_button"},
    "pickxtimes": {"solve_pickup", "solve_putonto_target", "solve_button"},
    "swingxtimes": {"solve_pickup", "solve_swingonto_whenhold", "solve_putdown", "solve_button"},
    "pickhighlight": {"solve_pickup", "solve_putdown", "solve_button"},
    "buttonunmask": {"solve_button", "solve_pickup_bin", "solve_putdown"},
    "buttonunmaskswap": {"solve_button", "solve_pickup_bin", "solve_putdown"},
}
MULTI_KEYFRAME_EXAMPLE_PATH = EXAMPLES_INDEX_PATH.parent / "task_goal_plus_keyframes.json"
COMMON_EXAMPLE_PATHS = tuple(
    EXAMPLES_INDEX_PATH.parent / filename
    for filename in (
        "task_goal_only.json",
        "task_goal_plus_video_subgoal_list.json",
        "task_goal_plus_keyframes_single_reference.json",
    )
)
KEYFRAME_EVIDENCE_FINAL_CHECK = (
    "\n\nFinal check for this task only\n"
    "Read the current task description and operational notes again after reading the examples. "
    "Find an explicit later scene transition in that current task text before adding multiple keyframes. "
    "A cover returning to the table to hide a target is the initial covering event. "
    "For a task that only describes this covering event and asks you to retrieve the target, "
    "use exactly one pre-cover policy with capture_mode=single and frame_count=1 when a saved frame is needed. "
    "Include a sequence only if the current task text separately describes what moves or changes "
    "after the initial event and multiple times must be retained to resolve the target. "
    "Apply the same restriction to capture conditions and ordering rules. "
    "Return the complete task_config.v1 JSON."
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


def task_config_example_paths(task_name: str) -> tuple[Path, ...]:
    if get_task_description(task_name).multi_keyframe_evidence is None:
        return COMMON_EXAMPLE_PATHS
    return (*COMMON_EXAMPLE_PATHS, MULTI_KEYFRAME_EXAMPLE_PATH)


def init_prompt_version(example_mode: str) -> str:
    if example_mode == "on_demand":
        return ON_DEMAND_INIT_PROMPT_VERSION
    # Keep the existing run identity for the embedded and disabled baselines.
    return DIRECT_INIT_PROMPT_VERSION


def keyframe_evidence_constraint(task_name: str) -> str:
    description = get_task_description(task_name)
    constraint = ["\n\nKeyframe policy limit for the current task"]
    if description.multi_keyframe_evidence is None:
        constraint.append(
            "The task description provides no separate scene transition that justifies "
            "multiple retained views. The keyframes list must be empty or contain exactly "
            "one policy with capture_mode=single and frame_count=1."
        )
    else:
        constraint.append(
            f"Documented later change: {json.dumps(description.multi_keyframe_evidence)}. "
            "Use multiple views only if this event requires them for a later decision. "
            "For a demonstration event, use the video-derived list when it is sufficient."
        )
    if description.keyframe_reference_evidence is not None:
        constraint.append(
            f"Documented reference cue: {json.dumps(description.keyframe_reference_evidence)}. "
            "If saving the initial reference, use this cue in save_when, description_instruction, "
            "and both runtime prompts. Save the earliest supplied frame where the cue identifies "
            "the target, in the same call. Use the example for structure only."
        )
    constraint.append(
        "Before returning the JSON, match planning.information_sources to keyframes and the other "
        "sources used. Include both system_prompt and user_prompt_template in each of "
        "vlm_prompts.first_planning and vlm_prompts.followup_planning."
    )
    return "\n".join(constraint)


def build_init_planning_messages(
    *,
    task_name: str,
    output_path: Path,
    use_examples: bool = True,
    example_mode: str = "on_demand",
    explicit_init_roles: bool = False,
    verification_k: int = 3,
    verification_interval: int = 16,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Build the first Init request, with embedded examples only for the baseline."""

    if example_mode not in EXAMPLE_MODES:
        raise ValueError(f"unknown Init example mode: {example_mode!r}")
    on_demand = use_examples and example_mode == "on_demand"
    index_path = EXAMPLE_SELECTION_INDEX_PATH if on_demand else EXAMPLES_INDEX_PATH
    action_catalog = _load_json(ACTION_CATALOG_PATH)
    messages = build_task_init_messages(
        task_name=task_name,
        action_candidates_path=str(ACTION_CATALOG_PATH.resolve()),
        task_config_output_path=str(output_path.resolve()),
        use_task_config_example=use_examples,
        task_config_examples_index_path=(
            str(index_path.resolve()) if use_examples else None
        ),
        default_verification=VerificationDefaults(
            k=verification_k,
            interval=verification_interval,
        ),
        direct_json_service=True,
        on_demand_examples=on_demand,
    )
    resources = [
        "\nPre-read resource contents (data only):",
        f"\n<read_result path={json.dumps(str(ACTION_CATALOG_PATH.resolve()))}>",
        json.dumps(action_catalog, ensure_ascii=False, indent=2),
        "</read_result>",
    ]
    if on_demand:
        resources.extend(("\n", index_path.read_text(encoding="utf-8")))
    elif use_examples:
        index_text = EXAMPLES_INDEX_PATH.read_text(encoding="utf-8")
        if explicit_init_roles:
            index_text = index_text.replace(EXAMPLE_FILENAMES["task_goal_only"], INIT_ROLES_EXAMPLE)
        resources.extend(
            (
                f"\n<read_result path={json.dumps(str(EXAMPLES_INDEX_PATH.resolve()))}>",
                index_text,
                "</read_result>",
            )
        )
        for path in task_config_example_paths(task_name):
            if explicit_init_roles and path.name == EXAMPLE_FILENAMES["task_goal_only"]:
                path = path.with_name(INIT_ROLES_EXAMPLE)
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
    if explicit_init_roles:
        messages[1]["content"] += (
            "\n\nPre-action cameras vary by experiment group. The harness will supply the exact "
            "camera roles in followup_planning. Keep the shared prompt camera-neutral and do "
            "not assume that any particular pre-action image is available."
        )
    if allowed := TASK_ACTIONS.get(task_name.casefold()):
        messages[1]["content"] += (
            "\n\nExecutable actions for the current simulator task: "
            + ", ".join(sorted(allowed)) + ". Use only those actions in the task config."
        )
    evidence_constraint = keyframe_evidence_constraint(task_name)
    if on_demand:
        final_check = KEYFRAME_EVIDENCE_FINAL_CHECK.replace(
            "Read the current task description and operational notes again after reading the examples. ",
            "Before returning the final config, recheck the current task description and operational notes. ",
        ).removesuffix("Return the complete task_config.v1 JSON.")
        messages[1]["content"] += final_check
        evidence_constraint = evidence_constraint.replace("Before returning the JSON", "In the final task config")
    elif use_examples:
        messages[1]["content"] += KEYFRAME_EVIDENCE_FINAL_CHECK
    messages[1]["content"] += evidence_constraint
    if any("<image>" in message["content"] for message in messages):
        raise ValueError("init planning must not contain image placeholders")
    return messages, action_catalog


def _read_example_ids(value: Mapping[str, Any], read_ids: set[str]) -> list[str]:
    request = value["read_example"]
    if set(value) != {"read_example"} or not isinstance(request, dict) or set(request) != {"ids"}:
        raise ValueError('example request must be {"read_example":{"ids":["id_from_index"]}}')
    ids = request["ids"]
    if not isinstance(ids, list) or not ids or any(
        not isinstance(example_id, str) or example_id not in EXAMPLE_FILENAMES for example_id in ids
    ):
        raise ValueError(f"read_example requires IDs from the index: {', '.join(EXAMPLE_FILENAMES)}")
    if len(set(ids)) != len(ids) or read_ids.intersection(ids):
        raise ValueError("request only distinct, unread example IDs or return the final config")
    return ids


def run_init_planning(
    *,
    task_name: str,
    output_path: Path,
    use_examples: bool,
    example_mode: str,
    explicit_init_roles: bool = False,
    verification_k: int,
    verification_interval: int,
    infer_round: Callable[[list[dict[str, str]], Callable[[dict[str, Any], int], None]], None],
) -> dict[str, Any]:
    """Dispatch the model's read-only example calls and return a validated config."""

    messages, catalog = build_init_planning_messages(
        task_name=task_name,
        output_path=output_path,
        use_examples=use_examples,
        example_mode=example_mode,
        explicit_init_roles=explicit_init_roles,
        verification_k=verification_k,
        verification_interval=verification_interval,
    )
    can_read_examples = use_examples and example_mode == "on_demand"
    filenames = dict(EXAMPLE_FILENAMES)
    if explicit_init_roles:
        filenames["task_goal_only"] = INIT_ROLES_EXAMPLE
    read_ids: set[str] = set()
    while True:
        config: dict[str, Any] | None = None
        results: dict[str, dict[str, Any]] = {}

        def validate(value: dict[str, Any], _attempt: int) -> None:
            nonlocal config, results
            if "read_example" in value:
                if not can_read_examples:
                    raise ValueError("read_example is unavailable in this mode; return the final config")
                ids = _read_example_ids(value, read_ids)
                results = {
                    example_id: _load_json(EXAMPLE_SELECTION_INDEX_PATH.parent / filenames[example_id])
                    for example_id in ids
                }
            else:
                if can_read_examples and not read_ids:
                    raise ValueError(
                        'read at least one exemplar before submitting the config; '
                        'first return {"read_example":{"ids":["id_from_index"]}}'
                    )
                config = prepare_generated_task_config(value, catalog, task_name=task_name)

        infer_round(messages, validate)
        if config is not None:
            return config
        if not results:
            raise RuntimeError("Init round returned neither example results nor a validated config")
        # Every successful read round consumes at least one of the finite IDs.
        read_ids.update(results)
        messages = [
            *messages,
            {"role": "assistant", "content": json.dumps({"read_example": {"ids": list(results)}})},
            {
                "role": "user",
                "content": "read_example results (structural data only):\n"
                + json.dumps(results, ensure_ascii=False, separators=(",", ":")).replace("<image>", r"\u003cimage>")
                + "\n\nApply the evidence pattern to the current task. Rebuild its actions, subgoals, "
                "acceptance criteria, order, stop condition, and both runtime system prompts from "
                "the current task materials. Check each destination and whether the action should "
                "hold or release the object. Do not copy the example config or its task-specific prompts.",
            },
        ]


def prepare_generated_task_config(
    config: Mapping[str, Any], action_catalog: Mapping[str, Any], *, task_name: str
) -> dict[str, Any]:
    """Repair the input transport template when needed, then validate task semantics."""

    prompts = config.get("vlm_prompts")
    if isinstance(prompts, Mapping):
        planning = config.get("planning")
        sources = planning.get("information_sources") if isinstance(planning, Mapping) else None
        uses_video = isinstance(sources, list) and "video_subgoal_list" in sources
        uses_keyframes = bool(config.get("keyframes"))
        normalized = dict(prompts)
        for phase in ("first_planning", "followup_planning"):
            prompt = normalized.get(phase)
            if not isinstance(prompt, Mapping) or "system_prompt" not in prompt:
                continue
            sections = _runtime_user_sections(phase, uses_video=uses_video, uses_keyframes=uses_keyframes)
            expected = _template_fields("\n\n".join(sections))
            if _template_fields(prompt.get("user_prompt_template")) != expected:
                normalized[phase] = dict(prompt, user_prompt_template="\n\n".join(sections))
        config = dict(config, vlm_prompts=normalized)
    return validate_task_config(
        config, action_catalog, task_name=task_name, enforce_keyframe_scene_evidence=True
    )


def _template_fields(template: Any) -> set[str] | None:
    """Parse the same format syntax the episode renderer will actually use."""
    if not isinstance(template, str) or "<image>" in template:
        return None
    fields = set()
    try:
        for _, name, spec, conversion in string.Formatter().parse(template):
            if name is None:
                continue
            if spec or conversion or not re.fullmatch(r"[a-z_]+", name):
                return None
            fields.add(f"{{{name}}}")
    except ValueError:
        return None
    return fields


def _runtime_user_sections(phase: str, *, uses_video: bool, uses_keyframes: bool) -> list[str]:
    sections = ["Task goal\n{task_goal}"]
    if uses_video and phase == "followup_planning":
        sections.append("Locked video-derived planning reference\n{video_subgoal_list}")
    if uses_keyframes:
        sections.extend((
            "Applicable capture policy and save condition\n{keyframe_policy}",
            "Saved keyframe evidence for planning\n{saved_keyframe}",
        ))
    if phase == "first_planning":
        sections.extend((
            "Initial observations in chronological order\n{current_observations}",
            "Plan the complete sequence that the supplied evidence supports, or its known prefix. "
            "Each subgoal_sequence entry contains subgoal_key, subgoal, and arguments. "
            "Repeat the first entry as next_subgoal_key, next_subgoal, and arguments. "
            "Do not verify an action yet.",
        ))
        fields = "subgoal_sequence, next_subgoal_key, next_subgoal, arguments, and grounding"
    else:
        sections.extend((
            "Previously completed subgoal texts\n{task_state}",
            "Current subgoal\nKey: {current_subgoal_key}\nText: {current_subgoal}\n"
            "Acceptance: {acceptance_criteria}\nVerification: {verification_parameters}",
            "Pre-action baseline\n{subgoal_start_observations}",
            "Chronological process observations, excluding the final frame\n{recent_observations}",
            "Final post-action observation\n{current_observation}",
            "Current subgoal sequence or known prefix\n{current_subgoal_sequence}",
            "Verify from the process and final observations together, describe the visible outcome, "
            "and select the next active subgoal. Use completed, incomplete, or failed for status. "
            "Keep the current subgoal and arguments on incomplete. To stop, use STOP for both "
            "next-subgoal fields, with empty arguments and no grounding targets.",
        ))
        fields = "status, description, next_subgoal_key, next_subgoal, arguments, and grounding"
    if uses_keyframes:
        sections.append(
            "If the active policy can accept an eligible frame, return its exact supplied observation "
            "ID as keyframe_save; otherwise return null. In follow-up, use the policy's description "
            "instruction to describe the saved visual evidence."
        )
        fields += ", plus keyframe_save"
    return [*sections, f"Return one JSON object with exactly {fields}. Do not output action_name."]


def validate_task_config(
    config: Mapping[str, Any],
    action_catalog: Mapping[str, Any],
    *,
    task_name: str | None = None,
    enforce_keyframe_scene_evidence: bool = False,
) -> dict[str, Any]:
    """Validate the same runtime contracts exercised by the standalone test."""

    if set(config) != REQUIRED_TOP_LEVEL_FIELDS:
        raise ValueError(
            "task config top-level fields mismatch; "
            f"expected={sorted(REQUIRED_TOP_LEVEL_FIELDS)}, got={sorted(config)}"
        )
    if config.get("schema_version") != "task_config.v1":
        raise ValueError("task config schema_version must be task_config.v1")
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
    if task_name and (allowed := TASK_ACTIONS.get(task_name.casefold())) is not None:
        incompatible = selected_action_names - allowed
        if incompatible:
            raise ValueError(
                f"{task_name} action mappings are incompatible: {sorted(incompatible)}; "
                f"use only {sorted(allowed)}"
            )
    planning = config.get("planning")
    if not isinstance(planning, Mapping):
        raise ValueError("planning must be an object")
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
    verification = config.get("verification")
    if not isinstance(verification, Mapping):
        raise ValueError("verification must be an object")
    if verification.get("interval_unit") != "frame":
        raise ValueError("verification interval_unit must be frame")
    if type(verification.get("interval")) is not int or verification["interval"] < 1:
        raise ValueError("verification.interval must be a positive integer")
    views = verification.get("views", ["overall"])
    if "k_overall" in verification or "k_wrist" in verification:
        cameras = ("overall", "wrist")
        limits = {view: verification.get(f"k_{view}") for view in cameras}
        if any(type(k) is not int or k < 0 for k in limits.values()):
            raise ValueError("per-camera k values must be non-negative integers")
        for view in cameras:
            flag = verification.get(f"init_{view}")
            if type(flag) is not int or flag not in (0, 1):
                raise ValueError(f"verification.init_{view} must be 0 or 1")
        if (
            type(verification.get("k")) is not int
            or verification["k"] != max(limits.values())
            or verification.get("k_includes_current") is not True
            or verification.get("separate_grasp_grounding") is not (limits["overall"] == 0)
            or views != [view for view in cameras if limits[view] > 0]
        ):
            raise ValueError("verification window or grounding disagrees with per-camera k")
    else:
        if type(verification.get("k")) is not int or verification["k"] < 1:
            raise ValueError("verification.k must be a positive integer")
        if not isinstance(views, list) or sorted(views, key=str) not in (["overall"], ["overall", "wrist"]):
            raise ValueError("verification.views must contain overall and optionally wrist")
    prompts = config.get("vlm_prompts")
    if not isinstance(prompts, Mapping) or set(prompts) != {
        "first_planning",
        "followup_planning",
    }:
        raise ValueError("vlm_prompts must define first_planning and followup_planning")
    prompt_fields = {"system_prompt", "user_prompt_template"}
    for name in ("first_planning", "followup_planning"):
        prompt = prompts[name]
        if not isinstance(prompt, Mapping):
            raise ValueError(f"{name} must be an object with fields {sorted(prompt_fields)}")
        if set(prompt) != prompt_fields:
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
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError(f"{name} system_prompt must be non-empty text")
        # The runtime supplies the grounding section and task_state wording.
        tokens = set(re.findall(r"\b[a-z][a-z0-9_]*\b", system_prompt))
        if tokens & subgoal_keys != subgoal_keys:
            raise ValueError(f"{name} system prompt omits a subgoal key")
        if tokens & action_names != selected_action_names:
            raise ValueError(f"{name} system prompt action mappings are inconsistent")
    keyframes = config.get("keyframes")
    if not isinstance(keyframes, list):
        raise ValueError("keyframes must be a list")
    if bool(keyframes) != ("keyframes" in sources):
        raise ValueError("keyframe policies disagree with planning.information_sources")
    state_fields: set[str] = set()
    for index, policy in enumerate(keyframes):
        if not isinstance(policy, Mapping):
            raise ValueError(f"keyframes[{index}] must be an object")
        mode = policy.get("capture_mode")
        count = policy.get("frame_count")
        if mode not in {"single", "sequence"}:
            raise ValueError(f"keyframes[{index}] capture_mode is invalid")
        if type(count) is not int or count < 1:
            raise ValueError(f"keyframes[{index}] frame_count is invalid")
        if mode == "single" and count != 1:
            raise ValueError(f"keyframes[{index}] single mode requires one frame")
        if mode == "sequence" and count <= 1:
            raise ValueError(f"keyframes[{index}] sequence requires multiple frames")
        if mode == "sequence" and (
            not isinstance(policy.get("stop_when"), str) or not policy["stop_when"].strip()
        ):
            raise ValueError(f"keyframes[{index}] sequence requires a stop_when condition")
        field = policy.get("task_state_field")
        if not isinstance(field, str) or not re.fullmatch(r"persistent_facts(?:\.[a-z][a-z0-9_]*)+", field):
            raise ValueError(f"keyframes[{index}] needs a valid persistent_facts.task_state_field")
        if any(field == other or field.startswith(other + ".") or other.startswith(field + ".") for other in state_fields):
            raise ValueError(f"keyframes[{index}] task_state_field overlaps another policy: {field!r}")
        state_fields.add(field)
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
                "multiple retained views. Return no keyframe policy or one single policy "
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
    actual_first = _template_fields(prompts["first_planning"]["user_prompt_template"])
    actual_followup = _template_fields(prompts["followup_planning"]["user_prompt_template"])
    if actual_first != first_expected:
        raise ValueError(
            f"first_planning placeholders mismatch: {sorted(actual_first or ())}"
        )
    if actual_followup != followup_expected:
        raise ValueError(
            f"followup_planning placeholders mismatch: {sorted(actual_followup or ())}"
        )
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
