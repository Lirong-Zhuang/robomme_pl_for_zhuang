"""Shared text memory contract for Agentic task configs and planning calls."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any


SCENE_MEMORY_CONFIG_VERSION = "task_config.v2"
MEMORY_UPDATE_FIELD = "memory_update"
SCENE_MEMORY_POLICY_FIELDS = {"when_to_save", "summary_instruction", "later_use"}

SCENE_MEMORY_FIRST_TEMPLATE = """Episode goal
{task_goal}

Scene memory policy
{scene_memory_policy}

Prior scene memory, oldest first
{scene_memory}

Initial observations, oldest first, ending in the live execution-start current_front
{current_observations}"""

SCENE_MEMORY_FOLLOWUP_TEMPLATE = """Episode goal
{task_goal}

Scene memory policy
{scene_memory_policy}

Prior scene memory, oldest first
{scene_memory}

Completed subgoal texts
{task_state}

Subgoal to verify
Key: {current_subgoal_key}
Text: {current_subgoal}
Acceptance: {acceptance_criteria}
Verification window: {verification_parameters}
The per-view history_sizes include the final observation, with the baseline
separate. Some process observations may contain only one view.

Pre-action baseline
{subgoal_start_observations}

Process observations, oldest first, excluding the final outcome
{recent_observations}

Final post-action observation and live view for the next decision
{current_observation}

Current ordered plan or known prefix
{current_subgoal_sequence}"""

SCENE_MEMORY_RUNTIME_RULES = """
Scene memory
Use the task's scene_memory_policy to decide what will matter to later decisions.
Store newly visible evidence only when the goal, later live views and retained
text will not let a later call reconstruct it. An empty rule list means no event is
expected; record unexpected evidence only if you can identify a later task
decision that depends on it. Do not retain routine motion or repeat a known fact.

Always return one memory_update field. Use null when there is no new evidence
worth retaining. Otherwise return an object with exactly observation_ids and
summary. observation_ids is a non-empty list of distinct IDs copied from the
live observation blocks in this request, in chronological order. Use one ID
for a snapshot, several for an observed transition or demonstration sequence.
When a cue has disappeared in the final view, use the earlier frames that show
it. Never reuse IDs from the saved text as evidence for a new update.

summary is standalone plain text. Name the visible objects, their landmarks or
relations, and the change or ordered steps needed later. Follow the relevant
summary_instruction. For object coordinates requested by the policy, label the
source overall observation ID and use [x,y] in normalized_1000, top-left origin,
for each visible object center. Mark unclear identities or points as unknown.
Historical coordinates help match objects; predict live grounding separately
from current_front for the selected action. Do not embed images or file paths.

Use the existing summaries and the evidence selected for a new update when
planning now. A verification status of incomplete or failed can still accompany
a useful memory update. Keep the top-level verification description focused on
evidence about the action. Completed-subgoal history stays in task_state.
""".strip()


def _plain_text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if re.search(r"<image\b|data:image/|file://|!\[[^\]]*\]\(", value, re.IGNORECASE):
        raise ValueError(f"{name} must be plain text without image references")
    return value.strip()


def validate_scene_memory_policy(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != {"rules"} or not isinstance(value["rules"], list):
        raise ValueError("scene_memory_policy must be an object with a rules list")
    rules = []
    for index, rule in enumerate(value["rules"]):
        if not isinstance(rule, Mapping) or set(rule) != SCENE_MEMORY_POLICY_FIELDS:
            raise ValueError(
                f"scene_memory_policy.rules[{index}] must contain when_to_save, summary_instruction, and later_use"
            )
        rules.append({
            key: _plain_text(f"scene_memory_policy.rules[{index}].{key}", rule[key])
            for key in ("when_to_save", "summary_instruction", "later_use")
        })
    return {"rules": rules}


def validate_memory_update(
    value: Any,
    *,
    observation_ids: Sequence[str] | None = None,
) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != {"observation_ids", "summary"}:
        raise ValueError("memory_update must be null or an object with observation_ids and summary")
    raw_ids = value["observation_ids"]
    if not isinstance(raw_ids, list) or not raw_ids:
        raise ValueError("memory_update.observation_ids must be a non-empty list")
    ids = [_plain_text("memory_update.observation_id", item) for item in raw_ids]
    if len(set(ids)) != len(ids):
        raise ValueError("memory_update.observation_ids must be distinct")
    if observation_ids is not None:
        order = {observation_id: index for index, observation_id in enumerate(observation_ids)}
        if any(item not in order for item in ids):
            raise ValueError(f"memory_update.observation_ids must come from this call: {list(observation_ids)!r}")
        ids.sort(key=order.__getitem__)
    return {"observation_ids": ids, "summary": _plain_text("memory_update.summary", value["summary"])}
