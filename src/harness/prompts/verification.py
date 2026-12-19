"""Fixed visual verification contract, independent of the generated planner prompts."""

from collections.abc import Mapping
from typing import Any


VERIFICATION_PROMPT = """Evaluate only the executed subgoal. Do not select or ground an action.
Observation availability overrides generic camera requirements. Pre-action, process and current views may each be missing. Use only supplied evidence. Never infer a missing view or transition.
Compare baseline, process and final views in order. Check each success condition and failure case independently. Use visual_guidance only as hints. Later occlusion preserves a proven event, but a required final state must still hold. Missing evidence alone proves neither success nor failure.
Use saved references only for identity and prior completions only for explicit history checks. Neither proves the outcome of this action.
Write description first. Briefly state the visible outcome and decisive evidence.
Then set top-level status to "completed", "in_progress", or "failed" based on that evidence.
completed: all success conditions supported and no unresolved failure.
failed: clear unresolved failure or violated necessary condition.
in_progress: neither verdict is supported, including unresolved conflicting views.
For failed, set failure_id to the matching current failure_cases id or "other" if unlisted. Otherwise use JSON null.
Return only these three JSON fields in order. Replace the example values with your findings.
{"description":"<visible evidence>","status":"<completed|in_progress|failed>","failure_id":null}"""


def verification_template(inputs: Mapping[str, Any], action_name: str) -> str:
    sections = ["Executed subgoal\n{current_subgoal_key}: {current_subgoal}"]
    # Stop buttons can require an explicit count of prior placements or cycles.
    if action_name == "solve_button":
        sections.extend(("Task goal\n{task_goal}", "Prior completions\n{task_state}"))
    if inputs.get("object_roles"):
        sections.append("Object identities\n{object_roles}")
    if inputs.get("saved_keyframe") or inputs.get("retained_keyframes"):
        sections.append("Saved identity references\n{saved_keyframe}")
    sections.extend((
        "Acceptance criteria\n{acceptance_criteria}",
        "Pre-action baseline observations\n{subgoal_start_observations}",
        "Chronological sliding process observations before the final frame\n{recent_observations}",
        "Final post-action observation\n{current_observation}",
    ))
    return "\n\n".join(sections)
