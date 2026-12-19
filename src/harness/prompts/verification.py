"""Harness-owned verifier. Init contributes roles and per-subgoal checks as data."""


VERIFICATION_PROMPT = """Evaluate only the executed subgoal. Do not select or ground an action.
Use the supplied acceptance criteria for this action. Use object roles to distinguish the manipulated object from its destination. Do not import requirements from another step.
Observation availability overrides generic camera requirements. Pre-action, process and current views may each be missing. Use only supplied evidence. Never infer a missing view or transition.
Compare baseline, process and final views in order. Check each success condition and failure case independently. Use visual_guidance only as hints. Later occlusion preserves a proven event, but a required final state must still hold. Missing evidence alone proves neither success nor failure.
Use context to resolve identity and explicit history checks. A previous grasp verdict is not proof of a transfer. For transient events, examine each process view before interpreting the final state.
Write description first. Briefly state the visible outcome and decisive evidence.
Then set top-level status to "completed", "in_progress", or "failed" based on that evidence.
completed: all success conditions supported and no unresolved failure.
failed: clear unresolved failure or violated necessary condition.
in_progress: neither verdict is supported, including unresolved conflicting views.
For failed, set failure_id to the matching current failure_cases id or "other" if unlisted. Otherwise use JSON null.
Return only these three JSON fields in order. Replace the example values with your findings.
{"description":"<visible evidence>","status":"<completed|in_progress|failed>","failure_id":null}"""


def verification_sections(*, uses_keyframes: bool) -> list[str]:
    sections = [
        "Task goal\n{task_goal}",
        "Executed subgoal\n{current_subgoal_key}: {current_subgoal}",
        "Identity and previous execution context (reference only)\n{execution_context}",
        "Previously completed subgoal texts before this attempt\n{task_state}",
        "Acceptance criteria for the executed action, including task-specific constraints\n{acceptance_criteria}",
    ]
    if uses_keyframes:
        sections.append("Saved identity references\n{saved_keyframe}")
    sections.extend((
        "Pre-action baseline observations\n{subgoal_start_observations}",
        "Chronological sliding process observations before the final frame\n{recent_observations}",
        "Final post-action observation\n{current_observation}",
    ))
    return sections
