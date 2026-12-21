"""Harness-owned verifier. Init contributes roles and per-subgoal checks as data."""


_VERIFICATION_RULES = """Evaluate only the executed subgoal. Do not select or ground an action.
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
"""

VERIFICATION_PROMPT = _VERIFICATION_RULES + """Return only these three JSON fields in order. Replace the example values with your findings.
{"description":"<visible evidence>","status":"<completed|in_progress|failed>","failure_id":null}"""


def capture_prompt(mode: str) -> str:
    rules = """Apply only the active capture policy. Inspect supplied overall frames in order.
Return keyframe_save as an exact eligible observation ID and keyframe_description as concise text.
Return both as null if no new evidence meets save_when. Skip routine actions and unchanged facts.
Follow description_instruction. Preserve the relevant identities, colors and positions relative to stable
landmarks. Report uncertainty explicitly. Do not invent correspondences, action outcomes or grasp points.
"""
    if mode == "single":
        return rules + "Use the earliest qualifying frame, even if the cue disappears by the final view."
    return rules + """Summarize observed motion in order through the latest eligible frame, relating previous
identities to new positions. Save the first frame satisfying stop_when as the terminal frame.
Also return boolean keyframe_stop_reached, true only when saving that terminal frame."""


def verification_prompt(*, capture_mode: str | None, memory_only: bool) -> str:
    if capture_mode is None:
        return VERIFICATION_PROMPT
    if memory_only:
        return ("The harness has already decided the action outcome. Return only the keyframe fields. "
                "Do not verify or plan.\n" + capture_prompt(capture_mode))
    return (_VERIFICATION_RULES + "Return one JSON object with description, status and failure_id first. "
            "In the same object independently add these keyframe fields for any verdict, "
            "including in_progress and failed. Keep scene changes separate from the verdict.\n"
            + capture_prompt(capture_mode))


def verification_sections(*, uses_keyframes: bool, write_memory: bool = False,
                          memory_only: bool = False) -> list[str]:
    sections = [
        "Task goal\n{task_goal}",
        "Executed subgoal\n{current_subgoal_key}: {current_subgoal}",
    ]
    if not memory_only:
        sections.extend((
            "Identity and previous execution context (reference only)\n{execution_context}",
            "Previously completed subgoal texts before this attempt\n{task_state}",
            "Acceptance criteria for the executed action, including task-specific constraints\n{acceptance_criteria}",
        ))
    if write_memory:
        sections.append("Environment capture policy\n{keyframe_policy}")
    if uses_keyframes:
        sections.append("Saved identity references\n{saved_keyframe}")
    sections.extend((
        "Pre-action baseline observations\n{subgoal_start_observations}",
        "Chronological sliding process observations before the final frame\n{recent_observations}",
        "Final post-action observation\n{current_observation}",
    ))
    return sections
