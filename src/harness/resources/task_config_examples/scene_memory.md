# Shared scene-memory examples (task_config.v2)

Every task uses the same scene memory input and output. Choose what to record
from the current task description, rather than choosing an example's task or
assigning an information-source category.

| Example | What it illustrates |
| --- | --- |
| `binfill.json` | Leave the rule list empty when the goal, live views and completed-subgoal history suffice. |
| `pickhighlight.json` | Describe the earliest visible marker-to-cube correspondence, including the marked cubes' colors, landmarks and historical centers. |
| `buttonunmaskswap.json` | Record the initial color-to-position correspondence, then update it with observed cover motion and the settled arrangement. |
| `movecube.json` | Describe the observed demonstration strategy, ordered steps and target identity using the relevant sequence of frames. |

`videorepick.json` is a held-out fixture for combined demonstration tracking
and changing object positions. It is not included in init-planning prompts.
The older `task_goal_*.json` files document the legacy `task_config.v1` contract.

## What init planning specifies

Each `scene_memory_policy.rules` item states `when_to_save` (an observable
event), `summary_instruction` (the facts the runtime summary must contain),
and `later_use` (the task decision that depends on the evidence). Empty rules
mean no anticipated event requires memory. A runtime call may still remember a
newly observed fact if an unforeseen change makes it important for a later step.

## What in-task planning writes and reads

First and follow-up planning both read `scene_memory_policy` and the ordered
`scene_memory` summaries. Each response includes `memory_update`, which is
`null` when there is no new evidence worth keeping, or a single text summary
with the current call's supporting observation IDs.

```json
{
  "observation_ids": ["recent_0_front"],
  "summary": "White disks mark the red cube at back left and the green cube at front right. Their centers in recent_0_front overall are red [245,380] and green [710,640], normalized_1000 from top left."
}
```

The runner validates the observation IDs and stores the summary with the
planning call index and observed subgoal key under
`task_state.json → persistent_facts.scene_memory`. A snapshot can cite one
observation. A demonstration or scene change can cite several. The top-level
follow-up `description` explains action verification, and the `task_state`
prompt input contains only completed-subgoal texts.

Live observation images travel in memory for the current model request. The
episode's scene memory and the `information_sources/ep_<id>/scene_memory.json`
export contain text and provenance only. Historical coordinates need their
source overall view and coordinate convention. Locate each executed grasp
again in the current front view. For real runs, use a new run name when the
init prompt version changes so cached legacy configs are not reused.

## Follow-up camera history

The evaluation runner can limit overall and wrist observations independently.
For example:

```bash
OVERALL_HISTORY_SIZE=5 WRIST_HISTORY_SIZE=2 RUN_NAME=agentic_views_5_2 bash scripts/eval_agentic.sh
```

The equivalent Python options are `--overall-history-size 5` and
`--wrist-history-size 2`. To set limits for just one task, add
`"history_sizes": {"overall": 5, "wrist": 2}` under the task config's
`verification` field. Explicit runner options override the corresponding task
config entry. If neither is set, that view uses `verification.k` when enabled.

Each limit includes the final observation and excludes the separate pre-action
baseline. At least one overall view is required for live grounding. Set wrist
to zero to omit it from the entire follow-up request. Each view retains its
own newest samples at `verification.interval`; an older process timepoint may
show only one view. Short actions can supply fewer observations than requested.
The first planning call keeps its existing initial-observation settings.
The effective limits are recorded in the episode log's `verification_window`.
