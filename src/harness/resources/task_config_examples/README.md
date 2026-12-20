# Task-config examples organized by information source

The active `task_config.v2` examples are named by how evidence is acquired and
retained, rather than by task name:

- `task_goal_only.json`
- `task_goal_plus_video_subgoal_list.json`
- `task_goal_plus_keyframes_single_reference.json` for one saved frame
- `task_goal_plus_keyframes.json` for evidence that spans multiple events

Use this index to infer the sources the current task needs, then consult the
examples for structure. The examples are non-exhaustive. Use one if it covers the
needed structure, or combine complementary patterns from multiple examples.
The multi-frame example is available only when the current task description
explicitly documents a separate scene transition relevant to matching the target
across time. A cover returning to hide the target completes the initial covering
event. For that event alone, save one reference as soon as it identifies the
target, when a retained reference is needed.

Each file is a worked structural and writing-style example. The init planner must
still infer a new config for the current task; it must not copy an example as the
current task's config or treat an example as an episode plan. An example must not
contain a concrete episode goal, current observations, or generated runtime state.
The represented tasks illustrate several metadata-acquisition patterns. When
the current task is a different task, every task-specific subgoal, action mapping,
argument, ordering rule, acceptance criterion, object role, note, keyframe event,
and runtime prompt must be generated anew from the current task inputs. Renaming an
example's task or objects is not an acceptable generated config.

Each subgoal adds only task-specific acceptance checks. Use success_conditions
for individual necessary facts and failure_cases for objects with id and condition.
Prefix task-specific failure IDs with `task_`. Both arrays may be
empty. The harness supplies action checks, known failures and visual guidance.
The verifier returns failure_id from the current checks or other for a clear
unlisted failure. Use JSON null for completed and in_progress.

Init generates only `first_planning` and `followup_planning` in `vlm_prompts`.
Top-level `verification` configures camera sampling. The harness independently
renders the verifier using the executed action's trusted rules, `object_roles`
and the current subgoal's task-specific checks. Separate the manipulated object
from its destination. For BinFill leave both `solve_put_into_bin` acceptance
arrays empty. Its entry and disappearance rules apply only to that action.
For tasks using only `task_goal`, the planner normally sees the current overall
image. Demonstration and keyframe tasks retain their visual references.

- `first_planning` is called once before any subgoal has executed. It performs no
  verification. It builds the concrete sequence currently inferable from the
  available sources and returns its first `next_subgoal_key`, instantiated subgoal
  text, arguments, and a separate `grounding` object for that selected action.
  Every sequence entry uses the same three fields. For a grasp in a video-derived
  list, its arguments include a `grasp_reference` with the target's coordinates
  and visible color in the execution-start overall image.
- `followup_planning` consumes the validated `{verification_result}` together
  with the completed subgoals in `{task_state}` and prior `{recent_failures}`.
  Both histories exclude this attempt. Apply the verdict once. The planner
  infers remaining work from the task rules, history and live evidence and
  selects the next key, text, arguments and current-image grounding. For
  keyframe tasks it also selects keyframe_save and returns keyframe_description
  describing the saved frame, or null if none. Keep task-specific sequencing
  rules in the system prompt and labeled inputs in the user template. Only
  `completed` counts toward the goal. On `in_progress`, preserve the current
  key, text, arguments, identity and repetition while updating the live point.
  A point supplied for a conflicting target is discarded before validation.

Only the selected grasp requires VLM `grounding`. The harness renders its role,
color policy, and coordinate convention from the action catalog and runner settings.
Points mark grasp centers on `current_front`. Other actions use `not_required`;
the executor reads any needed non-grasp geometry from the simulator. The model
still selects the action, target identity, and semantic arguments such as side.
Each stored grasp reference identifies its frame as `execution_start_overall`
and uses `normalized_1000` coordinates. It stays fixed in the ordered list.
Match it to live evidence before grounding the current grasp; a moved target
needs a new live point while its original reference remains in the list.

Each top-level subgoal has a unique stable `subgoal_key`. The VLM never outputs an
action name. The harness resolves `subgoal_key` to the task config's trusted action
and acceptance criteria, validates the instantiated text, and rejects unknown or
mismatched keys.

Object identity and operational notes are intentionally separate:

- `object_roles` is a minimal runtime glossary. Add an entry only when omitting its
  visible identity could cause the VLM to confuse interactive objects or choose,
  execute, or verify the wrong object. Each entry contains exactly `role` and
  `identity`. Generic identities already unambiguous from `task_goal`, observations,
  action names, and subgoal text may be omitted.
- `task_notes` contains only non-obvious rules that can change planning, execution,
  memory maintenance, or verification. It is not an object glossary and must not
  restate the task description or facts reliably available from runtime inputs.
- Applicable entries from both fields are inlined into the generated first and
  follow-up system prompts. Neither field is passed as a runtime placeholder.

Runtime memory is split into two files inside each episode directory:

- `task_state.json` is the complete, atomically replaced internal working state used
  for execution and recovery. It is not copied into a follow-up prompt. The runtime
  derives `{task_state}` as only an ordered JSON list of previously completed
  subgoal text strings; current/in_progress/failed subgoals, coordinates, grounding,
  action details, paths, and event metadata are excluded.
- `{recent_failures}` contains up to three prior failed executions, oldest first.
  Each entry records the subgoal instance, key, text, attempt number, failure ID
  and verification description. Rejected model replies never add entries.
- `task_events.jsonl` is an append-only detailed event log read only for audit,
  recovery, or explicit history lookup.

`harness.task_memory.TaskMemory` owns both files and provides first-plan commit,
action-event recording, combined verification/transition commit, current action and
acceptance lookup, compact follow-up input construction, and filtered event queries.
Video-derived facts and keyframe descriptions declare a `task_state_field` under
`persistent_facts`; `set_task_state_field()` writes that compact value and appends
the same update to the detailed event log.

Only configs with a non-empty `keyframes` list add `keyframe_save` to every first
and follow-up planner result. Its value is either `null` or an exact observation ID
supplied by the execution loop. `TaskMemory.save_keyframe_selection()` validates
that ID against the loop's trusted ID-to-image-path mapping and stores the resolved
image reference at the configured `task_state_field`. It never accepts a VLM-invented
path and does not copy or move the underlying image file.

Use multiple keyframes (a `sequence` or several `single` policies) only when
both conditions hold:

1. The current task description or supplied operational notes explicitly state
   that the scene undergoes a distinct later change after the initial reference
   is available, such as visually similar objects swapping positions after
   targets have been covered.
2. Evidence at multiple times is needed to recover the target correspondence
   or make a later decision. One reference frame and ordinary observations
   are insufficient.

Before choosing multiple frames, locate the sentence in the current task text
that describes the later change. The examples show how to retain evidence for
such events. If a cover is lowered or returns to its original position over a
target, that movement is part of the initial covering event. When the task text
ends there, retain exactly one pre-cover `single` frame with `frame_count: 1`
if the earlier identity must be remembered. An additional policy requires the
current task text to explicitly describe a separate change after covering, such
as an occluding object moving again or switching places with another one.

For an active policy, select an eligible frame in the first planning call that
receives one. Compare the chronological process frames and the final outcome
against `save_when`. When a transient cue disappears in the final image, select
the earlier matching process frame in that same call. For single capture, choose
the earliest supplied frame that satisfies the full condition.

Multiple keyframe policies can coexist in one episode. Each
`capture_mode: "single"` policy uses `frame_count: 1` and stops after one save.
`capture_mode: "sequence"` uses `frame_count` greater than one as a safety upper
bound, requires an observable `stop_when`, and may append one matching observation
on each planning call until `stop_when` is satisfied or the upper bound is reached.
The first observation satisfying `stop_when` is retained as the terminal frame when
capacity remains. Existing partial sequence evidence does not close an otherwise
active policy. Every keyframe policy sets `save_description: true`, and every
retained observation must have the description requested by
`description_instruction`.

Those configs also add `{keyframe_policy}` to their user prompts. TaskMemory builds
this runtime object directly from the applicable `task_config.keyframes[index]`
entry and adds a `task_config_ref` such as `task_config.keyframes[0]`. Consequently,
the exact `save_when`, view, capture, description, and destination settings are
visible in every relevant user message without relying on a system-prompt paraphrase.
The runtime marks whether that policy can still accept a save. Once full, further
save requests are logged and ignored without interrupting execution.
They additionally receive `{saved_keyframe}` explicitly: `null` before capture. A
single policy then receives one retained image-placeholder reference, trusted image
path, observation ID, and description. A sequence policy receives its ordered saved
observations and descriptions together with `saved_count`, the frame-count upper
bound, and the stop condition. Saved evidence from other policies is supplied
alongside that input when available. Video-list configs similarly receive the locked ordered list as
`{video_subgoal_list}` on every follow-up call. Their system prompts mark these
objects, together with `task_goal`, as mandatory subgoal-planning references.

The JSON files store prompt newlines as `\n`, as required by strict JSON. To view
one prompt as normal formatted text without changing what the VLM receives, run:

```bash
jq -r '.vlm_prompts.first_planning.system_prompt' \
  src/harness/resources/task_config_examples/task_goal_only.json
```

## Inferring sources and choosing a reference example

Determine whether a future concrete `task_goal`, in the format illustrated by the
representative task-goal examples, contains enough information to uniquely
construct every concrete subgoal. Test all of the following:

- the required `subgoal_key` or semantic subgoal type;
- its trusted action mapping;
- the number and order of subgoals;
- every argument value needed to instantiate the subgoal; and
- the semantic target identity or cross-time object correspondence needed to choose
  the correct currently visible object.

Ordinary visual localization of an object already named unambiguously by
`task_goal`, such as finding the currently visible green cube, is not missing
metadata and does not by itself justify video or keyframe memory. A target identity
or correspondence is missing metadata when it cannot be recovered from the current
goal and current observations alone, for example which visually similar container
previously covered a requested cube.

1. Use `task_goal` alone when it and ordinary current observations for live
   localization uniquely supply every item above.
2. Include `video_subgoal_list` when a demonstration supplies a necessary fact
   unavailable from the goal, ordinary runtime observations, or other retained
   sources. Examples include the strategy, subgoal order, and target identity.
   Encode those facts in the ordered subgoal list for later calls.
3. Include `keyframes` when a frame from the initial demonstration or live execution
   preserves task-relevant visual evidence needed later for planning or verification.

For each proposed source, ask which required decision would lack evidence if
that source were omitted. Combine sources only when each fills a gap.
Consult complementary examples when needed, and derive the plan and capture
conditions from the current task.

## Why the current examples use these profiles

### `task_goal_only.json` — represented by BinFill

BinFill task goals explicitly state the requested cube colors, their counts, and
that the button must be pressed after the placements. Those values are sufficient
to expand the goal into alternating pickup and bin-placement subgoals followed by
one button-press subgoal. No demonstration-derived strategy or transient visual cue
is required to decide the subgoal sequence.

### `task_goal_plus_video_subgoal_list.json` — represented by MoveCube

The MoveCube task goal asks the robot to reproduce the manner shown previously but
does not say whether that manner was tool hooking, closed-gripper pushing, or
pick-and-place. This missing choice changes both the action names and the ordered
subgoals. The planner must therefore inspect the initial demonstration, extract one
ordered strategy-specific subgoal list, and retain that list for execution.
Its grasp steps store a `grasp_reference` per target with the execution-start
grasp center and observed color. The first planner predicts these for all
planned grasps. The follow-up planner uses the saved reference to locate the
correct target in its current view.

The demonstration may also determine which visible instance to grasp when the
goal already gives the action order. In that case retain each demonstrated
correspondence and its execution-start grasp reference in the ordered list.

### `task_goal_plus_keyframes_single_reference.json` — represented by PickHighlight

PickHighlight automatically displays white disks beneath target cubes during
an early episode window. One `single` policy preserves the first supplied
overall frame that clearly shows the disks and the cubes they mark. Verify the
button press from the downward press in the wrist process frames and the
gripper's withdrawal in a later frame. The disks identify the pickup targets.
When the final frame has lost the disks, save the matching process frame in
the same call.

### `task_goal_plus_keyframes.json` — represented by ButtonUnmaskSwap

ButtonUnmaskSwap requires two kinds of eval-time visual memory. One transient view
preserves the colored-cube positions before visually similar containers hide them.
The containers then swap while the cubes remain hidden, so an ordered sequence must
propagate each initial identity to its final container position. The worked config
therefore demonstrates both a single policy and a sequence policy under the same
`task_goal + keyframes` source profile.

Apply both conditions above before transferring this sequence pattern. The
relevant change is the explicitly described relocation of the already covered
targets. Capture the initial reference before the cover hides the target.
For the later relocation, retain matching process frames as soon
as the motion is visible and preserve the first settled frame as the sequence end.

These files are also gold/reference outputs and end-to-end smoke-test fixtures. For
an inference experiment, select a structural example based on the needed evidence
and how it is passed to the planner, or use the no-example prompt variant with
`use_task_config_example=False`.
