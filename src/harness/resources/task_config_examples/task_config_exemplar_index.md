# Task Configuration Exemplar Selection Index

## Identify the evidence the current task needs

Start with the current task description, representative goal wording, object roles, and operational notes. Check which of these decisions can be made from the episode goal and ordinary live observations:

- Which action families are needed, what order they follow, and how many times each step repeats.
- Which objects, destinations, or sides each action refers to, and whether their identities are still available when the action is selected.
- Which visible conditions establish success for each action and when the task should stop.

Ordinary localization of a target that the goal already identifies does not require persistent memory. A missing strategy, demonstrated order, or identity that disappears from view may require additional evidence. For each additional source, identify the later decision that would lose necessary evidence without it.

## Select and read examples as needed

This index describes evidence patterns. Your first response must request at least one example through `read_example`; the harness will then disclose the full JSON for the selected IDs. Choose a single exemplar when it provides enough structural guidance. Combine IDs when each covers a separate evidence gap. When the task goal and live views are sufficient, read `task_goal_only` to see the minimal structure. Submit the task configuration only after receiving at least one exemplar.

| ID | Evidence needed | Structure to study |
| --- | --- | --- |
| `task_goal_only` | The goal and live views determine the steps, order, counts, and target identity. Repetition and counting alone do not add a memory source. | A minimal task config and an episode plan instantiated from goal parameters. The worked example uses a bin; the same evidence pattern also covers tasks with a disk, two destinations, or another action sequence. |
| `video_list` | The initial demonstration supplies a strategy, order, or target identity that the goal leaves unspecified. | How First Planning extracts that information, how the ordered reference and any necessary historical grasp identity are carried forward, and how later calls ground in the live scene. |
| `keyframe_single` | A transient cue matters later and a single observation preserves it, such as a highlight before it disappears or a visible identity before occlusion. | How to bind capture to the cue, what to describe, and how the saved observation resolves a later decision. |
| `keyframe_sequence` | A distinct later scene change requires tracking identity across multiple times, such as similar covers swapping positions after occlusion. | How separate observations or ordered captures preserve correspondence through the change, with a justified capture and stopping rule. |

Use a single keyframe when one observation suffices. A cover lowering to hide an object is part of the initial occlusion; it does not by itself establish a later identity change. Combine video and keyframes when the demonstration provides a strategy or order and a separate transient cue supplies a target identity the ordered reference cannot preserve by itself.

## Apply the pattern to the current task

Reuse the field structure and evidence flow. Re-derive the concrete subgoals, actions, argument templates, acceptance criteria, order, stop condition, and all three runtime prompts from the current task materials and trusted action catalog. An example action belongs in the new config only if its effect matches the current task. For example, releasing through a bin opening, placing on a disk, transporting an object while holding it, and releasing it at the current position describe different effects.

Before finalizing, check all three runtime prompts and any output examples for leftover task names, objects, destinations, actions, counts, and stop rules from the reference. Return a new task configuration. Reading an example is a way to resolve a structural question; it does not select that example as the configuration.
