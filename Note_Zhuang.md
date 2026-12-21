# Current development: Agentic method

**The current development focus is an Agentic method for RoboMME task
execution.** The new system is being built around an Agentic harness rather
than extending only the fixed Trinity or Oracle Plus inference pipelines. The
harness separates category-level initialization, in-task verification, and
in-task planning/execution, while keeping task configuration and task history
as explicit, readable state.

## Current Agentic framework

![Current Agentic planning, verification, and execution framework](assets/agent_framework_1.png)

The current workflow has three stages:

1. **Init Planning** starts with the task category, task description, trusted
   action candidates, learned operational notes, and a Task Config package. It
   generates a category-level `task_config.v2` and initializes `Task_log`; it
   does not assume an episode-specific task goal.
2. **In-Task Verification** evaluates the executed subgoal from its acceptance
   checks and observation window. It returns evidence, status and failure ID.
3. **In-Task Planning** creates the first plan after reset. Each later planning
   request consumes the verified result, history and live scene. The harness
   validates the next selection and commits the transition once.

### Agentic v2.0.0 development

The first v2 change applies to `task_goal + keyframes` without a video list.
First Planning describes matching reset evidence. The verifier uses the existing
process window to describe later events. Follow-up Planning receives the current
view and text, including evidence from this attempt. Images remain on disk for
review. Goal-only and video-list tasks retain their runtime protocols.
TaskMemory now writes only `task_state.json`. Use the episode and VLM logs
to review earlier decisions and model calls.

The shell launcher defaults to `runs/evaluation/agentic_v2.0/test_v2.0.0`. Use a fresh Init
config with v54. See the [v2 development notes](docs/agentic_v2_plan.md) for
the three-task command, capture rules, local tests and pending evaluation.

### Agentic v1.3 development checklist

Both planning phases receive Init's ordering rules and stop condition directly.
The harness assigns each planned step a stable ID and maintains its status.
Follow-up planning receives a preview of the sequence after verification,
completion order, the last executed ID and up to three prior failures. All
response retries see the same preview. A validated choice commits the change
once. The planner selects an open ID, adds a step with `NEW`, or returns `STOP`.

The v1.3 baseline is `runs/evaluation/agentic_v1.3/test_v1.3.6`. All tasks
use a 15 mm adjacent-depth threshold for `compact_colored` targets. The
run configuration and summary record this under `compact_colored_segmentation`.
Use a fresh run directory to keep the previous segmentation results separate.

The v53 Init prompt generates `task_config.v2` files. For repeated operations, Init
requests a shared ordinal for all steps within each cycle. First Planning checks
that the final cycle is complete before adding finishing steps. See the
[v1.3 checklist](docs/agentic_v1.3_plan.md) for evaluation and remaining work.

### Agentic v1.2 development plan

See the [v1.2 development plan](docs/agentic_v1.2_plan.md) for the comparison
protocol, logging layout and proposed work on conditional planning, recovery,
smaller verifiers and asynchronous execution. In v1.2.2, Init generates two planning
prompts, object identities and subgoal-specific constraints. The harness builds
the independent verifier from the executed action's knowledge and those task
semantics. Verification and planning still use the same model instance.

The v1.2.2 comparison used the v49 Init prompt. The figure above predates
the three-state verification rules.

### Acceptance inherited from v1.1

- Init supplies only task-specific `success_conditions` and `failure_cases`.
  Each case contains an `id` and an observable `condition`. Both arrays may
  be empty when the action already specifies everything needed.
- The harness adds the executed action's checks and visual guidance from
  [acceptance_knowledge](src/harness/resources/acceptance_knowledge/).
  The verifier receives the resulting checks for the current subgoal.
- The VLM reports `completed` when all necessary conditions hold, `failed`
  for a demonstrated unresolved failure and `in_progress` otherwise.
  The latter retains the current step for another attempt. For a release, the
  evaluator requests correction on the same evidence without re-execution.
  Exhausting the correction budget ends the episode with an error.
- Verifier JSON includes `failure_id`. A failed attempt uses a current case
  ID or `other` for an unlisted failure. Other statuses use JSON null.
  Check `episode_log/ep_<id>.json` for decision history and
  `task_state.json` for `last_verification`. The run configuration pins the knowledge
  library digest so a changed library requires a new run.

### Follow-up progress and recovery in v1.2.1

In `test_v1.28`, PickXtimes episodes 7 and 11 both had correct five-cycle
initial plans. After the second placement, the follow-up planner selected the
fifth pickup. TaskMemory appended the new step and both runs pressed the button
after only three placements.

In v1.2.1 the harness supplied verified counts, a planning mode and a
suggested successor. Conflicts such as early stopping or another release
with an empty hand triggered a planning correction. In v1.3 the planner
decides when to stop and the empty-hand check remains in TaskMemory.

## Benchmark submodule synchronization

`third_party/robomme_benchmark` is a Git submodule. The PL repository records
one exact benchmark commit rather than copying the benchmark files or following
the tip of a branch. Its configured URL is the personal fork
`https://github.com/Lirong-Zhuang/robomme_bm_for_zhuang.git`; the source team's
repository must not be used as the push target.

When a benchmark change is made locally, first commit and push it to the
benchmark fork. Then return to the PL repository, commit the updated submodule
pointer, and push the PL branch. The benchmark commit must be pushed before the
PL pointer so that another machine can fetch the referenced commit.

After those changes have been pushed, update the server from the PL repository
root with:

```bash
git pull --ff-only origin dev_agentic
git submodule sync --recursive
git submodule update --init --recursive
```

After switching PL branches, update just the benchmark to the commit pinned by
the current branch. For example, `dev_agentic` and the `rep*` branches can pin
different benchmark commits.

```bash
git submodule update --init -- third_party/robomme_benchmark
```

Verify the result with:

```bash
git status --short
git submodule status third_party/robomme_benchmark
```

`git status --short` should have no output. The benchmark SHA should match the
commit recorded by the PL repository, with a blank prefix rather than `+` or
`-`. If the server shows a diff that replaces the new benchmark SHA with an old
one, do **not** commit that diff: it means the PL pointer was pulled but the
submodule working directory was not updated. Run the synchronization commands
above instead. If that reverse pointer was already staged, unstage it with:

```bash
git restore --staged third_party/robomme_benchmark
```

The following one-time server configuration makes normal Git operations recurse
into submodules, but the explicit `sync` and `update` commands above remain the
safest deployment procedure:

```bash
git config submodule.recurse true
git config fetch.recurseSubmodules on-demand
```

Do not use `git submodule update --remote` for deployment. It may follow a
remote branch tip instead of checking out the exact benchmark commit pinned by
the PL repository. Before updating, check
`git -C third_party/robomme_benchmark status --short` and preserve any genuine
server-side changes rather than overwriting them.

# Trinity

**Base version: Trinity v2.2. Current development branch: Oracle Plus.**

This branch implements the Trinity pipeline for memory-based robot tasks. The
pipeline has three cooperating components: a Manager that predicts the current
subgoal, an Executer that performs the action, and a Reporter that determines
whether the subgoal has completed.

## Version overview

Trinity v0 is the first attempt to divide the system into the three-part
Manager-Executer-Reporter framework. Trinity v2.1 changes the Reporter from a
single current observation to a rolling window of multiple overall-camera
observations. The current Trinity v2.2 builds on the v2.1 temporal input and
adds the wrist-camera view, so every Reporter observation contains an overall
and wrist image pair.

The table below keeps only the best result for each compared version from the
provided experiments.

| Version | Best experiment | Average success rate | Main configuration |
| --- | --- | ---: | --- |
| Baseline | `Baseline_v4` | 0.78 | The VLM Predictor is fine-tuned on a single task; the VLA uses the RoboMME team's released multi-task fine-tuned model. |
| Trinity v0 | `Trinity_v0.7` | 0.80 | Best result from the initial Manager-Executer-Reporter framework; the Reporter uses a single-frame observation and the Executer uses the RoboMME multi-task fine-tuned model. |
| Trinity v2.1 | `Trinity_v2.1.7` | 0.78 | The Reporter uses multiple overall-camera frames instead of judging the current state from only one frame; the best run also uses a Reporter success buffer. |
| Trinity v2.2 | `Trinity_v2.2.1` | **0.84** | `k=3`; each Reporter observation contains paired overall and wrist views. |

Trinity v1 is intentionally omitted from the comparison table. It was a
standalone test of Reporter debounce rather than a directly comparable version.
That debounce behavior has since evolved into the `REPORTER_DEBOUNCE` switch in
`scripts/eval.sh`, so it can be enabled or disabled independently during eval.

For the current v2.2 implementation, the default Reporter prompt is
`dual_view_temporal_v3`: an overall/wrist init pair plus up to three recent
Reporter-call pairs. Manager and Reporter prompts are selected explicitly, and
prompt metadata is written to datasets and evaluation results.
`FRAMEWORK_VERSION` is now an output label; features such as debounce, prompt
version, history size, and the gripper gate are controlled by their own
configuration values.

### Trinity v2.2 architecture

![Trinity v2.2 architecture](assets/trinity-v2.2-architecture.png)

In this diagram, $O_t$ denotes the current-frame **overall observation**.
`OBS` denotes one paired **overall + wrist observation** used by the Reporter:
`OBS_init` is the paired observation captured when the current subgoal starts,
and `k-OBS` is the rolling window of the latest $k$ paired observations. The
current v2.2 configuration uses $k=3$.

## Oracle Plus: 27B VLM high-level action control

Oracle Plus replaces Trinity's Manager, Reporter, and VLA Executer at inference
time with one Qwen3.8-27B VLM. The VLM observes the task goal plus temporal
overall images (or the original paired overall/wrist images when enabled) and
returns strict JSON containing `completed`,
`next_subgoal`, an optional target `point=[y, x]`, and optionally a visual
`description`. The VLM does not output a Python function name. A task-specific
keyword matcher deterministically maps the subgoal to a trusted RoboMME MPLib
function, which produces the robot's low-level trajectory.

This implementation deliberately does **not** use `multi_choice`. Each task has
its own prompt, subgoal-keyword mapping, and parameter-binding
adapter. The adapter turns the program-resolved function name and pixel target
into a concrete simulator object. This prevents the model from invoking
arbitrary Python functions or passing fabricated simulator objects.

### Current execution path

```text
task goal + overall observations
                |
 robomme eval WebSocket client
                |
      msgpack request (image paths)
                |
 robomme-qwen38 Qwen3.8-27B server
                |
 description? + completed + next_subgoal + point (JSON)
                |
 task-specific subgoal keyword matcher
                |
 task-specific validated action adapter
                |
     RoboMME MPLib high-level function
                |
       dense simulator observations
```

The initial call predicts a complete proposed subgoal sequence and its first
subgoal. Each follow-up call compares a fixed observation captured immediately
before the current subgoal first became active with up to three continuous recent
overall observations, judges whether the active
subgoal completed, and either repeats it or advances. Every response is parsed
as JSON; the active subgoal must match exactly one trusted keyword rule before
execution. For grounded actions, the VLM point is expressed as `[y, x]` in the latest overall
image. As in Oracle Planner, RoboMME projects candidate-object world positions
into the image and selects the candidate whose projected center is closest to
the requested point.

### Implemented scope

The live eval currently supports the four Counting tasks (`BinFill`,
`PickXtimes`, `SwingXtimes`, and `StopCube`) plus `ButtonUnmask`,
`PickHighlight`, and `MoveCube`. Each has its own prompt, keyword mapper,
point-action registry, and concrete environment-object adapter. `StopCube`
uses the benchmark's incremental absolute-timestep checkpoints so the VLM can
reassess the moving cube before the timed button press.

RoboMME contains 22 public high-level functions in
`subgoal_planner_func.py`, but they are not all safe drop-in actions: several
are helpers, recovery operations, intentional failures, or require different
object parameters. Every additional task must therefore add a prompt, an
explicit keyword-to-function mapping, and an adapter before it becomes
selectable. An
unsupported task fails at startup instead of silently falling back to Oracle
choices.

| Component | Oracle Plus implementation |
| --- | --- |
| Model | Qwen3.8-27B FP8 through ms-swift, thinking disabled |
| Model environment | micromamba `robomme-qwen38`; dedicated WebSocket process |
| Evaluation environment | micromamba `robomme`; RoboMME, ManiSkill, SAPIEN, and MPLib |
| Simulator action space | `joint_angle`; trajectories are emitted internally by MPLib |
| Process connection | WebSocket + msgpack, following the existing VLA server/client lifecycle |
| Action selection | Program maps VLM subgoal keywords to a trusted function; VLM emits no action name |
| Description variants | `VLM_INCLUDE_DESCRIPTION=true/false` selects one of two strict prompt/output schemas |
| Target grounding | VLM pixel `[y, x]`; nearest projected candidate object, matching Oracle Planner |
| Views | Fixed subgoal-init observation plus a recent sliding window; overall-only by default, while `VLM_INCLUDE_WRIST=true` also supplies both groups' wrist images |
| Current task coverage | `BinFill`, `PickXtimes`, `SwingXtimes`, `StopCube`, `ButtonUnmask`, `PickHighlight`, `MoveCube` |
| Logs | Prompts, image paths, raw/parsed response, selected function, execution info, final status, eval-process RSS/cgroup OOM counters, other-process/eval GPU memory, VLM single-step latency, and VLM-to-mapped-action request time |

Run the evaluation from the repository root with:

```bash
bash scripts/eval_oracle_plus.sh
```

The launcher uses `/data/public/qwen/Qwen3.8-27B-FP8` by default. It starts
`scripts/serve_oracle_plus_vlm.py` inside `robomme-qwen38`, waits for the
WebSocket port, then runs `examples/robomme/eval_oracle_plus.py` inside
`robomme`. Configure task, episode IDs, repeats, GPU, model path, endpoint,
result name, and `VLM_INCLUDE_DESCRIPTION` at the top of the shell script.
Results are stored under `runs/evaluation/oracle-plus/<run-name>/` as one JSON
record per episode plus `summary.json`; the exact VLM input images are retained
beside each episode log for auditing. The VLM server log is stored under
`runs/evaluation/oracle-plus/server_logs/`.

With `OVERWRITE=false`, rerunning the launcher with the same run name resumes a
partial evaluation: completed repeat/task/episode entries in `episodes.jsonl`
are preserved and skipped, while entries whose latest status is `error` are
retried. `run_config.json` prevents results from different model, prompt, or
evaluation settings from being mixed. Set `OVERWRITE=true` only to delete the
existing run directory and start that run name again from scratch.

During evaluation the terminal shows one live episode progress bar per task.
The bar reports only the task name, completed/total episodes, and percentage;
separate status lines report init planning, in-task planning, execution, and
verification transitions.
Detailed evaluator output is redirected to
`runs/evaluation/agentic_v2.0/server_logs/<run-name>_eval.log`. Each task/repeat
stores the exact overall/wrist request images under `images/ep_<id>/`, annotated
rollout videos under `videos/`, and one complete raw/parsed VLM trace per episode
under `vlm_logs/`. Tasks that receive a pre-recorded demonstration additionally
store that demonstration-only video under the sibling `example/` directory; the
new-execution initial state is excluded from this video, while the rollout in
`videos/` starts at that new-execution initial state and excludes demonstration
frames. The per-repeat layout is:

```text
<run-name>/<TaskName>/repeat_<repeat_id>/
├── images/
│   └── ep_<episode_id>/
│       ├── call_0/
│       ├── call_1/
│       └── episode.json
├── videos/
│   └── <TaskName>_ep_<episode_id>_<status>_<goal>.mp4
├── example/                         # only for tasks that view a demonstration
│   └── <TaskName>_ep_<episode_id>_example_<goal>.mp4
└── vlm_logs/
    └── <TaskName>_ep_<episode_id>.json
```

`progress.json` is
updated after every episode; `log.json`, `summary.json`, and `episodes.jsonl`
provide final aggregate and per-episode machine-readable results.
`summary.json` and `log.json` report one total `episodes` count, one
`episodes_per_task` count, the overall `success_rate`, a compact
`task_success_rates` mapping, and detailed `task_summaries`. Results are
aggregated by task across repeats; there is no separate repeat summary.

## 1. Build the dataset

The QwenVL builder writes the processed dataset under
`<preprocessed_data_path>/qwenvl/`. The training JSONL files are:

```text
qwenvl/simple_subgoal_train.jsonl
qwenvl/grounded_subgoal_train.jsonl
```

### `data/` and `runs/` layout

All paths below are relative to the repository root. Names in angle brackets
are supplied by the corresponding build, training, or evaluation command.

```text
data/
├── robomme_data_h5/                         # optional local raw RoboMME HDF5 data
│   └── <TaskName>.h5
├── robomme_preprocessed_data/               # Executer training dataset
│   ├── data/
│   │   └── <sample_id>.pkl
│   ├── features/
│   │   └── episode_<episode_id>/
│   │       ├── token_emb_<step>.npy
│   │       └── kept_indices.json
│   └── meta/
│       └── stats.json
└── trinity_preprocessed_data/               # Manager training datasets
    └── <manager_dataset_name>/
        └── qwenvl/
            ├── images/
            │   ├── <TaskName>_ep<episode>_step<step>.png
            │   └── <TaskName>_ep<episode>_video.mp4
            ├── simple_subgoal_train.jsonl
            └── grounded_subgoal_train.jsonl

runs/
├── assets/
│   └── mme_vla_suite/                       # Executer normalization/assets data
├── ckpts/
│   ├── manager/
│   │   └── <manager_run_name>/
│   │       └── <version>/
│   │           └── checkpoint-<step>/       # Manager LoRA checkpoint
│   ├── executer/
│   │   └── <executer_run_name>/
│   │       └── <step>/                      # newly trained Trinity Executer
│   └── mme_vla_suite/
│       └── symbolic-simple-subgoal/
│           └── 79999/                       # legacy rep Executer checkpoint
└── evaluation/
    ├── server_logs/
    └── <executer_name>/
        └── <evaluation_run_name>/             # e.g. trinity_v2.2.2
            ├── summary.json                   # aggregate of all seeds/repeats
            └── seed<seed>/
                └── repeat<repeat_id>/
                    ├── progress.json
                    ├── log.json
                    └── <TaskName>/
                        ├── frames/
                        │   ├── overall/
                        │   │   └── ep<episode_id>/
                        │   │       └── step_<step>.png
                        │   └── wrist/
                        │       └── ep<episode_id>/
                        │           └── step_<step>.png
                        ├── manager_logs/
                        │   └── <TaskName>_ep<episode_id>.log
                        ├── reporter_logs/
                        │   └── <TaskName>_ep<episode_id>.log
                        └── videos/
                            └── <evaluation_video>.mp4
```

During an episode, Reporter also creates
`<TaskName>/init_frames/ep<episode_id>/{overall,wrist}/` for the active init
pair. That episode directory is deleted when evaluation of the episode ends.

### Build all `.h5` files

Omit `--tasks` to process every `.h5` file directly under
`--raw_data_path`:

```bash
uv run python scripts/build_dataset.py \
  --dataset_type manager_qwenvl \
  --raw_data_path /data/public/RoboMME \
  --preprocessed_data_path data/trinity_preprocessed_data/manager_all_data
```

### Build only specified tasks

Use `--tasks` followed by one or more task names. This example processes only
the `BinFill` dataset:

```bash
uv run python scripts/build_dataset.py \
  --dataset_type manager_qwenvl \
  --raw_data_path /data/public/RoboMME \
  --preprocessed_data_path data/trinity_preprocessed_data/manager_binfill_data_1 \
  --tasks BinFill
```

For multiple tasks, list their names separated by spaces, for example:

```bash
--tasks BinFill PickXtimes
```

Add `--visualize` only when visualization MP4s are needed. Keyframe duplicate
training samples are generated whether or not visualization is enabled.

### Build Reporter data

Reporter data uses the same selected frames and transition-frame duplication
as the QwenVL Manager builder. Within each subgoal span, the first observation
is the subgoal start frame. Selected intermediate observations are labelled
`{"success": false}` and the subgoal transition observation is labelled
`{"success": true}`. The terminal episode frame is excluded because the live
Reporter is not called after the environment terminates. Each subgoal owns a
capacity-`k` sliding window containing only Reporter-call observations, not
adjacent raw timesteps. The default is `k=3`. Every observation contains an
overall/wrist pair. The window grows naturally from one pair to three pairs,
then rolls at capacity. It is cleared immediately when the subgoal completes.

```bash
uv run python scripts/build_dataset.py \
  --dataset_type reporter_qwenvl \
  --raw_data_path /data/public/RoboMME \
  --preprocessed_data_path /home/zhuanglr/robomme_pl_for_zhuang/data/trinity_preprocessed_data/reporter_data \
  --reporter_history_size 3
```

The builder writes:

```text
reporter_data/reporter_qwenvl/images/
reporter_data/reporter_qwenvl/images/overall/
reporter_data/reporter_qwenvl/images/wrist/
reporter_data/reporter_qwenvl/simple_subgoal_train.jsonl
reporter_data/reporter_qwenvl/grounded_subgoal_train.jsonl
```

Each JSONL row contains `system`, `user`, and `assistant` messages plus 4, 6,
or 8 images by default: init overall/wrist, followed by one to three
Reporter-call overall/wrist pairs ordered oldest to newest with the current
observation last. The prompt is imported from the same shared module as live
Reporter inference, preventing training/inference prompt drift.

Before training, select the simple or grounded JSONL and GPU settings near the
top of `scripts/finetune_reporter.sh`. `REPORTER_HISTORY_SIZE` must match data
generation; the script validates the first row before starting training.
Then run:

```bash
bash scripts/finetune_reporter.sh
```

To evaluate a trained LoRA, set `REPORTER_ADAPTER_PATH` in `scripts/eval.sh`
to the generated checkpoint directory and keep `REPORTER_HISTORY_SIZE` equal
to the training value. Adapters trained with the old single-view media layout
should not be reused.

### Select the Qwen backbone

Manager/Reporter fine-tuning and evaluation support these local backbones:

- `Qwen3-VL-4B-Instruct`
- `Qwen3-VL-8B-Instruct`

Select one by name; its path is resolved as
`/data/public/qwen/<QWEN_BACKBONE_NAME>`:

```bash
QWEN_BACKBONE_NAME=Qwen3-VL-8B-Instruct bash scripts/finetune_manager.sh
QWEN_BACKBONE_NAME=Qwen3-VL-8B-Instruct bash scripts/finetune_reporter.sh
```

Set `QWEN_BACKBONE_ROOT` to change the common parent directory, or set
`QWEN_BACKBONE_PATH` as an explicit full-path override. Make sure each LoRA
adapter is evaluated with the same backbone size used for its training.

During evaluation, Manager and Reporter are independent. Set
`MANAGER_QWEN_BACKBONE_NAME` and `REPORTER_QWEN_BACKBONE_NAME` separately in
`scripts/eval.sh`; each also has its own `*_ROOT` and optional `*_PATH`
override next to the corresponding Manager or Reporter configuration.

## 2. Train the VLM subgoal predictor with tmux

Before training, set `DATASET_PATH`, `RUN_NAME`, `OUTPUT_DIR`, and, if needed,
`CUDA_VISIBLE_DEVICES` in `scripts/finetune_vlm_subgoal_predictor.sh`.

Create and enter a named tmux session:

```bash
tmux new -s vlm_train
```

Initialize micromamba and activate the `robomme` environment inside that
session:

```bash
micromamba activate robomme
```

Then start training:

```bash
bash scripts/finetune_vlm_subgoal_predictor.sh
```

Detach without stopping training by pressing:

```text
Ctrl-b, then d
```

List running tmux sessions and check whether the training session still
exists:

```bash
tmux ls
```

Enter the training session again:

```bash
tmux attach -t vlm_train
```

If the session is already attached elsewhere, detach it there and attach it
to the current terminal:

```bash
tmux attach -d -t vlm_train
```

After training has finished, the session can be closed from inside it with
`exit`, or from another terminal with:

```bash
tmux kill-session -t vlm_train
```

## 3. Evaluation

Before evaluation, edit the **Evaluation configuration** section near the top
of `scripts/eval.sh`. In particular, check:

- `EVAL_PRESET`
- `EXECUTER_CKPT_ID`
- `EXECUTER_SEEDS` and `NUM_REPEATS`
- `ONLY_TASKS` and `NUM_EPISODES`
- the Manager and Reporter adapter paths
- `MANAGER_PROMPT_VERSION` and `REPORTER_PROMPT_VERSION`
- `MANAGER_QWEN_BACKBONE_NAME` and `REPORTER_QWEN_BACKBONE_NAME`
- `REPORTER_HISTORY_SIZE` (must match Reporter training)
- `EXECUTER_GPU_ID` and `MANAGER_REPORTER_GPU_ID`
- `FRAMEWORK_VERSION`, `RUN_NAME`, and `SAVE_DIR`
- `REPORTER_DEBOUNCE` (`true`/`false`, independent of `FRAMEWORK_VERSION`)
- `REPORTER_GRIPPER_GATE` and its position thresholds when the optional pickup
  verification is enabled

Run the evaluation from the repository root:

```bash
bash scripts/eval.sh
```

The script evaluates every configured seed/repeat pair sequentially. It starts
a fresh policy server for each pair, writes the individual result under
`<SAVE_DIR>/<executer_name>/<evaluation_run_name>/seed<seed>/repeat<repeat>/`,
updates `summary.json` in the evaluation-run directory, and stops the server
automatically. Re-running with `OVERWRITE=false` resumes incomplete episodes.
Each completed run's `log.json`, and its corresponding item in the aggregate
summary's `runs` array, records only the GPU ID, total memory, pre-launch
occupied memory, and that eval's average process memory as one-decimal `GB`
strings. GPU statistics are not averaged across evals, and a GPU metadata
collection failure does not stop evaluation.
