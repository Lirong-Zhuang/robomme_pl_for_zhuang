# Harness v1 冗余优化版本记录

当前服务器与本地评估代码已恢复至批次 2 完成时的 v42 `0a2e4b0`。3A 和 3C-1 为历史实验。服务器上的 3C-1 代码归档于 Git stash `3aa963da884afbabf68f52971134fb755f20b25b`。

## 3C-1 运行记录（2026-12-12）

- 工作基线为 v42 `0a2e4b0`。服务器 3a 工作树改动已归档至 Git stash `027ef71d74a8b8d9fd624896bbb87bc248e9c0ae`。基线和 3a 的原评估目录继续作为历史数据。3a1、3a2、3a3 的成功数分别为 175、156、151／300，参考基线为 174／300。这三项均未合入。
- 3C-1 由 `OMIT_FOLLOWUP_GROUNDING=true` 启用。Follow-up 只让动作目录中需要 `vlm_points` 的下一动作输出顶层 `grounding`。其余动作和 STOP 由原有执行端校验补齐，状态与日志仍记录规范化的 grounding。First 和 Init 请求沿用 v42。
- 配对评估使用 Qwen3-VL-30B-A3B-Instruct-FP8、同一批参考 TaskConfig、BinFill、SwingXtimes、PickHighlight、ButtonUnmaskSwap 和 episode 1–4，各重复一次。两组分别计划 16 回合。
- 原始运行目录为 `runs/evaluation/agentic_v1/redundant_test_17_3c1_v42_control_20261212` 和 `runs/evaluation/agentic_v1/redundant_test_17_3c1_pilot_20261212`。以 `run_config.json`、`summary.json`、逐回合记录和 VLM 日志核对实际配置及结果。
- 本地和服务器均通过 Init / prompt 与 VLM Client 的 34 项单元测试。4 份历史 TaskConfig 的离线渲染检查确认了 First 请求一致、Follow-up 图像及顺序一致、抓取缺点仍进入原有校验链。

### 首轮配对与提示修正

| 运行 | 成功 / 总数 | 超时 | 异常 | VLM 请求 | 输入 token | 输出 token | 补定位 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v42 对照 | 10 / 16 | 0 | 0 | 96 | 232,776 | 12,805 | 4 |
| 3C-1 初版 | 9 / 16 | 3 | 1 | 305 | 600,036 | 23,194 | 120 |
| 3C-1 修正版 | 10 / 16 | 2 | 0 | 240 | 484,471 | 19,525 | 87 |

初版的完整输出字段列表误将 `grounding` 排除在所有动作之外。49 次允许省略的 Follow-up 均省略了该字段，120 次需要定位的 Follow-up 也全部省略，触发了 120 次补定位。核对 `PickHighlight` episode 1 时，首次 Follow-up 的 8 张图片逐张一致，初版在同一个抓取决策处漏写了定位，补定位给出白色目标，对照组直接给出绿色目标。初版在连续选择 31 次抓取后超时。其余两次超时也来自 `PickHighlight`。`ButtonUnmaskSwap` episode 3 出现 MPLib 规划重试耗尽。

`conditional_grounding_v2` 在系统与用户输出要求中明确列出必填字段，并把完整的 `grounding` 作为 VLM 定位动作的条件必填项。修正版复用既有对照组，使用相同 16 个回合单独复测，运行名为 `redundant_test_17_3c1_pilot_v2_20261212`。

### 修正版结果与结论

- 两组复用了字节一致的 4 份 TaskConfig，16 个 First 请求正文和图像字节均相同。所有 VLM 响应均有 token 用量，包含补定位调用。
- 在观察图像、模拟器帧、已完成历史和所选动作均相同的 41 对无需定位的 Follow-up 中，修正版每次平均少用 22.00 个输入 token 和 14.46 个输出 token。修正版在 48 次允许省略的 Follow-up 中实际省略了 37 次。
- 仍有 87／89 次需要定位的 Follow-up 漏写 `grounding`，补定位由 4 次升至 87 次。整轮请求从 96 次升至 240 次，总 token 从 245,581 升至 503,996（约 2.05 倍）。`PickHighlight` episode 1 恢复成功，episode 2 和 3 仍各重复选择抓取 36 和 35 次后超时。两组成功的逐回合集合相同。
- **3C-1 未达到启用条件。** 每条匹配请求的节省被补定位和额外请求抵消。生产评估默认使用 v42 契约。两个试验的配对统计位于 `runs/evaluation/agentic_v1/server_logs/3c1_20261212_v1_comparison.json` 和 `runs/evaluation/agentic_v1/server_logs/3c1_20261212_v2_comparison.json`。本次结论基于每组 16 回合。

## 3B-1 与 3D-2 离线 token 对照（2026-12-12）

使用服务器上 Qwen3-VL-30B-A3B-Instruct-FP8 的本地 tokenizer、聊天模板和图像处理配置，以 CPU 重建请求并计数。v42 对照中的 96 条多模态请求复算结果逐条与 vLLM 的输入 token 一致。离线对照固定输出和请求次数，节省量均为输入 token。

| 方案与数据 | 有改动的请求 | 单次平均节省 | 整批节省 | 在原始成本中的占比 |
| --- | ---: | ---: | ---: | ---: |
| 3B-1，纯 v42，300 回合 | 12 | 153 | 1,836 | 整轮 4,271,188 token 的 0.043% |
| 3D-2，纯 v42，300 回合 | 0 | 缺少适用请求 | 0 | 0% |
| 3D-2，v42 衍生的 3a3 单帧样本，300 回合 | 535 | 52.74 | 28,215 | 整轮 8,768,796 token 的 0.322% |
| 3D-2，v41 历史关键帧样本，60 回合 | 152 | 225.01 | 34,201 | 闭环输入 1,685,285 token 的 2.029%，整轮占比更低 |

- **3B-1 建议归档。** `redundant_baseline_batch2_on_demand` 的 6 个任务各有 2 次 Init 请求。沿用记录中的示例 ID 和读取顺序，12 次原始输入 token 均精确复现。仅从模型可见的目录移除 `grounding_backend`、`segmentation_profile` 和 `f2g_outputs`，每次恰好少 153 token，约占 Init 输入的 1.49%。全批 1,646 次请求均有服务器的原始用量。
- **3D-2 暂不上机，保留多帧场景作为候选。** 纯 v42 的 1,634 次回合内请求无可精简的已保存关键帧。两个代理数据集分别为 `redundant_test_18_3a3` 和 `single_kf_policy_test_1`。后者先按 v42 规则把图片路径改为相对路径，闭环输入总量为离线复算，含图像 token，Init 与输出未计入该分母。
- 3D-2 测量将已保存关键帧的 `task_config_ref` 缩写为 `policy_index`，从模型正文省去 `task_state_ref` 和附件路径。帧标签、描述、时间关系、容量、停止条件和跨策略分组均保留。候选请求复用原附件，逐条核对了图像标记顺序并记录有序图像 SHA-256。v41 代理中，83 条只含单帧证据的改动请求平均省 58.84 token，69 条含序列证据的改动请求平均省 424.88 token。是否值得闭环复测取决于目标任务中多帧证据实际出现的频率。

逐请求计数、附件哈希和测量脚本位于 `runs/evaluation/agentic_v1/server_logs/3b1_3d2_offline_20261212.json` 与 `runs/evaluation/agentic_v1/server_logs/measure_3b1_3d2_offline_20261212.py`。

- 基线提交 `f7fd775`，原分支 `dev_agentic`，改动分支 `dev_agentic_redundance_optimization`。
- 设计依据：[Harness v1｜VLM 调用与信息来源](https://app.notion.com/p/42981b39a9e580e99527d1ec17cca03b)。本文只记录该页衍生的冗余优化，不涵盖 v2 迁移。

## 当前状态

第三批合并试验回退后，默认沿用第二批 `minimal_task_config_v42_repetition_ordinals_on_demand_examples_v3`。3A 的三个单项实验已接入，按需开启，运行命令见下方「3A 运行方式与对照」。基线评测是 `redundant_test_10_on_demand`，使用 `qwen3vl-30b` 和 `on_demand` 示例模式，BinFill、PickXtimes、SwingXtimes 各跑 50 个回合。

- **已保留**批次 1 的 #1–2（示例按需读取和短索引）与批次 2 的 #3（图像路径使用相对路径）。
- **已试验并回退**批次 3 的 #5–11 和 #13。v49 已通过真实评测验证精简后的 Init → In-task → 执行器数据交接，第三批整体因成功率下降而暂停合入。三个实测任务只使用 `task_goal`，其中 #9 的关键帧输入精简还需要用关键帧任务验证。
- **待单独验证** #12 的结构化完成进度，在第三批完整评测中为 `false`。#4 的序列去重继续暂缓。

### 第三批实测与回退原因

三个 run 均完成 150 个回合。下表的 VLM 调用数来自各 run 的 `summary.json` 中的 `vlm.vlm_single_call.steps`。

| Run | 版本 | BinFill | PickXtimes | SwingXtimes | 总成功 | 失败 / 超时 / 报错 | VLM 调用 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `redundant_test_10_on_demand` | v42，第二批基线 | 40/50 | 47/50 | 47/50 | 134/150（89.3%） | 15 / 1 / 0 | 1,088 |
| `redundant_test_12_on_demand` | v47，第三批合并试验 | 33/50 | 39/50 | 29/50 | 101/150（67.3%） | 28 / 10 / 11 | 2,053 |
| `redundant_test_13_on_demand` | v49，第三批格式修复 | 32/50 | 42/50 | 29/50 | 103/150（68.7%） | 31 / 15 / 1 | 1,767 |

v47 有 8 个回合因抓取回复缺少 `grounding`、将序数填入 `color` 而终止。v49 通过输出结构约束修复交接，这 8 个异常在同一批回合中均未复现，其中 2 个成功、3 个失败、3 个超时。v49 唯一的 `error` 是 PickXtimes `ep_37` 在第三次抓取重试时找不到绿色连通域。

暂停的主要原因是格式修复后，仍比第二批少 31 个成功回合，整轮 VLM 调用增加约 62%。历史 run 的总 token 收益仍待核算。对照请求定位到两类变化。

- **首轮计划变短。** v42 中 BinFill 和 PickXtimes 的首轮计划均包含最后按键。v49 中，BinFill 有 20/50 个回合、PickXtimes 有 38/50 个回合的首轮计划只包含第一个抓取，剩余步骤由 In-task 补充。BinFill `ep_15` 的任务目标仍写明四个蓝块和一个绿块，实际在完成蓝块后提前按键。
- **SwingXtimes 的验收判据改变。** v42 要求方块位于目标上方且目标变红，v49 的生成配置只要求方块位于目标上方。`ep_2` 在第二次向右摆动后的 8 张输入图逐张一致，v42 根据变红判完成，v49 判未完成并继续重复向右摆动。另一个回合 `ep_1` 在输入图一致、完整计划与完成历史都已送达的情况下，仍提前跳过第三轮。

各项精简对成功率的贡献需按单项对照确认。后续从 v42 一次验证一项，优先检查可由程序确定性补齐的输出字段。对照时固定任务提示、验收判据、计划与完成历史、观测和模型。记录每任务成功率、异常和超时、整轮 prompt/completion token 以及调用数。动作恢复、OpenCV 分割、MPLib 路径和重复动作计数留作单独的行为或执行实验。

实跑文件保留在服务器 `/home/zhuanglr/robomme_pl_for_zhuang/runs/evaluation/agentic_v1/`。各 run 下的 `run_config.json`、`summary.json`、`episodes.jsonl` 可用于核对设置与结果，`task_configs/` 和 `<任务>/repeat_1/vlm_logs/` 可用于核对生成配置和实际请求。

## 第三批历史方案（2026-12-10）

基线代码为 `0a2e4b0`（v42）。本次实现 3A 的三个独立开关，默认运行 `baseline`。3B–3D 仅列入计划。下文的 **3B 为动作目录精简**。原先称为 3B 的末帧去重（#6）暂缓。实验编号表示单项对照，每项均从 v42 出发。

### 实验范围与运行名

| 实验 | 原编号与阶段 | 唯一改动与验收重点 | 默认或预留 RUN_NAME |
| --- | --- | --- | --- |
| 3A-1 已实现 | #10，Follow-up 输入 | 仅从发给模型的 `verification_parameters` 副本移除 `selection_reason`。从基线复用完整 TaskConfig，比较每次输入 token、放置误判和超时。 | `redundant_test_14_3a1` |
| 3A-2 已实现 | #13，Init 输出 | 从输出要求和模型可见示例移除 `task_goal_sufficient`。按 `information_sources == ["task_goal"]` 补齐后再校验，核对多信息源、截断与重试。 | `redundant_test_15_3a2` |
| 3B-1 计划 | #5，Init 输入 | 仅从模型可见的动作目录移除 `grounding_backend`、`segmentation_profile`、`f2g_outputs`。保留动作描述、可用性、颜色、点语义与语义参数。对照动作映射和完整目录校验。 | `redundant_test_16_3b1` |
| 3C-1 计划 | #8，Follow-up 输出 | 仅允许无需 VLM 定位的动作或 STOP 省略 `grounding`，由可信动作契约补齐。统一核对 system、user、输出示例和校验逻辑，统计补定位调用。 | `redundant_test_17_3c1` |
| 3A-3 已实现 | #13，Init 输入与输出 | Runner 提供实际默认值，示例仅省去与之相同的验证参数。模型给出选择理由和必要覆盖值，程序合并后再校验。核对最终视觉参数。 | `redundant_test_18_3a3` |
| 3D-1 计划 | #9，First 和 Follow-up 输入 | 用短策略 ID 表示 `keyframe_policy` 中的配置和状态路径。完整策略留在 TaskMemory，核对采集条件、可用性及保存时点。 | `redundant_test_19_3d1` |
| 3D-2 计划 | #9，Follow-up 和抓取修复输入 | 精简 `saved_keyframe`、`retained_keyframes` 的内部引用。保留图片、时间关系、描述、容量、停止条件和跨策略证据，检查多帧顺序。 | `redundant_test_20_3d2` |
| 3C-2 计划 | #8，First 输出 | 3C-1 通过后单测首次动作无需定位的情况。保留完整计划和首步字段，抓取定位必须位于顶层，检查首轮短计划和修复率。 | `redundant_test_21_3c2` |

**冻结范围** 包括视觉采样、末帧、窗口、视角、间隔、图片数量与顺序、关键帧描述和时间语义。保留 #4 两份计划及视频参考、#7 顺序和结束规则、#8 的首步字段与 `next_subgoal`、#11 原有验收提示与示例、#12 完成历史和 #13 的子目标语义示例。动作恢复、分割、轨迹与重复计数另立实验。

### 3A 运行方式与对照

`scripts/eval_agentic.sh` 读取 `REDUNDANCY_EXPERIMENT`，Python 对应参数为 `--redundancy-experiment`。可选 `baseline`、`3a1`、`3a2`、`3a3`，每次只启用一项。默认基线保持原启动设置。三个实验默认使用 BinFill、PickXtimes、SwingXtimes，各 50 个回合，单次重复。以下命令分别启动独立评测。

```bash
REDUNDANCY_EXPERIMENT=3a1 bash scripts/eval_agentic.sh
REDUNDANCY_EXPERIMENT=3a2 bash scripts/eval_agentic.sh
REDUNDANCY_EXPERIMENT=3a3 bash scripts/eval_agentic.sh
```

- `REFERENCE_RUN`（Python 的 `--reference-run`）默认指向同一 `SAVE_DIR` 下的 `redundant_test_10_on_demand`。使用其他任务或示例模式时指定包含相应配置、同模式的 v42 基线。可用 `RUN_NAME` 指定独立目录。复测请换新名称，保留原始记录。
- 3A-1 跳过 Init，将基线完整配置写入本次运行目录。3A-2、3A-3 首次运行重新生成配置，按需与嵌入式示例仅在构造请求时精简。原始响应保留在 Init 日志，`task_configs/` 保存补齐并校验后的 `task_config.v1`。
- `run_config.json` 记录实验名、参考运行名和各任务参考配置的 SHA-256。旧运行缺少实验名时视作基线。3A-2、3A-3 的 Init 版本分别追加 `_3a2`、`_3a3`。切换实验或参考配置变化时须另用运行名。
- 执行前逐任务比较 `k`、`views`、`interval`、`interval_unit`。参数偏离基线时将该任务排除，原因和未执行数量写入 `summary.json` 的 `init_failures`，其他任务继续。汇总时同时报告排除数和实际分母。3A-2、3A-3 还需对照生成的动作、验收判据、计划规则与运行时提示，标记语义变化。
- 按相同任务、episode、repeat、模型与预算配对。记录成功率、异常、超时、短计划、提前放下、放置误判、顶层定位缺失和 `grasp_repair` 次数。Init 与任务内分别统计请求数、耗时和 prompt/completion tokens，含重试和辅助调用。3A-1 的成本比较只计任务内阶段。缺失 `usage` 记为缺测，历史 v42 任务内 token 需在新运行名下补测。3D 使用 PickHighlight、ButtonUnmask、ButtonUnmaskSwap 和 VideoRepick 验证单帧、多帧及视频组合。

### 本地验证记录

3A 相关回归通过 121 项测试和 14 个子测试。对比修改前后的默认 Init 请求，七个任务在按需、嵌入、关闭示例三种模式下共 21 组输入逐字一致。两端启动脚本均通过 Bash 语法和实验名检查。

在 v42 三份服务器 TaskConfig 上模拟模型、F2G 与机器人执行，走通评测入口、配置复用、重新生成、同组续跑、跨组拒绝及采样间隔变化时的单任务排除。用三组历史附件路径重建 Follow-up 请求，3A-1 的 system prompt 和 8 个附件路径与顺序逐组相同。BinFill、PickXtimes、SwingXtimes 每次分别减少 213、216、207 个 user prompt 字符。实际 token、延迟与闭环成功率待服务器评测。

## 批次 1 按需读取版本

| 按需读取版本 | 变化 |
| --- | --- |
| `on_demand_examples_v1`（`da9f062`） | 引入按 ID 读取的渐进式披露。 |
| `on_demand_examples_v2` | 保留按需读取，扩展证据选择索引。系统提示和每次读取结果均要求按当前任务重推动作、目标、验收和运行时提示。曾加入按文本比较示例的检查，后因 BinFill 的合法配置也会被拦截而移除。校验以当前任务的动作兼容性和配置有效性为准。 |
| `on_demand_examples_v3` | 默认按需模式要求先读取至少一份示例。首轮应返回 `read_example`，服务端返回所选正文后才接受 TaskConfig。示例仍由模型选择，可继续读取互补示例。 |

## 批次 1 的接口和边界

生产入口是 `scripts/eval_agentic.sh` → `examples/robomme/eval_agentic.py` → `src/harness/init_planning.py`。默认 `on_demand`。首个 Init 请求携带完整可信动作目录、原有任务资料及[任务配置示例选择索引（Task Configuration Exemplar Selection Index）](../src/harness/resources/task_config_examples/task_config_exemplar_index.md)。完整 README 和示例 JSON 正文不进入首个请求。

默认按需模式下，VLM 首轮必须返回以下 JSON 请求。Harness 成功返回至少一份示例正文后，才接受最终 `task_config.v1`：

```json
{"read_example":{"ids":["video_list","keyframe_single"]}}
```

Harness 只从 `EXAMPLE_FILENAMES` 映射中读取所选 ID，可批量读取，保留读取历史供下一轮使用。这是复用现有 JSON 模式的 Harness 内部工具协议，无需配置 vLLM 的原生工具解析器。它只接受已知且未读过的 ID，拒绝路径、重复读取及混合最终配置与读取请求。模型可根据看到的资料追加读取；允许的 ID 数量限制了成功读取轮次。每轮沿用现有 JSON 校验重试预算，最终通过 v1 校验后才写入任务配置。

索引与映射按**证据类型**组织，禁止新增 `task_name → example` 表。当前四个可读模式为 `task_goal_only`、`video_list`、`keyframe_single`、`keyframe_sequence`。索引应保留足够详尽的证据判断和举一反三指引，同时避免内嵌示例 JSON。维护示例库时同时更新索引和 `EXAMPLE_FILENAMES`，并确认正式示例 JSON 中仍保留任务特有的结构信息。批次 1 未缩写所选 JSON 正文；使用 `embedded` 时仍复用基线的全 README 和自动嵌入候选集。

TaskConfig schema、first/follow-up 的输入输出、观测路径、历史图像、验收状态和计划转移均沿用 v1。**方案 #4 暂缓**：保持 `subgoal_sequence`、`plan.sequence`、`current_subgoal_sequence`、`video_subgoal_list` 以及 `grasp_reference` 的当前行为。

## 意见和分批安排

| 编号 | 意见来源与对应位置 | 处理方式 |
| --- | --- | --- |
| 1 | 代码审计发现 Init 预读完整候选；用户决定让 VLM 按需选取。Notion §2 `task_config_examples`。 | **批次 1 已实现**。通过 `read_example` 按选中的 ID 读取。默认至少读取一份，可继续读取互补示例。 |
| 2 | 代码审计建议精简 README；用户提出可从短索引选一份或组合。Notion §2 示例索引。 | **批次 1 已实现**。短索引独立于开发者 README，按证据需求描述示例。 |
| 3 | 代码审计发现重复发送绝对路径；用户选择相对路径。Notion §3–5 观测、关键帧和修复图片。 | **批次 2 已保留**。序列化时相对于 `run_dir`，上传前按同一基准还原。用文件校验和与顺序验证实际附件一致。 |
| 4 | 用户质疑视频列表字段；代码审计确认两份序列同源，同时后续规划实际读取序列。Notion §4 两份计划。 | **暂缓**。保留 first 生成的计划，以及 follow-up 的两份序列。 |
| 5 | 用户建议精简 grounding 目录。Notion §2 `action_catalog`。 | **批次 3**。只裁剪 Init 的模型可见投影，完整目录继续供执行器和校验器使用。 |
| 6 | 代码审计发现末帧可能被采样并再次追加。Notion §4 过程帧与最终帧。 | **批次 3**。按模拟步号去重，保留 `current_front` 和可用的更早过程帧。 |
| 7 | 用户提出检查顺序、结束规则是否冗余。Notion §2 `planning`。 | **批次 3**。验证运行时 prompt 含有效规则后，取消生成顶层副本，兼容旧配置。 |
| 8 | 代码审计发现首步字段会被覆盖，部分输出已可推导。Notion §3–4 计划输出与 grounding。 | **批次 3**。由程序补齐首步重复字段、可重建的下一步文本及无需定位的 grounding。首次序列条目的结构照旧。 |
| 9 | 代码审计发现关键帧内部字段进入 prompt。Notion §3–5 `keyframe_policy`、`saved_keyframe`。 | **批次 3**。用短策略 ID 与紧凑投影，保留采集条件、图像及描述。 |
| 10 | 代码审计发现 `verification_parameters` 投入完整设置。Notion §2、§4 验证参数。 | **批次 3**。在模型输入中只保留有效窗口、视角和必要间隔，理由留作日志。窗口大小仍固定。 |
| 11 | 代码审计发现三个 prompt 层重复通用规则。Notion §3–4 system/user prompt。 | **批次 3**。在运行时集中渲染通用契约，保留任务专用规则。 |
| 12 | 用户提出将完成进度合入结构化计划信息。Notion §4 `task_state`。 | **批次 3 单独测**。从已完成实例 ID 投影完成位置，比较替换完成文本前后的表现，两份计划输入均保留。 |
| 13 | 用户指出布尔值、视频字段和默认值冗余；代码审计补充 `subgoals[].example`。Notion §2 `default_verification`、`planning`、`subgoals`。 | **批次 3**。推导 `task_goal_sufficient`，以 runner 为实际默认来源，缩短示例的重复数值和样例文本。视频字段随 #4 保留。 |

表中的批次 3 条目标记原试验归属，当前实施范围以「第三批重排与版本控制」为准。

## 对照实验和交接步骤

### 批次 1：嵌入候选 vs 按需读取

用同一模型、任务、episode、repeat 和预算，以独立 `RUN_NAME` 生成全新的 TaskConfig。不要把已有 TaskConfig 复制到实验组，否则 Init 会走缓存。下面的命令需要仓库评估脚本已经配置好的 Linux、GPU、RoboMME、F2G 和 vLLM 环境：

```bash
TASKS='BinFill,PickHighlight,ButtonUnmaskSwap' \
  TASK_CONFIG_EXAMPLE_MODE=embedded RUN_NAME=redundancy_b1_embedded \
  bash scripts/eval_agentic.sh

TASKS='BinFill,PickHighlight,ButtonUnmaskSwap' \
  TASK_CONFIG_EXAMPLE_MODE=on_demand RUN_NAME=redundancy_b1_on_demand_v3 \
  bash scripts/eval_agentic.sh
```

默认启用示例。`USE_TASK_CONFIG_EXAMPLES=false` 或 Python 入口的 `--no-use-task-config-examples` 可运行额外的无示例对照，使用第三个运行名。`run_config.json` 记录有效模式和提示词版本；旧 run 被识别为 `embedded` 或 `disabled`，禁止直接跨模式续跑。独立的 `test_init_planning_vlm.py` 仍保留原来的嵌入式测试路径，批次 1 对照以生产入口为准。

- Init 日志在 `<run_dir>/vlm_logs/<task>_init_planning.json`。每轮记录 `round`、`attempt`、模型响应、校验错误、延迟以及服务器返回的 `usage`。无法解析的 JSON 也记录在日志里，其 `output` 为 `null`，原文在 `raw_response`，结束原因在 `finish_reason`。`length` 表示服务端因生成上限结束了这次输出。此类失败会在同一轮的 `--planner-attempts` 预算内重试，要求重新输出完整 JSON。它们和正常调用一起计入成本。按任务对所有轮次及重试求和，分别比较 `prompt_tokens`、`completion_tokens`、总耗时和请求数。`usage` 缺失记为缺测。HTTP 错误仍需查看服务日志。
- 先看配置通过率和所读示例的适配性。目标和实时观察已经足够的任务通常读取一份 `task_goal_only` 即可。单帧线索和多时点追踪分别核对，另用一个同时需要演示与关键帧的任务（如 `VideoRepick`）检查模型能按需组合。再比较各任务的闭环成功率，单独报告 `task_goal_only` 和关键帧组。若针对陌生任务测试，勿新增按任务名固定示例的规则。

按需读取 v1 的本地静态对照中，首个 Init 请求的 system + user 文本长度从约 9.4 万字符降至约 4.0 万字符（`BinFill`、`PickHighlight`），`ButtonUnmaskSwap` 从约 11.2 万降至约 4.1 万字符。该结果只计首个请求，不含后续读取及重试，也不等同于总 token 节省量。v2 使用更详尽的索引，以上数字为历史参考。

### 第二批与后续单项对照

- **第二批基线。** 固定同一份 TaskConfig，用相同观测比较附件 ID、顺序及图像字节，再量 first、follow-up、辅助描述和修复请求的文本 token。
- **下一轮从第二批做单项精简。** 先测容易核对的数据投影与确定性补齐，再分别测模板和完成历史。每项使用独立 run 名，验证后再合入下一项。
- **另立消融**：视角/窗口组合、抓取失败验收描述、文本替代历史关键帧均改变证据或决策，在上述冗余实验中固定。第 4 项仍排除在外。

### 本地验证入口

在已装测试依赖的仓库环境中运行：

```bash
PYTHONPATH=src python -m pytest -q \
  src/harness/tests/test_init_planning_prompt.py \
  src/harness/tests/test_vlm_client.py \
  src/harness/tests/test_task_memory.py
```

按需读取测试覆盖基线嵌入、首轮仅提供索引、拒绝未读示例就提交配置、按 ID 读取及组合、拒绝无效或重复 ID、显式关闭示例后的直出方案和原有任务内状态行为。测试集还包含 `test_eval_metrics.py` 和 `test_action_catalog.py`。需要 GPU 环境才能回答真实模型选择、总 token 收益和闭环成功率问题。

按需读取 v3 本地回归共 123 项通过。用模拟 vLLM 跑生产 Init 入口时，未读就提交的 BinFill 配置触发同轮重试。日志随后记录成功的 `output.read_example.ids`，其 `validation_error` 为 `null`，下一轮才写入最终配置。

Init 无效 JSON 重试补丁后，同组测试共 70 项通过。另用模拟 vLLM 响应验证了截断后重试成功、达到预算后报错、任务内规划仍沿用原有错误处理。此次补丁没有更改索引、提示词版本或配置 schema。

Init 生成的 system prompt 缺少 `VLM grounding` 标题时，校验不再因此拒绝配置。运行时从可信动作目录渲染该节，有标准的 `Output` 标题时会插在其前。动作映射和定位输出检查仍生效。

## 服务器故障集中排查

- 按需读取让完整示例紧邻最终生成；曾收到与 BinFill 示例完全相同的配置。旧版校验只验证全局目录中的动作名，无法发现放置动作和 simulator 目标不匹配。现在为默认六项任务提供经仓库动作和 benchmark 对照的动作范围，校验用于新生成及缓存配置。PickXtimes 不再接受 `solve_put_into_bin`，SwingXtimes 不再接受 `solve_putonto_target`。示例仍由模型自行选择。
- 缺少 `VLM grounding` 标题及固定的完成历史说明，由运行时渲染补齐。Init 用实际的 Python 模板语法预检，遇到缺失或无法渲染的用户模板时使用当前信息源对应的程序模板。检查采样间隔及关键帧状态路径，避免把无效配置带进 episode。动作选择后、提交前检查执行器使用的侧向或方向参数。仍保留可解析 JSON、任务语义、动作和 grounding 检验。
- Init 校验重试只把错误原因传回模型，完整被拒配置保留在日志，避免再次占用模型上下文。预算耗尽时只停止该任务，未执行数量和原因写入 `summary.json` 的 `init_failures`，其他任务继续评估，有失败时脚本仍返回非零退出码。已有完成记录的任务不静默换配置；只有没有完成记录的任务才会重新生成不兼容的旧缓存。做严格 A/B 对照时仍要使用新的运行名。
- 本地通过 120 项相关测试。另对默认六项任务模拟 VLM 服务，从生产入口跑过示例读取、截断重试、配置验证、两阶段提示渲染和计划状态维护，并复现了错误缓存重建及单任务失败后批次继续。未运行真实 RoboMME、F2G 或服务器 vLLM，因此这些检查不代表真实成功率或所有运行时错误均已排除。

## Init 输出达到上限时的恢复

服务器报告 `finish_reason: length` 且 JSON 解析失败时，下一次 Init 请求采用紧凑输出契约。模型仍生成任务特有的 system prompt、动作、验收规则、顺序及记忆策略，两份固定 `user_prompt_template` 改由 Harness 补齐。第一次调用和任务内调用继续使用原有 `VLM_MAX_TOKENS`。长度重试可以在服务器剩余上下文内增加预算，默认上限为 `VLM_INIT_RETRY_MAX_TOKENS=16384`；评估脚本用相同的 `VLM_MAX_MODEL_LEN` 配置 vLLM 与 Harness。没有可用的 `usage.prompt_tokens` 时只启用紧凑输出，维持原预算。Init 日志同时记录 `max_tokens`、`finish_reason` 和 `usage`，方便分辨预算和输出模式的效果。

该次本地验证通过 122 项，Bash 语法检查通过。默认六项任务的模拟批次覆盖了首次截断、重试预算提升、配置保存和任务内提示渲染。后续真实评测结果见页首。
