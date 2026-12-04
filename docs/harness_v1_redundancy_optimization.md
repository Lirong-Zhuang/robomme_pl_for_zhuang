# Harness v1 冗余优化版本记录

- 基线提交 `f7fd775`，原分支 `dev_agentic`，改动分支 `dev_agentic_redundance_optimization`。
- 设计依据：[Harness v1｜VLM 调用与信息来源](https://app.notion.com/p/42981b39a9e580e99527d1ec17cca03b)。本文只记录该页衍生的冗余优化，不涵盖 v2 迁移。
- 批次 1 已实现，涉及方案 #1–2。当前 Init 提示词版本 `minimal_task_config_v40_visible_button_press_cycle_on_demand_examples_v3`。部署端消融尚未运行。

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
| 3 | 代码审计发现重复发送绝对路径；用户选择相对路径。Notion §3–5 观测、关键帧和修复图片。 | **批次 2**。序列化时相对于 `run_dir`，上传前按同一基准还原。用文件校验和与顺序验证实际附件一致。 |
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

### 后续批次

- **批次 2 只改图像相对路径。** 固定同一份 TaskConfig，用相同观测比较附件 ID、顺序及图像字节，再量 first、follow-up、辅助描述和修复请求的文本 token。保留批次 1 的已验证设置。
- **批次 3 分项精简。** 以通过验证的上一批为基线，先测容易核对的数据投影与确定性补齐，再测模板和完成历史。记录每任务成功率、请求 token、延迟和重试次数；若合入多项后出现回退，按单项对照定位原因。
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

本地 122 项通过，Bash 语法检查通过。默认六项任务的模拟批次覆盖了首次截断、重试预算提升、配置保存和任务内提示渲染。实体评估环境的效果仍待复测。
