# Agentic v1.3 泛化性开发清单

**目标**　在已有动作和传感器能够支持新任务的前提下，只提供任务描述、回合目标和可用观测或示范，就能生成配置并运行。接入新任务无需修改 Python、注册专属规则或补写解题提示。

**状态**　v1.3.3 已移除任务动作白名单。v1.3.5 加强重复序数提示。v1.3.6 已按目标类型默认启用深度辅助分割，待闭环评测。保留 [v1.2 开发记录](agentic_v1.2_plan.md) 和 `test_v1.2.6` 作为历史对照。

## 1. 让 Planner 根据验收和历史自主判断进度、选步与恢复

- [x] **移除 Harness 的任务计数和推进分类。** 删除按任务名解析配额、计算循环和指定摆动方向的逻辑。去掉 `plan_progress`、`planning_mode`、`expected_successor` 和按建议动作生成的示例。由 Planner 根据 Init 生成的任务规则、目标、已有计划、历史和现场观测判断剩余工作、下一步及停止时机。
- [x] **直接传入推进策略。** 首轮和后续 Planner 都通过 `planning_policy` 收到 Init 生成的 `ordering_rules` 和 `stop_condition`。首次运行 `test_v1.3.2` 时用 v51 重新生成配置。
- [x] **按实例维护计划。** Harness 为首轮序列中的每一步分配独立 ID。步骤从 `pending` 变为 `active`，验收后标记 `completed` 或 `failed`，继续执行时保持 `active`。同一 ID 重试时更新尝试序号。Planner 也可用 `NEW` 新增步骤，用 `supersede_ids` 明确将过时的未完成步骤标为 `superseded`。原有步骤保留 ID 和顺序。
- [x] **保留验收与完成历史。** 验收器仍只从 `task_state` 读取此前完成的文本。后续 Planner 的 `task_memory` 提供带状态的完整序列、实际完成顺序、刚执行的 ID 和近期失败。序列已经反映本次独立的 `verification_result`。所有回复重试共用这一份预览，下一步通过校验后才提交一次。环境直接终止时沿用终止记录，不额外调用模型或推断未验收动作的结果。
- [x] **提供近期失败记录。** `recent_failures` 按时间顺序保留最近 3 次已提交的失败，记录子目标实例、键、文本、尝试序号、失败原因与验收描述。当前验收单独提供，完整事件保留在日志中。暂不生成长期摘要。
- [x] **保留物理约束。** 夹爪检测继续报告空抓和空放，Planner 可以换目标或调整顺序。再次抓取时重新定位。明确空手时禁止继续搬运或释放，`in_progress` 保持当前子目标，不确定的释放只复核原观测。
- [x] **闭环验证。** 比较三项任务的漏计、重复、提前结束和方向错误，重点复查连续空抓、途中掉落和原计划缺步后的恢复表现。区分动作重试和模型输出格式重试。

## 2. 让 Init 自主组合动作

### v1.3.3 · 移除任务动作白名单

- [x] 删除 `TASK_ACTIONS`。Init 请求不再按任务名追加动作列表，生成配置和加载缓存时均不再按任务名限制动作。保留动作目录成员校验、配置与规划提示词的一致性检查。
- [x] v52 Init 提示词要求 VLM 根据当前任务描述、代表性目标和物体角色推导所需效果，按 Action Catalog 中的动作效果、输入和感知需求自主匹配，跳过标记为 `incomplete` 的动作。示例只提供配置结构和证据使用方式。
- [x] 保留 `task_goal_only.json` 和原有示例读取流程，默认 `on_demand` 仍需至少读取一个示例。动作目录、任务描述、任务专属验收与模板要求、运行时规划、感知和执行逻辑不变。
- [ ] 在全新的 `runs/evaluation/agentic_v1.3/test_v1.3.3` 下重新生成配置，避免复用旧的共享 Init 配置。检查 `vlm_logs/*_init_planning.json` 和 `task_configs/*.json`，记录所读示例、动作误选与遗漏、首轮配置校验及重试情况。配置通过校验后仍需核对动作语义和实际可执行性。
- [x] `test_v1.3.3` 的 BinFill 50/50、PickXtimes 50/50、SwingXtimes 28/50，合计 128/150。`test_v1.3.2` 分别为 50/50、50/50、45/50。两轮 SwingXtimes 动作映射相同，v1.3.3 有 21 回合的首轮计划漏掉第三次左移，另有 1 回合按按钮时运动规划报错。

### v1.3.5 · 用序数区分重复周期

- 对照组 `test_v1.3.4` 沿用 v52，将 SwingXtimes 描述中的 `repetitions` 改为 `right-to-left swing cycles`，总计 29/50。要求三次摆动的回合中 3/23 成功，20/23 的首轮计划漏掉第三次左移。
- [x] v53 要求 Init 在重复单元的每一步模板中声明 `{ordinal}`。首轮 Planner 按 `first`、`second`、`third` 等序数逐组展开，组内共享序数，完成整组后再递增，收尾前复查最后一组。一次性步骤不附加周期序数。模板未声明周期参数时只在规划时计数。保留示例、动作库和方案 B 的描述，不在 Python 中计算任务次数或补步。
- [ ] 在全新的 `test_v1.3.5` 下用 v53 重新生成配置。检查生成的模板和首轮实际输出是否带有一致的周期序数，分别报告 23 个三次摆动回合的首轮漏步数与闭环成功数。回归检查一次和两次摆动、PickXtimes 的重复操作以及 BinFill 的物体序号。

### 后续工作

- [ ] **按能力提供动作库。** 按执行器实际支持的能力暴露动作，保留参数、感知输入和物理前提检查。
- [ ] **移除专属配置要求。** 解除 ButtonUnmaskSwap 固定子目标键名和英文模板、MoveCube 固定物体描述、BinFill 强制清空附加验收条件等限制。执行端优先读取结构化参数。
- [ ] **隔离同任务示例。** 允许仅凭接口说明生成配置。需要示例时选用与评测任务无重合的示例，记录实际读取的内容，重点检查 BinFill 的 `task_goal_only.json`。

验收时给相同描述换一个未注册名称，直接提供任务文本进入 Init。检查可用动作集合和校验规则一致，合法的新动作组合能通过，缺少执行能力或必要参数时仍明确报错。

## 3. 将 OpenCV 深度辅助分割推广到更多任务

- [x] **按目标类型启用分割。** v1.3.6 移除 BinFill 任务名判断。所有 `compact_colored` 目标默认按颜色和相邻像素的深度差划分连通区域，阈值为 15 mm。没有合格的深度候选区域时回退到颜色连通区域。根据 VLM 定位点选出最近区域后再清理掩码，保持一次 F2G 调用。其他分割类型不变。

验收时在 BinFill、PickXtimes 和 SwingXtimes 中，分别对照纯颜色分割与深度辅助分割。覆盖同色相邻和单独摆放的小块，以现有 15 mm 深度跳变阈值为起点，比较掩码粘连、目标误切、空抓率和分割耗时。

## 扩展到更多任务前的执行检查

- [ ] **区分候选位置与目标选择。** 允许从仿真读取 bin、button、target 的位置。多目标时由 Planner 指定候选，执行器按选择绑定。检查固定左右按钮、默认 `goal_site`、RouteStick 固定索引、PatternLock 最近点回退及固定颜色假设。打乱候选顺序后验证实际执行目标。
- [ ] **排查额外仿真真值。** 检查 MoveCube 推动物体的位姿及尺寸、InsertPeg 的 `is_grasping` 和自由端位姿。用可观测信息替代，记录控制输入来源。无法支持的动作明确标记，避免静默回退到真值。

## 回归与对照

- [ ] 保留执行历史、独立验收、滑动窗口、关键帧接口、夹爪检测、OpenCV、F2G 和动作物理约束。当前开环入箱验收只检查释放前持物情况和程序执行结果，单独记录其适用范围及误判。
- [ ] 先在 BinFill、PickXtimes、SwingXtimes 上逐项消融，再测未注册的新任务。固定模型、回合、随机种子、相机和超时预算。仅改运行时逻辑时复用兼容配置，修改 Init 时重新生成并保存配置与提示词。
- [ ] 分任务报告成功率、超时率、恢复率、每回合 VLM 调用数、输入输出 token 和决策延迟。检查日志中的实际输入与拦截原因。离线回放用于检查信息流，闭环运行用于比较成功率。

## 主要代码入口

| 范围 | 文件 |
| --- | --- |
| 进度、计划历史与恢复 | [task_memory.py](../src/harness/task_memory.py)、[eval_agentic.py](../examples/robomme/eval_agentic.py) |
| Init、任务描述与提示词 | [init_planning.py](../src/harness/init_planning.py)、[task_description.py](../src/harness/prompts/task_description.py)、[init_prompt.py](../src/harness/prompts/init_prompt.py)、[grounding_prompt.py](../src/harness/grounding_prompt.py) |
| OpenCV 深度辅助分割 | [opencv_segmenter.py](../src/harness/grounding/opencv_segmenter.py)、[eval_agentic.py](../examples/robomme/eval_agentic.py) |
| 目标绑定与动作执行 | [env_targets.py](../src/harness/actions/env_targets.py)、[semantic_arguments.py](../src/harness/actions/semantic_arguments.py)、[trajectory.py](../src/harness/actions/trajectory.py)、[动作目录](../src/harness/resources/action_candidates/action_catalog.json) |
