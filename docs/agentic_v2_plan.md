# Agentic v2 开发说明

**v2.0.0 · 第一阶段**　从 [v1.3.6](agentic_v1.3_plan.md) 延续独立的验收与规划。当前只改动关键帧组的长期记忆。目标是让后续 Planner 从当前视图和历史文字恢复目标身份，减少重复输入图片的开销。真实成功率与耗时仍待评测。

## 1. 生效范围

沿用 `task_config.v2` 和原信息源名称。Init v54 生成策略。运行时根据配置分流，不按任务名硬编码。

| 信息源 | 本阶段行为 |
| --- | --- |
| `task_goal` | 保留执行历史与现有验收机制，不增加环境描述请求。 |
| `task_goal + keyframes` | 开启文本记忆。首轮和验收阶段负责写入，后续 Planner 只读。 |
| 含 `video_subgoal_list` | 保留视频动作列表、抓取参考及原有图像路径。混合配置也沿用原流程。 |

只要 Init 为任务生成了非空关键帧策略且没有视频列表，就会使用新流程。普通抓放和可由任务进度恢复的变化无需配置保存策略。

## 2. 采集与读取

1. **Init** 在 `keyframes[]` 中指定 `save_when`、`description_instruction` 和 `task_state_field`。一次揭示使用 `single`。若遮挡后还会发生影响身份判断的换位，再配置 `sequence` 和可观察的 `stop_when`。
2. **First Planner** 继续使用 reset 提供的观测。首个符合条件的全局帧在同一回复中返回 `keyframe_save` 和 `keyframe_description`，无需额外的图片描述请求。没有符合条件的证据时两者均为 null。
3. **Verifier** 复用动作前、过程与最终观测。策略未关闭时，同一回复独立给出验收三字段和采集字段。即使动作仍在进行或失败，也可记录消失在最终画面之前的线索。夹爪 gate 已有判定时，只有未关闭的策略会请求一次只写记忆的推理，不能更改 gate 结论。
4. **Follow-up Planner** 接收已验收的计划进度、`verification_result`、`saved_keyframe` 文本和当前单帧。正常使用当前 overall，关闭该视角时遵循视角实验设置。当前轮新描述立即可读。历史位置仅用于匹配身份，执行点需在当前图重新定位。
5. **提交** 只接受本轮实际提供的 overall 观测 ID。规划重试复用同一份验收和描述，下一步通过校验后只写入一次。原图仍存在本地，后续验收和规划都不再附带已保存的图片。

每轮只处理一个活动策略，至多选择一帧。单帧保存后关闭。序列描述应覆盖本窗口内直至所选帧的有序运动，保留最后确定的对应关系。相邻完全相同的非终态描述会被忽略。首次满足停止条件时，随终态描述返回 `keyframe_stop_reached=true` 并关闭序列。`frame_count` 是上限。模型仍需判断语义上的变化与停止时机。

## 3. 描述示例

下表为假设观测。描述应保留能区分目标的颜色、相对位置、稳定参照物及不确定性。验收结论和已完成步骤分别进入验收记录与计划历史。

| 任务 | 保存时机 | 示例文本 |
| --- | --- | --- |
| PickHighlight | 首次清晰看见白色光圈及对应小块，即使动作结束时光圈已经消失 | 白圈标出两个方块。红块在按钮左后方，绿块在前排最右侧。 |
| ButtonUnmask | 容器遮挡前颜色和位置同时清楚 | 从左到右为蓝、红、绿，红块靠近后排按钮。 |
| ButtonUnmaskSwap | 先存初始位置，再按顺序记录遮挡后的换位直至静止 | 原左侧蓝块上方的容器从后方移到右侧并停稳。另两个容器交叉时被遮挡，红绿对应关系不确定。 |

## 4. 复核与后续评测

`scripts/eval_agentic.sh` 的默认输出目录为 `runs/evaluation/agentic_v2.0/test_v2.0.0`。使用新目录生成 v54 配置，避免读取 v1.3 的旧模板。以下命令只检查三项任务的启动参数。

```bash
TASKS=PickHighlight,ButtonUnmask,ButtonUnmaskSwap EPISODE_IDS=0 bash scripts/eval_agentic.sh --dry-run
```

在每个任务的 `repeat_<n>/` 下复核以下文件。

- `task_memory/ep_<id>/task_state.json` 是 TaskMemory 唯一写入的文件。它保存计划进度、最近动作、最近验收、近期失败及 `persistent_facts` 中的环境记忆。
- `information_sources/ep_<id>/keyframes.json` 保存策略、描述与可回查的源图地址。原图位于 `images/ep_<id>/`。
- `episode_log/ep_<id>.json` 中的 `decisions[].environment_update` 记录本次采集结果。结合 `vlm_logs/` 检查请求视图和重试。

v2 已移除 `task_events.jsonl` 的读写和查询接口。新快照不再生成事件编号或游标。历史实验文件未做批量清理。复盘时使用回合日志与 VLM 日志，无法再从独立事件流逐条查询动作起止和字段变更。

本地检查通过 261 项测试，另有 3 项可选测试跳过。当前 Python 环境缺少 `gymnasium` 和 `sapien`，未运行 `test_grounding_env_gt.py` 和 `test_action_scaffold.py`。本阶段未运行真实 VLM 或仿真闭环。

- [x] 本地模拟测试覆盖首轮单次调用、短暂高亮、验收和规划重试、空抓 gate、换位序列终止、跨策略引用，以及视频混合配置的图像保留。
- [ ] 在相同模型、视角、采样间隔和 episode 上对照 v1.3.6，分别统计成功率、每轮图片数、VLM 调用数、规划与验收耗时、整回合用时。
- [ ] 复查同色近邻、遮挡后身份混淆、同一窗口连续换位，以及两项策略在同一窗口内同时满足的漏记风险。
