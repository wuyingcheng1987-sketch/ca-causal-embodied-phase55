# CLAUDE_FINDINGS — Phase 55.3 Rev 3

## 审查对象（Review target）

- 仓库：`wuyingcheng1987-sketch/ca-causal-embodied-phase55`
- 分支：无。本次审查的是上传的 ZIP，Rev 3 尚未推送到仓库。
- Commit SHA：无。本次审查以 ZIP 的 SHA-256 作为标识：`93e91ccf5a3eaad363638ed3dce17de360c904096c0c1ee6d0be48cfb731bcf2`（`phase55_3_rev3_deliverable.zip`）。
  - 审查时，仓库中的 `dev/phase55-3` 和 PR #1 仍停在 `c7c8781cf749fea4557b8fa044eaaceae6257b5c`（来源：`git ls-remote`）。
  - diff 的基线是 `c7c8781`（Rev 2 加上 CI 修复）。
- 审查时间（UTC）：2026-12-02T07:18:25Z 开始，2026-12-02T07:22Z 结束。
  - Dawson Creek：2026-12-02T00:18:25-07:00 至 00:22-07:00 [America/Dawson_Creek]。
  - 来源：本容器的系统时钟。

## 总体结论（Overall status）：PASS WITH FINDINGS

这是对现状的判断，不是指令。各条建议是否采纳、何时处理，由项目负责人与 Gemini 决定。

**已验证**

- 122 个 v41 冻结文件未改动。
- 在 Python 3.11、3.12、3.13 以及 `-O` 模式下，43 项测试和 gate 全部通过。
- 所有确定性字段与 ZIP 中附带的 gate 报告完全一致。

**已关闭**

- J：正向与负向基准现在使用同一个基线。
- M：新组合场景与重复场景已分开统计。
- N：`finalize_tx` 现在会明确报错。
- CI 依赖安装。
- Rev 4 与 55.2 的回归检查（G、H、E、F、3、A）以及模糊测试：0 违例。

**未关闭**

- 反例 K：“比字典对照少 1 步”的结果，来自基准脚本自己加上的 1 步，不是环境里真实发生的交互。
- 反例 L-1 / L-2：之所以能通过，是因为训练集里加了一个对比场景；归纳算法本身没有改。

## 发现（Findings）

### F1 — High — 多跳优势来自脚本附加的计分，而不是真实交互

- **文件与行号：**
  - `dkb_sdk/cross_scene_induction_v55.py` 第 746–761 行：多出的 1 步在这里加进计数。
  - 第 573–584 行：`law::calibrate_slide_track` 是在固定代码里注册的，不是从数据归纳出来的。
- **证据**（`证据/反例/probe_r3_K_downstream_penalty_out.txt`）：

| 策略 | 报告交互数 | 环境真实 step | 脚本附加的步数 |
| --- | ---: | ---: | ---: |
| `depgraph_minimal_auto` | 4 | 4 | 0 |
| `dict_direct_only_auto` | 5 | 4 | 1 |

  - 环境的动作只有 `flat_push`、`grip_lift_place`、`lever_slide` 三个。环境中没有校准动作，`law::calibrate_slide_track` 从未被执行，也不是归纳得到的。
  - 这个 +1 只在同时满足三个条件时才加上：场景是 `book_scene`、故障中包含 `surface_sticky`、下游规律仍为 VERIFIED。
- **影响：**
  - 按真实交互算，依赖图和字典对照打平，都是 4 步。
  - 交付报告里“字典对照多浪费 1 步”“节省 1 步”的结论，来自计分规则，而不是行为差异。按协议，这属于“无效的测试证据”。
- **复现：** `python3 probe_r3_K_downstream_penalty.py <rev3 目录>`
- **可考虑的做法：**
  - 把下游校准做成环境里真实的动作，或者带成功条件的下游任务，让两种策略都去实际执行。这样差异就来自轨迹本身，而不是记账。
  - 或者在报告中把这一项改称为“依赖图状态差异（下游被标记为 NEEDS_REVALIDATION）”，不再计为“节省的交互”。
  - 下游规律也可以考虑从交互数据中归纳（例如从 `slide_track_used(obj)` 这个效果），而不是在固定代码里注册。

### F2 — Medium — L-1 / L-2 的修复依赖新增的对比场景，归纳方法本身没有变

- **文件与行号：**
  - `dkb_sdk/cross_scene_induction_v55.py` 第 80–86 行：新增训练场景 `slide_tray_scene`。
  - 第 462–465 行：触发属性仍然是用“负例属性并集减去正例属性并集”算出来的。
- **证据**（`证据/反例/probe_r3_L_contrast_scene_out.txt`）：
  - 去掉 `slide_tray_scene` 后，`flat_push` 的触发属性退回到 `contact_medium`、`contact_small`、`rigid_heavy`、`upright_required`，L-1 和 L-2 再次被误拒（`INAPPLICABLE_ATTRS:contact_medium`、`INAPPLICABLE_ATTRS:low_friction`）。
  - `slide_tray_scene` 同时带有 `contact_small` 和 `contact_medium` 两个属性。它的属性正好覆盖了所有需要排除的无关属性，而且不含任何因果属性。
  - 在负例 `cup_scene` 中加入一个无关属性 `glossy_finish`，它就会变成 `flat_push` 的触发属性，`glossy_box_scene` 因此被误拒，而在环境中 `flat_push` 实际是能成功的。
- **影响：** 修正来自按答案设计的训练数据，识别因果触发属性的能力并没有提高。一旦新场景的属性超出训练覆盖范围，问题就会重新出现。
- **复现：** `python3 probe_r3_L_contrast_scene.py <rev3 目录>`
- **可考虑的做法：**
  - 改用受控对比：对每个负例，找出它与某个正例之间最小的属性差异；或者在环境中做针对性的补充探索，逐个属性做消融。
  - 或者在报告中注明：“触发属性的识别依赖训练场景的属性覆盖面”。
  - 可以考虑去掉 `slide_tray_scene` 中物理上互相矛盾的属性组合，并把 `glossy_finish` 反例写成回归测试。

### F3 — Medium — “无预知标签的自主检测”实际读取的是环境直接返回的标签

- **文件与行号：**
  - `dkb_sdk/cross_scene_induction_v55.py` 第 194–297 行：`env.step` 的每次返回都带有 `failure_category`、`violated_env_channel`、`exercised_env_channel`、`missing_preconditions`。
  - 第 542 行和第 654–657 行：智能体直接使用这些字段。
- **证据**（`证据/反例/probe_r3_env_labels_out.txt`）：
  - 发生故障时，环境直接返回 `violated_env_channel = 'env_surface_friction'`。
  - 成功时，环境会告诉智能体每个动作属于哪个约束通道（`exercised_env_channel`）。这相当于把原来手写的 `ACTION_ENV_CONSTRAINT_MAP` 搬进了环境。
- **影响：**
  - 与 Rev 2 中由基准直接告知标签相比，这是一个进步。
  - 但文档字符串和报告中的说法（“NO oracle hint”“without any hardcoded dictionary”“自主识别故障通道”）言过其实。故障定位和通道归属是环境提供的诊断信息，不是智能体推断出来的。
  - 按协议架构清单中“模拟路径被当成真实路径”这一项，这一点需要明确说明。
- **可考虑的做法：**
  - 在文档字符串和报告中改为“环境提供诊断通道字段”。
  - 如果要验证真正的自主定位，可以增加一种只返回成功或失败的模式，让智能体根据跨场景中哪些方法失败来推断故障通道。

### F4 — Low — 交付物不在仓库中，因此没有 commit SHA

- **证据：** 审查时，`dev/phase55-3` 和 PR #1 仍停在 `c7c8781`；Rev 3 只以 ZIP 形式存在。
- **影响：** 协议第 5 节和第 7 节以 commit SHA 作为被审查快照的身份，以仓库作为事实来源。本次审查只能以 ZIP 的哈希作为标识。
- **可考虑的做法：** 把 Rev 3 推送到 `dev/phase55-3`。之后的审查就能对应到具体的 commit SHA，PR #1 上的 CI 也会自动重新运行。

### F5 — Low — 部分文档字符串中的数字已过时

- **文件与行号：**
  - `test_phase55_3_cross_scene_unit.py` 第 130–131 行，以及 `dkb_sdk/cross_scene_induction_v55.py` 第 835–836 行，写的是 6 / 11 / +2 / −1。
  - 实际的断言和 gate 报告是 7 / 12 / +3 / −2。
- **可考虑的做法：** 把文档字符串改成与断言一致。

### F6 — Low — 测试覆盖有所缩减

- **证据：**
  - `test_02` 删掉了 `grip_lift_place` 和 `flat_push` 关于 `support_scenes`、`common_add`、`common_del`、`scene_specific_pre` 的断言。
  - 原来的 `test_06`（负向对照）并入了 `test_04`，测试总数因此从 44 变为 43。
- **可考虑的做法：** 按加入 `slide_tray_scene` 后的归纳结果，补回这些骨架断言，防止骨架出现静默回退。

## 此前反例的回归状态（来自 reviews/13）

| 项目 | 状态 | 证据 |
| --- | --- | --- |
| J：基线不一致 | 已关闭。两个基准使用同一个惰性基线：局部扰动节省 +3（4 vs 7），全局扰动节省 −2（12 vs 10）。预先重探基线另行列出（局部 16，全局 22） | `benchmark_numbers_out.txt` |
| K：无预知标签、字典对照 | **未关闭**（见 F1、F3） | `probe_r3_K_downstream_penalty_out.txt` |
| L-1 / L-2：误拒合法场景 | **有条件通过**（见 F2） | `probe_r3_L_contrast_scene_out.txt` |
| M：未见场景与训练场景相同 | 已关闭。4 个新组合；2 个重复场景单独统计 | gate 报告 |
| N：`finalize_tx` 静默返回 False | 已关闭。现在会抛出 `TX_ALREADY_FINALIZED` 或 `TX_ALREADY_ROLLED_BACK` | `probe_r3_depgraph_regressions_out.txt` |
| CI 未安装依赖 | 已关闭（在 `c7c8781` 中修复） | reviews/14 |
| 依赖图 G、H、E、F、3、A；模糊测试 | 仍保持关闭；模糊测试 2,000 条序列、50,000 次操作，0 违例 | `probe_r3_depgraph_regressions_out.txt`、`fuzz_on_r3_out.txt` |

## 未能验证的事项（Unverified items）

- Rev 3 没有 CI 运行记录，因为代码不在仓库中。
- 交付报告中的工程部分（例如“Gemini 在本地 Python 3.11.2 上运行”）没有独立核实。本次实际执行过的内容都列在 `TEST_RESULTS.md` 中。
- `cross_scene_induction_v55.py` 中与基准无关的部分，没有逐行通读。

## 建议的下一步（Recommended next action）

以下仅供参考，由项目负责人决定：

1. 把 Rev 3 推送到 `dev/phase55-3`，让之后的审查和 CI 都能对应到具体的 commit SHA。
2. 处理 F1：把下游校准做成真实的动作或真实的下游任务，或者修改报告中的说法。
3. 处理 F2 和 F3：把 `glossy_finish` 反例和“只返回成功或失败”模式写成回归测试。
4. 请项目负责人决定：是否以目前已验证的范围（J、M、N、CI、完整性）验收 55.3，并把 F1–F3 转入 55.4 继续跟进。
