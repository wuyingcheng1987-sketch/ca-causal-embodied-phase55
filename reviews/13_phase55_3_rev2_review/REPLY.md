# Phase 55.3 Rev 2（跨场景方法归纳：书本 / 杯子 / 砖块）审查报告

审查日期：2026-12-01
审查对象：PR #1，`dev/phase55-3`（提交 `c218d51`）→ `main`（提交 `a154d70`，标签 `v55.2-pass`）

## 一、裁决：CONDITIONAL PASS

这是对现状的判断，不是指令。各条建议是否采纳、何时处理，由项目负责人与 Gemini 决定。

### 通过的部分

- **完整性**
  - `main` 与此前审查通过的 55.2 Rev 4 交付包逐文件一致，只多了 CI、协作文档和推送脚本。
  - 122 个 v41 文件 0 修改。
  - `dev/phase55-3` 只新增 55.3 相关文件，没有 55.4 及之后阶段的代码。
- **复跑**
  - 在 Python 3.11、3.12、3.13 以及 `python3 -O` 下，44 项测试和 gate 全部通过。
  - gate 报告中的所有确定性字段（基准轨迹、交互次数、负向对照结果）与提交的报告逐字一致；只有耗时、解释器版本和 `-O` 标志不同。
- **Rev 4 遗留项已关闭**
  - 反例 G：已关闭。回滚因冲突被拒绝；`revalidate_law` 撤销规律时，会同步清理指向它的绑定。
  - 观察 H：已关闭。`finalize_tx` 只能作用于栈顶事务，要求填写原因；事务收尾后不能再回滚，被阻塞的栈可以解除。
  - 更早的反例 E、F、3、A：仍保持关闭。
  - 模糊测试（2,000 条序列、50,000 次操作）：0 违例。

### 附条件的原因

没有 P0，但本阶段的核心结论在归因上站不住，另外 CI 处于失败状态：

1. **【P1】正向基准的“节省 9 次”主要来自基线的重新探索开销，而非扰动的局部性。** 负向对照之所以得到 0，是因为它换了一个更便宜的基线定义。
2. **【P1】PR 上的 CI 在三个 Python 版本上全部失败**，原因是工作流没有安装 numpy。
3. **【P1】“不适用条件”的归纳会把与失败无关的属性，以及由状态前置条件缺失导致的失败，都记成不适用的触发属性**，造成合法场景被错误拒绝。

## 二、完整性

| 检查项 | 结果 |
| --- | --- |
| `main` 与 55.2 Rev 4 交付包 | 逐文件一致；只多出 `.github/`、`.gitignore`、`docs/collab/`、`scripts/push_bundle_to_github.sh` |
| 122 个 v41 文件（`main`、`dev/phase55-3`） | 与此前审查的 v41 归档逐字节相同 |
| `dev/phase55-3` 中的 `SHA256SUMS.txt` | 通过 |
| 相对 `main` 的改动 | 新增 `cross_scene_induction_v55.py`、`run_phase55_3_gate.py`、2 个 55.3 测试文件、交付报告和 gate JSON；修改 `causal_dep_graph_v53.py`（finalize_tx、反例 G 冲突检查、撤销时清理绑定）、`test_phase53_2_depgraph_unit.py`，以及 CI 的编译检查列表 |

## 三、复跑

| 环境 | `-W error` 编译 | gate（44 项测试） | 确定性字段与提交的报告 |
| --- | --- | --- | --- |
| Python 3.11.18 / NumPy 2.4.6 | 通过 | 通过 | 一致 |
| Python 3.12.3 / NumPy 2.5.5 | 通过 | 通过 | 一致 |
| Python 3.13.18 / NumPy 2.5.3 | 通过 | 通过 | 一致 |
| Python 3.13.18 `-O` | 通过 | 通过 | 一致 |

基准输出：`depgraph_post_pert = 3`，`global_reset_post_pert = 12`，`saved = 9`，`trajectories_differ = True`，`unseen_zero_shot_steps = 3/3`。负向对照的 `saved = 0`。

## 四、发现与供参考的建议

### 【P1】正向基准的节省来自基线的重新探索开销；负向对照使用了不同的基线

**观察**

- 在正向基准（`run_cross_scene_repair_benchmark_v55`，第 550–554 行）中，`v41_style_global_reset` 会清空记忆，并把 3 个场景 × 3 个动作重新探索一遍，计 9 次交互，然后再求解。
- 在负向对照（`run_negative_control_global_perturbation_v55`，第 619–623 行）中，同名的基线只把规律标为 INVALIDATED，**不重新探索**。

**反例 J**（`证据/反例/probe_553_benchmark_attribution.py`）：负向对照改用正向基准的基线定义（清空后重新探索）：

| 扰动 | depgraph | 清空后重新探索 | 节省 |
| --- | ---: | ---: | ---: |
| 三类约束全部失效 | 9 | 18 | **9**（报告为 0） |
| 只有 surface_sticky 失效 | 3 | 12 | 9 |

局部扰动和全局扰动下的“节省”相同，说明这 9 次来自基线本身的重新探索，并不能说明“局部修复只在扰动具有局部性时带来收益”。交付报告第一节第 2 条的结论，在一致的基线下不成立。

**反例 K**（同一脚本）：

- 不使用依赖图，只按 `ACTION_ENV_CONSTRAINT_MAP` 字典删除对应方法，也得到 3 次交互，与依赖图完全相同。
- 在动作到约束一对一的映射下，依赖图相对一次字典查表没有额外收益。
- 此外，扰动对应哪个约束标签（`env_surface_friction`）是基准直接告诉 depgraph 智能体的，智能体没有自己检测；基线则得不到这个信息。

**可考虑的做法**

- 正向基准与负向对照使用同一个基线定义，并在报告中写明基线的具体行为。
- 增加一个“不知道扰动标签”的设置：由智能体在执行失败后，自己识别是哪个约束失效。这样才能把依赖图的价值与预先告知的信息区分开。
- 在依赖图确实有作用的结构上做对照，例如多个方法共享同一个约束、或者存在多跳依赖的场景，并加入“字典定向失效”作为额外的对照组，用来分离依赖图本身的贡献。

### 【P1】PR 上的 CI 在三个 Python 版本上全部失败

**观察**

- `.github/workflows/phase55_ci.yml` 在 `setup-python` 之后没有安装依赖。
- PR #1 的 3 次 CI 运行（3.11、3.12、3.13）都在 `import numpy` 时失败（`证据/CI失败日志摘录.txt`）。
- 交付报告中“44/44 通过”的结论，目前没有得到 CI 的验证。

**可考虑的做法**：在 `setup-python` 之后加一步 `python3 -m pip install -r requirements_phase52.txt`，或者直接 `pip install numpy`。这样 CI 结果就能和本地复跑结果相互印证。

### 【P1】“不适用条件”的归纳把相关当成了因果

**观察**

- `induce_from_concrete_memory`（第 321–326 行）用“负例场景的属性并集减去正例场景的属性并集”来作为不适用触发属性，结果把与失败没有因果关系的属性也算了进去。
- 由状态前置条件缺失导致的失败，也被当成属性造成的。例如 `book_scene` 的 `lever_slide` 失败，原因是缺少 `lever_ready`，结果 `contact_large`、`low_friction` 被记成了触发属性。
- 这与模块说明中的“inductively derives applicable vs. inapplicable physical conditions”、“zero hardcoded action rules”（第 13 行）的说法有出入；而且 `ACTION_ENV_CONSTRAINT_MAP` 本身就是手写的。

**反例 L**（`证据/反例/probe_553_induction.py`）：

- **L-1：** 场景属性为 {中等接触面、低摩擦、形状稳定、不易倾倒}，状态中有 `surface_clear`。环境中 `flat_push` 实际会成功，方法判定却是 `INAPPLICABLE_ATTRS:contact_medium`。
- **L-2：** 低摩擦、大接触面、有 `lever_ready` 的物体。环境中 `lever_slide` 实际会成功，方法判定却是 `INAPPLICABLE_ATTRS:contact_large,low_friction`，最后退回到试错探索，用了 3 步。

**可考虑的做法**

- 判断触发属性时，只采用失败原因与属性相关的负例；状态前置条件缺失造成的失败，归到 `common_pre` 或场景特有的前置条件里。
- 或者改用最小区分属性：每个负例只取一个能区分它与正例的最小属性子集。
- 在报告中注明，当前的归纳属于基于相关性的保守估计，可能出现误拒。
- 反例 L-1、L-2 可以直接写成回归测试。

### 【P2】三个“未见场景”中，有两个与训练场景完全相同

**观察**

- `flat_folder_scene` 与 `book_scene`、`tall_glass_scene` 与 `cup_scene` 的属性、初始状态和目标完全相同，只有名字不同（反例 M）。
- 只有 `heavy_mug_scene` 是新的属性组合。
- 报告中“未见属性组合零样本迁移 3/3”的说法，实际只有 1/3 是新组合。

**可考虑的做法**：改为 1/3（新组合），另外 2 个作为“同属性复现”单独统计；也可以再增加若干真正的新组合，包括会失败的组合。

### 【P2】对已收尾或已回滚的事务再次调用 `finalize_tx`，会静默返回 False

**观察**：`finalize_tx`（`causal_dep_graph_v53.py`，第 515–516 行）在事务已回滚或已收尾时直接返回 False（观察 N）。这和本轮“已收尾事务再回滚时明确报错”的做法不一致。

**可考虑的做法**：改为明确报错，例如 `TX_ALREADY_FINALIZED` 或 `TX_ALREADY_ROLLED_BACK`；或者在审计中记录一次重复调用。

### 观察（不计入分级）

- 提交的 gate 报告是在 `python3 -O` 下生成的（`optimize_flag = 1`）。可以考虑同时提交默认模式下的报告，或者在报告中注明生成方式。
- 合成环境的说明（`SYNTHETIC_SENSOR_MODEL`、未运行物理仿真）和迁移类型的区分，已经按上一轮的参考建议写进报告。
- v41 冻结文件 `relational_causal_v33.py` 在 Python 3.12 及以上版本仍有 `\P` 的 SyntaxWarning，这是选项 B 下的已知情况。

## 五、对下一轮的参考建议

1. 基准统一基线，加入“未告知扰动标签”和“字典定向失效”两种对照，重新给出收益结论。
2. CI 安装依赖后，在 PR 上跑出通过的结果。
3. 反例 J、K、L-1、L-2 写成回归测试；“未见场景”的统计口径改为 1/3 新组合。

## 六、证据文件

| 文件 | 说明 |
| --- | --- |
| `证据/gate输出_3.11.txt`、`证据/gate输出_3.12.txt`、`证据/gate输出_3.13.txt`、`证据/gate输出_O.txt` | 三个解释器与 `-O` 的 gate 输出 |
| `证据/gate报告_差异.txt` | 各次重跑与提交的 gate 报告之间的逐字段差异 |
| `证据/CI失败日志摘录.txt` | PR #1 CI 失败日志的摘录 |
| `证据/反例/probe_553_benchmark_attribution.py` 及输出 | 反例 J（基线不一致）、K（字典定向失效与依赖图结果相同） |
| `证据/反例/probe_553_induction.py` 及输出 | 反例 L（不适用条件误拒）、M（未见场景与训练场景相同） |
| `证据/反例/probe_553_depgraph_regressions.py` 及输出 | 反例 G、H、E、F、3、A 的回归，以及观察 N |
| `证据/反例/fuzz_rev4_on_553.py` 及输出 | 依赖图不变量模糊测试，0 违例 |

脚本用法：`python3 <脚本> <dev/phase55-3 检出目录的绝对路径>`
