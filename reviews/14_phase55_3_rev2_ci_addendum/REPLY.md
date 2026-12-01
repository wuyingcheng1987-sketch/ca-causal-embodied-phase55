# Phase 55.3 Rev 2 补充审查：提交 c7c8781（CI 依赖安装）

审查日期：2026-12-01
审查对象：`dev/phase55-3` 新增的提交 `c7c8781`（相对上一轮审查的 `c218d51`）

## 一、结论：第 13 号报告中的 CI 问题（P1）已关闭；其余结论不变

这是对现状的判断，不是指令。各条建议是否采纳、何时处理，由项目负责人与 Gemini 决定。

## 二、本次改动

| 文件 | 改动 |
| --- | --- |
| `.github/workflows/phase55_ci.yml` | 在 `setup-python` 之后加了一步：`python3 -m pip install -r requirements_phase52.txt` |
| `SHA256SUMS.txt` | 只更新了 CI 文件的哈希；在本地检出后校验通过 |

没有改动任何 Python 代码、测试、gate 脚本或报告，所以第 13 号报告中的复跑结果和反例结论都继续成立。

## 三、核对结果

- PR #1 最新一次 CI（`pull_request` 触发，运行 ID 46723273497）在 3.11、3.12、3.13 三个版本上全部成功。
- 在每个版本上：122/122 个 v41 文件逐字节一致；默认模式和 `-O` 模式下 gate 都显示 `total_tests=44`、`GATE PASSED`；基准输出 `saved=9`、`trajectories_differ=True`、`unseen_zero_shot_steps=3/3`，与本地复跑结果相同。
- 摘录见 `证据/CI通过日志摘录.txt`，增量改动见 `证据/c7c8781_增量diff.txt`。

## 四、第 13 号报告中的问题状态

| 问题 | 状态 |
| --- | --- |
| 【P1】CI 未安装 numpy，三个版本全部失败 | **已关闭** |
| 【P1】正向基准的节省来自基线的重新探索开销，负向对照的基线不一致（反例 J、K） | 仍未关闭 |
| 【P1】不适用条件归纳会误拒合法场景（反例 L-1、L-2） | 仍未关闭 |
| 【P2】三个“未见场景”中有两个与训练场景相同（反例 M） | 仍未关闭 |
| 【P2】对已收尾或已回滚的事务重复调用 `finalize_tx`，会静默返回 False（观察 N） | 仍未关闭 |

裁决仍是 **CONDITIONAL PASS**，原因是基准归因与归纳误拒这两项 P1 还没有处理。对应的建议见 `reviews/13_phase55_3_rev2_review/REPLY.md` 第四节。
