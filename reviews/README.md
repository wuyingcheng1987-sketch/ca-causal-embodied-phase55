# Claude 审查建议汇总

本目录收录 Claude 在本项目中做出的全部独立审查报告、核对回复，以及对应的复现证据。

**本目录只包含建议与证据，不包含、也不修改任何项目代码。** 所有裁决与分级（PASS / CONDITIONAL PASS / FAIL，P0 / P1 / P2）都是对当时交付物现状的判断；各条建议是否采纳、何时处理，由项目负责人与实现方决定。

自 15 号起，报告按 `AI_COLLABORATION_PROTOCOL.md` 第 6 节拆为 `CLAUDE_FINDINGS.md`、`TEST_RESULTS.md`、`ARCHITECTURE_IMPACT.md`，结论用 PASS / PASS WITH FINDINGS / FAIL / BLOCKED，分级用 Critical / High / Medium / Low，时间按 `PROJECT_TIME_STANDARD.md` 记录。

每个子目录都附有 `SHA256SUMS.txt`，可以在该子目录内运行 `sha256sum -c SHA256SUMS.txt` 进行校验。`证据/反例/` 下的脚本只用于在审查方的临时副本中复现问题，不属于项目代码。

## 目录

| 序号 | 目录 | 审查对象 | 结论 / 要点 |
| --- | --- | --- | --- |
| 01 | `01_phase52_v41_review/` | Phase 52 审计包（v1–v41） | 完整性通过，结果可复现；Exp 7 冷启动少报、稳态 p99 被第 1 轮污染、两个闭环标志为写死常量；共 9 条建议 |
| 02 | `02_complete_archive_v1_v41_check/` | 完整总包（v1–v41，含协议文档） | 内容与前序材料逐字节一致；协议文档中有 3 处表述建议修正 |
| 03 | `03_reply_check_v41_to_v42/` | v41 → v42 协议确认回复 | 内容准确；建议在总清单中分别登记三个总包的哈希 |
| 04 | `04_phase53_v42_review/` | Phase 53（v42） | 历史冻结首次通过外部比对；`relational_law_and_memory_v18.py` 中的 `\l` 转义在 Python 3.12 及以上版本导致失败 |
| 05 | `05_reply_check_phase53_response/` | v43 修复计划回复 | 计划可行；补充多解释器测试、反事实对照组、v18 修补放入新归档 3 点 |
| 06 | `06_phase54_v43_review/` | Phase 54（v43） | 通过，无高优先级问题；Python 3.11 / 3.12 / 3.13 全部复现；4 条中低优先级建议（参考语气） |
| 07 | `07_playbook_ack/` | Gemini × Claude 协同手册 | 确认 4 步审查流程；提示 v41 / v43 版本线分叉 |
| 08 | `08_phase55_2_rev1_review/` | Phase 55.2 Rev 1（CausalDepGraph） | CONDITIONAL PASS：非 LIFO 回滚会重放已撤销的修改（P0）、保留缓存计数偏高、依赖图未驱动决策等 |
| 09 | `09_phase55_2_rev2_review/` | Phase 55.2 Rev 2 | CONDITIONAL PASS：快照回滚会抹掉事务之后的新写入（P0）、递归 DFS 栈溢出等 |
| 10 | `10_phase55_2_rev3_review/` | Phase 55.2 Rev 3 | CONDITIONAL PASS：逆操作回滚可以绕过 REVOKED 终态，版本号倒退（P0） |
| 11 | `11_phase55_2_rev4_review/` | Phase 55.2 Rev 4 | PASS：无 P0；模糊测试 2,000 条序列 0 违例；遗留 1 项 P1（绑定恢复后指向已撤销规律）和 1 项 P2（冲突后栈阻塞） |
| 12 | `12_phase55_3_readiness_reply/` | 55.2 结项与 55.3 开工简报 | 事实核对一致；列出方案 A / B 的权衡和 55.3 基准设计参考，由负责人决定 |
| 13 | `13_phase55_3_rev2_review/` | Phase 55.3 Rev 2（PR #1，`dev/phase55-3`） | CONDITIONAL PASS：基准节省主要来自基线的重新探索，负向对照基线不一致（P1）；CI 未安装 numpy，全部失败（P1）；不适用条件归纳误拒合法场景（P1）；Rev 4 遗留项已关闭 |
| 14 | `14_phase55_3_rev2_ci_addendum/` | 55.3 Rev 2 补充（提交 `c7c8781`） | CI 安装依赖后三个版本全绿，CI 问题（P1）关闭；其余 P1 / P2 仍未关闭，裁决仍为 CONDITIONAL PASS |
| 15 | `15_phase55_3_rev3_review/` | 55.3 Rev 3（ZIP，SHA-256 `93e91ccf…`，未入库） | 按协作协议格式：PASS WITH FINDINGS。J / M / N / CI 已关闭；K 未关闭（字典对照多出的 1 步是脚本计分，High）；L 依赖人为加入的对比场景（Medium）；故障通道由环境直接给出（Medium） |

## 说明

- 01、04 两份是较早的报告，其中个别措辞偏指令性（如“建议改为……”）。自 06 起，报告统一采用“观察 + 可考虑的做法”的参考语气。两种写法的建议性质相同。
- 证据输出中出现的绝对路径，是审查时所用临时环境的路径，与项目无关。
- 各轮审查所用的原始交付包（SDK 归档、交付 ZIP）不在本目录中；它们的 SHA-256 记录在对应报告里。
