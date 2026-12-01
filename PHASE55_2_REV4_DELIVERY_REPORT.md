# Phase 55.2（Rev 4）交付报告 — CausalDepGraph

**基线版本：** `dkb_sdk v41.0.0`（122 个原始文件与 `MANIFEST_SHA256_V41.json` 逐字节一致，0 修改、0 缺失）  
**所属阶段：** Phase 55.2（仅包含 CausalDepGraph 模块与测试，未提前引入 Phase 55.3 及后续阶段代码）  
**前置审查闭环：** 关闭 Claude 对 Rev 3 的唯一 P0 发现（反例 E、F），并补齐单调版本号、嵌套 LIFO 兼容与 `REVOKED` 终态免疫保护。

## 一、Rev 4 修复摘要（关闭 Claude Rev 3 发现）

1. **【P0 闭环】反例 E / 反例 F — 回滚前原子一致性校验（禁止绕过 `REVOKED` 终态与覆盖事后注册）：**
   - `apply_minimal_repair` 在事务 delta 中同时记录受影响规律的 `prev_law_states` 与 `post_law_states`（事务执行后的 `(status, version)`）。
   - `rollback_repair` 在修改任何状态或弹出 `_active_tx_stack` 之前，先校验所有 `post_law_states` 中的规律当前 `(status, version)` 是否完全一致；一旦发现任一规律在事务后被 `revalidate_law`（如置为 `REVOKED` 终态，反例 E）或 `register_law`（如修改前置条件重注册，反例 F）修改或删除，立即原子拒绝整个回滚（不发生任何部分回滚），向 `audit_log` 写入 `ROLLBACK_REJECTED_CONFLICT`，并抛出 `ValueError("ROLLBACK_CONFLICT_LAW_MODIFIED:...")`。
2. **版本号严格单调递增（永不倒退）与嵌套 LIFO 兼容：**
   - 回滚成功时不再写回旧版本号，而是执行 `law.version += 1` 生成新版本，并将 `law_versions_after_rollback` 写入 `ROLLBACK_REPAIR` 审计日志。
   - 若 `_active_tx_stack` 中存在更早的活跃事务且其 `post_law_states[lid]` 精确匹配当前回滚事务的 `prev_law_states[lid]`，则同步推进该前置事务的期望后置版本号，确保合法的嵌套 LIFO 连续回滚（先 `tx2` 再 `tx1`）在版本号单调递增的前提下完整通过。
3. **`REVOKED` 终态在修复路径上的免疫保护与绑定跳过审计：**
   - `apply_minimal_repair` 遇到已处于 `REVOKED` 终态的规律时，不再将其降级覆盖为 `INVALIDATED` 或 `NEEDS_REVALIDATION`，确保 `REVOKED` 终态在所有路径上不可绕过。
   - 若被移除的动作绑定在事务后已被重新绑定到其他规律，`rollback_repair` 保留新绑定并在 `ROLLBACK_REPAIR` 审计日志的 `skipped_rebound_actions` 字段显式记录，消除静默跳过。
4. **移除死代码：** 删除 Rev 3 切换为逆操作增量回滚后已不再使用的 `_capture_snapshot` / `_restore_snapshot`。

## 二、测试与验收数据（34/34 全部通过）

- **新增回归测试（`test_phase53_2_depgraph_unit.py`）：**
  - `test_11_p0_counterexampleE_rollback_cannot_bypass_revoked_terminal_state`（反例 E）
  - `test_12_p0_counterexampleF_rollback_rejects_reregistered_law_atomically`（反例 F + 多规律原子拒绝）
  - `test_13_monotonic_versions_nested_lifo_and_revoked_immunity_on_repair`（版本号单调递增 + 嵌套 LIFO 回滚 + `REVOKED` 免疫）
- **总测试数：** `34/34` PASSED（含 13 项 DepGraph 单元、3 项集成、4 项 53.1 单元、3 项 53.1 集成、6 项 v41 回归、5 项 v40 回归），在常规 `python3` 与 `python3 -O` 下均全部通过。
- **200 组 8 物体 3 次动态重映射确定性指标：**
  - 总交互次数：`A = 17263` | `v41 = 9268` | `v55_depgraph = 9268` | `global_reset = 11911`
  - 清除后保留的失败缓存：`2746`
  - 运行时一致性检查：`392/392`
  - 逐步轨迹与 v41 一致：`200/200`

## 三、研究边界声明

- `actuator_authority = False`
- `external_physics_runtime_status = "NOT_EXECUTED"`
- `sensor_model_type = "SYNTHETIC_SENSOR_MODEL"`
- `budget_classification = "SOFT_REALTIME_PROCESS_ISOLATION"`
- `riemann_hypothesis_claim = "NONE"`
