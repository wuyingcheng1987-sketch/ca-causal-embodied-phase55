# TEST_RESULTS — Phase 55.3 Rev 3

- 审查对象：`phase55_3_rev3_deliverable.zip`，SHA-256 `93e91ccf5a3eaad363638ed3dce17de360c904096c0c1ee6d0be48cfb731bcf2`。没有 commit SHA，见 CLAUDE_FINDINGS 中的 F4。
- 执行环境：Linux 云端容器。每个 Python 版本都在解压目录的独立副本中运行。
- 时间均为 UTC，来自本容器的系统时钟。

## 已执行

| 命令 | 环境 | 开始时间（UTC） | 结果 |
| --- | --- | --- | --- |
| `sha256sum -c --quiet SHA256SUMS.txt` | — | 2026-12-02T07:18Z | 通过 |
| 将 122 个 v41 文件与此前审查过的 v41 归档逐字节比对 | — | 2026-12-02T07:18Z | 0 修改，0 缺失 |
| `python -W error -m py_compile dkb_sdk/causal_dep_graph_v53.py dkb_sdk/cross_scene_induction_v55.py test_phase53_*.py test_phase55_*.py run_phase55_*_gate.py` | 3.11.18、3.12.3、3.13.18 | 07:19–07:20Z | 通过，0 警告 |
| `python run_phase55_3_gate.py` | Python 3.13.18 / NumPy 2.5.3 | 2026-12-02T07:19:22Z | 退出码 0，43 项测试，`GATE PASSED` |
| `python run_phase55_3_gate.py` | Python 3.11.18 / NumPy 2.4.6 | 2026-12-02T07:19:35Z | 退出码 0，43 项测试，`GATE PASSED` |
| `python run_phase55_3_gate.py` | Python 3.12.3 / NumPy 2.5.5 | 2026-12-02T07:19:51Z | 退出码 0，43 项测试，`GATE PASSED` |
| `python3 -O run_phase55_3_gate.py` | Python 3.13.18 | 2026-12-02T07:20:08Z | 退出码 0，43 项测试，`GATE PASSED`（此模式下 gate 按设计不写报告） |
| 重跑生成的 gate 报告与随包报告逐字段比对 | 3.11 / 3.12 / 3.13 | 07:20Z | 只有 `elapsed_s` 和 `runtime/python_version` 不同，其余确定性字段全部一致 |
| `probe_r3_K_downstream_penalty.py` | 3.13 | 07:20Z | 字典对照：真实 4 步，另有脚本附加的 1 步（F1） |
| `probe_r3_L_contrast_scene.py` | 3.13 | 07:20Z | 去掉对比场景后 L-1 / L-2 再次失败；含无关属性 `glossy_finish` 的场景被误拒（F2） |
| `probe_r3_env_labels.py` | 3.13 | 07:20Z | 环境直接返回 `violated_env_channel` / `exercised_env_channel`（F3） |
| `probe_r3_depgraph_regressions.py` | 3.13 | 07:21Z | G、H、E、F、3、A 仍保持关闭；N 已关闭 |
| `fuzz_on_r3.py`（2,000 条序列 / 50,000 次操作） | 3.13 | 07:21Z | 0 违例 |

gate 摘要行（三个版本以及 `-O` 模式下完全相同）：

```
[Cross-Scene Benchmark] depgraph_auto=4 | dict_direct_auto=5 | lazy_global_auto=7 | upfront_reexplore=16 | saved_vs_lazy=3 | saved_vs_dict=1 | novel_unseen=4/4
```

## 未执行

- GitHub Actions CI：Rev 3 尚未推送到仓库，因此没有 CI 运行。
- `phase52_minimal_cpu_example.py` 和 v41 时期的 `ca_2d_phase52_suite.py` 没有单独运行；这两个文件在本次修订中没有改动。

## 相关日志

- `证据/gate输出_3.11.txt`、`证据/gate输出_3.12.txt`、`证据/gate输出_3.13.txt`、`证据/gate输出_O.txt`
- `证据/gate报告_差异.txt`
- `证据/随包_phase55_3_rev3_gate_report.json`、`证据/重跑_phase55_3_rev3_gate_report.json`
- `证据/rev2_c7c8781_到_rev3_代码diff.txt`
- `证据/反例/`（脚本及其输出）
