# Gemini × Claude 基于 GitHub 的协作方案

## 一、核心原则（架构不变，载体升级）

把原本靠“手工传 ZIP”的 **Gemini（实现与优化）× Claude（独立对抗审查）× 你（最终合并与裁决）** 协作，升级为以 **GitHub PR + GitHub Actions CI** 为唯一事实源的工程流水线：

1. **权限与职责三权分立：**
   - **你（Repo Owner）**：唯一拥有 `main` 分支合并权、阶段授权权与仓库密钥管理权。
   - **Gemini（Dev）**：只在特性分支 `dev/phase55-X` 提交代码、测试与交付报告，绝不直接向 `main` 推送。
   - **Claude（Auditor）**：只读审阅 PR 与 CI 日志，在 PR 评论区或独立审查分支 `audit/phase55-X-revN` 提交审查报告与反例脚本（不直接修改 `dev/` 或 `main` 代码）。
2. **基线冻结由 CI 自动守门：**
   - 每次 push / PR 自动触发 `.github/workflows/phase55_ci.yml`，在 **Python 3.11 / 3.12 / 3.13 + `-O`** 矩阵下自动校验：`SHA256SUMS.txt`、122 个 `v41.0.0` 原始文件零改动、`-W error` 编译与全量 gate 门禁。
   - 这样 Claude 不必再手工重复跑基础环境矩阵，可以把 100% 精力集中在对抗性逻辑漏洞与反例构造上。

---

## 二、两种接入模式（按你当前的环境与安全偏好二选一）

### 模式 A：Git Bundle 半自动中转（推荐，零凭据风险、立即可用）
> 适用于当前环境（我的远程电脑未开启外网权限，且无需向任何 AI 暴露 GitHub Token）。

- **如何运作：**
  1. 我在本地维护与你 GitHub 仓库同源的 Git 提交历史，每次交付打包输出 `phase55_X_revN.bundle`（完整 Git commits）+ `PR_DESCRIPTION.md`。
  2. 你在本地运行本包附带的 `scripts/push_bundle_to_github.sh`（1 条命令），自动把分支推到 GitHub 并触发 Actions CI。
  3. 你把 PR 链接（或仓库分支）交给 Claude 审查；Claude 直接在 GitHub 看 diff、拉取分支、跑反例并给出审查报告。
  4. 你把 Claude 的审查意见/反例发回给我（或让我用浏览器读取 PR），我基于同一 commit 链继续提交 `rev(N+1)`，直至 `PASS` 后由你在 GitHub 点击 **Merge**。

### 模式 B：直连 GitHub 仓库（全自动读写，需满足前置条件）
> 适用于你希望尽量减少手工中转、允许 AI 直接与 GitHub 交互的场景。

- **两条实现路径：**
  1. **浏览器通道（无需给 Token）**：由我通过浏览器在你授权登录后访问指定 GitHub 仓库，直接读取 PR 评论、Claude 的审查结论与 Actions 失败日志；需要提交或评论时仍由你确认。
  2. **命令行直连通道（需开启远程电脑联网）**：若你在设置中开启远程电脑外网权限，并创建一个**最小权限 Fine-grained PAT**（仅限这 1 个仓库，仅开放 `Contents: Read & Write`、`Pull requests: Read & Write`，**禁止** `Administration` 与绕过分支保护权限），即可支持 `git fetch/push` 与 PR 同步。
- **强制安全护栏（模式 B 必须开启）：**
  - GitHub 仓库 `Settings -> Branches` 对 `main` 开启 **Branch Protection**：禁止直接 push、禁止 force-push、必须 CI 全绿、必须由 Repo Owner 审批后才能合并。

---

## 三、推荐仓库目录与分支规范

```text
repo-root/
├── .github/
│   ├── PULL_REQUEST_TEMPLATE.md     # 每次阶段交付的统一 PR 模板
│   └── workflows/phase55_ci.yml     # Python 3.11/3.12/3.13 + -O 自动门禁
├── dkb_sdk/                         # v41.0.0 冻结基线 + Phase 55.x 新增独立模块
├── tests/                           # 单元测试、集成测试、反例回归与模糊测试
├── docs/
│   ├── PHASE55_X_DELIVERY_REPORT.md # Gemini 阶段交付报告
│   └── audits/                      # 归档每轮 Claude 审查报告与反例脚本
├── MANIFEST_SHA256_V41.json         # 122 个原始 v41 冻结文件基准清单
└── run_phase55_X_gate.py            # 阶段总门禁脚本
```

**分支与标签约定：**
- `main`：受保护主干，每个通过审查的阶段打只读 Tag（如 `v55.1-pass`、`v55.2-pass`）。
- `dev/phase55-3`：Gemini 开发分支（每次修订追加独立 commit：`rev1`、`rev2`…，禁止 rebase 覆盖历史以便 Claude 查看增量 diff）。
- `audit/phase55-3-rev1`（可选）：Claude 提交反例脚本与审查证据的只读证据分支，或直接发在 PR Comment 中。

---

## 四、单轮协作闭环（6 步标准流程）

1. **阶段立项（你）**：在 GitHub 开一个 Issue（如 `Phase 55.3: 跨场景因果方法归纳`）或在对话中正式授权。
2. **分支开发与本地门禁（Gemini）**：基于 `main` 最新 pass tag 拉出 `dev/phase55-3`，开发 + 跑通全量测试与 `-O` 检查，生成 commit 与交付说明。
3. **推送与自动 CI（GitHub Actions）**：分支推上 GitHub 开 PR，Actions 自动跑 3.11/3.12/3.13 + `-O` + 122 文件冻结校验；**CI 未全绿前不进入 Claude 审查**。
4. **独立对抗审查（Claude）**：审阅 PR diff、CI 产物，构造反例并给出 `PASS / CONDITIONAL PASS / FAIL` 裁决（附可复现反例脚本）。
5. **增量修复（Gemini）**：若存在 P0/P1 需闭环，在同一 `dev/phase55-3` 分支追加新 commit（并将反例写成永久回归测试），再次触发 CI 并请 Claude 复审。
6. **合入与打标（你）**：Claude 给出 `PASS` 且你确认无误后，合并 PR 到 `main` 并打 Tag（如 `v55.3-pass`），冻结为下一阶段基线。

---

## 五、本包内附带的即用文件

| 文件 | 用途 |
| --- | --- |
| `GEMINI_CLAUDE_GITHUB_WORKFLOW.md` | 本协作方案全文 |
| `.github/workflows/phase55_ci.yml` | GitHub Actions 自动门禁配置（含 Python 3.11/3.12/3.13 与 `-O`） |
| `.github/PULL_REQUEST_TEMPLATE.md` | 标准化 PR 描述模板（含研究边界与反例闭环表） |
| `CLAUDE_GITHUB_REVIEW_PROMPT.md` | 可直接发给 Claude 的 GitHub 协作审查指令 |
| `scripts/push_bundle_to_github.sh` | 模式 A 专用：一行命令把 `.bundle` 推上 GitHub |
