# 公开发布清单

审查日期为 2026-12-17。当前状态为 **待完成根项目授权与首次 Git 暂存审查**。基础和派生模型都应在附件授权条件明确前排除。 [许可证审查](license_compliance.md)

## 已检查

- [x] 枚举正式工程中的 118 个发布候选文件（本次两份报告写入前），排除 Git 元数据、pytest 缓存及 Python 字节码目录。合计 581,161 字节，最大文件为 `assets/cases/success.png`（110,212 字节）。候选中未发现模型、数据归档、密钥文件或超限文件。 [GitHub 文件大小限制](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)
- [x] 对候选文本按常见 GitHub/OpenAI/AWS 密钥形态、私钥头、凭据赋值、URL 内嵌认证、邮箱及个人路径进行模式筛查，未发现命中。两张案例图检查了图像元数据，未发现 EXIF 或嵌入文本。未发现明显的公司数据入口。模式扫描无法证明没有隐写、未知格式的凭据或公司版权归属问题。
- [x] 历史环境文档中的 GPU 型号、显存与驱动版本属于复现信息。未发现设备序列号、MAC、机器名或 Windows 用户目录残留。公开前由所有权人确认是否保留设备配置。
- [x] 正式及原始目录的 `git rev-parse --show-toplevel` 均确认当前不在 Git 仓库中。正式目录没有 `.git`，本地无提交、暂存区或远端可审。若曾有另一份仓库或历史，本次未获得该副本。
- [x] 现有 `.gitignore` 已覆盖主要模型后缀、常规数据/训练目录、虚拟环境、Python 和 pytest 缓存、常见 dotenv 文件。本地确有忽略范围内的 pytest 临时目录。
- [x] CI 权限为 `contents: read`，使用 `pull_request` 而非提权的 `pull_request_target`，未发现直接引用项目 secrets。已使用大版本标签的 Actions 建议在后续发布加固时锁定到核实的 commit SHA，并关闭无需使用的 checkout 凭据持久化。

## 首次提交前处理

- [ ] 由权利人确认项目根许可证以及首次公开的内容范围。采用 AGPL 路线时加入 LICENSE，同步 README 和第三方声明。只保留已署名并确认来源的两张案例图。
- [ ] 补充忽略规则并检查实际暂存结果。现有规则尚未覆盖 `.ruff_cache/`、`pytest-results.xml`、`.coverage*`、`htmlcov/`、`*.whl` 及散落在约定目录之外的 `VisA_*.tar`、`*.ckpt`、`*.pkl`、`*.npy`、`*.npz` 等工件。可按实际产物选用模式；密钥、私有报告和任何用于本机配置的文件仍需逐项审查。不要屏蔽已获准的案例、测试或报告。
- [ ] 先用 `git add --dry-run .` 审查将加入的文件，再明确暂存允许发布的路径。检查 `git status --short --ignored`、`git diff --cached --name-only` 和 `git diff --cached`。在初始化后用 `git check-ignore -v -- <path>` 核实具体规则。审查 `.env.example` 仅含占位值。
- [ ] 若接入已有仓库，对所有分支、标签及可达历史执行凭据和大对象扫描，例如先用 `git log --all --name-only` 和 `git rev-list --objects --all` 找到待核查路径。若发现曾提交有效密钥，先撤销并轮换，再按托管方指南处理历史。 [GitHub 敏感数据处理指南](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository)
- [ ] 等首次 Windows/Linux CI 完成，再将托管结果写入对外状态。保留可重建环境、合成测试与归档统计。完整数据、原始日志转储、缓存、内网资料均排除。
- [ ] **独立附件门槛**：首次发布时排除全部 PT、ONNX、TensorRT 引擎和未核实数据。后续确需公开时，逐个记录来源、哈希、许可依据、对应源码/通知、发布渠道和最终授权决定。Git LFS 或 Release 只解决传输，不改变再分发条件。

本次只写审查文档。没有初始化 Git、提交、更改许可证、修改忽略规则、公开仓库或上传工件。
