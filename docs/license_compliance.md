# 发布前许可证审查

审查日期为 2026-12-17，范围为准备公开的正式工程。原始目录仅作为证据源读取。建议首发仅包含有权公开的项目源码、复现配置、统计、文档和已署名的 VisA 案例。根项目授权决定尚未落地，模型附件另设发布阻塞。

## 框架、权重和导出物

| 对象 | 实际证据 | 发布处置 |
|---|---|---|
| Ultralytics 框架 8.4.231 | 安装包 METADATA 声明 AGPL-3.0，训练与推理要求文件均固定 8.4.231。上游对应标签提供许可证正文，厂商另提供 Enterprise 方案。 | 公开作品集采用 AGPL 路线前，确认对拟授权代码的权利并满足相应告知及源码义务。 |
| `yolo26n-sem-ade20k.pt` 基础权重 | 厂商 ADE20K 指南明确引用该文件。官方 assets v8.4.0 发布页登记的 SHA-256 与本地文件及归档相同，为 `68ac71bef2868c987fff7cd7c49cb656922f6d8447ad21af3893305577435000`。厂商 YOLO26 文档明确写明代码与模型的 AGPL-3.0/Enterprise 路线。 | 首发链接到官方来源，继续排除本地副本。如需镜像，记录选定许可路线、适用的版权与许可声明以及对应源码交付方式。 |
| Patch640 微调 PT 和 FP32 ONNX | 微调起点为上述基础权重。归档指纹表明部署 PT 与训练 best PT 一致。厂商文档将自训模型和导出模型纳入相应许可路线。 | **模型附件阻塞**。在记录确切分发方案、对应源码和通知前，保持本地。ONNX 导出不会替换原模型的许可条件。若采用商业协议，核对书面授权是否实际覆盖计划中的再分发。 |

厂商文档另列出 ADE20K **图像**的使用限制。该数据集说明和官方发布权重的许可信息各自适用，不能用一方推定另一方。首发范围不含 ADE20K 图像或注释。厂商关于闭源、内部工具、SaaS 和导出模型的说明属于其公开授权立场，具体分发按适用许可正文和所持协议确定。 [8.4.231 LICENSE](https://github.com/ultralytics/ultralytics/blob/v8.4.231/LICENSE) · [官方权重与摘要](https://github.com/ultralytics/assets/releases/expanded_assets/v8.4.0#ref-list-161) · [ADE20K 指南](https://docs.ultralytics.com/datasets/semantic/ade20k/) · [YOLO26 许可证说明](https://docs.ultralytics.com/models/yolo26/) · [Enterprise 方案](https://www.ultralytics.com/license)

## VisA 图像与标注

上游分别提供代码 Apache-2.0 与数据 CC BY 4.0。数据许可允许在满足条件时分享及改编，须保留适用的作者、版权、来源和许可信息，说明改动，并避免附加限制。两张案例图可追溯到原始 PCB4 图像和标签，项目的 [案例署名](../assets/cases/ATTRIBUTION.md) 已记录作者、原始相对路径、许可证、裁剪与掩膜处理。两张 PNG 文件没有文本或 EXIF 元数据。发布时图片应和 README、署名页一并保留。完整 VisA 数据继续通过上游下载，首发不打包完整数据或原始分割 CSV。新增图片若来源或授权无法确认，先从候选清单排除。 [VisA 数据许可](https://github.com/amazon-science/spot-diff/blob/main/LICENSE-DATASET) · [VisA 代码许可](https://github.com/amazon-science/spot-diff/blob/main/LICENSE) · [CC BY 4.0 正文](https://creativecommons.org/licenses/by/4.0/legalcode)

## 其他依赖与引用代码

| 依赖 | 审查结果 |
|---|---|
| NumPy 2.4.6、Pillow 13.0.0 | 历史 METADATA 分别为 BSD-3-Clause、0BSD、MIT、Zlib、CC0-1.0 的组合，以及 MIT-CMU。 |
| OpenCV 5.1.0.95 | 历史包为 Apache 2.0。CI headless 变体的最终 wheel 及其打包组件须在锁定环境后核查。 |
| Torch 2.14.1+cu126、TorchVision 0.29.1+cu126 | Torch 元数据列有 Apache-2.0、LLVM 例外、BSD-2/3、BSL-1.0、MIT 等；TorchVision 为 BSD。CUDA 版二进制及所带 NVIDIA 组件应以具体发行包的通知和附带条款核查。 |
| ONNX 1.23.2、ONNX Runtime 1.32.0、onnxslim 0.1.100 | 历史包分别声明 Apache-2.0、MIT、MIT。 |
| Ultralytics Platform 0.1.145、THOP 2.2.5 | 历史包分别声明 AGPL-3.0-only、AGPL-3.0。 |
| pytest、Ruff、GitHub Actions | 属于开发或 CI 工具，与应用源码分开。pytest 与 Ruff 上游均使用 MIT。GitHub Actions 由工作流引用，未将 action 源码复制进工程。 |

运行依赖通过 requirements 声明。当前发布候选中没有上游工具仓库、框架源码副本、外部 wheel 或完整数据。将正式工程 Python 函数与原工程保存的 SPot-the-Difference Python 工具做规范化 AST 精确比较，未发现匹配。该检查无法识别改写、片段借用或未留档来源。需由代码作者复核外部片段出处。发布二进制、容器或捆绑依赖前，另核对实际解析版本的传递依赖和各发行包的许可证及通知。 [安装包版本快照](../reports/environment/original_packages.csv) · [第三方声明](../THIRD_PARTY_NOTICES.md) · [pytest 许可](https://github.com/pytest-dev/pytest/blob/main/LICENSE) · [Ruff 许可](https://github.com/astral-sh/ruff/blob/main/LICENSE)

## 根项目许可证建议

建议所有权人确认后，对本人有权许可的工程代码采用 **AGPL-3.0-only**，作为与当前 Ultralytics 开源路线对齐的首发方案。加入完整 LICENSE，同步更新中英文 README，保留第三方声明。按实际分发方式标记修改、保留版权通知，并提供适用的对应源码及控制构建、安装和运行的脚本。对适用的修改程序网络交互场景，核对 AGPL 第 13 条的源码提供义务。VisA 案例继续按其数据许可标注，第三方依赖保留原许可证，模型附件单独办理。未收到所有权人的选择，本次未写入根 LICENSE。 [AGPL 正文（上游版本）](https://github.com/ultralytics/ultralytics/blob/v8.4.231/LICENSE)
