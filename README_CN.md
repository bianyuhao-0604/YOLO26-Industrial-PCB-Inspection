# YOLO26 工业 PCB 缺陷检测

[English](README.md)

基于 Ultralytics YOLO26n-sem 和 VisA 的 PCB 缺陷二值语义分割工程。整板缩放容易损失细小缺陷的细节，大量背景像素也可能掩盖漏检，使总体像素准确率看起来很高。

## 工程贡献

我实现了数据准备和掩膜检查流程，排查了近全背景预测，并比较样本均衡和损失权重设置。我实现了 Patch640 滑窗切片与重叠融合，在原始尺寸图像上对比了分割效果，并完成 ONNX 导出与一致性检查。底层 YOLO26 架构和预训练模型来自 Ultralytics。

## 整体架构

```mermaid
flowchart LR
  A["VisA PCB images + masks"] --> B["Image-level split and mask checks"]
  B --> C["Balanced training + Patch640 extraction"]
  C --> D["YOLO26n-sem fine-tuning"]
  D --> E["Full1024 / Patch640 inference"]
  E --> F["Hann-weighted class voting for Patch640"]
  E --> G["Full-resolution validation"]
  F --> G
  D --> H["FP32 ONNX export"]
  H --> I["Paired PT / ONNX patch check"]
```

## 数据与分割任务

项目使用 VisA 的 PCB1–PCB4。类别图以 0 表示背景、1 表示缺陷。保留官方 highshot 测试集，在切片前从官方训练集划出验证集，得到 2,386 张训练图、264 张验证图和 1,766 张测试图。训练集原有 2,170 张正常图和 216 张异常图。均衡策略按板型保留全部异常训练图，抽取等量正常图。切片训练也平衡正负窗口。 [VisA 与官方划分](https://github.com/amazon-science/spot-diff) · [实验记录](docs/experiments.md)

Patch640 使用 640×640 窗口和 480 像素步长，末窗对齐图像边界。重叠区域使用权重下限为 0.05 的二维 Hann 窗融合，对硬类别掩膜的缺陷票数加权求比例，再逐像素按阈值生成掩膜。

## 主要结果

> [!IMPORTANT]
> **评估边界：** 0.55 投票阈值在同一验证集上选出，属于非盲测调优（val-tuned, non-blind），不能作为无偏的泛化性能估计。官方测试集此前已用于诊断分析，当前指标仅作内部工程基准。
>
> **Evaluation boundary:** The 0.55 vote threshold was selected on the same validation set (val-tuned, non-blind) and does not provide an unbiased estimate of generalization. The official test split was previously used for diagnostic analysis. All current metrics are for internal engineering benchmarking only.

两种方案在同一批 264 张原始 VisA 验证图上评估。IoU、精确率（Precision）、召回率（Recall）和 Dice 均先累计像素混淆计数再计算。

| 方案 | 缺陷 IoU | 精确率（Precision） | 召回率（Recall） | F1/Dice | 均值 ms/图 | P95 ms/图 | FPS | 显存峰值 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full1024 | 0.64000 | 0.81473 | 0.74900 | 0.78049 | 17.83 | 21.45 | — | — |
| Patch640 @ 0.50 | 0.70582 | 0.76814 | 0.89690 | 0.82754 | 64.06 | 74.12 | — | — |
| Patch640 @ 0.55 (val-tuned, non-blind) | 0.70658 | 0.76946 | 0.89633 | 0.82806 | — | — | — | — |

表中比较了两套训练及推理流程。RTX 4060 Laptop GPU 的墙钟计时不含读取输入和写最终掩膜。Patch640 还计入切片、融合及融合分数数组落盘。0.55 行来自同一验证集上对已保存融合分数的阈值扫描。`—` 表示该设置下未测量或未记录的指标。 [指标 CSV](reports/evaluation/comparison_summary.csv) · [阈值扫描 CSV](reports/evaluation/threshold_overall.csv) · [实验记录](docs/experiments.md)

### 代表性验证案例

各面板使用相同裁剪区域，IoU 按投票阈值 0.50 下的整图计算。`pcb4_020` 样本掩膜重合度较高（IoU 0.9037），`pcb4_046` 样本大面积漏检（IoU 0.0347）。两张叠加图的颜色约定均为绿色 Green = True Positive（正确检出），蓝色 Blue = False Positive（误报），红色 Red = False Negative（漏检）。

![pcb4_020，IoU 0.9037，Green = True Positive（正确检出），Blue = False Positive（误报），Red = False Negative（漏检）](assets/cases/success.png)

*`pcb4_020` — IoU 0.9037。绿色 Green = True Positive（正确检出），蓝色 Blue = False Positive（误报），红色 Red = False Negative（漏检）。*

![pcb4_046，IoU 0.0347，Green = True Positive（正确检出），Blue = False Positive（误报），Red = False Negative（漏检）](assets/cases/failure.png)

*`pcb4_046` — IoU 0.0347。绿色 Green = True Positive（正确检出），蓝色 Blue = False Positive（误报），红色 Red = False Negative（漏检）。*

[案例来源及 CC BY 4.0 署名](assets/cases/ATTRIBUTION.md)

### 模型规模与导出

开发记录中模型融合前有 **1,630,692 个参数**，融合后有 **1,625,612 个参数**。归档 Patch640 PT 为 **3.28 MiB**，FP32 ONNX 为 **5.99 MiB**。ONNX 输入为 `[1, 3, 640, 640]`，输出为 `[1, 640, 640]` 的 UINT8 类别图。在 20 张验证切片上，CUDA PyTorch 与 CPU ONNX Runtime 的最终掩膜平均像素一致率为 **99.999658%**。 [工件哈希](reports/artifact_hashes.csv) · [ONNX 验证](reports/deployment/onnx_verification.csv)

## 快速开始与复现

在仓库根目录新建 Python 3.11.6 环境，先安装经核实的桌面版 PyTorch 2.14.1+cu126 和 TorchVision 0.29.1+cu126，再执行以下命令。 [环境与 wheel 要求](docs/environment.md)

```sh
python -m pip install -r requirements/onnx.txt
python -m pip install -e . --no-deps
python scripts/train_visa_patch640.py --show-config
```

下载 VisA 及 highshot 划分，获取有权使用的 ADE20K 初始权重。复现指南列出了文件路径和哈希。随后运行主要对比流程，也可给训练命令传入其他 YAML。 [数据准备和完整实验命令](docs/reproducibility.md)

```sh
python scripts/prepare_visa.py
python scripts/tools/check_visa_masks.py
python scripts/prepare_balanced_visa.py
python scripts/prepare_visa_patches.py
python scripts/train_visa_weighted_10.py --device 0
python scripts/train_visa_patch640.py --device 0
python scripts/evaluate_patch640.py --device 0
python scripts/sweep_patch_thresholds.py
python scripts/predict_image.py --model runs/YOLO26n_VisA_PCB_Patch640/weights/best.pt --image datasets/visa_pcb/images/val/pcb4_020.jpg --output diagnostics/pcb4_020.png --mode patch640 --device 0 --vote-threshold 0.5
```

将有权使用的 Patch640 权重复制到 `deployment/models/yolo26n_visa_pcb_patch640.pt`，然后导出及验证。

```sh
python scripts/export_patch640_onnx.py --device 0
python scripts/verify_patch640_onnx.py --device 0
```

## 仓库目录

| 路径 | 内容 |
|---|---|
| [src/pcb_inspection](src/pcb_inspection/) | 数据与掩膜处理、切片、训练、推理、指标和 ONNX 检查 |
| [scripts](scripts/) · [configs](configs/) | 命令入口、可执行配置和历史参数 |
| [reports](reports/) · [assets](assets/) | 原始指标、工件哈希、图表与案例 |
| [tests](tests/) · [deployment](deployment/) | 核心回归测试与 ONNX 接口 |
| [docs](docs/) | 复现指南、实验记录、模型卡与局限性 |

## 进度与局限

已完成数据准备、训练实验、整图验证，并归档 FP32 ONNX 导出和切片一致性记录。后续需用全新留出板图验证、开展多次受控实验，并对齐计时中的 I/O 边界。Jetson、TensorRT、FastAPI 和 PyQt 仍在规划中。 [局限性](docs/limitations.md) · [部署路线图](docs/roadmap.md)

## 引用与许可证

模型系列及预训练初始化来自 [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/)。数据来源为 Yang Zou、Jongheon Jeong、Latha Pemula、Dongqing Zhang 和 Onkar Dabeer 的 [SPot-the-Difference（ECCV 2022）](https://github.com/amazon-science/spot-diff)。案例图中的 VisA 成分按上游 [CC BY 4.0 数据许可](https://github.com/amazon-science/spot-diff/blob/main/LICENSE-DATASET)共享。

仓库自身的开源许可证及基础权重、派生权重的再分发权限待确认。已安装的 Ultralytics 包声明 AGPL-3.0。许可证与公开发布审查完成前，仓库应保持私有，基础及微调 PT 权重、ONNX 导出物和完整数据集在相关权限及发布范围确认前均排除在发布范围之外。详见[第三方声明 THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)、[案例署名](assets/cases/ATTRIBUTION.md)及[许可证审查](docs/license_compliance.md)。
