# Model card · YOLO26n-sem Patch640 PCB Inspection

| 项目 | 内容 |
|---|---|
| 任务 | VisA pcb1–pcb4 的二值语义分割。0 为背景，1 为缺陷。 |
| 初始化 | YOLO26n-sem ADE20K 预训练权重。 |
| 模型工件 | Patch640 `best.pt` 与部署 PT 的 SHA-256 相同。另有 FP32 ONNX 历史工件，详见 [工件指纹](../reports/artifact_hashes.csv)。公开再分发权限待确认。 |
| 输入和输出 | Patch640 接收 640×640 窗口。静态 ONNX opset 18，`images` FLOAT `[1,3,640,640]`，`output0` UINT8 `[1,640,640]`。最终输出为类 ID 图。 |
| 整图推理 | 640 窗口，步长 480，右/下边界贴齐。二维 Hann 加权二值类别图，权重下限 0.05。 |
| 历史训练环境 | Windows 11，RTX 4060 Laptop GPU，Ultralytics 8.4.231，Torch 2.14.1+cu126，详见 [原环境记录](environment.md)。 |

## 验证表现

在 264 张原始 VisA 验证图上，先累计像素混淆计数再计算指标。Patch640 的全局缺陷 IoU / 精确率（Precision）/ 召回率（Recall）/ Dice 为 **0.70582 / 0.76814 / 0.89690 / 0.82754**（投票阈值 0.50）。Patch640 @ 0.55 (val-tuned, non-blind) 的对应结果为 **0.70658 / 0.76946 / 0.89633 / 0.82806**，该阈值在同一验证集上选得，属于非盲测调优，不能作为无偏泛化性能估计。官方测试集此前已用于诊断分析，当前指标仅作内部工程基准。PCB4 的 Defect IoU 低于 Full1024。 [整图评估](../reports/evaluation/comparison_summary.csv) · [阈值报告](../reports/evaluation/threshold_overall.csv)

ONNX 历史一致性验证覆盖 20 张验证切片，比较 CUDA PyTorch 和 CPU ONNX Runtime 的最终类别图。平均像素一致率为 99.999658%。该证据只覆盖抽样切片的输出一致性。 [ONNX 验证表](../reports/deployment/onnx_verification.csv)

## 用途与边界

目标用途为公开数据上的算法研究、离线实验和作品集演示。面向新产线、相机、板型或缺陷定义时，需要独立样本、人工复核流程及漏检与误报验收标准。真实生产部署、Jetson 延时与 TensorRT 结果均待验证。 [局限性](limitations.md)
