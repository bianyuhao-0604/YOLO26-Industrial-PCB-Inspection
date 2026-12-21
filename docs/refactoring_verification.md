# 重构与一致性验证

## 代码变更清单

| 文件或模块 | 职责与变更 |
|---|---|
| `scripts/**.py` | 22 个原入口名保留。入口只调用共享 CLI，接受 `--root`，涉及设备选择的命令接受 `--device`。 |
| `cli.py`、`logging_utils.py` | 参数解析、按需加载工作流、Windows 多进程入口保护和进度日志。 |
| `datasets.py`、`patch_dataset.py` | VisA 官方划分、平衡训练抽样、原图分区后切片、坐标清单及 YAML 输出。 |
| `masks.py`、`data_checks.py`、`splits.py` | 二值掩膜检查、质量诊断、跨分集源文件路径及 SHA-256 检查。切片检查在创建目标目录之前运行。 |
| `tiling.py`、`inference.py` | 复用切片坐标、整图与切片 YOLO 调用、类别图提取及 Hann 加权硬投票。 |
| `metrics.py`、`evaluation.py` | 复用二值混淆矩阵、缺陷 IoU 及其他像素指标，保留整图对比、阈值扫描和调试输出。 |
| `training.py`、`models.py` | 合并共享训练入口和六套训练参数，保留过拟合诊断、测试集验证和模型辅助命令。 |
| `onnx_export.py`、`onnx_validation.py`、`onnx_contract.py` | 导出、抽样验证和静态 ONNX 契约检查。 |
| `tests/test_core.py` | 4 项回归测试，涵盖边缘坐标、硬投票、掩膜与指标及改名后的重复原图。 |

`docs/migration_map.md` 保留上一阶段原文件与正式工程入口的映射。本表记录入口背后的核心模块。

## 模块依赖

```text
scripts → cli → 各工作流
datasets → masks, splits
patch_dataset → masks, splits, tiling
evaluation → inference, metrics
inference → masks, tiling
onnx_export → onnx_contract
onnx_validation → onnx_contract, inference, masks, metrics
training / models / inference → Ultralytics（实际模型调用）
onnx_contract → ONNX（模型图签名）
```

第三方模型调用继续使用 YOLO 包装器。整图保持 OpenCV BGR 输入及 `imgsz=1024`。切片保持 BGR、640、步长 480、右侧和底部贴边及 batch=2。框架继续处理通道转换、归一化、布局、缩放和类别图恢复。融合累加经过 Hann 加权的 0/1 图，权重下限为 0.05。0.50 和扫描阈值均作用于加权投票比例。

原始 VisA 异常标注仍按历史规则将非零像素映射到类别 1。对准备后的单通道 PNG，读取并验证 0/1，遇到非法类别不再静默当作背景。导出/验证检查现有契约 `images FLOAT [1,3,640,640]` 与 `output0 UINT8 [1,640,640]`。历史 ONNX 为 opset 18。验证仍从切片验证集抽取 10 正、10 负，按最终掩膜比较。

## 对照结果

| 检查 | 结果 |
|---|---|
| 启动与静态检查 | 22 个入口的 `--help` 成功。核心模块可导入，Python 文件通过 AST 解析，4 项核心回归测试通过。 |
| 训练参数 | 从原始脚本提取的 6 套训练参数和 run 名与新预设一致，默认设备保持 0。未启动训练。 |
| 切片位置 | 对边长 640、641、1024、1070、1120、1358、1920 执行原函数和新函数，坐标完全一致。 |
| 同输入、同配置的模型边界对照 | 每种 PCB 各取一张真实验证图。旧、新代码收到相同 BGR 像素与同一预测替身。每批输入的 SHA-256 和预测调用参数相同，融合图逐像素相等，最大绝对差为 0。 |
| 真实历史评估数据 | 读取全部 264 份历史融合分数和对应原图 GT，阈值 0.50 下逐图混淆矩阵和指标一致。汇总 TP=216206、FP=65260、FN=24852、TN=395912274，缺陷 IoU=0.7058220542051071，与历史 CSV 一致。 |
| 掩膜和分区 | 264 张原图验证掩膜及 ONNX 历史样本对应的 20 张切片掩膜通过 0/1 检查。原图和平衡版的 train/val/test 均通过跨分集路径与精确字节检查。原 patch manifest 中 420 个训练和 264 个验证原图名无交集。 |
| 同权重端到端推理 | 原部署 PT 和 ONNX 指纹与归档一致。真实模型对照未执行：原 Python 3.11 虚拟环境无法启动，备用 Python 3.12 与原 Torch/ONNX 扩展 ABI 不兼容，ONNX Runtime 扩展加载失败。没有复跑导出、checker 或预测。 |

已执行部分未发现数值差异。新增的无效输入拒绝属于行为变更：非法 mask、跨分集的相同源路径或精确重复文件、异常 ONNX 张量签名会明确报错。重新编码后的近重复与同板同批次关系仍需依赖额外来源元数据检查。真实权重验证应在兼容环境中对同一 checkpoint、相同设备、相同框架版本和固定样本运行旧、新入口后再记录结论。
