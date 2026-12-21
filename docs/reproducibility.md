# 实验复现

从仓库根目录执行。准备独立的工作目录和 [运行环境](environment.md)。数据准备和实验流程命令支持 `--root`，默认使用 checkout。单图推理使用显式的模型、图像和输出路径。Windows 和 Linux 使用同样的 Python 脚本，配置内的路径用正斜线，代码用 `pathlib` 解析。生成的数据 YAML 使用本次工作区的数据路径，迁移工作区后重新生成配置。将 `--config` 指向仓库内的配置可把代码与数据工作区分开。

## 1. 获取数据和权重

按 VisA 上游的 Data download 章节下载 `VisA_20220922.tar`，解压到 `datasets/raw/VisA/`。读取器接受该目录或其一级子目录作为数据根。确认其中有 `pcb1` 至 `pcb4` 及对应 `image_anno.csv`。将官方 `2cls_highshot.csv` 放到 `visa_source/spot-diff/split_csv/2cls_highshot.csv`，保留官方文件的行顺序。 [VisA 官方说明](https://github.com/amazon-science/spot-diff#data-download)

从获准来源获取 `yolo26n-sem-ade20k.pt`，放到 `weights/`。对比 [历史工件哈希表](../reports/artifact_hashes.csv) 中的 split CSV 和初始化权重条目。有发布授权时，可使用仓库的下载入口尝试通过 Ultralytics 获取基础权重，下载结果仍须按历史哈希核对。

```sh
python scripts/download_model.py
python scripts/tools/check_model.py
python -c "import hashlib,pathlib; p=pathlib.Path('weights/yolo26n-sem-ade20k.pt'); print(hashlib.sha256(p.read_bytes()).hexdigest())"
python -c "import hashlib,pathlib; p=pathlib.Path('visa_source/spot-diff/split_csv/2cls_highshot.csv'); print(hashlib.sha256(p.read_bytes()).hexdigest())"
```

## 2. 准备并检查数据

```sh
python scripts/prepare_visa.py
python scripts/tools/check_visa_masks.py
python scripts/tools/check_visa_resolution.py
python scripts/prepare_balanced_visa.py
python scripts/prepare_visa_patches.py
python scripts/tools/check_visa_patches.py
```

保留官方 test，从官方 train 按板型和标签抽取约 10% 验证集，划分种子 42。平衡采样和切片采样也使用种子 42。先按原图隔离，再执行 640×640、步长 480 和贴边补窗。训练切片平衡正负样本，验证保留全部切片。预期原图 train/val/test 为 2386/264/1766，平衡训练 432 张，切片 train/val 为 1474/1584。掩膜为 0 背景和 1 缺陷。若输出目录已存在，应选用新的工作区，以免混入旧数据。

## 3. 复现训练配置

`configs/train/` 是可执行配置，采用 YAML 1.2 的 JSON 子集。编辑时保留双引号、逗号及 JSON 布尔值的格式。`train` 仅包含原脚本显式参数，运行器原样传递；`historical_effective` 来自保存的 args.yaml，用于记录解析后的参数，包含 seed、数据增强策略和损失相关参数。它不覆盖框架默认值。未记录的数据用 unknown。Baseline 的历史 `optimizer: auto` 是配置值，运行时实际选到的优化器和学习率待确认。`cls_pw` 是框架参数，完整内部损失实现由固定版本决定。

| 实验 | 初始权重 | epochs 配置 | imgsz | 历史 seed | 优化器 | cls_pw |
|---|---|---:|---:|---:|---|---:|
| baseline | ADE20K | 100 | 640 | 0 | auto | 0.0 |
| balanced | ADE20K | 100 | 1024 | 42 | AdamW | 0.0 |
| weighted_05 | ADE20K | 100 | 1024 | 42 | AdamW | 0.5 |
| weighted_10 | ADE20K | 100 | 1024 | 42 | AdamW | 1.0 |
| patch640 | ADE20K | 100 | 640 | 42 | AdamW | 1.0 |

各配置的历史参数、路径和设备可在加载模型前打印。历史训练实际记录的轮数见 [实验记录](experiments.md)。

```sh
python scripts/train_visa.py --config configs/train/baseline.yaml --show-config
python scripts/train_visa.py --device 0
python scripts/train_visa_balanced.py --device 0
python scripts/train_visa_weighted.py --device 0
python scripts/train_visa_weighted_10.py --device 0
python scripts/train_visa_patch640.py --device 0
```

评估默认读取原 run 名下的 `best.pt`。在新的工作根运行时先确认训练输出名符合配置，避免因同名目录存在而自动递增。

## 4. 评估、推理、导出和验证

以下两条测试脚本分别对应历史 baseline 和 Balanced 的整图官方 test。Patch640 对比使用原图 val，阈值扫描仍在同一 val 上完成。

```sh
python scripts/validate_visa.py --device 0
python scripts/test_visa_balanced.py --device 0
python scripts/evaluate_patch640.py --device 0
python scripts/sweep_patch_thresholds.py
python scripts/predict_image.py --model runs/YOLO26n_VisA_PCB_Patch640/weights/best.pt --image path/to/pcb.jpg --output diagnostics/pcb_mask.png --mode patch640 --device 0 --vote-threshold 0.5
```

推理 PNG 类别编码为 0/1，普通看图工具中可能接近全黑。阈值 0.5 用于 Hann 加权后的类别投票比例。整图模式使用 `--mode full` 及 Full1024 对应 checkpoint。

将有权使用的 Patch640 最佳 PT **复制**到 `deployment/models/yolo26n_visa_pcb_patch640.pt`，并核对复制前后哈希，再运行：

```sh
python scripts/export_patch640_onnx.py --device 0
python scripts/verify_patch640_onnx.py --device 0
```

ONNX 验证用 CPU 后端与指定设备上的 PT 比较。记录是 20 张验证切片的类别掩膜一致性，种子 42，正负各 10 张。在本地保留每次运行的 `args.yaml`、`results.csv`、`pip freeze`、GPU/驱动信息、工作配置、split/manifest 和模型哈希。对照 [历史报告](../reports/evaluation/comparison_summary.csv) 时报告数据划分、阈值和指标定义。只有独立测试才可作为独立泛化结果。
