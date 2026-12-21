# 环境管理

## 已核实的原环境

原虚拟环境的 `pyvenv.cfg` 记录 Python **3.11.6**。读取该环境的 `METADATA` 和 `WHEEL` 文件，确认 Ultralytics **8.4.231**、Torch **2.14.1+cu126**、TorchVision **0.29.1+cu126**。完整快照包含 69 个包及现存 wheel 标签，见 [包快照](../reports/environment/original_packages.csv) 和 [主机记录](../reports/environment/original_host.md)。这些快照供取证，不能用作跨平台锁文件。

当前主机读到 Windows 11 Professional 24H2（26100）和 RTX 4060 Laptop GPU（8188 MiB，驱动 566.24）。历史每次运行对应的系统构建号、驱动和实际选择的 CUDA 内核版本均待确认。旧虚拟环境指向的 Python 无法启动，未用其他版本冒充原环境。旧环境未被修改。

## 依赖分层

| 文件 | 用途 |
|---|---|
| `requirements/common.txt` | NumPy、Pillow，覆盖数据准备、掩膜读写及核心测试。 |
| `requirements/train.txt` | 训练与评估所需的 Ultralytics、OpenCV，约束历史 Torch 与 TorchVision CUDA 构建。 |
| `requirements/inference.txt` | PyTorch 推理。当前实现同样经过 Ultralytics，直接依赖与训练组相同。 |
| `requirements/onnx.txt` | 现有 YOLO 包装器的 ONNX 导出及 CPU 验证，增加 ONNX、ONNX Runtime 和 onnxslim。 |
| `requirements/dev.txt` | 独立 CPU 测试与代码检查依赖，使用 pytest 和 Ruff。 |
| `requirements/jetson.txt` | 待确认的平台依赖记录。JetPack、CUDA、TensorRT、Python、PyTorch 与架构组合均为 unknown。 |

正式安装入口只列直接依赖和历史关键构建约束。Jupyter、调试器和间接依赖留在原环境快照。其他传递依赖由 pip 解析。Jetson 请先按设备型号和 JetPack 选择 NVIDIA 提供的 ARM64 构建，再记录版本并实机验证。 [NVIDIA Jetson PyTorch 指南](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/)

## 建立新环境

先独立安装 Python 3.11.6，并在仓库根目录创建新环境。Windows 若安装了多个 3.11 补丁版本，应核对实际选中的解释器。

Windows PowerShell：

```powershell
py -3.11 -V
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -V
```

Linux：

```bash
python3.11 -V
python3.11 -m venv .venv
source .venv/bin/activate
python -V
```

核心开发测试：

```sh
python -m pip install -r requirements/dev.txt
python -m pip install -e . --no-deps
python -m pytest -m "not integration and not gpu"
```

训练或部署复现时，在新环境中先从获准的原始 wheel 仓库或内部归档取得与平台和 CPython 3.11 匹配的两个二进制包，再用下列流程。wheel 名用实际文件名替换；历史版本的公开下载可用性及 Linux 对应构建待确认。若没有同版本构建，记录阻塞与实际尝试的版本，不改动历史配置。 [PyTorch 官方版本索引](https://pytorch.org/get-started/previous-versions/)

```sh
python -m pip install /path/to/verified-torch.whl /path/to/verified-torchvision.whl
python -m pip install -r requirements/train.txt
python -m pip install -r requirements/onnx.txt
python -m pip install -e . --no-deps
python -m pip check
python -c "import torch, torchvision, ultralytics; print(torch.__version__, torchvision.__version__, ultralytics.__version__, torch.version.cuda, torch.cuda.is_available())"
```

只做 PyTorch 推理时用 `requirements/inference.txt`。使用 `--device cpu` 不改变已安装的 Torch 构建。另用 CPU wheel 或其他平台重新安装属于新环境，需在复现实验中标明差异。未在新环境下载 GPU 依赖或运行真实模型。

## 本次验证

备用 Python 可通过 4 项核心测试。6 套 YAML 均逐项核对原脚本参数，并用训练替身检查参数调用及外置工作目录解析。单图推理入口通过帮助命令检查。未在备用环境替装历史 Torch、运行模型或下载训练数据。
