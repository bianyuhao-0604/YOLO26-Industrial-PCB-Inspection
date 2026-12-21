# pytest 与持续集成测试报告

本地验证于 2026-12-17 在 Windows 11 运行。隔离工具环境使用 Python 3.12.16、pytest 9.2.0、Ruff 0.17.7、NumPy 2.5.5、OpenCV 5.1.0 和 ONNX 1.23.2。测试工具安装在独立临时目录。

| 检查 | 实际结果 |
|---|---|
| Ruff lint | 通过 |
| Ruff 格式 | 65 个文件已格式化 |
| CPU 单元测试 | 30 通过，2 个集成用例按标记从此运行筛除 |
| 原 VisA train/val/test 划分 | 真实数据集成测试通过，检查源路径与完全相同文件内容 |
| 原 ONNX 文件 | ONNX graph checker 和项目静态 I/O 契约通过 |
| CUDA PT 与 CPU ONNX 推理对照 | 未执行。历史 Python 3.11 虚拟环境的基础解释器不可启动，备用 Python 的独立 CPU 环境不具备兼容 CUDA PyTorch 和 ONNX Runtime。 |
| GitHub 托管 CI | 已配置 Windows 和 Ubuntu、Python 3.11 矩阵，本地未触发托管运行。 |

CPU 用例覆盖图像与掩膜配对、缺失掩膜、二值类别、分集间重复、坐标覆盖及边缘、图像与标签同位置裁剪、Hann 权重、含等号的阈值、指标及空掩膜、BGR 解码、ONNX 图和 I/O、配置错误以及带空格和中文的路径。真实 PT/ONNX 用例使用历史 20 张切片和真实权重，要求每行重现已归档的指标。

验证发现并修复两处程序问题：切片准备结束时日志引用了未导入的 STRIDE；Windows OpenCV 的文件路径接口无法读取该测试的中文文件名。单图推理现在通过 pathlib 读写字节、由 OpenCV 负责编解码，保留 BGR 和 0/1 掩膜。首次运行也受系统 pytest 临时目录权限影响，改用项目忽略目录下全新的 basetemp 后重跑。

复现命令及所需文件见 [测试说明](../../tests/README.md)。CPU ONNX 测试验证模型图与签名，无权重推理结果。
