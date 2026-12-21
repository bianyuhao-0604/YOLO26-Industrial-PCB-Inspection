# Deployment roadmap

| Status | Workstream | Acceptance evidence |
|---|---|---|
| Planned | Jetson target | Select the Jetson and JetPack versions. Record device/runtime versions and run representative full-size inputs on the device. |
| Planned | TensorRT FP16 | Build an engine on a compatible target. Validate fixed input shape, class mask parity and defect IoU against ONNX. Measure latency and memory with explicit timing boundaries. |
| Planned | FastAPI | Define a versioned image input and mask response, size limits and error handling. Verify a documented request against a local inference backend. |
| Planned | PyQt | Define image selection, progress, mask overlay and export. Test UI responsiveness and errors with recorded examples. |

The current implementation provides offline Python scripts and historical PyTorch/ONNX validation evidence.
