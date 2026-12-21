# Deployment

The historical ONNX model contract is FP32 input `images` with shape `[1,3,640,640]` and UINT8 mask output `output0` with shape `[1,640,640]`, opset 18. The export and verification scripts use Ultralytics. The verification uses final masks from 20 validation patches.

Place authorized artifacts in the ignored `deployment/models/` directory. Historical artifact identities are in `reports/artifact_hashes.csv`.
