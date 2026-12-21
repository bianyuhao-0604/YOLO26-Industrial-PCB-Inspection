# Tests

```sh
python -m pip install -r requirements/dev.txt
python -m ruff check .
python -m ruff format --check .
python -m pytest -m "not integration and not gpu"
```

Use the development requirements in a dedicated CPU environment. The GitHub Actions matrix runs these checks on Ubuntu and Windows and publishes JUnit results.

For optional tests, set `PCB_TEST_WORKSPACE` to the workspace containing the prepared VisA data and, for GPU parity, the original PT and ONNX under `deployment/models/`. Use an environment with CUDA PyTorch, Ultralytics and CPU ONNX Runtime for parity.

```sh
python -m pytest -m "integration and not gpu"
python -m pytest -m "gpu"
```

The GPU suite compares the 20 historical patch-pair metrics exactly against the archived CSV. See the [local test report](../reports/testing/test_report.md).
