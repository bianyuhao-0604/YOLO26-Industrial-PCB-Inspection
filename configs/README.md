# Configurations

- `train/` contains executable presets in JSON-compatible YAML 1.2. Each original training entry selects its matching preset and accepts `--config` and `--show-config`. Model and data paths resolve against `--root`.
- `experiments/` preserves the original resolved Ultralytics arguments with local paths redacted. These files are evidence, separate from executable presets.
- `data/` contains historical dataset YAML snapshots. The data preparation commands generate active YAML in the selected workspace.
- See [experiment reproduction](../docs/reproducibility.md) for evaluation and artifact conventions.
