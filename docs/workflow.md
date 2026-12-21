# Local workflow

Run commands from the checkout root. The migrated scripts resolve the checkout root from their own file locations. They retain historical artifact names, experiment names and device selections.

| Stage | Script | Local inputs and outputs |
|---|---|---|
| Original image dataset | `prepare_visa.py` | Extracted VisA and upstream highshot CSV → datasets/visa_pcb |
| Balanced dataset | `prepare_balanced_visa.py` | visa_pcb → visa_pcb_balanced |
| Patch dataset | `prepare_visa_patches.py` | visa_pcb_balanced → visa_pcb_patch640 |
| Training | `train_visa*.py` | Base weights and generated dataset YAML → local runs |
| Full-image comparison | `evaluate_patch640.py` | Weighted10 and Patch640 best checkpoints + original val → local comparison |
| Threshold sweep | `sweep_patch_thresholds.py` | Saved fusion scores + original val masks → threshold CSV |
| Export and verification | `export_patch640_onnx.py`, `verify_patch640_onnx.py` | Authorized PT → ONNX → patch-level verification CSV |

Python entry points live in `scripts/`. Run a selected entry with `python scripts/<file>.py`. Place the authorized base checkpoint at `weights/yolo26n-sem-ade20k.pt`. To export an authorized trained checkpoint, place it at `deployment/models/yolo26n_visa_pcb_patch640.pt`. These paths are local input conventions. Preparation scripts may require output directories to be absent.

For visualization and diagnostic workflows see `scripts/tools/`. Training diagnostics live in `scripts/experiments/`. No fresh training or inference was performed as part of migration.

## Command-line options

Install the project before running scripts. Use `python scripts/evaluate_patch640.py --help` to inspect options. `--root` selects the workspace containing datasets, weights and generated results. Model workflows support `--device` where applicable. The default GPU selection remains index 0, and the ONNX verification backend remains CPU.

Run the small regression suite with `python -m unittest discover -s tests -v`. See the [refactoring and parity report](refactoring_verification.md).
