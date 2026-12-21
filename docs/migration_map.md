# Migration map

Original paths are relative to the audited source root. Target paths are relative to this checkout. Fixed experiment names in executable scripts preserve the original runtime layout. Historical YAML paths use a placeholder.

| Original | Target | Reason |
|---|---|---|
| `scripts/check_model.py` | `scripts/tools/check_model.py` | Preserve workflow with checkout-relative root. |
| `scripts/check_visa_masks.py` | `scripts/tools/check_visa_masks.py` | Preserve workflow with checkout-relative root. |
| `scripts/check_visa_patches.py` | `scripts/tools/check_visa_patches.py` | Preserve workflow with checkout-relative root. |
| `scripts/check_visa_resolution.py` | `scripts/tools/check_visa_resolution.py` | Preserve workflow with checkout-relative root. |
| `scripts/diagnose_prediction.py` | `scripts/tools/diagnose_prediction.py` | Preserve workflow with checkout-relative root. |
| `scripts/download_model.py` | `scripts/download_model.py` | Preserve workflow with checkout-relative root. |
| `scripts/evaluate_patch640.py` | `scripts/evaluate_patch640.py` | Preserve workflow with checkout-relative root. |
| `scripts/export_patch640_onnx.py` | `scripts/export_patch640_onnx.py` | Preserve workflow with checkout-relative root. |
| `scripts/overfit_test.py` | `scripts/experiments/overfit_test.py` | Preserve workflow with checkout-relative root. |
| `scripts/prepare_balanced_visa.py` | `scripts/prepare_balanced_visa.py` | Preserve workflow with checkout-relative root. |
| `scripts/prepare_visa.py` | `scripts/prepare_visa.py` | Preserve workflow with checkout-relative root. |
| `scripts/prepare_visa_patches.py` | `scripts/prepare_visa_patches.py` | Preserve workflow with checkout-relative root. |
| `scripts/smoke_test.py` | `scripts/experiments/smoke_test.py` | Preserve workflow with checkout-relative root. |
| `scripts/sweep_patch_thresholds.py` | `scripts/sweep_patch_thresholds.py` | Preserve workflow with checkout-relative root. |
| `scripts/test_visa_balanced.py` | `scripts/test_visa_balanced.py` | Preserve workflow with checkout-relative root. |
| `scripts/train_visa.py` | `scripts/train_visa.py` | Preserve workflow with checkout-relative root. |
| `scripts/train_visa_balanced.py` | `scripts/train_visa_balanced.py` | Preserve workflow with checkout-relative root. |
| `scripts/train_visa_patch640.py` | `scripts/train_visa_patch640.py` | Preserve workflow with checkout-relative root. |
| `scripts/train_visa_weighted.py` | `scripts/train_visa_weighted.py` | Preserve workflow with checkout-relative root. |
| `scripts/train_visa_weighted_10.py` | `scripts/train_visa_weighted_10.py` | Preserve workflow with checkout-relative root. |
| `scripts/validate_visa.py` | `scripts/validate_visa.py` | Preserve workflow with checkout-relative root. |
| `scripts/verify_patch640_onnx.py` | `scripts/verify_patch640_onnx.py` | Preserve workflow with checkout-relative root. |
| `runs/visa_pcb_smoke_test/args.yaml` | `configs/experiments/smoke_test.yaml` | Historical arguments with workstation root redacted. |
| `runs/visa_pcb_smoke_test/results.csv` | `reports/training/smoke_test.csv` | Historical per-epoch statistics. |
| `runs/visa_overfit_test/args.yaml` | `configs/experiments/overfit_test.yaml` | Historical arguments with workstation root redacted. |
| `runs/visa_overfit_test/results.csv` | `reports/training/overfit_test.csv` | Historical per-epoch statistics. |
| `runs/YOLO26n_VisA_PCB/args.yaml` | `configs/experiments/baseline.yaml` | Historical arguments with workstation root redacted. |
| `runs/YOLO26n_VisA_PCB/results.csv` | `reports/training/baseline.csv` | Historical per-epoch statistics. |
| `runs/YOLO26n_VisA_PCB_Balanced/args.yaml` | `configs/experiments/balanced.yaml` | Historical arguments with workstation root redacted. |
| `runs/YOLO26n_VisA_PCB_Balanced/results.csv` | `reports/training/balanced.csv` | Historical per-epoch statistics. |
| `runs/YOLO26n_VisA_PCB_Weighted_05/args.yaml` | `configs/experiments/weighted_05.yaml` | Historical arguments with workstation root redacted. |
| `runs/YOLO26n_VisA_PCB_Weighted_05/results.csv` | `reports/training/weighted_05.csv` | Historical per-epoch statistics. |
| `runs/YOLO26n_VisA_PCB_Weighted_10/args.yaml` | `configs/experiments/weighted_10.yaml` | Historical arguments with workstation root redacted. |
| `runs/YOLO26n_VisA_PCB_Weighted_10/results.csv` | `reports/training/weighted_10.csv` | Historical per-epoch statistics. |
| `runs/YOLO26n_VisA_PCB_Patch640/args.yaml` | `configs/experiments/patch640.yaml` | Historical arguments with workstation root redacted. |
| `runs/YOLO26n_VisA_PCB_Patch640/results.csv` | `reports/training/patch640.csv` | Historical per-epoch statistics. |
| `datasets/visa_pcb/visa_pcb.yaml` | `configs/data/visa_pcb.yaml` | Historical dataset schema with workstation root redacted. |
| `datasets/visa_pcb_balanced/visa_pcb_balanced.yaml` | `configs/data/visa_pcb_balanced.yaml` | Historical dataset schema with workstation root redacted. |
| `datasets/visa_pcb_patch640/visa_pcb_patch640.yaml` | `configs/data/visa_pcb_patch640.yaml` | Historical dataset schema with workstation root redacted. |
| `datasets/visa_overfit/overfit.yaml` | `configs/data/overfit.yaml` | Historical dataset schema with workstation root redacted. |
| `runs/visa_patch_comparison/comparison_summary.csv` | `reports/evaluation/comparison_summary.csv` | Historical full-image validation evidence. |
| `runs/visa_patch_comparison/per_image_metrics.csv` | `reports/evaluation/per_image_metrics.csv` | Historical full-image validation evidence. |
| `runs/visa_patch_comparison/threshold_search/threshold_overall.csv` | `reports/evaluation/threshold_overall.csv` | Historical full-image validation evidence. |
| `runs/visa_patch_comparison/threshold_search/threshold_by_pcb.csv` | `reports/evaluation/threshold_by_pcb.csv` | Historical full-image validation evidence. |
| `deployment/validation/onnx_verification.csv` | `reports/deployment/onnx_verification.csv` | Historical 20-patch verification evidence. |
| `Training/deployment checkpoints, official split CSV, patch manifest` | `reports/artifact_hashes.csv` | Fingerprint source artifacts without distributing their contents. |
| `audit_reports/project_audit.md; audit_reports/refactoring_plan.md; audit_reports/release_risks.md` | `README.md; README_CN.md; docs/experiments.md; docs/workflow.md; docs/roadmap.md; THIRD_PARTY_NOTICES.md` | Summarize evidence, limitations, operations and remaining work. |
| `Datasets, whole runs, models, virtual environment, caches, Word files, notebooks and architecture notes` | `Excluded` | Keep generated, oversized or uncleared material outside the publication project. |
