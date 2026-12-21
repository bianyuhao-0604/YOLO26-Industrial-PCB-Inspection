# Changelog

## 0.1.0

- Created a standalone portfolio project with bilingual documentation and repository-relative workflow paths.
- Preserved selected historical parameters, metrics and artifact fingerprints.
- Documented validation boundaries and planned deployment work.

## Workflow refactoring

- Extracted reusable dataset, mask, tiling, training, prediction, metrics and ONNX modules behind the existing command names.
- Added exact duplicate-source checks and core regression tests.
- Recorded algorithm parity and the runtime constraints on model-level verification.
