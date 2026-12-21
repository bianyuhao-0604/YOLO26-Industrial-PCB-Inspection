# YOLO26 Industrial PCB Inspection

[简体中文](README_CN.md)

A binary semantic segmentation workflow for PCB defect inspection, built on Ultralytics YOLO26n-sem and VisA. Small defects can lose detail when a full board image is resized, while the abundance of background pixels can make overall pixel accuracy look high even when defects are missed.

## Engineering contributions

I built the data preparation and mask validation pipeline, investigated near-background-only predictions, and evaluated sample balancing and loss weighting. I implemented Patch640 tiling and overlap fusion, compared the resulting masks on original-size images, and built the ONNX export and consistency checks. The underlying YOLO26 architecture and pretrained model come from Ultralytics.

## Architecture

```mermaid
flowchart LR
  A["VisA PCB images + masks"] --> B["Image-level split and mask checks"]
  B --> C["Balanced training + Patch640 extraction"]
  C --> D["YOLO26n-sem fine-tuning"]
  D --> E["Full1024 / Patch640 inference"]
  E --> F["Hann-weighted class voting for Patch640"]
  E --> G["Full-resolution validation"]
  F --> G
  D --> H["FP32 ONNX export"]
  H --> I["Paired PT / ONNX patch check"]
```

## Data and segmentation

The project uses VisA PCB1–PCB4. The class map uses 0 for background and 1 for defect. The official highshot test split was retained, and validation was drawn from the official training split before tiling. The resulting original-image splits contain 2,386 training, 264 validation and 1,766 test images. The training split had 2,170 normal and 216 abnormal images. Per-board balancing retained all abnormal training images and sampled an equal number of normal images. Patch training also balanced positive and negative windows. [VisA and official splits](https://github.com/amazon-science/spot-diff) · [Experiment record](docs/experiments.md)

Patch640 uses 640×640 windows with a 480-pixel stride and aligns the last window to the image boundary. The overlap is fused with a 2D Hann window floored at 0.05. Each pixel is classified by thresholding the weighted fraction of hard defect votes.

## Results

Both paths were evaluated on the same 264 original validation images. Segmentation metrics pool pixel counts before computing IoU, precision and recall.

| Path | Defect IoU | Precision | Recall | Mean ms/image | P95 ms/image |
|---|---:|---:|---:|---:|---:|
| Full1024 | 0.64000 | 0.81473 | 0.74900 | 17.83 | 21.45 |
| Patch640 @ 0.50 | 0.70582 | 0.76814 | 0.89690 | 64.06 | 74.12 |

The comparison covers two training and inference pipelines. The RTX 4060 Laptop GPU wall times exclude image loading and final mask writes. Patch640 also includes tiling, fusion and saving the fusion-score array. A 0.55 vote threshold reached 0.70658 defect IoU on the same validation set used to select it. The official test set was previously used for diagnostics. [Metrics CSV](reports/evaluation/comparison_summary.csv) · [Experiment record](docs/experiments.md)

### Representative validation cases

The panels use the same crop, with IoU reported for the entire image. PCB4 sample 020 shows strong overlap (0.9037). Sample 046 shows a substantial miss (0.0347). The overlay separates correct detections, false positives and missed pixels.

![Successful PCB defect segmentation](assets/cases/success.png)

![PCB defect segmentation failure with missed area](assets/cases/failure.png)

[Case provenance and CC BY 4.0 attribution](assets/cases/ATTRIBUTION.md)

### Model footprint and export

The development record reports **1,630,692 parameters** before fusion and **1,625,612** after fusion. The archived Patch640 PT is **3.28 MiB**, and its FP32 ONNX export is **5.99 MiB**. The ONNX graph uses an input of `[1, 3, 640, 640]` and returns a UINT8 class map of `[1, 640, 640]`. On 20 validation patches, CUDA PyTorch and CPU ONNX Runtime had **99.999658% mean pixel agreement** on final class masks. [Artifact fingerprints](reports/artifact_hashes.csv) · [ONNX verification](reports/deployment/onnx_verification.csv)

## Quick start and reproduction

Create a fresh Python 3.11.6 environment from the checkout root. Install the verified desktop builds of PyTorch 2.14.1+cu126 and TorchVision 0.29.1+cu126 first. Then run the following. [Environment and wheel requirements](docs/environment.md)

```sh
python -m pip install -r requirements/onnx.txt
python -m pip install -e . --no-deps
python scripts/train_visa_patch640.py --show-config
```

Download VisA and its highshot split, and obtain the authorized ADE20K base checkpoint. The reproduction guide lists input paths and hashes. Then run the main comparison or pass an alternate YAML to the training commands. [Data setup and full experiment commands](docs/reproducibility.md)

```sh
python scripts/prepare_visa.py
python scripts/tools/check_visa_masks.py
python scripts/prepare_balanced_visa.py
python scripts/prepare_visa_patches.py
python scripts/train_visa_weighted_10.py --device 0
python scripts/train_visa_patch640.py --device 0
python scripts/evaluate_patch640.py --device 0
python scripts/sweep_patch_thresholds.py
python scripts/predict_image.py --model runs/YOLO26n_VisA_PCB_Patch640/weights/best.pt --image datasets/visa_pcb/images/val/pcb4_020.jpg --output diagnostics/pcb4_020.png --mode patch640 --device 0 --vote-threshold 0.5
```

Copy the authorized Patch640 checkpoint to `deployment/models/yolo26n_visa_pcb_patch640.pt` before exporting and verifying.

```sh
python scripts/export_patch640_onnx.py --device 0
python scripts/verify_patch640_onnx.py --device 0
```

## Repository guide

| Path | Contents |
|---|---|
| [src/pcb_inspection](src/pcb_inspection/) | Dataset and mask handling, tiling, training, inference, metrics and ONNX checks |
| [scripts](scripts/) · [configs](configs/) | CLI entry points, executable presets and historical arguments |
| [reports](reports/) · [assets](assets/) | Source metrics, artifact fingerprints, plots and example masks |
| [tests](tests/) · [deployment](deployment/) | Core regression tests and the ONNX interface |
| [docs](docs/) | Reproduction guide, experiment record, model card and limitations |

## Status and limitations

Completed work covers dataset preparation, training experiments, full-image validation, and archival evidence of FP32 ONNX export and patch-level parity. The next validation steps are a new held-out board set, repeated controlled runs and latency measurements with matched I/O boundaries. Jetson, TensorRT, FastAPI and PyQt remain planned. [Limitations](docs/limitations.md) · [Deployment roadmap](docs/roadmap.md)

## Credits and licensing

Model family and pretrained initialization: [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/). Dataset: Yang Zou, Jongheon Jeong, Latha Pemula, Dongqing Zhang and Onkar Dabeer, [SPot-the-Difference, ECCV 2022](https://github.com/amazon-science/spot-diff). The VisA components in the case figures are shared under the upstream [CC BY 4.0 dataset license](https://github.com/amazon-science/spot-diff/blob/main/LICENSE-DATASET).

The repository's own open-source license and base/derived weight redistribution permissions are pending. Ultralytics' installed package declares AGPL-3.0. See [third-party notices](THIRD_PARTY_NOTICES.md) and [case attribution](assets/cases/ATTRIBUTION.md).
