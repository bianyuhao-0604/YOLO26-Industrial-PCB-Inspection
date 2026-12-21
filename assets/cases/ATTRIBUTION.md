# VisA case figure attribution

Images and mask annotations are from VisA by Yang Zou, Jongheon Jeong, Latha Pemula, Dongqing Zhang and Onkar Dabeer, SPot-the-Difference (ECCV 2022). Dataset components are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) per the [upstream dataset license](https://github.com/amazon-science/spot-diff/blob/main/LICENSE-DATASET).

Changes include binarizing annotations, aligned cropping and scaling, and compositing color overlays with historical Patch640 class masks. Predictions were reconstructed from the archived fusion scores at vote threshold 0.50. Counts were verified against `reports/evaluation/per_image_metrics.csv`.

| Figure | Local validation ID | Upstream original | Upstream annotation |
|---|---|---|---|
| success.png | pcb4_020.jpg | pcb4/Data/Images/Anomaly/020.JPG | pcb4/Data/Masks/Anomaly/020.png |
| failure.png | pcb4_046.jpg | pcb4/Data/Images/Anomaly/046.JPG | pcb4/Data/Masks/Anomaly/046.png |
