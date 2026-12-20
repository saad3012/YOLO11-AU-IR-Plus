# Transfer Learning and Boundary-Aware Mask Supervision for Infrared UAV Segmentation

Reproduction and extension of **YOLO11-AU-IR** (Chen et al., 2025) for segmenting drones in infrared images.

Saad Tariq, Noor Muhammad, M. Talha Tariq
Department of Computer Science, Air University, Islamabad

## What we changed

1. **Transfer learning:** COCO weights of YOLO11n-seg are loaded into every matching layer.
2. **Detail path:** stride-4 backbone features are added to the mask prototype branch through a gate that starts at zero.
3. **Boundary-aware mask loss:** edge-weighted cross-entropy plus Dice.
4. **Infrared augmentation (variant C only):** gain, shading, blur and noise, with mosaic off for the last 15 epochs.

## Results on the test set (60 images, one run per variant)

| Variant | Mask mAP@0.50 | Mask mAP@0.50:0.95 | Recall |
|---|---|---|---|
| Baseline (reproduced) | 0.903 | 0.508 | 0.745 |
| A: transfer learning | 0.967 | 0.596 | 0.889 |
| B: A + detail path + boundary loss (selected on validation) | 0.976 | 0.583 | 0.918 |
| C: B + infrared augmentation | 0.979 | 0.603 | 0.938 |

| Metric | Baseline | Proposed (B) |
|---|---|---|
| Dice | 0.754 | 0.848 |
| Boundary F1 (1 px) | 0.536 | 0.645 |
| Parameters | 2,139,591 | 2,144,167 |

![Baseline against proposed model](results/baseline_vs_proposed.png)

**Limitations:** one seed per variant, a small test set, and many test images that resemble training images (36 of 60 have a correlation above 0.9).

**Note on the robustness table in notebook 02:** the labels "seen" and "unseen" refer to the augmentation of variant C. The selected model B was trained without it.

## Files

| Path | Content |
|---|---|
| `notebooks/01_reproduction.ipynb` | Training and testing the original model |
| `notebooks/02_improved_model.ipynb` | Improved variants, evaluation and figures |
| `improved/auir_plus.py` | Detail path, loss, augmentation and trainer |
| `improved/train_variant.py` | Trains one variant |
| `improved/auir_eval.py` | Dice, boundary F1, bootstrap, robustness and similarity check |
| `results/` | Figures |

## Dataset

AUVD-Seg300 (180 training, 60 validation, 60 test images) is provided by the original authors and is not copied here:
https://github.com/chen-yuzhi/YOLO11-AU-IR

## How to run

Tested with Python 3.10.22, PyTorch 2.11.0, Ultralytics 8.3.36 (the authors' modified version) and an RTX 4060 Laptop GPU (8 GB).

1. Get the original code and dataset from https://github.com/chen-yuzhi/YOLO11-AU-IR. The authors' modified `ultralytics` package must be used, not the standard one from pip.
2. Run `notebooks/01_reproduction.ipynb` to train the baseline.
3. In `notebooks/02_improved_model.ipynb`, change `PROJECT_ROOT` and `PACKAGE_PARENT` in the first code cell to your own folders, then run all cells. The notebook writes the files of `improved/` itself.

## Credit

Based on: Y. Chen et al., "Detecting infrared UAVs on edge devices through lightweight instance segmentation," *PLoS ONE*, vol. 20, no. 8, e0330074, 2025. https://doi.org/10.1371/journal.pone.0330074

The base model uses Ultralytics YOLO, which is released under the AGPL-3.0 license.
