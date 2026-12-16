# Boosting Image-Level Discrimination Across Object Detectors for Road Traffic Accident Detection

**English** | [简体中文](README.zh-CN.md)

This repository accompanies the paper *Boosting Image-Level Discrimination Across Object Detectors for Road Traffic Accident Detection*. The proposed module reads an intermediate feature map from a frozen detector and combines the two decisions to predict whether a road image contains an accident.

## Download the repository

Install Git and Git LFS on the reproduction machine, then run the commands below. The clone retrieves the code and file manifests. The final command downloads the images, checkpoints and large installation wheel. If interrupted, run `git lfs pull` again from the repository root.

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/liiuyan/ICME-Accident-Detection-Ungated.git
cd ICME-Accident-Detection-Ungated
git lfs pull
```

## Start with one detector

1. From the repository root, enter the detector directory and verify the files. The verifier checks release hashes and recomputes metrics from the archived predictions with Python’s standard library. Replace `YOLO11s` with any model in the environment table below.

```bash
cd YOLO11s
python3 -B verify.py
```

2. Install the Linux + CUDA environment listed for that detector. For YOLO11s, follow the [installation commands](YOLO11s/README.md#install-the-experiment-environment). The eight models use different PyTorch and CUDA builds. Create a separate environment for each one.

3. From the model directory, choose **one** of the two routes below. Each command covers the detector baseline, nine main comparison options, four ablation rows and fixed-FP analysis for all three seeds of that detector. YOLO11s also reproduces the two Figure 3 examples with seed 0.

**Start with detector training.** Train the accident detector from its supplied initialization, select its weights and threshold on validation, freeze it, train the heads and test.

```bash
python run.py --route full --experiment all --seeds 0 1 2
```

**Start with the paper’s trained detectors.** Load each seed’s selected detector and threshold, train the heads and test.

```bash
python run.py --route from-detector --experiment all --seeds 0 1 2
```

To recompute image predictions using both the published detector and the published module weights, use evaluation-only mode.

```bash
python run.py --route from-detector --experiment all --seeds 0 1 2 --evaluate-only
```

## Experiment selection

| Goal | Arguments after `python run.py --route from-detector` |
|---|---|
| Detector baseline for all paper seeds | `--experiment baseline --seeds 0 1 2` |
| All nine comparison options | `--experiment comparison --seeds 0 1 2` |
| Proposed method and AIM for seed 0 | `--experiment comparison --select ours aim --seeds 0` |
| All four ablation rows | `--experiment ablation --seeds 0 1 2` |
| Average-only and max-only ablations | `--experiment ablation --select row2 row3 --seeds 0 1 2` |
| Preview experiments and seeds | `--experiment all --seeds 0 1 2 --plan` |

The comparison options are `ours`, `dsmil`, `bcnn`, `csra`, `wildcat`, `ml_decoder`, `aim`, `swl_iou` and `deep_sets`. The ablation options `row1` through `row4` follow the order in the paper. Each model guide gives their decision rules and reference F1 scores. Use `python run.py --help` for the full interface. Append `--output /path/to/runs` to choose a disk for checkpoints, cached features and reports.

## Model environments

The CUDA column identifies the PyTorch binary build. Follow each model’s installation commands, including any bundled wheel. Training and image inference use Linux and one CUDA GPU.

| Model and install guide | Python | PyTorch | torchvision | PyTorch CUDA build |
|---|---|---|---|---|
| [YOLO11s](YOLO11s/README.md) | 3.12.3 | 2.11.0 | 0.26.0 | cu128 |
| [YOLO12s](YOLO12s/README.md) | 3.11.16 | 2.2.2 | 0.17.2 | cu118 |
| [EfficientDet-D2](EfficientDet-D2/README.md) | 3.10.8 | 2.5.1 | 0.20.1 | cu121 |
| [YOLO26s](YOLO26s/README.md) | 3.10.8 | 2.8.0 | 0.23.0 | cu128 |
| [D-FINE-S](D-FINE-S/README.md) | 3.10.8 | 2.4.1 | 0.19.1 | cu121 |
| [DEIM-D-FINE-S](DEIM-D-FINE-S/README.md) | 3.11.9 | 2.5.1 | 0.20.1 | cu124 |
| [ECDet-S](ECDet-S/README.md) | 3.11.9 | 2.11.0 | 0.26.0 | cu128 |
| [RT-DETR-R18](RT-DETR-R18/README.md) | 3.10.8 | 2.0.1 | 0.15.2 | cu117 |

## Data and paper results

The detectors share one [data directory](data/README.md). Under `difficult_v2/`, the training, validation and internal test splits contain 2,973, 636 and 636 images respectively. The independent paper test set under `final_test/` contains 1,567 images, including 600 accident images. See the [split and image manifest](data/DATA_MANIFEST.json) and [annotation checksums](data/label_identity.csv). A separate copy of the same image data can be used via `--data-root /path/to/data`.

| Model | Detector F1 | Detector + proposed module F1 |
|---|---:|---:|
| [YOLO11s](YOLO11s/README.md) | 77.74% | 92.45% |
| [YOLO12s](YOLO12s/README.md) | 83.62% | 92.63% |
| [EfficientDet-D2](EfficientDet-D2/README.md) | 82.73% | 90.05% |
| [YOLO26s](YOLO26s/README.md) | 86.27% | 92.81% |
| [D-FINE-S](D-FINE-S/README.md) | 73.41% | 86.38% |
| [DEIM-D-FINE-S](DEIM-D-FINE-S/README.md) | 81.67% | 92.03% |
| [ECDet-S](ECDet-S/README.md) | 89.40% | 94.06% |
| [RT-DETR-R18](RT-DETR-R18/README.md) | 90.41% | 94.95% |

Values are image-level F1 percentages averaged over seeds 0, 1 and 2. Each model prints the path to its `paper_metrics.csv`. The report includes per-seed results and the fixed false-positive analysis. Run each detector in its own environment to cover all eight columns. The YOLO11s model guide also gives the Figure 3 output path.

## Check the three paper tables

M0 uses each detector’s native proposal rules and validation threshold. M1 trains, selects its checkpoint on validation and scores every image, including images with no proposals. Ours and `row4` use M0 OR M1. `row1` reports that same M1 alone. `row2` and `row3` combine M0 with a GAP-only or GMP-only classifier, respectively. The eight comparison methods retain their own independent decision rules.

- In each model’s `evaluation/reference/`, `final_test_methods.csv` and `final_test_ablation.csv` correspond to Tables 1 and 3. `resources.csv` records pure training time per head. Ours takes 0.45 min on average and shares its weights with M1. Average seeds within each detector, then weight the eight detectors equally. F1 is 83.16% for M0, 87.93% for M1, 91.86% for M0 OR GAP, 91.85% for M0 OR GMP and 91.92% for Ours.
- Table 2 caps false positives at each seed’s observed count for Ours. Lower only the native threshold, including tied eligible scores as a group. Ours detects 51.58 more accidents on average with gains in 23 of 24 runs. This post-hoc analysis leaves the main thresholds unchanged.
- `candidate_coverage.csv` separates train, validation, internal test and final test. We retrained 20 single-pooling heads and retained 28 equivalent heads where all four splits had proposals on every image. The 13 CLI options include both `ours` and `row4`. Counting that result once and adding the baseline gives 312 distinct results across models and seeds.
- `verify.py` recomputes archived results. Both training routes and `--evaluate-only` compute live predictions from images. `paper_comparison.csv` reports reference differences separately. Use a fresh `--output` directory when changing code versions to keep caches separate.

## License

The [MIT License](LICENSE) applies to original code and documentation contributed by the paper authors. Third-party source code, packaged wheels and upstream-derived components retain their applicable upstream terms and notices. The YOLO detector sources carry the [Ultralytics AGPL-3.0 license](YOLO11s/detector/vendor/LICENSE). EdgeCrafter code and weights are subject to its [non-commercial license](ECDet-S/detector/vendor/LICENSE.md). See each model directory for the corresponding upstream notices. Dataset images and model weights are outside the scope of the project's MIT grant. Their use and redistribution are subject to the terms of the respective rights holders.
