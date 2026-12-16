# ECDet-S — road traffic accident detection

**English** | [简体中文](README.zh-CN.md) · [All models](../README.md)

Reproduce the ECDet-S detector baseline, main comparison, four ablations and fixed false-positive (FP) analysis. The mean image-level F1 over seeds 0, 1 and 2 is **89.40%** for the detector and **94.06%** for the proposed method.

Ours pools full-image features on every image. When there are no proposals, M0 is negative and M1 still participates in training, validation selection and inference. The archived predictions serve as references only. Reports retain live scores and decisions. Use a new `--output` directory when switching versions.

## Install the experiment environment

After cloning with Git LFS installed, run these commands from the repository root.

```bash
git lfs pull
cd ECDet-S
```

Use a separate Linux environment with a CUDA-capable NVIDIA GPU and a driver compatible with the indicated PyTorch build. The experiment used **Python 3.11.9, PyTorch 2.11.0, torchvision 0.26.0, CUDA build 12.8**. With that Python interpreter available, run the following commands from this directory. [Recorded package versions](environment/original-linux.txt) · [Installation requirements](environment/requirements.txt)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r environment/requirements.txt
```

To check the released files against their SHA-256 manifests and compare archived predictions with the reported numbers, run the command below. This check uses the Python standard library and can run without a GPU.

```bash
python3 -B verify.py
```

## Reproduce all results for ECDet-S

**Route 1. Train the accident detector, then train the heads and test.** For each seed, the detector starts from the supplied initialization and the validation set determines the detector weights and threshold. All heads for that seed use the resulting frozen detector.

```bash
python run.py --route full --experiment all --seeds 0 1 2
```

**Route 2. Start from the paper’s trained accident detectors.** For each seed, load its released detector and threshold, train the heads and test.

```bash
python run.py --route from-detector --experiment all --seeds 0 1 2
```

**Evaluation with released weights.** To recompute predictions from the images with both the detector and head weights supplied by the authors, use the following command.

```bash
python run.py --route from-detector --experiment all --seeds 0 1 2 --evaluate-only
```

## Select experiments

Use `--experiment comparison` for the main comparison and `--experiment ablation` for the ablation table. Add `--select` followed by one or more names from that group, or omit it to run the whole group. Each external method applies its own image-level decision threshold. The detector baseline is available separately. The 13 options use 11 independent sets of head weights per seed. The full method (`ours`) and ablation rows 1 and 4 share weights and a threshold. Row 1 reports the head decision alone. Rows 2 and 3 each train a separate head.

| Group | CLI option | Input and decision | Mean F1 |
|---|---|---|---:|
| comparison | `ours` | Ours, dual pooling on every image, M0 OR M1 | 94.06% |
| comparison | `dsmil` | DSMIL, spatial features | 85.53% |
| comparison | `bcnn` | B-CNN, spatial features | 90.35% |
| comparison | `csra` | CSRA, spatial features | 87.16% |
| comparison | `wildcat` | WILDCAT, spatial features | 88.61% |
| comparison | `ml_decoder` | ML-Decoder, spatial features | 85.66% |
| comparison | `aim` | AIM, spatial features | 83.74% |
| comparison | `swl_iou` | SWL-IoU, proposal sets with training-box IoU supervision | 90.64% |
| comparison | `deep_sets` | Deep Sets, proposal sets | 93.76% |
| ablation | `row1` | Average and max pooling, module decision alone | 92.60% |
| ablation | `row2` | Average pooling only, logical OR with detector | 93.45% |
| ablation | `row3` | Max pooling only, logical OR with detector | 94.58% |
| ablation | `row4` | Average and max pooling, logical OR with detector (full method) | 94.06% |

Run the detector baseline, select two comparison methods for one seed, select two ablation rows for all three seeds, or preview the complete run. Each line is a separate example.

```bash
python run.py --route from-detector --experiment baseline --seeds 0 1 2
python run.py --route from-detector --experiment comparison --select ours aim --seeds 0
python run.py --route from-detector --experiment ablation --select row2 row3 --seeds 0 1 2
python run.py --route from-detector --experiment all --seeds 0 1 2 --plan
```

Use `python run.py --help` for the available flags. A seed subset reports only those seeds. Use `--seeds 0 1 2` for comparison with the paper.

## Detector and module implementation

The EdgeCrafter detector initializes its backbone from `ecvitt.pth` and trains for 74 epochs. The selection step ranks 16 native candidates by validation F1, recall and precision with the original tie-breaking rule. These are the 14 checkpoints saved at five-epoch intervals through epoch 70, plus `last.pth` and `best.pth`. The native trainer stops updating `last.pth` after epoch 72 and continues training through 74. The paper selected epochs 72, 55 and 55. An interrupted detector attempt is preserved, and rerunning starts a new attempt. The original GPU was an RTX 4090.

The adapter uses 640 × 640 images, FP32, batch size 64 and accident-class proposals from the native top 300. It reads the second encoder map (192 × 40 × 40). Dual pooling gives a 384-element vector. Both routes use freshly extracted full-image features. The spatial feature cache needs about 4.1 GiB per seed. The [COCO annotations and order manifests](../data/ecdet/) preserve detector and feature-cache order. The reproduction package points the experimental configuration at shared data and adds the route entry points, module adapters and result reports. EdgeCrafter source and weights retain the [upstream non-commercial license](detector/vendor/LICENSE.md).

The [detector](detector/) and [adapters](adapters/) provide the frozen features and proposals. The [proposed module](methods/ours/), [external methods](methods/external/) and [experiment configurations](configs/) define training and decision rules. [Checkpoints](checkpoints/) include three selected detectors and 11 selected heads per seed. All eight models share [the dataset](../data/). To use an identical image collection on another disk, add `--data-root /path/to/data` pointing to a directory containing `difficult_v2/` and `final_test/`.

## Read the results

The program prints the path to `paper_metrics.csv`, which aggregates the selected seeds. In the same report, `per_seed.csv` contains individual metrics and `fixed_fp_mean.csv` gives the fixed-FP comparison for the full method. The archived mean FP budget is **13.00**. At this budget the detector recovered **526.00** accident images and the proposed decision recovered **544.33**, averaged across the three seeds. This post-hoc threshold comparison is specific to the fixed-FP analysis. The main comparison uses thresholds chosen on validation.

Per-seed `paper_comparison.csv` reports differences in image decisions and F1 relative to the paper. Training runs also report parameter counts and training time. The paper’s cross-detector timing uses measurements from all eight model directories. The [archived predictions and results](evaluation/reference/) provide reference values. Outputs default to `outputs/`. Use `--output /path/to/runs` to place checkpoints, reports and cached features on another disk.
