# YOLO12s — road traffic accident detection

**English** | [简体中文](README.zh-CN.md) · [All models](../README.md)

Reproduce the YOLO12s detector baseline, main comparison, four ablations and fixed false-positive (FP) analysis. The mean image-level F1 over seeds 0, 1 and 2 is **83.62%** for the detector and **92.63%** for the proposed method.

Ours pools full-image features on every image. When there are no proposals, M0 is negative and M1 still participates in training, validation selection and inference. The archived predictions serve as references only. Reports retain live scores and decisions. Use a new `--output` directory when switching versions.

## Install the experiment environment

After cloning with Git LFS installed, run these commands from the repository root.

```bash
git lfs pull
cd YOLO12s
```

Use a separate Linux environment with a CUDA-capable NVIDIA GPU and a driver compatible with the indicated PyTorch build. The experiment used **Python 3.11.16, PyTorch 2.2.2, torchvision 0.17.2, CUDA build 11.8**. With that Python interpreter available, run the following commands from this directory. [Recorded package versions](environment/original-linux.txt) · [Installation requirements](environment/requirements.txt)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/requirements.txt -c environment/original-linux.txt
python -m pip install --no-deps environment/wheels/flash_attn-2.7.3+cu11torch2.2cxx11abiFALSE-cp311-cp311-linux_x86_64.whl
```

To check the released files against their SHA-256 manifests and compare archived predictions with the reported numbers, run the command below. This check uses the Python standard library and can run without a GPU.

```bash
python3 -B verify.py
```

## Reproduce all results for YOLO12s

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
| comparison | `ours` | Ours, dual pooling on every image, M0 OR M1 | 92.63% |
| comparison | `dsmil` | DSMIL, spatial features | 86.94% |
| comparison | `bcnn` | B-CNN, spatial features | 82.54% |
| comparison | `csra` | CSRA, spatial features | 84.73% |
| comparison | `wildcat` | WILDCAT, spatial features | 87.37% |
| comparison | `ml_decoder` | ML-Decoder, spatial features | 92.42% |
| comparison | `aim` | AIM, spatial features | 90.03% |
| comparison | `swl_iou` | SWL-IoU, proposal sets with training-box IoU supervision | 85.04% |
| comparison | `deep_sets` | Deep Sets, proposal sets | 84.13% |
| ablation | `row1` | Average and max pooling, module decision alone | 88.90% |
| ablation | `row2` | Average pooling only, logical OR with detector | 93.90% |
| ablation | `row3` | Max pooling only, logical OR with detector | 92.38% |
| ablation | `row4` | Average and max pooling, logical OR with detector (full method) | 92.63% |

Run the detector baseline, select two comparison methods for one seed, select two ablation rows for all three seeds, or preview the complete run. Each line is a separate example.

```bash
python run.py --route from-detector --experiment baseline --seeds 0 1 2
python run.py --route from-detector --experiment comparison --select ours aim --seeds 0
python run.py --route from-detector --experiment ablation --select row2 row3 --seeds 0 1 2
python run.py --route from-detector --experiment all --seeds 0 1 2 --plan
```

Use `python run.py --help` for the available flags. A seed subset reports only those seeds. Use `--seeds 0 1 2` for comparison with the paper.

## Detector and module implementation

The detector uses the authors’ V1.0 source (Ultralytics 8.3.63, revision `3a336a4adf3683d280e1a50d03fa24bbe7f24a5b`) and the bundled Linux x86-64 FlashAttention 2.7.3 wheel for CPython 3.11. The original GPU was an RTX 4090. [Weight and wheel sources and hashes](environment/upstream-assets.json)

Each seed trains continuously for 100 epochs from the official `yolov12s.pt` initialization. Validation and checkpoint saving run every epoch. The paper selected EMA weights at epochs 34, 96 and 81. The original seed 2 run resumed at epoch 53 after completing epoch 52. After an actual interruption, rerun in the same output directory to check the saved recovery state against the selection history and resume.

Detector training uses batch size 32 and rectangular validation uses 64. The adapter extracts FP16 detector outputs, proposal boxes and backbone layer 4 (zero-based, 256 channels). The spatial heads cache the training and validation feature maps. Native batch order, shapes and annotation indices are in [data/yolo12](../data/yolo12/).

The [detector](detector/) and [adapters](adapters/) provide the frozen features and proposals. The [proposed module](methods/ours/), [external methods](methods/external/) and [experiment configurations](configs/) define training and decision rules. [Checkpoints](checkpoints/) include three selected detectors and 11 selected heads per seed. All eight models share [the dataset](../data/). To use an identical image collection on another disk, add `--data-root /path/to/data` pointing to a directory containing `difficult_v2/` and `final_test/`.

## Read the results

The program prints the path to `paper_metrics.csv`, which aggregates the selected seeds. In the same report, `per_seed.csv` contains individual metrics and `fixed_fp_mean.csv` gives the fixed-FP comparison for the full method. The archived mean FP budget is **31.33**. At this budget the detector recovered **491.00** accident images and the proposed decision recovered **544.67**, averaged across the three seeds. This post-hoc threshold comparison is specific to the fixed-FP analysis. The main comparison uses thresholds chosen on validation.

Per-seed `paper_comparison.csv` reports differences in image decisions and F1 relative to the paper. Training runs also report parameter counts and training time. The paper’s cross-detector timing uses measurements from all eight model directories. The [archived predictions and results](evaluation/reference/) provide reference values. Outputs default to `outputs/`. Use `--output /path/to/runs` to place checkpoints, reports and cached features on another disk.
