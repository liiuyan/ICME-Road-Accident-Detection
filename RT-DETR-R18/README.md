# RT-DETR-R18 — road traffic accident detection

**English** | [简体中文](README.zh-CN.md) · [All models](../README.md)

Reproduce the RT-DETR-R18 detector baseline, main comparison, four ablations and fixed false-positive (FP) analysis. The mean image-level F1 over seeds 0, 1 and 2 is **90.41%** for the detector and **94.95%** for the proposed method.

Ours pools full-image features on every image. When there are no proposals, M0 is negative and M1 still participates in training, validation selection and inference. The archived predictions serve as references only. Reports retain live scores and decisions. Use a new `--output` directory when switching versions.

## Install the experiment environment

After cloning with Git LFS installed, run these commands from the repository root.

```bash
git lfs pull
cd RT-DETR-R18
```

Use a separate Linux environment with a CUDA-capable NVIDIA GPU and a driver compatible with the indicated PyTorch build. The experiment used **Python 3.10.8, PyTorch 2.0.1, torchvision 0.15.2, CUDA build 11.7**. With that Python interpreter available, run the following commands from this directory. [Recorded package versions](environment/original-linux.txt) · [Installation requirements](environment/requirements.txt)

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu117
python -m pip install -r environment/requirements.txt
```

To check the released files against their SHA-256 manifests and compare archived predictions with the reported numbers, run the command below. This check uses the Python standard library and can run without a GPU.

```bash
python3 -B verify.py
```

## Reproduce all results for RT-DETR-R18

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
| comparison | `ours` | Ours, dual pooling on every image, M0 OR M1 | 94.95% |
| comparison | `dsmil` | DSMIL, spatial features | 79.65% |
| comparison | `bcnn` | B-CNN, spatial features | 87.69% |
| comparison | `csra` | CSRA, spatial features | 81.06% |
| comparison | `wildcat` | WILDCAT, spatial features | 80.18% |
| comparison | `ml_decoder` | ML-Decoder, spatial features | 89.58% |
| comparison | `aim` | AIM, spatial features | 90.84% |
| comparison | `swl_iou` | SWL-IoU, proposal sets with training-box IoU supervision | 89.59% |
| comparison | `deep_sets` | Deep Sets, proposal sets | 94.17% |
| ablation | `row1` | Average and max pooling, module decision alone | 87.88% |
| ablation | `row2` | Average pooling only, logical OR with detector | 96.21% |
| ablation | `row3` | Max pooling only, logical OR with detector | 91.93% |
| ablation | `row4` | Average and max pooling, logical OR with detector (full method) | 94.95% |

Run the detector baseline, select two comparison methods for one seed, select two ablation rows for all three seeds, or preview the complete run. Each line is a separate example.

```bash
python run.py --route from-detector --experiment baseline --seeds 0 1 2
python run.py --route from-detector --experiment comparison --select ours aim --seeds 0
python run.py --route from-detector --experiment ablation --select row2 row3 --seeds 0 1 2
python run.py --route from-detector --experiment all --seeds 0 1 2 --plan
```

Use `python run.py --help` for the available flags. A seed subset reports only those seeds. Use `--seeds 0 1 2` for comparison with the paper.

## Detector and module implementation

Each seed starts from the authors’ COCO initialization and trains for 72 epochs. The EMA detector and image threshold are selected on validation. The paper selected epochs 38, 35 and 29 for seeds 0, 1 and 2. Seed 1 was interrupted after training epoch 28, before validation. The default schedule is continuous. After an actual interruption, rerun the command with the same output directory to resume detector training from `checkpoint.pth`. Head training can resume at an epoch boundary.

The frozen detector uses 640 × 640 images, batch size 8, FP32 and the math SDPA backend. The adapter reads the first encoder output (256 × 80 × 80) and keeps class-0 proposals scoring at least 0.001 from 300 native predictions. The spatial feature cache needs about 22 GiB per seed. The COCO IDs and lists are in [data/rtdetr_r18](../data/rtdetr_r18/). The detector is based on upstream commit `29320b6fd828f8e0987a71426cf2d961b09dfed7`.

With released weights, `val_replay.json` checks M0 only. The nine joint validation records for Ours, GAP and GMP across three seeds were not retained. The independent validation selections and final test predictions are complete. On final test, `final_test_replay.json` checks native and classifier scores to an absolute tolerance of 1e-5. A classifier decision change within 1e-5 of the threshold on both sides is logged and the live decision is retained. Changes in native proposal availability or M0 fail the check.

The [detector](detector/) and [adapters](adapters/) provide the frozen features and proposals. The [proposed module](methods/ours/), [external methods](methods/external/) and [experiment configurations](configs/) define training and decision rules. [Checkpoints](checkpoints/) include three selected detectors and 11 selected heads per seed. All eight models share [the dataset](../data/). To use an identical image collection on another disk, add `--data-root /path/to/data` pointing to a directory containing `difficult_v2/` and `final_test/`.

## Read the results

The program prints the path to `paper_metrics.csv`, which aggregates the selected seeds. In the same report, `per_seed.csv` contains individual metrics and `fixed_fp_mean.csv` gives the fixed-FP comparison for the full method. The archived mean FP budget is **24.33**. At this budget the detector recovered **555.33** accident images and the proposed decision recovered **564.33**, averaged across the three seeds. This post-hoc threshold comparison is specific to the fixed-FP analysis. The main comparison uses thresholds chosen on validation.

Per-seed `paper_comparison.csv` reports differences in image decisions and F1 relative to the paper. Training runs also report parameter counts and training time. The paper’s cross-detector timing uses measurements from all eight model directories. The [archived predictions and results](evaluation/reference/) provide reference values. Outputs default to `outputs/`. Use `--output /path/to/runs` to place checkpoints, reports and cached features on another disk.
