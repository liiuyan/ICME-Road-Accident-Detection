# YOLO11s — road traffic accident detection

**English** | [简体中文](README.zh-CN.md) · [All models](../README.md)

Reproduce the YOLO11s detector baseline, main comparison, four ablations and fixed false-positive (FP) analysis. The mean image-level F1 over seeds 0, 1 and 2 is **77.74%** for the detector and **92.45%** for the proposed method.

Ours pools full-image features on every image. When there are no proposals, M0 is negative and M1 still participates in training, validation selection and inference. The archived predictions serve as references only. Reports retain live scores and decisions. Use a new `--output` directory when switching versions.

The two Figure 3 examples use seed 0 and display M1 scores of 0.394 and 0.002. Rebuilding inputs for single-pooling training produced small native score differences (maximum absolute difference about 1.46 × 10⁻⁶). One seed-1 training image, `daytime_undefined_000285.jpg`, had 7 versus 6 proposals. Proposal presence and M0 decisions agreed throughout.

## Install the experiment environment

After cloning with Git LFS installed, run these commands from the repository root.

```bash
git lfs pull
cd YOLO11s
```

Use a separate Linux environment with a CUDA-capable NVIDIA GPU and a driver compatible with the indicated PyTorch build. The experiment used **Python 3.12.3, PyTorch 2.11.0, torchvision 0.26.0, CUDA build 12.8**. With that Python interpreter available, run the following commands from this directory. [Recorded package versions](environment/versions.json) · [Installation requirements](environment/requirements.txt)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-deps environment/wheels/ultralytics-8.4.22-py3-none-any.whl
python -m pip install --no-deps -r environment/requirements.txt
python environment/check.py
```

To check the released files against their SHA-256 manifests and compare archived predictions with the reported numbers, run the command below. This check uses the Python standard library and can run without a GPU.

```bash
python3 -B verify.py
```

## Reproduce all results for YOLO11s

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
| comparison | `ours` | Ours, dual pooling on every image, M0 OR M1 | 92.45% |
| comparison | `dsmil` | DSMIL, spatial features | 81.35% |
| comparison | `bcnn` | B-CNN, spatial features | 80.17% |
| comparison | `csra` | CSRA, spatial features | 83.53% |
| comparison | `wildcat` | WILDCAT, spatial features | 85.67% |
| comparison | `ml_decoder` | ML-Decoder, spatial features | 93.78% |
| comparison | `aim` | AIM, spatial features | 92.95% |
| comparison | `swl_iou` | SWL-IoU, proposal sets with training-box IoU supervision | 83.35% |
| comparison | `deep_sets` | Deep Sets, proposal sets | 86.68% |
| ablation | `row1` | Average and max pooling, module decision alone | 90.44% |
| ablation | `row2` | Average pooling only, logical OR with detector | 91.23% |
| ablation | `row3` | Max pooling only, logical OR with detector | 92.21% |
| ablation | `row4` | Average and max pooling, logical OR with detector (full method) | 92.45% |

Run the detector baseline, select two comparison methods for one seed, select two ablation rows for all three seeds, or preview the complete run. Each line is a separate example.

```bash
python run.py --route from-detector --experiment baseline --seeds 0 1 2
python run.py --route from-detector --experiment comparison --select ours aim --seeds 0
python run.py --route from-detector --experiment ablation --select row2 row3 --seeds 0 1 2
python run.py --route from-detector --experiment all --seeds 0 1 2 --plan
```

Use `python run.py --help` for the available flags. A seed subset reports only those seeds. Use `--seeds 0 1 2` for comparison with the paper.

## Detector and module implementation

The detector starts from the official COCO weights and trains for 100 epochs per seed. Validation selects the checkpoint and image threshold from all 100 candidates. The heads reuse the feature map at `model.4` from the same forward pass. The original GPU was an RTX 4090. The package includes the Ultralytics 8.4.22 wheel and its matching source tree, the COCO initialization and the weights used by the native AMP check. The original training prerequisites are under [detector/verification](detector/verification/). [Official weight assets](https://github.com/ultralytics/assets/releases/expanded_assets/v8.4.0) · [Official wheel](https://pypi.org/project/ultralytics/8.4.22/#files)

Published-weight evaluation replays the validation and test predictions for the detector and proposed method. The per-seed `val_replay.json` and `final_test_replay.json` record the checks. Scores outside the original tolerances or a change in native proposal availability, classifier eligibility or a decision stop evaluation. External and single-pooling heads are also checked against their recorded validation predictions (`val_heads_replay.json`).

Running `all` with seed 0 writes `seed0/figures/figure3.png` and the accompanying JSON for the two Figure 3 examples. The [published figure](evaluation/reference/figure3_paper.png) is available for comparison. Allow about 15.5 GiB per seed for the spatial feature cache plus room for 100 detector candidates per seed on the full route. After interruption, a head resumes at the last completed epoch. The detector preserves the interrupted attempt and starts a new one.

The [detector](detector/) and [adapters](adapters/) provide the frozen features and proposals. The [proposed module](methods/ours/), [external methods](methods/external/) and [experiment configurations](configs/) define training and decision rules. [Checkpoints](checkpoints/) include three selected detectors and 11 selected heads per seed. All eight models share [the dataset](../data/). To use an identical image collection on another disk, add `--data-root /path/to/data` pointing to a directory containing `difficult_v2/` and `final_test/`.

## Read the results

The program prints the path to `paper_metrics.csv`, which aggregates the selected seeds. In the same report, `per_seed.csv` contains individual metrics and `fixed_fp_mean.csv` gives the fixed-FP comparison for the full method. The archived mean FP budget is **28.33**. At this budget the detector recovered **432.67** accident images and the proposed decision recovered **540.33**, averaged across the three seeds. This post-hoc threshold comparison is specific to the fixed-FP analysis. The main comparison uses thresholds chosen on validation.

Per-seed `paper_comparison.csv` reports differences in image decisions and F1 relative to the paper. Training runs also report parameter counts and training time. The paper’s cross-detector timing uses measurements from all eight model directories. The [archived predictions and results](evaluation/reference/) provide reference values. Outputs default to `outputs/`. Use `--output /path/to/runs` to place checkpoints, reports and cached features on another disk.
