# EfficientDet-D2 — road traffic accident detection

**English** | [简体中文](README.zh-CN.md) · [All models](../README.md)

Reproduce the EfficientDet-D2 detector baseline, main comparison, four ablations and fixed false-positive (FP) analysis. The mean image-level F1 over seeds 0, 1 and 2 is **82.73%** for the detector and **90.05%** for the proposed method.

Ours pools full-image features on every image. When there are no proposals, M0 is negative and M1 still participates in training, validation selection and inference. The archived predictions serve as references only. Reports retain live scores and decisions. Use a new `--output` directory when switching versions.

## Install the experiment environment

After cloning with Git LFS installed, run these commands from the repository root.

```bash
git lfs pull
cd EfficientDet-D2
```

Use a separate Linux environment with a CUDA-capable NVIDIA GPU and a driver compatible with the indicated PyTorch build. The experiment used **Python 3.10.8, PyTorch 2.5.1, torchvision 0.20.1, CUDA build 12.1**. With that Python interpreter available, run the following commands from this directory. [Recorded package versions](environment/original-linux.txt) · [Installation requirements](environment/requirements.txt)

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/requirements.txt
```

To check the released files against their SHA-256 manifests and compare archived predictions with the reported numbers, run the command below. This check uses the Python standard library and can run without a GPU.

```bash
python3 -B verify.py
```

## Reproduce all results for EfficientDet-D2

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
| comparison | `ours` | Ours, dual pooling on every image, M0 OR M1 | 90.05% |
| comparison | `dsmil` | DSMIL, spatial features | 70.68% |
| comparison | `bcnn` | B-CNN, spatial features | 62.46% |
| comparison | `csra` | CSRA, spatial features | 72.78% |
| comparison | `wildcat` | WILDCAT, spatial features | 71.79% |
| comparison | `ml_decoder` | ML-Decoder, spatial features | 77.67% |
| comparison | `aim` | AIM, spatial features | 83.50% |
| comparison | `swl_iou` | SWL-IoU, proposal sets with training-box IoU supervision | 84.04% |
| comparison | `deep_sets` | Deep Sets, proposal sets | 79.58% |
| ablation | `row1` | Average and max pooling, module decision alone | 83.36% |
| ablation | `row2` | Average pooling only, logical OR with detector | 90.45% |
| ablation | `row3` | Max pooling only, logical OR with detector | 89.74% |
| ablation | `row4` | Average and max pooling, logical OR with detector (full method) | 90.05% |

Run the detector baseline, select two comparison methods for one seed, select two ablation rows for all three seeds, or preview the complete run. Each line is a separate example.

```bash
python run.py --route from-detector --experiment baseline --seeds 0 1 2
python run.py --route from-detector --experiment comparison --select ours aim --seeds 0
python run.py --route from-detector --experiment ablation --select row2 row3 --seeds 0 1 2
python run.py --route from-detector --experiment all --seeds 0 1 2 --plan
```

Use `python run.py --help` for the available flags. A seed subset reports only those seeds. Use `--seeds 0 1 2` for comparison with the paper.

## Detector and module implementation

The bundled `efficientdet-pytorch` source implements `tf_efficientdet_d2`. The original single-GPU experiment used an RTX 4090 and timm 0.9.2. [Upstream revision](https://github.com/rwightman/efficientdet-pytorch/tree/c6dff775a36cea0bf9b76c58e59f936411c5ce01) · [COCO initialization and checksum](environment/initial-weight.json)

The full route trains for 160 continuous epochs from the COCO initialization (150 training epochs plus 10 cooldown epochs). Each epoch saves a checkpoint. The paper selected epochs 59, 67 and 41. Each selected `bench_state_dict_ema` includes the anchor buffers. After an interruption, repeat the command in the same output directory to check the recovery state and selection history.

Detector training and evaluation use 768 × 768 images and batch size 16. The adapter runs FP32 inference and reads P3 from the final BiFPN (112 channels). The six spatial methods cache about 13.9 GiB of feature tensors per seed, in addition to detector checkpoints and head training state. [Shared D2 inputs](../data/efficientdet_d2/) include COCO annotations, native image order and 12 compressed module-input records under `prepared/` (four splits for each of the three seeds). Their decompressed bytes match the archived experiment inputs.

The [detector](detector/) and [adapters](adapters/) provide the frozen features and proposals. The [proposed module](methods/ours/), [external methods](methods/external/) and [experiment configurations](configs/) define training and decision rules. [Checkpoints](checkpoints/) include three selected detectors and 11 selected heads per seed. All eight models share [the dataset](../data/). To use an identical image collection on another disk, add `--data-root /path/to/data` pointing to a directory containing `difficult_v2/` and `final_test/`.

## Read the results

The program prints the path to `paper_metrics.csv`, which aggregates the selected seeds. In the same report, `per_seed.csv` contains individual metrics and `fixed_fp_mean.csv` gives the fixed-FP comparison for the full method. The archived mean FP budget is **15.00**. At this budget the detector recovered **470.67** accident images and the proposed decision recovered **504.00**, averaged across the three seeds. This post-hoc threshold comparison is specific to the fixed-FP analysis. The main comparison uses thresholds chosen on validation.

Per-seed `paper_comparison.csv` reports differences in image decisions and F1 relative to the paper. Training runs also report parameter counts and training time. The paper’s cross-detector timing uses measurements from all eight model directories. The [archived predictions and results](evaluation/reference/) provide reference values. Outputs default to `outputs/`. Use `--output /path/to/runs` to place checkpoints, reports and cached features on another disk.
