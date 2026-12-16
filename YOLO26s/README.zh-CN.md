# YOLO26s

[English](README.md) | **简体中文**

本目录复现论文表 1 至表 3 的 YOLO26s 结果。三个种子为 0、1、2。每个种子的检测器和外接模块分别使用验证集选择权重及判定阈值，最终测试集共 1,567 张图像。

Ours 对每张图像计算双池化特征。没有候选框时，M0 为阴性，M1 仍参与训练、验证选模和推理。`row1` 单独报告 M1，`row2`、`row3` 分别将仅 GAP、仅 GMP 的判定与 M0 取或，`row4` 与 `ours` 共用权重、阈值及 M0 或 M1 的结果。归档只用于核对，运行结果保留现场预测。切换版本请指定新的 `--output` 目录。

## 安装

原实验使用 Linux、单张 NVIDIA GeForce RTX 4090、Python 3.10.8 和 PyTorch 2.8.0+cu128。请在独立 Python 环境中安装。训练器使用随本目录发布的 Ultralytics 8.4.155 实验源码。原训练环境未安装 Albumentations。完整版本见[原实验依赖](environment/original-linux.txt)。

在仓库根目录取回 Git LFS 文件，然后进入本模型目录。

```bash
git lfs pull
cd YOLO26s
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r environment/requirements.txt
```

图像和标签由各模型共用。YOLO26s 的四份清单记录原实验的划分顺序、矩形批次和输入尺寸。[共享数据](../data/) · [YOLO26s 批次清单](../data/yolo26/)

## 复现全部结果

**路线一 · 从训练事故检测器开始。** 每个种子从官方 YOLO26s COCO 权重初始化，按原配置连续训练 100 轮，训练批大小为 32。每轮在 636 张验证图像上比较 EMA 权重，并选择图像级阈值。模块训练和最终测试使用本次选出的检测器。

```bash
python run.py --route full --experiment all --seeds 0 1 2
```

**路线二 · 使用论文已训练的检测器。** 加载每个种子的检测器及对应阈值，冻结检测器，重新训练所选的外接模块并测试。论文三个检测器分别选自第 77、80、66 轮。

```bash
python run.py --route from-detector --experiment all --seeds 0 1 2
```

两条路线均包含检测器基线、9 个主对比选项、4 行消融和固定误报上限结果。在第二条命令后加 `--evaluate-only`，可直接用已发布的检测器和模块权重从图像重新评估。只看检测器基线可使用 `--experiment baseline`。

## 选择个别实验

| 实验组 | `--select` 取值 | 输入与判定 |
|---|---|---|
| `comparison` | `ours` | 同一张特征图做平均、最大池化，模块判定与检测器判定取或 |
| `comparison` | `dsmil`、`bcnn`、`csra`、`wildcat`、`ml_decoder`、`aim` | 使用骨干网络第 4 号层的空间特征图，各自独立判定 |
| `comparison` | `swl_iou`、`deep_sets` | 使用检测器候选框集合，各自独立判定 |
| `ablation` | `row1` | 双池化，仅用模块判定 |
| `ablation` | `row2` | 仅平均池化，与检测器取或 |
| `ablation` | `row3` | 仅最大池化，与检测器取或 |
| `ablation` | `row4` | 双池化，与检测器取或 |

`ours`、`row1` 和 `row4` 按论文设计共用同一种子的双池化权重和阈值。第 2、3 行分别重新训练。因此每个种子有 13 个可选配置、11 份独立的模块权重。以下两条命令分别选择一个对比方法和两行消融。

```bash
python run.py --route from-detector --experiment comparison --select aim --seeds 0
python run.py --route from-detector --experiment ablation --select row2 row3 --seeds 0 1 2
```

## 源码、权重与输出

- [检测器](detector/) 包含原实验的 Ultralytics 源码、EMA 选择及原生验证逻辑，上游版本标识为 `590427b052171d75dadd813d5f2a9d49a94dfa9d`。实际中断后重用同一输出目录，检测器检查最近检查点与验证历史是否对应，可恢复时按原生方式续训。若两者错位，程序保留旧检查点，另建训练目录。
- [模块接入](adapters/) 保留原生矩形批次、FP32 权重、CUDA FP16 自动混合精度、one-to-many 输出及 NMS。特征取自 `model.model[4]`，共 256 个通道。六种空间特征方法会为训练集和验证集保存特征网格，张量本身约占 8.4 GiB/种子。
- [本文模块](methods/ours/) 包含双池化模型与 Ours 训练器。[对比方法](methods/external/) 包含 8 种外部方法的接入、优化规则及单池化消融。两条路线均从当前检测器的整图特征提取池化向量。
- [权重](checkpoints/) 包含 3 份已选检测器、33 份已选模块、YOLO26s 官方初始化权重及 Ultralytics 原生 AMP 检查使用的 YOLO26n 权重。
- [论文参考结果](evaluation/reference/) 包含逐图预测、权重对应的原生输出校验值、纯训练时间和参数量。三个种子平均 F1 为基线 86.27%、本文方法 92.81%。消融四行依次为 87.43%、92.27%、93.72%、92.81%。平均误报上限为 21.67 时，检测器降阈值检出 486.33 张，联合判定检出 538.33 张，平均多检出 52.00 张。

运行结果默认写入 `outputs/`，可用 `--output` 指定位置。`paper_metrics.csv` 汇总 F1、精确率和召回率。`fixed_fp_mean.csv` 汇总固定误报上限实验。各个种子的 `paper_comparison.csv` 给出与论文逐图判定的差异数及 F1 差值。如只需核对发布文件和归档数值，可运行 `python -B verify.py`。
