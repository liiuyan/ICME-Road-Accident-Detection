# ECDet-S

[English](README.md) | **简体中文**

本目录对应论文表 1 至表 3 的 ECDet-S 结果。三个种子为 0、1、2。检测器按原配置训练 74 轮，在验证集上选择 EMA 权重和图像级阈值，再冻结检测器训练外接模块。最终测试集有 1,567 张图像，其中 600 张含事故。

Ours 对每张图像计算双池化特征。没有候选框时，M0 为阴性，M1 仍参与训练、验证选模和推理。`row1` 单独报告 M1，`row2`、`row3` 分别将仅 GAP、仅 GMP 的判定与 M0 取或，`row4` 与 `ours` 共用权重、阈值及 M0 或 M1 的结果。归档只用于核对，运行结果保留现场预测。切换版本请指定新的 `--output` 目录。

## 安装

原实验环境为 Linux、单张 NVIDIA GeForce RTX 4090、Python 3.11.9、PyTorch 2.11.0+cu128 和 torchvision 0.26.0+cu128。使用独立 Python 环境，在仓库根目录取回图像和权重，再进入模型目录。[原实验环境](environment/original-linux.txt)

```bash
git lfs pull
cd ECDet-S
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r environment/requirements.txt
```

各模型共用顶层的训练、验证和测试图像及标签。ECDet-S 的原始 COCO 标注也在顶层。每个划分保留检测器的 COCO 遍历顺序和模块训练使用的特征缓存顺序。[共享数据](../data/) · [ECDet-S 标注与顺序清单](../data/ecdet/)

## 复现全部结果

**路线一 · 从训练事故检测器开始。** 用 `ecvitt.pth` 初始化骨干网络，按原配置连续训练 74 轮。训练结束后，程序从本次原生训练器保存的 16 个候选中按原规则选择检测器，再训练外接模块并测试。

```bash
python run.py --route full --experiment all --seeds 0 1 2
```

**路线二 · 使用论文已训练的检测器。** 按种子加载论文选中的检测器和验证阈值，重新训练模块并测试。论文的三个检测器分别选自第 72、55、55 轮。

```bash
python run.py --route from-detector --experiment all --seeds 0 1 2
```

`all` 包含检测器基线、9 个主对比选项、4 行消融，以及固定误报上限比较。第二条命令末尾加 `--evaluate-only` 可直接使用已发布的模块权重，从图像重新评估。只运行基线可使用 `--experiment baseline`。

## 选择个别实验

| 实验组 | `--select` 取值 | 论文中的输入和判定 |
|---|---|---|
| `comparison` | `ours` | 双池化模块判定与检测器判定取或 |
| `comparison` | `dsmil`、`bcnn`、`csra`、`wildcat`、`ml_decoder`、`aim` | 读取同一张编码器特征图，各方法独立判定 |
| `comparison` | `swl_iou`、`deep_sets` | 使用检测器输出的候选框集合，各方法独立判定 |
| `ablation` | `row1` | 平均池化和最大池化，仅用模块判定 |
| `ablation` | `row2` | 仅平均池化，与检测器取或 |
| `ablation` | `row3` | 仅最大池化，与检测器取或 |
| `ablation` | `row4` | 平均池化和最大池化，与检测器取或 |

`ours`、`row1`、`row4` 共用同一种子的双池化权重和阈值。第 2、3 行各自训练。因此每个种子的 13 个选项对应 11 份独立模块权重。

```bash
python run.py --route from-detector --experiment comparison --select aim --seeds 0
python run.py --route from-detector --experiment ablation --select row2 row3 --seeds 0 1 2
```

## 代码、选模与结果

- [检测器与选模](detector/) 使用原实验的 EdgeCrafter 训练器。16 个候选包括前 70 轮每 5 轮保存的一份检查点，以及原生 `last.pth` 和 `best.pth`。按验证 F1、召回率和精确率选择候选，并按原有顺序规则处理并列。最后重载所选 EMA，逐图核对验证分数。原生训练器在第 72 轮后停止更新 `last.pth`，训练继续到第 74 轮。若检测器训练实际中断，重新执行入口会保留原检查点，另开一次训练。已完成的检测器训练可复用。
- [模块接入](adapters/) 保留原生 640 × 640 预处理、64 张一批的 FP32 前向，以及原生 top-300 输出中的事故类别候选。空间特征取自编码器第二张输出图，形状为 192 × 40 × 40。双池化得到 384 维输入。六种空间特征方法需要保存训练集和验证集的网格，约 4.1 GiB/种子。
- [本文模块](methods/ours/) 包含 Ours 的模型、训练器和验证阈值选择。[对比方法](methods/external/) 包含 8 种外部方法的接入、优化规则及单池化消融。两条路线均从当前检测器的整图特征提取池化向量。
- [权重](checkpoints/) 包含骨干初始化、3 份已选检测器及 33 份已选模块。每个检测器附 16 个历史候选的验证记录。[归档结果](evaluation/reference/) 保存逐图预测、纯训练时间、参数量及固定误报上限比较。
- 本包将实验配置改为从共享目录读取数据，新增两条复现路线的命令入口、模块接入与结果汇总。EdgeCrafter 源码和权重适用其非商业用途许可，许可与署名随源码保留。[EdgeCrafter 许可](detector/vendor/LICENSE.md)

默认输出位于 `outputs/`，可用 `--output` 指定路径。`paper_metrics.csv` 汇总所选种子的 F1、精确率和召回率，`fixed_fp_mean.csv` 汇总固定误报上限下的检出数，`paper_comparison.csv` 给出每个种子与论文的逐图差异数。另可使用 `python -B verify.py` 仅核对发布文件和归档数值。

| 论文结果 | ECDet-S 三种子均值 |
|---|---|
| 检测器基线 / 本文方法 F1 | 89.40% / 94.06% |
| 消融第 1 至 4 行 F1 | 92.60%、93.45%、94.58%、94.06% |
| 固定误报上限 | 13.00 张 |
| 检测器降阈值 / 本文联合判定检出 | 526.00 / 544.33 张，平均增加 18.33 张 |
