# D-FINE-S

[English](README.md) | **简体中文**

本目录复现论文表 1、表 2、表 3 中 D-FINE-S 的结果。三个检测器种子为 0、1、2。每个种子都用相同的事故图像训练集和验证集，最后在 1,567 张独立测试图像上评估。本文方法读取冻结编码器的第一张输出特征图，再将模块判定与检测器判定取或。

Ours 对每张图像计算双池化特征。没有候选框时，M0 为阴性，M1 仍参与训练、验证选模和推理。`row1` 单独报告 M1，`row2`、`row3` 分别将仅 GAP、仅 GMP 的判定与 M0 取或，`row4` 与 `ours` 共用权重、阈值及 M0 或 M1 的结果。归档只用于核对，运行结果保留现场预测。切换版本请指定新的 `--output` 目录。

## 安装和校验

先在仓库根目录取回 Git LFS 管理的图像和权重，进入本目录核对文件。校验脚本仅依赖 Python 标准库，会检查图像与标注、权重指纹、逐图判定、平均 F1 和固定误报上限结果。

```bash
git lfs pull
cd D-FINE-S
python3 -B verify.py
```

原训练环境为单卡 Linux、Python 3.10.8、PyTorch 2.4.1、torchvision 0.19.1、CUDA 12.1。建议在独立的 Python 3.10 环境中执行以下命令。原环境的完整版本记录见 [original-linux.txt](environment/original-linux.txt)。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r environment/requirements.txt
```

## 复现全部结果

在 `D-FINE-S/` 目录选择一条命令即可。两条路线都运行检测器基线、9 个主对比选项、4 行消融和固定误报上限分析。

**路线一 · 从训练事故检测器开始。** 加载 Objects365 预训练权重，训练 64 轮，按验证集表现选择本次训练的 EMA 检测器和阈值。随后冻结检测器，提取特征，训练和测试各模块。

```bash
python run.py --route full --experiment all --seeds 0 1 2
```

**路线二 · 使用论文的事故检测器。** 加载各个种子已选好的 EMA 权重和阈值，直接提取特征、训练和测试各模块。

```bash
python run.py --route from-detector --experiment all --seeds 0 1 2
```

如果只想用论文发布的全部权重从图像重新计算结果，可以跳过训练。

```bash
python run.py --route from-detector --experiment all --seeds 0 1 2 --evaluate-only
```

训练和图像推理使用 Linux 与 `cuda:0`。无卡机器可运行 `python3 -B verify.py` 核验归档。

使用 `--evaluate-only` 时，程序先在 636 张验证图像上按原规则核对发布的检测器和本文模块，再评估 1,567 张最终测试图像。每个种子的 `val_replay.json` 和 `final_test_replay.json` 记录核对结果。分数差超过原脚本的绝对与相对容差，或检测器候选状态、模块资格、基线、模块、联合判定有差异时，评估中止。

每个种子的 `paper_comparison.csv` 给出所选各项与论文逐图判定的差异数和 F1 差值。两条训练路线始终使用本次验证选出的模块阈值，完整路线也使用本次验证选出的检测器阈值。

## 单独选择实验

| 实验组 | 可选名称 | 对应实验 |
|---|---|---|
| `comparison` | `ours` | 本文双池化模块，与检测器取或 |
| `comparison` | `dsmil`、`bcnn`、`csra`、`wildcat`、`ml_decoder`、`aim` | 六种基于空间特征的外部方法，各用自己的分类分数和阈值 |
| `comparison` | `swl_iou`、`deep_sets` | 两种使用检测器候选框集合的外部方法 |
| `ablation` | `row1` | 双池化，仅采用模块判定 |
| `ablation` | `row2` | 仅平均池化，与检测器取或 |
| `ablation` | `row3` | 仅最大池化，与检测器取或 |
| `ablation` | `row4` | 双池化，与检测器取或，与主对比的 `ours` 相同 |

例如，用已训练检测器只训练种子 0 的 AIM，或复现三个种子的消融第 2、3 行。

```bash
python run.py --route from-detector --experiment comparison --select aim --seeds 0
python run.py --route from-detector --experiment ablation --select row2 row3 --seeds 0 1 2
```

去掉 `--select` 可以运行整组。只看检测器时用 `--experiment baseline`。加 `--plan` 可以预览选项。每个种子实际训练 11 套模块权重。`ours`、`row1`、`row4` 共用同一套双池化权重和模块阈值，`row1` 只切换最终判定方式。`row2` 和 `row3` 分别训练各自的权重。

## 代码、数据和权重

| 路径 | 内容 |
|---|---|
| [detector/](detector/) | 事故检测器训练入口、配置路径处理、原实验 D-FINE 源码与许可证。原实验记录的上游提交为 `956d1709314c2c6a4df6f34de232054578a7449f`，训练器保留了事故图像级验证和 EMA 选择逻辑 |
| [adapters/features.py](adapters/features.py) | 原生 640 × 640 输入、批大小 16、编码器第一张 256 × 80 × 80 特征图，以及候选框转接和 SWL-IoU 监督 |
| [methods/ours/g3.py](methods/ours/g3.py) | 本文方法的双池化和可训练分类模块 |
| [methods/external/](methods/external/) | 模块构造、训练和选择、八种对比方法的接入以及第三方来源 |
| [configs/](configs/) | 实验选择、三个检测器训练配置和模块训练参数 |
| [../data/](../data/) | 八个模型共享的图像和框标注。`dfine/` 保存 COCO 标注、原生数字图像 ID、划分与图像级标签 |
| [checkpoints/](checkpoints/) | Objects365 初始化权重、3 个检测器、33 个已选模块、验证阈值，以及种子 2 的历史恢复点 |
| [evaluation/reference/](evaluation/reference/) | 论文实验的逐图预测、分方法汇总、固定误报上限和各个种子的参数量与训练耗时 |

三个种子均从 Objects365 初始化连续训练 64 轮，按原训练器的规则保存检查点。种子 2 的论文实验曾在第 17 轮后因文件描述符上限中断；随包保留该历史检查点用于核对。实际中断后，在同一输出目录重新运行原命令，会从本次训练保存的 `recovery_latest.pth` 继续。两条路线在测试前都锁定验证集阈值。

## 输出

默认结果位于 `outputs/<路线>/<设备>/reports/`。程序结束时打印 `paper_metrics.csv` 的完整路径。同目录中，`per_seed.csv` 记录每个种子的混淆计数、精确率、召回率与 F1，`fixed_fp_mean.csv` 记录固定误报上限下两种判定的检出数。`seed*/predictions/` 保存逐图记录。训练路线还会写出参数量和实测训练时间。

可用 `--output /path/to/runs` 指定工作磁盘。训练空间特征方法时，每个种子的 3,609 张开发集图像约需 22 GiB 特征空间，另需检测器权重和训练状态空间。仅训练池化或候选框方法时，程序保留紧凑的特征索引。相同输入和代码下，重复运行可复用已完成的阶段；模块训练可从最近一个完整轮次继续。
