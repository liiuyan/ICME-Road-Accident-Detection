# RT-DETR-R18

[English](README.md) | **简体中文**

本目录复现论文表 1–3 的 RT-DETR-R18 一列。三个随机种子分别为 0、1、2，每个种子在相同验证集上选择 EMA 检测器和图像级阈值，再在 1,567 张独立测试图像上评估。原实验三个种子均训练 72 轮，分别选中第 38、35、29 轮。

Ours 对每张图像计算双池化特征。没有候选框时，M0 为阴性，M1 仍参与训练、验证选模和推理。`row1` 单独报告 M1，`row2`、`row3` 分别将仅 GAP、仅 GMP 的判定与 M0 取或，`row4` 与 `ours` 共用权重、阈值及 M0 或 M1 的结果。归档只用于核对，运行结果保留现场预测。切换版本请指定新的 `--output` 目录。

## 安装与校验

从 GitHub 克隆后，先在仓库根目录取回 Git LFS 文件。在已有完整图像和权重的本地副本上，可直接进入模型目录并运行校验。

```bash
git lfs pull
cd RT-DETR-R18
python3 -B verify.py
```

校验只依赖 Python 标准库，会核对权重、数据、三个种子的逐图判定和固定误报上限。原训练环境为 Linux 单卡、Python 3.10.8、PyTorch 2.0.1+cu117 和 torchvision 0.15.2。建议使用独立的 Python 3.10 环境。完整环境版本见 [original-linux.txt](environment/original-linux.txt)。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu117
python -m pip install -r environment/requirements.txt
```

## 复现全部结果

进入 `RT-DETR-R18/` 后从下列两条命令中选一条。每条都会覆盖检测器基线、9 个对比选项、4 行消融，以及本文方法的固定误报上限分析。

**路线一 · 从训练事故检测器开始。** 从原作者的 COCO 初始化权重出发，按种子调用相应的训练代码。每轮用验证集评估，选出本次训练的 EMA 和阈值，随后冻结检测器、训练外接模块并测试。三个种子默认各连续训练 72 轮。种子 1 的论文实验曾在第 28 轮训练结束、验证开始前中断并恢复。

```bash
python run.py --route full --experiment all --seeds 0 1 2
```

**路线二 · 使用论文的事故检测器。** 直接加载三个种子各自的已选检测器和阈值，训练模块并测试。

```bash
python run.py --route from-detector --experiment all --seeds 0 1 2
```

如果只需用论文发布的检测器和模块权重从图像重新计算测试结果，可以跳过训练。

```bash
python run.py --route from-detector --experiment all --seeds 0 1 2 --evaluate-only
```

训练和图像推理使用 Linux 与 `cuda:0`。无卡机器可运行 `python3 -B verify.py` 核验归档。

使用 `--evaluate-only` 时，`val_replay.json` 只核对 M0。三个种子的 Ours、GAP 和 GMP 共 9 条联合验证记录未留存，独立头选模与最终测试结果完整。`final_test_replay.json` 对检测器和模块分数采用 1e-5 的绝对容差。若仅模块判定发生变化且两次分数距阈值均不超过 1e-5，程序会记录边界样本并保留本次判定。原生候选状态或 M0 不一致时终止核对。

每个种子的 `paper_comparison.csv` 给出所选各项与论文逐图判定的差异数和 F1 差值。两条训练路线始终使用本次验证选出的模块阈值，完整路线也使用本次验证选出的检测器阈值。

## 选择实验

| 实验组 | 选项 | 图像判定 |
|---|---|---|
| `comparison` | `ours` | 本文双池化模块与检测器取或 |
| `comparison` | `dsmil`、`bcnn`、`csra`、`wildcat`、`ml_decoder`、`aim` | 六种空间分类头，按各自的验证阈值独立判定 |
| `comparison` | `swl_iou`、`deep_sets` | 两种候选框集合方法，按各自的验证阈值独立判定 |
| `ablation` | `row1` | 平均池化 + 最大池化，只采用模块判定 |
| `ablation` | `row2` | 仅平均池化，与检测器取或 |
| `ablation` | `row3` | 仅最大池化，与检测器取或 |
| `ablation` | `row4` | 平均池化 + 最大池化，与检测器取或 |

例如，用已训练检测器只训练种子 0 的 AIM，或只训练三个种子的消融第 2、3 行。

```bash
python run.py --route from-detector --experiment comparison --select aim --seeds 0
python run.py --route from-detector --experiment ablation --select row2 row3 --seeds 0 1 2
```

只运行检测器基线时选 `--experiment baseline`。去掉 `--select` 可运行该组全部选项，加 `--plan` 可预览本次任务。每种子有 11 套独立模块权重。`ours`、`row1`、`row4` 共用双池化模块的权重与阈值，`row2`、`row3` 分别独立训练。

## 目录与计算约定

| 路径 | 内容 |
|---|---|
| [detector/](detector/) | RT-DETR 作者代码、许可证、COCO 初始化载入和三个种子的事故检测训练入口。原实验记录的上游提交为 `29320b6fd828f8e0987a71426cf2d961b09dfed7` |
| [adapters/features.py](adapters/features.py) | 原生图像变换、冻结编码器第一张 256 × 80 × 80 特征图、候选框与 SWL-IoU 匹配 |
| [methods/ours/g3.py](methods/ours/g3.py) | 本文双池化分类模块 |
| [methods/external/](methods/external/) | 外部方法构造、模块训练及第三方来源 |
| [configs/](configs/) | 两类实验选项、各个种子的检测器及模块训练配置 |
| [../data/](../data/) | 各模型共享的图像和框标注。`rtdetr_r18/` 保存 RT-DETR 实际使用的 COCO 编号及清单 |
| [checkpoints/](checkpoints/) | 作者 COCO 初始化权重、3 个已选 EMA 检测器、33 个已选模块及验证阈值 |
| [evaluation/reference/](evaluation/reference/) | 三个种子的归档逐图预测、固定误报上限及模块训练开销 |

冻结检测器采用原生 640 × 640 输入、批大小 8、FP32 和 math SDPA 评估，保留原生的 300 个候选预测。类别 0 且分数至少 0.001 的候选用于图像级判定。外接头在单独进程中使用原模块计算设置，双池化及其消融逐图评分，其他方法按原生批次评分。

## 输出与空间

程序会打印汇总表 `paper_metrics.csv` 的路径。相同报告目录中的 `per_seed.csv`、`fixed_fp_mean.csv` 和 `seed*/predictions/` 分别保存各个种子的指标、平均误报预算下的检出数和逐图预测。训练模块还会生成参数量与实测纯训练时间。论文表 1 的时间列为八个模型的汇总，本目录给出 RT-DETR-R18 的数据。

默认输出位于 `outputs/`，可用 `--output /path/to/runs` 指定其他磁盘。六种空间方法需要保存完整训练和验证特征，每种子约 22 GiB。池化与候选框方法只需紧凑索引。完整训练路线另会保存原生检测器的逐轮检查点。相同输入下已完成的阶段可复用；外接头训练中断后从最近完成的轮次继续，检测器发生真实中断后，在同一输出目录重新运行原命令，会从本次训练的 `checkpoint.pth` 继续。
