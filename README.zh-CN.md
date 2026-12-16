# Boosting Image-Level Discrimination Across Object Detectors for Road Traffic Accident Detection

[English](README.md) | **简体中文**

本仓库提供《面向道路交通事故检测的跨目标检测器图像级判别增强》的复现代码。本文模块读取冻结检测器的中间特征，与检测器共同判断单张道路图像是否包含事故。

## 下载完整仓库

在复现实验的机器上安装 Git 和 Git LFS，然后执行下列命令。克隆会取回代码和清单，最后一条命令下载图像、权重及大体积安装包。若下载中断，在仓库根目录再次执行 `git lfs pull` 即可继续。

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/liiuyan/ICME-Accident-Detection-Ungated.git
cd ICME-Accident-Detection-Ungated
git lfs pull
```

下载完成后，进入任一模型目录，按该模型说明安装 Linux + CUDA 环境，选择一条复现路线。数据划分、各类权重及文件校验方式见[数据与实验文件说明](data/README.zh-CN.md)。

## 数据与模型

各模型共用顶层的 `data/`。其中 `difficult_v2/` 包含训练集（2,973 张）、验证集（636 张）和内部测试集（636 张）的图像及标注。`final_test/` 包含论文最终测试集的 1,567 张图像，其中 600 张为事故图像。数据划分、图像指纹和标注指纹分别记录在 `data/DATA_MANIFEST.json` 和 `data/label_identity.csv` 中。

| 模型 | 复现实验 | 论文三种子平均 F1 |
|---|---|---|
| [YOLO11s](YOLO11s/README.zh-CN.md) | 检测器基线、9 个主对比选项、4 行消融、固定误报上限实验和图 3 | 检测器 77.74%，本文方法 92.45% |
| [YOLO12s](YOLO12s/README.zh-CN.md) | 100 轮检测器基线、9 个主对比选项、4 行消融和固定误报上限实验 | 检测器 83.62%，本文方法 92.63% |
| [EfficientDet-D2](EfficientDet-D2/README.zh-CN.md) | 160 轮检测器基线、9 个主对比选项、4 行消融和固定误报上限实验 | 检测器 82.73%，本文方法 90.05% |
| [YOLO26s](YOLO26s/README.zh-CN.md) | 检测器基线、9 个主对比选项、4 行消融和固定误报上限实验 | 检测器 86.27%，本文方法 92.81% |
| [D-FINE-S](D-FINE-S/README.zh-CN.md) | 检测器基线、9 个主对比选项、4 行消融和固定误报上限实验 | 检测器 73.41%，本文方法 86.38% |
| [DEIM-D-FINE-S](DEIM-D-FINE-S/README.zh-CN.md) | 检测器基线、9 个主对比选项、4 行消融和固定误报上限实验 | 检测器 81.67%，本文方法 92.03% |
| [ECDet-S](ECDet-S/README.zh-CN.md) | 74 轮检测器基线、9 个主对比选项、4 行消融和固定误报上限实验 | 检测器 89.40%，本文方法 94.06% |
| [RT-DETR-R18](RT-DETR-R18/README.zh-CN.md) | 检测器基线、9 个主对比选项、4 行消融和固定误报上限实验 | 检测器 90.41%，本文方法 94.95% |

各模型的训练和图像推理在 Linux + CUDA 上运行，可在无卡机器上使用各目录的 `verify.py` 核对发布文件和归档数值。

## 各模型的安装环境

以下是原实验记录的版本，最后一列是 PyTorch 安装包的 CUDA 构建版本。请为每个模型使用独立的 Linux 环境，点击模型名即可查看安装命令。

| 安装说明 | Python | PyTorch | torchvision | PyTorch CUDA 构建版本 |
|---|---|---|---|---|
| [YOLO11s](YOLO11s/README.zh-CN.md) | 3.12.3 | 2.11.0 | 0.26.0 | cu128 |
| [YOLO12s](YOLO12s/README.zh-CN.md) | 3.11.16 | 2.2.2 | 0.17.2 | cu118 |
| [EfficientDet-D2](EfficientDet-D2/README.zh-CN.md) | 3.10.8 | 2.5.1 | 0.20.1 | cu121 |
| [YOLO26s](YOLO26s/README.zh-CN.md) | 3.10.8 | 2.8.0 | 0.23.0 | cu128 |
| [D-FINE-S](D-FINE-S/README.zh-CN.md) | 3.10.8 | 2.4.1 | 0.19.1 | cu121 |
| [DEIM-D-FINE-S](DEIM-D-FINE-S/README.zh-CN.md) | 3.11.9 | 2.5.1 | 0.20.1 | cu124 |
| [ECDet-S](ECDet-S/README.zh-CN.md) | 3.11.9 | 2.11.0 | 0.26.0 | cu128 |
| [RT-DETR-R18](RT-DETR-R18/README.zh-CN.md) | 3.10.8 | 2.0.1 | 0.15.2 | cu117 |

## 常用命令

在模型目录中执行。选择 `comparison` 或 `ablation` 时，可用 `--select` 选择该组中的一项或多项。以下每行都是独立的示例。

```bash
python run.py --help
python run.py --route from-detector --experiment baseline --seeds 0 1 2
python run.py --route from-detector --experiment comparison --select ours aim --seeds 0
python run.py --route from-detector --experiment ablation --select row2 row3 --seeds 0 1 2
python run.py --route from-detector --experiment all --seeds 0 1 2 --plan
```

如需直接从图像重新评估已发布的检测器和模块权重，可运行以下命令。

```bash
python run.py --route from-detector --experiment all --seeds 0 1 2 --evaluate-only
```

## 快速复现 YOLO11s

下载完整仓库后，在仓库根目录运行以下命令检查文件完整性。校验仅使用 Python 标准库，也会从论文的逐图预测复算三个种子的结果。

```bash
cd YOLO11s
python3 -B verify.py
```

训练使用 Linux 和 CUDA。按照模型说明安装 Python、PyTorch 和其余依赖后，在 `YOLO11s/` 目录从以下两条路线中选择一条。[环境安装、单项实验和结果文件说明](YOLO11s/README.zh-CN.md)

**从训练检测器开始。** 从官方 COCO 初始化权重训练各个种子的事故检测器，按验证集选出权重，随后训练外接模块并测试。

```bash
python run.py --route full --experiment all --seeds 0 1 2
```

**使用论文检测器。** 加载各个种子对应的已训练检测器，训练外接模块并测试。

```bash
python run.py --route from-detector --experiment all --seeds 0 1 2
```

如只需从测试图像重新评估发布的检测器及外接模块权重，在第二条命令末尾加 `--evaluate-only`。运行结束时，程序会打印汇总表 `paper_metrics.csv` 的位置。

## 快速复现 D-FINE-S

运行 `git lfs pull` 后进入 `D-FINE-S/`。环境安装和可选实验见模型说明。两条路线共用顶层图像，读取 `data/dfine/` 中的 COCO 标注。

**从 Objects365 初始化权重训练检测器，再训练模块并测试**

```bash
python run.py --route full --experiment all --seeds 0 1 2
```

**加载已训练检测器，再训练模块并测试**

```bash
python run.py --route from-detector --experiment all --seeds 0 1 2
```

## 快速复现 RT-DETR-R18

进入 `RT-DETR-R18/` 后，按模型说明安装依赖，选择一条路线复现三个种子的全部结果。[安装、13 个选项与输出说明](RT-DETR-R18/README.zh-CN.md)

**从 COCO 初始化权重训练事故检测器，再训练模块并测试**

```bash
python run.py --route full --experiment all --seeds 0 1 2
```

**加载论文的事故检测器，再训练模块并测试**

```bash
python run.py --route from-detector --experiment all --seeds 0 1 2
```

## 快速复现 DEIM-D-FINE-S

进入 `DEIM-D-FINE-S/` 并安装该模型的依赖。从 COCO 初始化权重训练检测器、外接模块并测试，或从论文的检测器权重开始训练外接模块，两条路线分别使用以下命令。[环境、实验选项与输出说明](DEIM-D-FINE-S/README.zh-CN.md)

```bash
python run.py --route full --experiment all --seeds 0 1 2
```

```bash
python run.py --route from-detector --experiment all --seeds 0 1 2
```

## 快速复现 YOLO26s

进入 `YOLO26s/` 并按模型说明安装 Linux + CUDA 环境。第一条命令从官方权重训练检测器，第二条命令直接使用论文选出的检测器。两条路线都会训练所选模块，评估三个种子。[安装、13 个选项与输出说明](YOLO26s/README.zh-CN.md)

```bash
python run.py --route full --experiment all --seeds 0 1 2
```

```bash
python run.py --route from-detector --experiment all --seeds 0 1 2
```

## 快速复现 ECDet-S

进入 `ECDet-S/` 并按模型说明安装依赖。第一条命令训练 74 轮事故检测器，从原生保存的 16 个候选中选模，再训练外接模块并测试。第二条命令直接加载论文选中的检测器。[环境、实验选项与结果](ECDet-S/README.zh-CN.md)

```bash
python run.py --route full --experiment all --seeds 0 1 2
```

```bash
python run.py --route from-detector --experiment all --seeds 0 1 2
```

## 快速复现 YOLO12s

进入 `YOLO12s/`，按模型说明安装原 Linux + CUDA 环境和随附的 FlashAttention。第一条命令从官方初始化权重连续训练 100 轮检测器，再训练模块并测试。第二条使用论文选出的检测器。两条命令均覆盖三个种子的 13 个选项。[环境、实验选项与结果](YOLO12s/README.zh-CN.md)

```bash
python run.py --route full --experiment all --seeds 0 1 2
```

```bash
python run.py --route from-detector --experiment all --seeds 0 1 2
```

## 快速复现 EfficientDet-D2

进入 `EfficientDet-D2/` 并按模型说明安装 Linux + CUDA 环境。第一条命令从 COCO 初始化权重开始，按原日程连续训练 160 轮检测器，再训练模块并测试。第二条直接使用论文选中的三个检测器。两条路线都使用顶层共享数据，覆盖 13 个选项。[环境、实验选项与结果](EfficientDet-D2/README.zh-CN.md)

```bash
python run.py --route full --experiment all --seeds 0 1 2
```

```bash
python run.py --route from-detector --experiment all --seeds 0 1 2
```

## 如何核对三张表

检测器 M0 沿用各自的候选筛选规则和验证阈值。即使检测器没有候选框，M1 也读取整图特征参与训练、验证选模和判定。Ours 和 `row4` 均为 M0 或 M1，`row1` 单独报告同一个 M1。`row2` 和 `row3` 分别用仅 GAP 和仅 GMP 的分类头与 M0 取或。8 个外部方法各自独立判定。

- 每个模型的 `evaluation/reference/` 中，`final_test_methods.csv` 对应表 1，`final_test_ablation.csv` 对应表 3。`resources.csv` 按头统计纯训练时间，Ours 平均为 0.45 分钟，M1 与 Ours 共用权重。各基座先平均三个种子，再对八个基座等权平均。M0、M1、仅 GAP 联合、仅 GMP 联合和 Ours 的 F1 依次为 83.16%、87.93%、91.86%、91.85% 和 91.92%。
- 表 2 以每个种子的 Ours 实际误报数为上限，只对有候选的图像逐组降低检测器阈值，同分同时处理。24 组中 23 组多检出事故，平均多检出 51.58 张。该事后分析不改变主表阈值。
- `candidate_coverage.csv` 分开记录训练、验证、内部测试和最终测试的无框数量。20 个单池化头经补训，另外 28 个头在四个划分均无空候选时等价复用。每个种子有 13 个命令选项。`row4` 与 `ours` 只计一次，加上基线，共 312 条独立报告记录。
- `verify.py` 用归档逐图结果复算。两条训练路线和 `--evaluate-only` 均从图像重新计算预测，`paper_comparison.csv` 单列与归档的差异。更换版本请使用新的 `--output` 目录，避免混用缓存。

## 许可

本仓库中由论文作者原创的代码和文档使用 [MIT 许可证](LICENSE)。第三方源码、随附的 wheel 和基于上游实现的部分保留各自适用的许可与署名。YOLO 检测器源码附有 [Ultralytics AGPL-3.0 许可证](YOLO11s/detector/vendor/LICENSE)，EdgeCrafter 代码和权重适用[上游非商业许可证](ECDet-S/detector/vendor/LICENSE.md)。其他上游许可见各模型目录。数据图像和模型权重的使用与再分发遵循相应权利方条款，仓库的 MIT 授权仅覆盖上述原创代码和文档。
