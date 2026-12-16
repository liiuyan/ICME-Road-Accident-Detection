# YOLO12s

[English](README.md) | **简体中文**

本目录复现论文中 YOLO12s 的检测器基线、9 个主对比选项、4 行消融以及固定误报上限实验。三个种子的检测器基线平均 F1 为 83.62%，本文方法为 92.63%。

Ours 对每张图像计算双池化特征。没有候选框时，M0 为阴性，M1 仍参与训练、验证选模和推理。`row1` 单独报告 M1，`row2`、`row3` 分别将仅 GAP、仅 GMP 的判定与 M0 取或，`row4` 与 `ours` 共用权重、阈值及 M0 或 M1 的结果。归档只用于核对，运行结果保留现场预测。切换版本请指定新的 `--output` 目录。

## 环境与数据

在仓库根目录执行 `git lfs pull`，然后进入 `YOLO12s/`。原实验使用 Linux x86-64、单张 NVIDIA GeForce RTX 4090、Python 3.11.16、PyTorch 2.2.2+cu118 和 torchvision 0.17.2+cu118。在独立的 Python 3.11 环境中安装依赖：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/requirements.txt -c environment/original-linux.txt
python -m pip install --no-deps environment/wheels/flash_attn-2.7.3+cu11torch2.2cxx11abiFALSE-cp311-cp311-linux_x86_64.whl
```

检测器使用作者 V1.0 源码内的 Ultralytics 8.3.63，提交号为 `3a336a4adf3683d280e1a50d03fa24bbe7f24a5b`。入口直接加载 `detector/vendor/`。原版 CUDA FlashAttention 的安装包随仓库提供，官方权重和安装包的来源及校验值见 [upstream-assets.json](environment/upstream-assets.json)。

图像和框标注由所有模型共用。训练集、验证集、内部测试集分别有 2,973、636、636 张图像，论文最终测试集有 1,567 张图像。`../data/yolo12/` 只保存原生矩形批次的图像顺序、尺寸和标注索引。使用其他图像存储位置时，可向命令添加 `--data-root /path/to/data`，该目录下应包含 `difficult_v2/` 和 `final_test/`。

## 两条完整复现路线

**从训练检测器开始。** 从官方 `yolov12s.pt` 初始化，种子 0、1、2 各连续训练 100 轮。每轮按原协议验证、保存检查点，训练结束后加载验证集选出的 EMA 和阈值，再训练所选模块、评估最终测试集。

```bash
python run.py --route full --experiment all --seeds 0 1 2
```

**从论文检测器开始。** 每个种子加载对应的已训练检测器和验证阈值，冻结检测器，从图像提取特征，训练模块并测试。

```bash
python run.py --route from-detector --experiment all --seeds 0 1 2
```

论文三个种子的检测器分别选中第 34、96、81 轮。种子 2 的历史任务在完成第 52 轮后中断，从第 53 轮恢复。完整训练入口按默认配置连续运行，使用本次验证结果选模。需要以论文当时选中的同一组检测器为起点时，请选第二条路线。遇到真实中断，可在相同输出目录重发原命令，检测器会读取原训练器保存的完整恢复状态；训练器会核对状态与选模记录。

## 13 个可选实验

使用 `--experiment all` 选择全部 13 项。`--experiment comparison` 选择主对比组，`--experiment ablation` 选择四行消融。在组内使用 `--select` 可以指定一项或多项。

| 组别 | 选项 | 实验内容 |
|---|---|---|
| 主对比 | `ours` | 冻结检测器与本文模块以逻辑 OR 联合判定 |
| 主对比 | `dsmil`、`bcnn`、`csra`、`wildcat`、`ml_decoder`、`aim` | 六种空间特征对比方法 |
| 主对比 | `swl_iou`、`deep_sets` | 两种候选框集合对比方法 |
| 消融 | `row1` | GAP + GMP，仅用模块判定 |
| 消融 | `row2` | 仅用 GAP，与检测器联合判定 |
| 消融 | `row3` | 仅用 GMP，与检测器联合判定 |
| 消融 | `row4` | GAP + GMP，与检测器联合判定，对应完整方法 |

`ours`、`row1` 和 `row4` 共用同一模块权重。全部运行时，每个种子训练 11 组模块权重，分别输出 13 个选项的结果。检测器基线随每次最终评估输出，也可用 `--experiment baseline` 单独评估。例如，只训练种子 0 的两个单池化消融：

```bash
python run.py --route from-detector --experiment ablation --select row2 row3 --seeds 0
```

如果检测器和模块都使用发布权重，可在第二条完整命令末尾添加 `--evaluate-only`，从验证集和最终测试集图像重新计算预测。

## 代码、权重与输出

| 路径 | 内容 |
|---|---|
| `detector/` | 作者检测器源码、三个种子的原训练与选模脚本、路线入口 |
| `adapters/` | 原生矩形批次、FP16 检测、骨干第 4 层（从 0 开始，256 通道）特征以及候选框提取 |
| `methods/ours/`、`methods/external/` | 本文模块、对比方法、优化器及消融训练实现 |
| `configs/` | 实验选项、判定方式和三个种子的本文模块参数 |
| `checkpoints/` | 官方初始化及 AMP 自检权重、论文选中的 3 份检测器和 33 份模块权重 |
| `evaluation/` | 逐图评估、固定误报比较和论文结果参照 |
| `outputs/` | 运行时生成，可用 `--output` 指定其他磁盘 |

检测器训练 batch 为 32，原生矩形验证 batch 为 64。空间特征对比方法会缓存训练集和验证集的特征图，输出盘需有足够空间。验证集用于选权重和阈值。最终测试按已选阈值逐图预测，每个种子先计算指标，再计算三种子均值。固定误报上限实验单独在检测器阈值上作事后统计。

运行结束会打印 `paper_metrics.csv` 的位置。同目录的 `per_seed.csv` 保存每个种子的结果，`fixed_fp_mean.csv` 给出完整方法的固定误报统计。训练路线另输出参数量和纯训练时间。若只想核对发布文件和归档结果，可执行 `python -B verify.py`。
