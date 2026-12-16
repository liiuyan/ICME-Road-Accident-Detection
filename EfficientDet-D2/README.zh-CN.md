# EfficientDet-D2

[English](README.md) | **简体中文**

本目录复现论文中 EfficientDet-D2 的检测器基线、9 个主对比选项、4 行消融和固定误报上限实验。三个种子的检测器基线平均 F1 为 82.73%，本文方法为 90.05%。

Ours 对每张图像计算双池化特征。没有候选框时，M0 为阴性，M1 仍参与训练、验证选模和推理。`row1` 单独报告 M1，`row2`、`row3` 分别将仅 GAP、仅 GMP 的判定与 M0 取或，`row4` 与 `ours` 共用权重、阈值及 M0 或 M1 的结果。归档只用于核对，运行结果保留现场预测。切换版本请指定新的 `--output` 目录。

## 环境与数据

在仓库根目录执行 `git lfs pull` 取回图像和权重，然后进入 `EfficientDet-D2/`。原实验使用 Linux、单张 NVIDIA GeForce RTX 4090、Python 3.10.8、PyTorch 2.5.1+cu121、torchvision 0.20.1+cu121 和 timm 0.9.2。在独立的 Linux Python 3.10 环境中安装：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/requirements.txt
```

入口直接加载随附的 `efficientdet-pytorch` 源码。检测器为 `tf_efficientdet_d2`，上游提交为 `c6dff775a36cea0bf9b76c58e59f936411c5ce01`；COCO 初始化权重随仓库提供。[上游实现](https://github.com/rwightman/efficientdet-pytorch/tree/c6dff775a36cea0bf9b76c58e59f936411c5ce01) · [初始化权重来源及校验值](environment/initial-weight.json)

所有模型共用 `../data/difficult_v2/` 和 `../data/final_test/`。D2 使用的 COCO 标注、图像顺序和模块输入参照位于 `../data/efficientdet_d2/`。其中 `prepared/seed{0,1,2}/` 各有训练、验证、内部测试和最终测试四份压缩 JSON；解压后的字节与原实验输入一致。图像放在其他磁盘时，可加 `--data-root /path/to/data`，该目录下应有上述两个图像目录。

## 两条完整复现路线

**从检测器训练开始。** 从 COCO 初始化权重训练三个种子的事故检测器。每个种子按原日程连续训练 160 轮（150 轮主训练和 10 轮冷却），按验证集选出 EMA 和图像阈值，再冻结检测器、训练所选模块并测试。

```bash
python run.py --route full --experiment all --seeds 0 1 2
```

**从论文检测器开始。** 加载每个种子对应的检测器和阈值，直接提取特征、训练所选模块并测试。

```bash
python run.py --route from-detector --experiment all --seeds 0 1 2
```

两条路线都使用 768 × 768 输入，检测器训练与评估 batch 均为 16。论文中种子 0、1、2 分别选中第 59、67、41 轮的完整 EMA（`bench_state_dict_ema`，含锚框缓冲区）。完整训练路线使用本次运行的验证结果选模，每轮正常保存训练检查点。遇到真实中断，可指定同一输出目录重发原命令，入口会检查保存的恢复状态和选模历史。

## 选择实验

| 实验组 | 选项 | 判定方式 |
|---|---|---|
| 主对比 | `ours` | 本文模块读取最终 BiFPN 的 P3 特征（112 通道），与检测器通过逻辑 OR 联合判定 |
| 主对比 | `dsmil`、`bcnn`、`csra`、`wildcat`、`ml_decoder`、`aim` | 六种空间特征对比方法各自输出图像级预测 |
| 主对比 | `swl_iou`、`deep_sets` | 两种候选框集合方法各自输出图像级预测 |
| 消融 | `row1` | GAP + GMP，仅用模块判定 |
| 消融 | `row2` | 仅用 GAP，与检测器联合判定 |
| 消融 | `row3` | 仅用 GMP，与检测器联合判定 |
| 消融 | `row4` | GAP + GMP，与检测器联合判定 |

`--experiment all` 运行全部 13 项；`comparison` 和 `ablation` 分别选择主对比组和消融组。检测器基线随实验输出，也可用 `--experiment baseline` 单独评估。`ours`、`row1` 和 `row4` 共用一份模块权重，全部运行时每个种子训练 11 组模块权重。例如，使用论文检测器只训练种子 0 的两个单池化消融：

```bash
python run.py --route from-detector --experiment ablation --select row2 row3 --seeds 0
```

如果要从图像重新评估论文发布的检测器和模块权重，可在第二条完整路线的命令末尾加 `--evaluate-only`。验证集用于选模和选阈值，最终测试集按冻结阈值逐图预测。

## 目录与结果

| 路径 | 内容 |
|---|---|
| `detector/` | 检测器源码、原生训练与选模脚本、两条路线的入口 |
| `adapters/` | B16 图像预处理、FP32 推理、P3 特征与候选框提取 |
| `methods/ours/`、`methods/external/` | 本文模块、对比方法、消融与优化器实现 |
| `configs/` | 各选项的模块和判定规则、三个种子的 Ours 配置 |
| `checkpoints/` | COCO 初始化权重、3 份检测器 EMA 和 33 份论文模块权重 |
| `evaluation/` | 逐图预测、固定误报统计和归档结果参照 |
| `outputs/` | 运行时生成的检查点、特征和结果，可用 `--output` 指定其他磁盘 |

空间特征对比方法会缓存 2,973 张训练图像和 636 张验证图像的 FP32 特征图。仅这些张量每个种子约占 13.9 GiB，输出盘还需容纳检测器检查点及模块训练状态。

每次运行结束会打印 `paper_metrics.csv` 的位置。`per_seed.csv` 保存各个种子的结果；`fixed_fp_mean.csv` 汇总与完整方法同一误报预算下的检出数；训练路线还保存参数量和纯训练时间。论文固定误报上限平均为 15.00，调阈值后的检测器平均检出 470.67 张事故图像，完整方法平均检出 504.00 张。仅核对发布文件和归档结果时，可执行 `python -B verify.py`。
