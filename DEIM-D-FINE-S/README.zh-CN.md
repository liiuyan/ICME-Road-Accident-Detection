# DEIM-D-FINE-S

[English](README.md) | **简体中文**

本目录对应论文表 1、表 2 和表 3 的 DEIM-D-FINE-S 列。三个种子分别为 0、1、2。事故检测器从官方 COCO 权重初始化，在 2,973 张训练图像上训练。每轮使用 636 张验证图像选择 EMA 权重和图像级阈值。冻结检测器后训练外接模块，最终测试使用 1,567 张独立图像。

Ours 对每张图像计算双池化特征。没有候选框时，M0 为阴性，M1 仍参与训练、验证选模和推理。`row1` 单独报告 M1，`row2`、`row3` 分别将仅 GAP、仅 GMP 的判定与 M0 取或，`row4` 与 `ours` 共用权重、阈值及 M0 或 M1 的结果。归档只用于核对，运行结果保留现场预测。切换版本请指定新的 `--output` 目录。

## 环境与数据

原实验使用单卡 Linux、Python 3.11.9、PyTorch 2.5.1+cu124 和 torchvision 0.20.1+cu124。在仓库根目录取回 Git LFS 文件，再进入模型目录安装依赖。完整版本见 [原实验环境](environment/original-linux.txt)。

```bash
git lfs pull
cd DEIM-D-FINE-S
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r environment/requirements.txt
```

图像和原始标签在仓库顶层共享。DEIM 使用的 COCO 标注、图像编号和划分清单保存在 [data/deim](../data/deim/)。可用 `python -B verify.py` 核对发布文件及归档结果。

## 两条复现路线

**从训练检测器开始。** 从官方 `deim_dfine_hgnetv2_s_coco_120e.pth` 初始化，按原配置连续训练 132 轮。程序使用本次验证集选出的检测器和阈值，随后训练外接模块并测试。原训练器负责保存检查点。若训练实际中断，在相同输出目录重新运行原命令，可从本次训练已保存的完整恢复状态 `resume_complete.pth` 继续。

```bash
python run.py --route full --experiment all --seeds 0 1 2
```

**使用论文的检测器权重。** 按种子加载发布的事故检测器及其验证阈值，训练同种子的外接模块，再做最终测试。

```bash
python run.py --route from-detector --experiment all --seeds 0 1 2
```

两条路线都会输出检测器基线、所选方案的逐图预测和 F1。运行全部选项时，还会生成固定误报上限的检出数比较。若检测器和外接模块都使用已发布权重，可在第二条命令末尾加 `--evaluate-only`。

## 选择实验

| 实验组 | `--select` 取值 | 论文中的判定方式 |
|---|---|---|
| `comparison` | `ours` | 平均和最大池化，模块判定与检测器取或 |
| `comparison` | `dsmil`、`bcnn`、`csra`、`wildcat`、`ml_decoder`、`aim` | 各方法读取编码器第一张输出特征图，使用各自的图像级分数和验证阈值 |
| `comparison` | `swl_iou`、`deep_sets` | 使用原检测器筛选后的候选框集合 |
| `ablation` | `row1` | 双池化，仅用模块判定 |
| `ablation` | `row2` | 平均池化，与检测器取或 |
| `ablation` | `row3` | 最大池化，与检测器取或 |
| `ablation` | `row4` | 双池化，与检测器取或 |

9 个主对比选项和 4 个消融选项对应每个种子 11 套外接权重。`ours`、`row1` 和 `row4` 使用同一套模块权重和阈值。只运行检测器基线时使用 `--experiment baseline`。以下示例分别选择一个对比方法和两行消融。

```bash
python run.py --route from-detector --experiment comparison --select aim --seeds 0
python run.py --route from-detector --experiment ablation --select row2 row3 --seeds 0 1 2
```

## 代码与结果

- [检测器](detector/) 包含论文实验使用的 DEIM 训练器与图像级 EMA 选择逻辑。上游源码提交为 `09d35d53d39ee3145a1e61e3a989b28b9468d1dd`。三个种子的训练配置在 [configs/detector](configs/detector/)。
- [检测器接入](adapters/) 保留原生 FP32 前向、批大小 64、300 个候选查询以及事故类别和 0.001 分数筛选条件。编码器首张特征图为 256 × 80 × 80，本文模块使用原实验的 CPU 双池化。
- [本文模块](methods/ours/) 包含 Ours 模型、训练与验证阈值选择。[对比方法](methods/external/) 包含 8 种外部方法的接入、优化配置和第三方来源。
- [权重](checkpoints/) 包含 1 份官方初始化、3 份已选检测器和 33 份已选外接权重。每个种子的选择记录保存了对应阈值和权重校验值。
- [归档结果](evaluation/reference/) 包含论文逐图预测、三个种子的参数量与纯训练时间、原生候选的校验值和池化参考值。主表三种子平均 F1 为检测器 81.67%、本文方法 92.03%。消融四行依次为 88.23%、90.65%、92.17%、92.03%。在平均误报上限 26.00 下，检测器降阈值最多检出 514.67 张，本文联合判定检出 534.33 张。

默认输出位于 `outputs/`，可用 `--output` 指定目录。六种空间特征方法的训练和验证网格约占 22 GiB/种子。`paper_metrics.csv` 汇总所选种子的 F1、精确率和召回率。`fixed_fp_mean.csv` 汇总固定误报上限下的检出数。各个种子的 `paper_comparison.csv` 给出本次 F1 与论文结果的差值及逐图判定差异数。重新训练的模块始终使用本次验证集选出的阈值。
