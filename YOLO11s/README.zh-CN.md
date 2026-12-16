# YOLO11s 道路交通事故图像判别复现

[English](README.md) | **简体中文**

本目录可复现论文主对比表和消融表中的 **YOLO11s 列**、固定误报上限表中的 **YOLO11s 行**，以及图 3 的两个样本。事故检测器为 Ultralytics YOLO11s，输入是单幅道路图像。外接模块复用同一次前向的 `model.4` 特征。训练、验证、内部测试、论文最终测试分别有 2,973、636、636、1,567 张图像。最终测试集含 600 张事故图像。

Ours 对每张图像计算双池化特征。没有候选框时，M0 为阴性，M1 仍参与训练、验证选模和推理。`row1` 单独报告 M1，`row2`、`row3` 分别将仅 GAP、仅 GMP 的判定与 M0 取或，`row4` 与 `ours` 共用权重、阈值及 M0 或 M1 的结果。归档只用于核对，运行结果保留现场预测。切换版本请指定新的 `--output` 目录。

图 3 种子 0 的两个 M1 分数按三位小数显示为 0.394 和 0.002。单池化补训时，重建输入的检测器分数与原实验有微小差异，最大绝对差约 1.46 × 10⁻⁶。种子 1 有一张训练图像 `daytime_undefined_000285.jpg` 的候选数为 7 与 6。两批记录的候选有无和 M0 判定一致。

## 运行两条路线

以下命令在 Linux 的 `YOLO11s/` 目录中运行。训练和评估默认使用同级的 `../data/` 共享数据。原实验使用 Python 3.12.3、PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128、Ultralytics 8.4.22 和 RTX 4090。先在独立环境安装依赖。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-deps environment/wheels/ultralytics-8.4.22-py3-none-any.whl
python -m pip install --no-deps -r environment/requirements.txt
python environment/check.py
python verify.py
```

**路线一，从训练事故检测器开始。** 每个种子从随包的官方 COCO 初始化权重开始训练 100 轮。用 636 张验证图像对 100 个候选检查点选权重和整图阈值。该种子的全部方法随后共用本次选出的冻结检测器。

```bash
python run.py --route full --experiment all --seeds 0 1 2
```

**路线二，使用论文的三个事故检测器。** 先核验每个种子的已选权重及阈值，运行仅检测器基线，然后训练所选外接方法并测试。

```bash
python run.py --route from-detector --experiment all --seeds 0 1 2
```

若仅想从图像重新评估原实验已训练好的检测器和外接头，在第二条命令末尾加 `--evaluate-only`。若想先查看执行清单，加 `--plan`。这两项都不会启动训练。`verify.py` 仅使用 Python 标准库，从已保存的逐图预测复算论文数字，并逐文件核验项目文件及共享数据。

在无卡机器上可以运行 `python3 -B verify.py` 核验归档。两条路线的训练和图像推理均使用 Linux 与 CUDA。

使用 `--evaluate-only` 时，程序先在 636 张验证图像上按原规则核对发布的检测器和本文模块，再评估 1,567 张最终测试图像。每个种子的 `val_replay.json` 和 `final_test_replay.json` 记录核对结果。分数差超过原脚本的绝对与相对容差，或检测器候选状态、模块资格、基线、模块、联合判定有差异时，评估中止。

YOLO11s 还会把所选外部方法和单池化消融的验证集预测与对应权重在训练阶段保存的逐图记录核对。重新训练时使用本次训练记录，结果见 `val_heads_replay.json`。

每个种子的 `paper_comparison.csv` 给出所选各项与论文逐图判定的差异数和 F1 差值。两条训练路线始终使用本次验证选出的模块阈值，完整路线也使用本次验证选出的检测器阈值。

## 选择实验

主对比用 `--experiment comparison`，消融用 `--experiment ablation`。两组均可用 `--select` 选一项或多项，省略时运行整组。以下名称就是命令可接受的选项。

| 主对比选项 | 方法 | 输入和最终判定 | 论文 YOLO11s 三种子平均 F1 |
|---|---|---|---:|
| `ours` | 本文方法 | 双池化用于所有图像，M0 与 M1 取或 | 92.45% |
| `dsmil` | DSMIL | 空间特征，独立判定 | 81.35% |
| `bcnn` | B-CNN | 空间特征，独立判定 | 80.17% |
| `csra` | CSRA | 空间特征，独立判定 | 83.53% |
| `wildcat` | WILDCAT | 空间特征，独立判定 | 85.67% |
| `ml_decoder` | ML-Decoder | 空间特征，独立判定 | 93.78% |
| `aim` | AIM | 空间特征，独立判定 | 92.95% |
| `swl_iou` | SWL-IoU | 候选框集合，训练时用训练集真实框构造 IoU 监督，独立判定 | 83.35% |
| `deep_sets` | Deep Sets | 候选框集合，独立判定 | 86.68% |

| 消融选项 | 对应论文行 | 训练和使用的权重 | 论文 YOLO11s 三种子平均 F1 |
|---|---|---|---:|
| `row1` | 双池化，仅用模块判定 | 使用完整头的权重和阈值，只取模块判定 | 90.44% |
| `row2` | 仅平均池化，与检测器取或 | 将平均池化向量复制拼接，独立训练 | 91.23% |
| `row3` | 仅最大池化，与检测器取或 | 将最大池化向量复制拼接，独立训练 | 92.21% |
| `row4` | 双池化，与检测器取或 | 与 `ours` 共用同一次训练、权重、阈值和预测 | 92.45% |

13 个选项对应 11 套实际需要训练的外接权重。仅检测器基线单列，用 `--experiment baseline`。只选 `row1` 或 `row4` 时，程序会自动准备完整头。

```bash
python run.py --route from-detector --experiment comparison --select ours csra --seeds 0
python run.py --route from-detector --experiment ablation --select row1 row2 row3 row4 --seeds 0 1 2
python run.py --route from-detector --experiment baseline --seeds 0 1 2
```

## 输入和代码位置

| 目录 | 内容 |
|---|---|
| `detector/` | 原始训练、验证选模、核验记录、Ultralytics 8.4.22 完整包源码与运行资源。运行时加载随包安装的官方 wheel |
| `adapters/` | 从同一次原生预测读取整图中间特征与保留候选框，生成池化、空间头和候选集合头所需输入 |
| `methods/ours/g3.py` | 本文双池化和带可学习尺度的分类头。最终逻辑或在 `evaluation/predict.py` 中执行 |
| `methods/external/` | 对比方法构造、训练、单池化消融、外部作者实现。复用的历史头和优化器在 `methods/ours/cvpr_exp/` |
| `configs/` | 检测器配置、9 个主对比选项、4 个消融选项，以及三个种子的训练参数 |
| `../data/` | 所有模型共用的图像、框标注及校验清单。`difficult_v2/` 包含开发集，`final_test/` 包含论文最终测试集。可用 `--data-root` 指向同样包含这两个子目录的另一份同指纹数据 |
| `checkpoints/` | 初始化及 AMP 自检权重、三个事故检测器，以及每个种子的 11 个已选外接头和对应阈值 |
| `evaluation/` | 最终测试、固定误报上限分析、图 3 两个样本的归因可视化、原实验逐图预测和汇总 |
| `environment/` | 依赖、原环境版本、关键官方源码指纹和文件校验清单 |

原训练脚本需要的 `FORMAL_START_GATES.json` 和 `DATA_VERIFIED.json` 保存在 `detector/verification/`。完整路线在本次输出目录生成数据路径及训练工作区。原始 COCO 权重 `yolo11s.pt` 的 SHA-256 为 `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`。混合精度自检使用的 `yolo26n.pt` 已随包保存，其 SHA-256 为 `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`。[官方 v8.4.0 发布文件](https://github.com/ultralytics/assets/releases/expanded_assets/v8.4.0)

Ultralytics 8.4.22 的官方 wheel 已放在 `environment/wheels/`。其 299 个包内文件均与 `detector/vendor/ultralytics/` 逐字节核对，其中包括混合精度自检读取的测试图像。[PyPI 官方发行文件](https://pypi.org/project/ultralytics/8.4.22/#files)

## 读取结果

每次执行结束会打印 `paper_metrics.csv` 的路径。默认输出到 `outputs/<路线>/<设备>/reports/<权重来源>/<实验>/<种子组合>/`。其中 `per_seed.csv` 是每个种子的混淆矩阵和指标，`paper_metrics.csv` 是所选种子的均值和样本标准差。只有选择 `0 1 2` 时才与论文三种子汇总口径一致。

- `seed*/predictions/` 保存正式测试的逐图标签、分数、阈值和判定。仅检测器的论文平均 F1 为 **77.74%**，完整方法为 **92.45%**。
- 完整方法的 `fixed_fp_per_seed.csv` 和 `fixed_fp_mean.csv` 对应固定误报上限实验。表中 YOLO11s 的平均误报上限为 28.33，检测器平均检出 432.67 张事故图像，完整方法平均检出 540.33 张，多检出 107.67 张。该分析在训练完成后用测试标签计算，所得阈值仅用于这一项分析。
- 训练产生的 `resources_per_seed.csv`、`resources_mean.csv` 记录参数和纯训练时间。后者按所选种子求平均，时间受硬件影响。论文主表的“平均纯训练时间”是跨八基座指标，本目录提供 YOLO11s 分项。
- `--experiment all` 包含种子 0 时，`seed0/figures/figure3.png` 和旁边的 JSON 展示同一对真实样本的原图、检测框、梯度归因、阈值与判定，使用本次路线的检测器和本文模块重新计算。
- `evaluation/reference/` 保存论文原实验的逐图预测、主对比和消融的汇总、训练资源记录，以及图 3 原图 `figure3_paper.png`，可与本次生成的结果对照。发布权重评估与重新训练使用各自的报告目录。

完整路线会保存每个种子的 100 个候选检测器。空间特征分类头另需约 15.5 GiB/种子的开发集特征空间。可用 `--output` 指定容量足够的磁盘。权重和特征按路线、设备和种子隔离，重复选择方法会复用相同输入下已完成的训练。中断后重新执行原命令，外接头从最近完整轮次继续；检测器若中断，保留原尝试并从新尝试重新训练。
