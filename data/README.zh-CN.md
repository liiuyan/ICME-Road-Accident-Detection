# 数据与实验文件

[English](README.md) | **简体中文** · [复现入口](../README.zh-CN.md#下载完整仓库)

克隆仓库后，在根目录运行 `git lfs pull`。8 个模型共用本目录中的一份图像和原始标注，各模型专用标注、划分顺序和预处理模块输入位于本目录的相应子目录。

| 位置 | 内容 |
|---|---|
| `difficult_v2/` | 训练 2,973 张、验证 636 张、内部测试 636 张图像及相应标注 |
| `final_test/` | 论文独立最终测试集，1,567 张图像，其中 600 张含事故 |
| [DATA_MANIFEST.json](DATA_MANIFEST.json) 和 [label_identity.csv](label_identity.csv) | 划分、图像身份、图像与标注指纹 |
| `../<模型>/checkpoints/` | 初始化权重、论文选定的事故检测器、外接模块及对应阈值 |
| `../<模型>/evaluation/reference/` | 归档逐图预测、论文结果及模型专用参考输入 |
| `../<模型>/environment/` | 环境版本、安装依赖及文件校验清单，YOLO11s 与 YOLO12s 还含配套 wheel |

以 YOLO11s 为例，在仓库根目录依次执行 `cd YOLO11s` 和 `python3 -B verify.py`，即可核对该模型文件及归档数值。随后按 [YOLO11s 环境和训练说明](../YOLO11s/README.zh-CN.md)选择复现路线。各类资产的许可适用范围见[仓库许可说明](../README.zh-CN.md#许可)。

预处理文件用于核对图像、原生候选和特征身份。两条训练路线均使用本次检测器提取的整图特征。验证集用于选模，内部测试集独立保留，论文指标仅在 `final_test` 上计算。

## 数据来源与署名

训练集、验证集和内部测试集取自 CADP（Shah 等，2018）、BDD100K（Yu 等，2020）、DAWN（Kenk 和 Hassaballah，2020）及另行获授权的事故图片。最终测试集从 ACCIDENT（Picek 等，2026）和 Nexar Dashcam Collision Prediction Dataset（Moura 等，2025）中每个入选视频提取一帧。项目组按统一的单类事故标准筛选并标注图像。请保留原数据来源署名，遵守各来源的使用条款。仓库中的 MIT 许可证仅适用于作者原创的代码和文档。
