# AGENTS.md

本文件供 Codex 等 AI 编码代理阅读。项目概况见 `README.md`。

## 任务

计算机视觉课程期末报告题目 2（25 分）。题目原文：

> 使用课程提供的样例代码形式，阅读文献“Context Encoders: Feature Learning by Inpainting”，并参考该文献的代码（需要改写），在 sample 代码架构基础上实现“Context Encoders: Feature Learning by Inpainting”的图像修补功能。报告要求给出你的代码结构、设计思想和训练结果。自己查询 AI 了解图像修复算法的评价指标，并编写代码进行测试，报告给出代码设计及实现方法，以及性能指标计算方法及结果。

报告需要覆盖：① 代码结构；② 设计思想；③ 训练结果；④ 图像修复评价指标的计算方法及测试结果。

## 仓库约定

- 仓库根目录就是课程提供的 sample 代码（一个 UNet 语义分割示例），**实现必须在这一架构上改写完成**，保持它的代码组织形式：入口为 `train.py` / `test.py`，参数在 `configs/config_loader.py`，网络结构与训练逻辑在 `model/`，数据读取在 `dataset.py`。
- `reference/` 下是论文 PDF 和两份论文参考代码，**只读，不要修改**，只供参考改写。两份参考代码写于 Python 2 和较旧的库版本，在当前环境里原样运行都会报错，需要改写后才能运行；报错的具体位置见 `README.md` 的“文件来源”一节和 `REPORT_GUIDE.md` 的 A.6。
- 数据集位于项目根目录的 `dataset/`（Paris StreetView，需从课程提供的 `dataset.rar` 解压得到），**不要提交数据集和模型权重**（`dataset/`、`data/`、`*.pth` 已在 `.gitignore` 中忽略）。
- `test.py` 需要能在验证集上计算并输出图像修复的评价指标（例如 PSNR、SSIM、L1 / L2 误差），供报告引用。
