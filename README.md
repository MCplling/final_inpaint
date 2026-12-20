# 期末题目 2：基于 Context Encoder 的图像修补（Inpainting）

> 计算机视觉课程期末报告 · 题目 2（25 分）
> 在课程提供的 sample 代码架构上，参考论文代码实现
> *Context Encoders: Feature Learning by Inpainting*（CVPR 2016）的图像修补功能。

## 当前状态

当前默认使用课程规模 CE（64 通道、4000 单元瓶颈、25 轮）。每轮验证，使用 test.py --run full_course --checkpoint best --split test 复测验证最优权重。报告只采用 25 轮正式实验（8 组对照 + 40 轮续训检查）；改版前的 4/12 轮初筛仅作本地过程痕迹，不参与报告。复测现有权重和从头训练见 [实验步骤](EXPERIMENT_GUIDE.md)，原始框架核对、论文与当前代码差异见 [报告笔记](REPORT_GUIDE.md)。运行产物保存在本机 runs/，不随 Git 分发。

## 题目原文

> 使用课程提供的样例代码形式，阅读文献“Context Encoders: Feature Learning by Inpainting”，并参考该文献的代码（需要改写），在 sample 代码架构基础上实现“Context Encoders: Feature Learning by Inpainting”的图像修补功能。报告要求给出你的代码结构、设计思想和训练结果。自己查询 AI 了解图像修复算法的评价指标，并编写代码进行测试，报告给出代码设计及实现方法，以及性能指标计算方法及结果。

报告需要覆盖四项内容：代码结构、设计思想、训练结果、图像修复评价指标的计算方法及测试结果。

## 目录结构

沿用 train.py → configs/config_loader.py → MyDataset → Trainer.train_model()，test.py 负责评估。model/context_encoder.py 定义 CE、小波生成器和局部判别器。原 UNet、UNet2 和注意力示例仅保留作对照。以下文件来源表描述改写之前的初始版本。

## 文件来源

| 内容 | 来源 | 说明 |
|------|------|------|
| sample 代码（根目录） | `practise/8/实验8.rar` → `sample.rar` | 课程提供的原始 sample，逐字节原样拷贝；只是没有复制其中的 `__pycache__/` 与 `.idea/` |
| 参考代码 1 | `end/期末考试安排/down_use.rar` → `1---context_encoder_pytorch-master.zip` | [BoyuanJiang/context_encoder_pytorch](https://github.com/BoyuanJiang/context_encoder_pytorch)。生成器 `_netG`：5 层步长 2 卷积编码 → 4×4 卷积得到 1×1 瓶颈 → 5 层反卷积解码（输入 128×128，输出中心 64×64）；判别器 `_netlocalD` 作用于 64×64 区域；损失为 L2（MSE）与对抗损失（BCE）按 `--wtl2` 加权；`test.py` 调用 `psnr.py` 计算 PSNR。目录结构与课程数据集一致 |
| 参考代码 2 | `end/期末考试安排/down_use.rar` → `2---context-encoder-pytorch-master.zip` | [fbuchert/context-encoder-pytorch](https://github.com/fbuchert/context-encoder-pytorch)。按论文官方 Lua 实现改写，`ContextEncoder / ContextDecoder / ContextGenerator / ContextDiscriminator` 分层清晰，带 TensorBoard 记录与 `eval.py` 评估脚本 |
| 论文 PDF | `end/期末考试安排/1---.pdf` | CVPR 2016 原文（IEEE Xplore 版本） |

两份参考代码都是完整的独立项目，但写于 Python 2 和较旧的库版本，在当前环境里**原样运行都会报错，需要改写后才能运行**。
以下是在 conda 环境 `test_visual`（Python 3.13、torch 2.11、torchvision 0.26、Pillow 12.3）中实测的结果：

- **参考代码 1**：导入和网络的前向计算正常，但训练和测试脚本运行到下面这些语句时会报错。
  `train.py` 第 76、98 行和 `test.py` 第 52 行使用的 `transforms.Scale` 在新版 torchvision 中已被移除；
  `train.py` 第 153 行和 `test.py` 第 64 行用浮点数作为张量尺寸；
  `test.py` 第 79 行的 `dataiter.next()` 是 Python 2 的写法，第 83 行用浮点数做切片下标；
  `train.py` 第 236 行用 `[0]` 索引 0 维张量。
  具体的修改方法见 `REPORT_GUIDE.md` 的 A.6。`test_one.py` 另有 `Image.ANTIALIAS` 已被删除的问题。
  把 `dataset.rar` 解压到项目根目录，就满足它要求数据所在的目录布局。
  测试前还需要训练好的模型文件，压缩包里没有提供。
- **参考代码 2**：`main.py` 一启动就会导入没有安装的 `polyaxon_client`，需要先安装这个包，或者去掉这一行导入。
  它的默认数据配置与课程 Paris 不同，本项目未引入其数据加载器。

以上结论来自对代码中具体语句的逐项实测，没有实际跑完训练或测试。
题目要求的正是在 sample 代码架构上改写实现，参考代码只用于对照。

两份参考代码中自带的图片数据集（`paris_eval_gt/`、`val_corrupted/`）没有复制进来，
它们与课程数据集里的验证集完全相同，见下一节。

## 数据集（不提交到 Git）

课程提供的数据集在 `end/期末考试安排/dataset.rar`（Paris StreetView，约 279 MB）。
解压到项目根目录后结构如下：

```
dataset/
├── train/paris_train/                      # 3000 张训练图片（.jpg），均为 936×537 的原始尺寸，未裁剪
├── val/paris_eval/                         # 100 张验证图片（001_im.png ~ 100_im.png），227×227，即论文使用的 Paris 评测集
└── val_corrupted/paris_eval_corrupted/     # 100 张对应的缺失图片，227×227
```

以上信息是从 `dataset.rar` 中逐张核对得到的：

- 训练图片没有预先裁剪或缩放，训练前需要处理成固定大小。
- `val_corrupted` 里的图片是把验证原图中心 99×99 的区域（x、y 都在 64–162 之间）填成纯白色得到的，
  其余像素与原图完全相同。
- 参考代码 1 的 `test.py` 不读取 `val_corrupted`：它把验证原图缩放并裁剪成 128×128，
  再把中心 64×64 的区域填成数据集的平均颜色 (117, 104, 123) 作为网络的输入，
  然后对修补结果和原图的中心区域计算 PSNR。

`dataset/`、`data/` 与模型权重（`*.pth`）已在 `.gitignore` 中忽略，不会被提交。

## 环境依赖

训练测试使用 torch、torchvision、Pillow、numpy 和 configargparse。题目 2 只读课程 Paris StreetView 数据集，默认根目录为 dataset/。reference/ 仅供阅读。初始 sample 版本为 1714120，实测基于修改后的工作目录。
