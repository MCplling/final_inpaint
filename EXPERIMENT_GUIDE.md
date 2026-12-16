# 期末题目 2 · 实验步骤指导

## 0. 一句话主线

先复测 CE，再用同一批 Paris 图比较小波生成器，最后单独看 CIFAR-10 和损失消融。报告笔记见 [REPORT_GUIDE.md](REPORT_GUIDE.md)。以下为本机 PowerShell 命令，每个代码块都在项目根目录执行。

## 1. 阶段划分

### 环境与数据

~~~powershell
Set-Location 'C:\Users\86134\Desktop\skin\csvisual\end\final_inpaint'
$py = "$HOME\anaconda3\envs\test_visual\python.exe"
& $py -c "import torch, torchvision, configargparse, PIL; print(torch.__version__,torch.cuda.is_available())"
~~~

本机数据已备好。换目录时按需恢复。CIFAR-10 直接使用本地标准文件，torchvision 会检查完整性。

~~~powershell
if (!(Test-Path dataset)) { tar xf ..\期末考试安排\dataset.rar }
if (!(Test-Path data\cifar-10-batches-py)) {
    New-Item -ItemType Directory -Force data
    Copy-Item '..\..\practise\6\down_use\2---context-encoder-pytorch-master\context-encoder-pytorch-master\data\cifar-10-batches-py' -Destination data -Recurse
}
~~~

### 先看已有结果

正式对照的统一预算为 25 轮，沿用课程参考 train.py 的 niter。旧版 4 轮用于初筛，12 轮用于探索，旧权重仍可评估。完整 CE 的生成器有 71,124,544 个参数。以下命令均在上面设置好 $py 的 PowerShell 窗口执行。

~~~powershell
& $py test.py --run full_course --checkpoint best --split test
& $py test.py --run full_paper --checkpoint best --split test
& $py test.py --run no_overlap25 --checkpoint best --split test
& $py test.py --run small_hole64 --checkpoint best --split test
& $py test.py --run wave_hole64 --checkpoint best --split test
& $py test.py --run no_overlap40 --checkpoint best --split test
~~~

默认 --checkpoint last 是末轮。best 是逐轮验证集平均 PSNR 最高的生成器，未指定 --split 时读取 val。旧 ce5、wave5、cifar2 等只支持 last。测试时结构与数据集由权重自动恢复。--limit 仅影响本次命令，正式结果不加此参数。

### 从零训练，使用新名称避免覆盖

每条训练命令单独运行。手动复现实验时课程版和论文策略版优先。默认 --epochs 25 --batch_size 64 --seed 42。每轮 2800 个样本即 44 次更新，末批 48 张。

~~~powershell
& $py train.py --run my_course --profile course
& $py train.py --run my_paper --profile paper
& $py train.py --run my_small --profile course --nef 32 --ngf 32 --nBottleneck 256
& $py train.py --run my_wave --profile course --model wave
& $py train.py --run my_cifar --profile course --dataset cifar
& $py train.py --run my_mse --profile course --adv 0
& $py train.py --run my_no_overlap --profile course --overlap 0
& $py train.py --run my_small64 --overlap 0 --nef 32 --ngf 32 --nBottleneck 256
& $py train.py --run my_wave64 --overlap 0 --model wave
~~~

|本机运行名|对应新运行|要回答的问题|
|---|---|---|
|full_course|my_course|课程规模 CE 在统一验证条件下表现怎样？|
|full_paper|my_paper|联合改变学习率比例、对抗权重和重叠带有何影响？|
|small25|my_small|缩小生成器后有何变化？D 保留 64 通道以控制变量。|
|wave25|my_wave|改用小波生成器的结果怎样？|
|cifar25|my_cifar|相同训练预算换数据集后有何现象？|
|mse25|my_mse|保留加权重建、去掉对抗项怎样？|
|no_overlap25|my_no_overlap|训练也遮满 64，去掉已知边缘监督，结果怎样？|
|small_hole64|my_small64|训练、测试都遮 64 时，缩小 CE 影响多大？|
|wave_hole64|my_wave64|训练、测试都遮 64 时，换小波网络影响多大？|

### 参数与续训

- course 为默认预设。nef、ngf、ndf 均为 64，nBottleneck 为 4000。G 和 D 的学习率均为 0.0002，adv=0.002，overlap=4，overlap_weight=10。paper 改为 0.0002 / 0.00002、0.001、7、10。plain 使用同学习率、adv=0.001、overlap=0。
- 若要单独改变一项，显式写 --lr_g、--lr_d、--adv、--overlap 或 --overlap_weight。只给 --lr 时它提供 G 的学习率，D 按预设比例推导。--nef、--ngf 和 --nBottleneck 仅用于 CE。完整参数说明见报告指导附 B。
- 首次训练后保留整个运行目录。续训用已完成的轮数作为 --start_epoch，--epochs 指目标总数。保持其余训练设置一致。下例假定 my_no_overlap 恰好跑到 25，复制整个目录以留存旧结果。每次使用不同的新目录名。

~~~powershell
if (Test-Path runs/my_no_overlap40) { throw '目标已存在' }
Copy-Item runs/my_no_overlap runs/my_no_overlap40 -Recurse
& $py train.py --run my_no_overlap40 --profile course --overlap 0 --start_epoch 25 --epochs 40
& $py test.py --run my_no_overlap40 --checkpoint best --split val
~~~

### 如何决定轮数并测试

1. 打开 train.csv，对照 MSE、weighted_MSE 和 val_PSNR。4 轮仅 176 次更新，旧版 batch 16 时四轮有 700 次更新，不能仅按轮次横比。
2. 主对照固定 25 轮。若最后五轮验证 PSNR 仍有明显新高，可另外续训到 40 轮。若训练误差继续下降而验证集数轮停滞，优先检查掩码设置和过拟合，保留最优轮。25 轮是实验预算，不能保证收敛。
3. 用 val 选定方案，再跑留出测试。以下循环只处理已经训练好的新目录。不同测试会写出不同文件，相同命令重复运行会刷新同名输出。

~~~powershell
foreach ($name in 'my_course','my_paper','my_small','my_wave','my_cifar','my_mse','my_no_overlap','my_small64','my_wave64') {
    if (Test-Path "runs/$name/best.pth") {
        & $py test.py --run $name --checkpoint best --split test
    }
}
~~~

### 六组有重叠带的实验怎样复核

统一表用 --checkpoint best，按 64×64 验证集 PSNR 选模。若要报告每组训练满 25 轮且洞宽与训练一致的结果，使用下列循环。先确认 train.csv 末行是第 25 轮，若已续训请改用保存的 25 轮目录。--matched 只改变评估时的遮挡和计分范围，不改变选模依据。

~~~powershell
foreach ($name in 'full_course','full_paper','small25','wave25','mse25','cifar25') {
    & $py test.py --run $name --checkpoint last --split val --matched
    & $py test.py --run $name --checkpoint last --split test --matched
}
~~~

同一组内检查“换权重”和“换洞宽”时，分别固定另一个因素。例如课程版如下。

~~~powershell
& $py test.py --run full_course --checkpoint best --split val --matched
& $py test.py --run full_course --checkpoint best --split test --matched
& $py test.py --run full_course --checkpoint last --split test
~~~

末轮匹配评估输出为 val_e25_n200_hole56.csv 和 test_e25_n100_hole56.csv，论文策略版结尾为 hole50。原 best 文件保留。runs/overlap_check25.csv 是本次核对生成的静态汇总，重新测试后以各运行目录的新 CSV 为准。报告指导 8.1 分列各组结果。

## 2. 实验记录

本机 no_overlap40 是 no_overlap25 的独立续训副本。对照图见 runs/curves25.png。本机 25 轮和 40 轮全遮挡 CE 验证最优轮分别是 25 和 39，测试 PSNR 分别为 18.303 和 18.270 dB。主表仍采用统一 25 轮预算。正式结果见 [报告指导第 8 节](REPORT_GUIDE.md)。原版 4 和 12 轮记录也移至该节，单独保留。

## 3. 对比实验

建议固定样本编号，将课程基线和其他组逐行配对。记录 PSNR、SSIM、MAE、MSE、BorderMAE，另看接缝和结构延续。相同数值不代表人眼看起来一样清晰。测试集此前已做过探索，属于课程内部对照，不能宣称独立外部盲测。

## 4. 需要保存的材料

- runs/运行名/train.csv 每轮记录训练误差、验证 PSNR、峰值显存和时间。best.pth 仅保存最优生成器和配置，last.pth 含双网络和优化器，用于续训。完整 CE 每组约需 1.2 GB，保存末轮期间另需约 0.9 GB 临时空间。
- best_test_e轮次_n100.csv 最后一行是逐图均值，PNG 前六张从左到右为遮挡、修补、原图。附加诊断文件带 _hole56 或 _hole50。runs/paris_curves.png 对应旧实验。
- 本机保留数据和权重，提交代码排除 dataset、data、runs、缓存和无关参考资料，控制在 50M 内。正式报告按课程要求自行撰写。
