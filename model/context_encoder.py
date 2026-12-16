import torch
from torch import nn


def down(cin, cout, first=False):
    layers = [nn.Conv2d(cin, cout, 4, 2, 1, bias=False)]
    if not first:
        layers.append(nn.BatchNorm2d(cout))
    return nn.Sequential(*layers, nn.LeakyReLU(0.2, inplace=True))


def up(cin, cout, start=False):
    # 仅 CE 的第一层从 1×1 展开到 4×4，其余逐级放大两倍
    return nn.Sequential(nn.ConvTranspose2d(cin, cout, 4, 1 if start else 2,
                                           0 if start else 1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(True))


class ContextEncoder(nn.Module):
    def __init__(self, c=64, g=64, b=4000, legacy=False):
        super().__init__()
        # 课程 _netG：4×4 汇集空间信息。旧版末层带偏置，仅加载旧权重时保留。
        self.main = nn.Sequential(
            down(3, c, True), down(c, c), down(c, 2*c), down(2*c, 4*c), down(4*c, 8*c),
            nn.Conv2d(8*c, b, 4, bias=False), nn.BatchNorm2d(b), nn.LeakyReLU(0.2),
            up(b, 8*g, True), up(8*g, 4*g), up(4*g, 2*g), up(2*g, g),
            nn.ConvTranspose2d(g, 3, 4, 2, 1, bias=legacy), nn.Tanh())

    def forward(self, x):
        return self.main(x)


class LocalD(nn.Module):
    def __init__(self, c=64):
        super().__init__()
        # 64×64 局部块 → 单个 logit。Sigmoid 交给 BCEWithLogitsLoss。
        self.main = nn.Sequential(down(3, c, True), down(c, 2*c), down(2*c, 4*c),
                                  down(4*c, 8*c), nn.Conv2d(8*c, 1, 4, bias=False))

    def forward(self, x):
        return self.main(x).flatten(1)


class WaveBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        # 正交 Haar 四个滤波器，每个通道独立分解为低频和三个方向细节。
        filters = torch.tensor([[1,1,1,1], [1,-1,1,-1], [1,1,-1,-1], [1,-1,-1,1]]) / 2
        self.register_buffer('haar', filters.reshape(4, 1, 2, 2).repeat(c, 1, 1, 1))
        self.mix = nn.Sequential(nn.Conv2d(4*c, c, 1), nn.GELU(),
                                 nn.Conv2d(c, c, 5, padding=2, groups=c),
                                 nn.Conv2d(c, 4*c, 1), nn.BatchNorm2d(4*c))

    def forward(self, x):
        # 16×16 → 8×8，在子带间混合信息，再用同一组正交基重建残差
        bands = nn.functional.conv2d(x, self.haar, stride=2, groups=x.size(1))
        return x + nn.functional.conv_transpose2d(self.mix(bands), self.haar,
                                                   stride=2, groups=x.size(1))


class WaveGenerator(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        # WavePaint 启发的轻量分支，保留空间网格，再裁出与 CE 一致的中心预测。
        self.main = nn.Sequential(down(3, c, True), down(c, c), down(c, 2*c),
                                  WaveBlock(2*c), WaveBlock(2*c), WaveBlock(2*c),
                                  up(2*c, c), up(c, c), nn.ConvTranspose2d(c, 3, 4, 2, 1),
                                  nn.Tanh())

    def forward(self, x):
        return self.main(x)[:, :, 32:96, 32:96]


def generator(config):
    if config['model'] == 'wave':
        return WaveGenerator()
    if 'nef' not in config:
        return ContextEncoder(32, 32, 256, legacy=True)
    return ContextEncoder(config['nef'], config['ngf'], config['nBottleneck'])
