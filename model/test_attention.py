import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskAttentionBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, mask=None):
        # mask: [B,1,H,W], 0表示背景，1表示前景
        attn = self.conv(x)  # 生成注意力图
        attn = self.sigmoid(attn)
        if mask is not None:
            attn = attn * mask  # 用mask约束注意力范围
        return x * attn  # 加权输出


class UNetWithMaskAttention(nn.Module):
    def __init__(self, in_ch=3, out_ch=1):
        super().__init__()
        # 编码器（简化版）
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU()
        )
        self.pool = nn.MaxPool2d(2)

        # 注意力模块
        self.attn = MaskAttentionBlock(64)

        # 解码器（简化版）
        self.up = nn.Upsample(scale_factor=2, mode='bilinear')
        self.dec1 = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, out_ch, 1)
        )

    def forward(self, x, mask=None):
        # 编码
        x1 = self.enc1(x)
        x1 = self.pool(x1)

        # 注意力
        x1 = self.attn(x1, mask)

        # 解码
        x1 = self.up(x1)
        return self.dec1(x1)

# 测试入口
if __name__ == "__main__":
    # 初始化模型
    model = UNetWithMaskAttention(in_ch=3, out_ch=1)
    model.eval()  # 推理模式

    # 1. 构造测试输入（BCHW格式）
    batch_size = 2
    height, width = 256, 256
    input_tensor = torch.randn(batch_size, 3, height, width)  # 随机生成3通道图像

    # 2. 构造掩码（可选，1表示前景区域）
    mask = torch.zeros(batch_size, 1, height // 2, width // 2)  # 掩码尺寸需与注意力模块输入匹配
    mask[:, :, 64:128, 64:128] = 1  # 中心区域设为前景

    # 3. 前向传播
    with torch.no_grad():  # 关闭梯度计算
        output = model(input_tensor, mask)

    # 4. 输出结果分析
    print(f"输入尺寸: {input_tensor.shape}")
    print(f"掩码尺寸: {mask.shape if mask is not None else 'None'}")
    print(f"输出尺寸: {output.shape}")
