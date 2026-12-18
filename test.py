import csv
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
import configs.config_loader as cfg_loader
from dataset import MyDataset
from model.context_encoder import generator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def metrics(pred, target):
    # 输入为 [0,1] 的 RGB 缺失块。每张图独立计算，末批同权。
    error = pred - target
    mae = error.abs().mean((1, 2, 3))
    mse = error.square().mean((1, 2, 3))
    psnr = -10 * mse.log10()  # 完全一致时为 +inf
    # SSIM：11×11 高斯有效窗口，逐通道总体方差、协方差。
    t = torch.arange(-5, 6, device=pred.device, dtype=pred.dtype)
    g = torch.softmax(-t.square() / (2 * 1.5**2), dim=0)
    kernel = torch.outer(g, g).expand(3, 1, 11, 11).contiguous()
    moments = torch.cat([pred, target, pred.square(), target.square(), pred*target])
    x, y, xx, yy, xy = torch.nn.functional.conv2d(moments, kernel, groups=3).chunk(5)
    luminance = (2*x*y + .01**2) / (x*x + y*y + .01**2)
    structure = (2*(xy-x*y) + .03**2) / (xx-x*x + yy-y*y + .03**2)
    ssim = (luminance * structure).mean((1, 2, 3))
    # 自定义边缘误差：洞内四周 4 像素环，角点只计算一次。
    rim = torch.ones_like(error[0, 0], dtype=torch.bool)
    rim[4:-4, 4:-4] = False
    border = error.abs()[:, :, rim].mean((1, 2))
    return torch.stack((mae, mse, psnr, ssim, border), dim=1)


def test(images, gts, outputs, path, margin=0):
    # 每行依次为遮挡输入、仅替换缺失块的结果、原图
    repaired = images.clone()
    repaired[:, :, 32+margin:96-margin, 32+margin:96-margin] = outputs
    grid = torch.stack((images, repaired, gts), dim=1).flatten(0, 1)
    save_image((grid+1)/2, path, nrow=3)


@torch.no_grad()
def eval():
    args = cfg_loader.get_config()
    path = Path('runs') / args.run
    state = torch.load(path/f'{args.checkpoint}.pth', map_location='cpu', weights_only=True)
    if state['args'].get('dataset', 'paris') != 'paris':
        raise ValueError('Choose a Paris StreetView checkpoint for evaluation.')
    args.root = args.root or state['args']['root']
    model = generator(state['args'])
    model.load_state_dict(state['G'])
    model.to(device).eval()
    test_dataset = MyDataset(args, args.split)
    # 附加诊断保持训练洞宽，保留已知像素，只给真正缺失的区域打分。
    m = state['args'].get('overlap', 0) if args.matched else 0
    if 64-2*m < 11:
        raise ValueError('Matched hole too small for 11x11 SSIM')
    test_dataset.margin = m
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    prefix = ('best_' if args.checkpoint == 'best' else '') + f"{args.split}_e{state['epoch']}_n{len(test_dataset)}"
    if args.matched:
        prefix += f'_hole{64-2*m}'
    scores = []
    for images, gts in test_loader:
        images, gts = images.to(device), gts.to(device)
        outputs = model(images)[:, :, m:64-m, m:64-m]
        if not scores:
            test(images[:6], gts[:6], outputs[:6], path/f'{prefix}.png', m)
        target = gts[:, :, 32+m:96-m, 32+m:96-m]
        scores.append(metrics((outputs.double()+1)/2, (target.double()+1)/2).cpu())
    scores = torch.cat(scores)
    names = ['MAE', 'MSE', 'PSNR', 'SSIM', 'BorderMAE']
    with (path/f'{prefix}.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['image', *names])
        for key, row in zip(test_dataset.img_list, scores.tolist()):
            writer.writerow([str(key), *row])
        writer.writerow(['mean', *scores.mean(0).tolist()])
    print(args.run, 'paris', prefix, sum(p.numel() for p in model.parameters()),
          dict(zip(names, scores.mean(0).tolist())))


if __name__ == '__main__':
    eval()
