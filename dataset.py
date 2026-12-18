from pathlib import Path
import random
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms


class MyDataset(Dataset):
    def __init__(self, args, split):
        # 训练可保留已知重叠带，验证和测试统一遮满 64，防止已知像素抬高指标。
        self.margin = args.overlap if split == "train" else 0
        self.transform = transforms.Compose([transforms.Resize(128), transforms.CenterCrop(128),
                                             transforms.ToTensor(), transforms.Normalize([.5]*3, [.5]*3)])
        root = Path(args.root or './dataset')
        if split == 'test':
            self.img_list = sorted(root.glob('val/paris_eval/*.png'))
        else:
            # 固定划分训练图，课程提供的 100 张验证原图留作最终测试。
            self.img_list = sorted(root.glob('train/paris_train/*.jpg'))
            random.Random(42).shuffle(self.img_list)
            self.img_list = self.img_list[:2800] if split == 'train' else self.img_list[2800:]
        random.Random(123).shuffle(self.img_list)
        if args.limit:
            self.img_list = self.img_list[:args.limit]
        if not self.img_list:
            raise ValueError(f'Empty {split} split, check --root')
        self.cache = {}

    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, idx):
        if idx not in self.cache:
            with Image.open(self.img_list[idx]) as src:
                self.cache[idx] = self.transform(src.convert('RGB'))
        gt = self.cache[idx]
        image = gt.clone()
        hole = slice(32+self.margin, 96-self.margin)
        image[:, hole, hole] = gt.new_tensor([117, 104, 123])[:, None, None] / 127.5 - 1
        return image, gt
