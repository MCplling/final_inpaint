from pathlib import Path
import random
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
from torchvision.datasets import CIFAR10


class MyDataset(Dataset):
    def __init__(self, args, split):
        # 训练可保留已知重叠带，验证和测试统一遮满 64，防止已知像素抬高指标。
        self.margin = args.overlap if split == "train" else 0
        self.transform = transforms.Compose([transforms.Resize(128), transforms.CenterCrop(128),
                                             transforms.ToTensor(), transforms.Normalize([.5]*3, [.5]*3)])
        self.cifar = args.dataset == 'cifar'
        if self.cifar:
            self.images = CIFAR10(args.root or './data', train=split != 'test', download=False)
            # 每类等量抽样，验证集与训练集在各类内互斥。
            self.img_list = []
            for k in range(10):
                ids = [i for i, label in enumerate(self.images.targets) if label == k]
                random.Random(42+k).shuffle(ids)
                self.img_list.extend(ids[280:300] if split == 'val' else ids[:280 if split == 'train' else 10])
        else:
            root = Path(args.root or './dataset')
            if split == 'test':
                self.img_list = sorted(root.glob('val/paris_eval/*.png'))
            else:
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
        key = self.img_list[idx]
        if idx not in self.cache:
            if self.cifar:
                image = self.images[key][0]
            else:
                with Image.open(key) as src:
                    image = src.convert('RGB')
            self.cache[idx] = self.transform(image)
        gt = self.cache[idx]
        image = gt.clone()
        hole = slice(32+self.margin, 96-self.margin)
        image[:, hole, hole] = gt.new_tensor([117, 104, 123])[:, None, None] / 127.5 - 1
        return image, gt
