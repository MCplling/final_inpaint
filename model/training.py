from __future__ import division
import torch
import numpy as np
from torch.utils import data


class Trainer(object):
    def __init__(self, model, TrainDataset, args):
        self.args = args
        self.model = model
        if torch.cuda.is_available():
            self.model.cuda()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.Trainloader = data.DataLoader(dataset=TrainDataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
        self.criterion = torch.nn.BCEWithLogitsLoss()
        self.optimizer = torch.optim.Adam(lr=1e-3, params=model.parameters())
        self.epochs = args.epochs
        self.start_epoch = args.start_epoch


    def train_model(self):
        self.model.train()
        for epoch in range(self.start_epoch, self.epochs):
            epoch_loss = 0
            for i, (images, gts) in enumerate(self.Trainloader):
                images = images.to(self.device)
                gts = gts.to(self.device)
                self.optimizer.zero_grad()
                outputs = self.model(images)
                loss = self.criterion(outputs, gts)
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()
            print(f'Epoch {epoch + 1}/{(self.epochs-self.start_epoch)}, 损失函数的平均值为: {epoch_loss / len(self.Trainloader)}')
        torch.save(self.model, 'UNet.pth')
