from pathlib import Path
import time
import torch
from torch.utils import data
from model.context_encoder import LocalD
from dataset import MyDataset


class Trainer(object):
    def __init__(self, model, TrainDataset, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.D = LocalD(args.ndf).to(self.device)
        self.val_loader = data.DataLoader(MyDataset(args, 'val'), batch_size=args.batch_size,
                                          generator=torch.Generator().manual_seed(42))
        self.best = -float('inf')
        self.weights = torch.ones(64, 64, device=self.device)
        m = args.overlap
        if m:
            self.weights.fill_(args.overlap_weight)
            self.weights[m:-m, m:-m] = 1
        # CE 的 1×1 瓶颈做 BatchNorm，不能单独训练最后一张。
        n = len(TrainDataset)
        if min(n, args.batch_size) < 2:
            raise ValueError('Training needs at least two images per batch')
        self.Trainloader = data.DataLoader(dataset=TrainDataset, batch_size=args.batch_size,
                                           shuffle=True, num_workers=0, drop_last=n % args.batch_size == 1)
        self.criterion = torch.nn.BCEWithLogitsLoss()
        self.optimizer = torch.optim.Adam(model.parameters(), lr=args.lr_g, fused=self.device.type == "cuda", betas=(0.5, 0.999))
        self.optD = torch.optim.Adam(self.D.parameters(), lr=args.lr_d, fused=self.device.type == "cuda", betas=(0.5, 0.999))
        self.epochs = args.epochs
        self.start_epoch = args.start_epoch
        self.path = Path('runs') / args.run
        self.path.mkdir(parents=True, exist_ok=True)
        if self.start_epoch:
            state = torch.load(self.path/'last.pth', map_location="cpu", weights_only=True)
            if state['args'].get('dataset', 'paris') != 'paris':
                raise ValueError('Choose a Paris StreetView checkpoint to resume training.')
            if 'nef' not in state['args']:
                raise ValueError('Old checkpoints support evaluation only. Start a new run.')
            self.best = state['best']
            if state['epoch'] != self.start_epoch or any(state['args'][k] != v for k,v in vars(args).items()
                    if k not in ('epochs', 'start_epoch', 'run', 'matched', 'checkpoint', 'split')):
                raise ValueError('Resume with the same configuration and last epoch')
            self.model.load_state_dict(state['G'])
            self.D.load_state_dict(state['D'])
            self.optimizer.load_state_dict(state['opt'])
            self.optD.load_state_dict(state['optD'])
            torch.set_rng_state(state['rng'].cpu())
        elif (self.path/'last.pth').exists() or (self.path/'best.pth').exists():
            raise FileExistsError('Choose another --run or resume with --start_epoch')


    @torch.no_grad()
    def validate(self):
        self.model.eval()
        scores = []
        for images, gts in self.val_loader:
            outputs = self.model(images.to(self.device))
            target = gts[:, :, 32:96, 32:96].to(self.device)
            mse = ((outputs.double()-target.double())/2).square().mean((1,2,3))
            scores.append(-10*mse.log10())
        self.model.train()
        return torch.cat(scores).mean().item()

    def train_model(self):
        self.model.train()
        print(self.device, vars(self.args), 'n=', len(self.Trainloader.dataset), flush=True)
        for epoch in range(self.start_epoch, self.epochs):
            start = time.perf_counter()
            totals = torch.zeros(5, device=self.device)
            count = 0
            w = self.args.adv
            for images, gts in self.Trainloader:
                images = images.to(self.device)
                target = gts[:, :, 32:96, 32:96].to(self.device)
                outputs = self.model(images)
                d_loss = adv = outputs.new_zeros(())
                if w:
                    # 更新 D 时截断 G 的梯度，真实块标 1，生成块标 0。
                    self.D.train().requires_grad_(True)
                    self.optD.zero_grad()
                    real, fake = self.D(target), self.D(outputs.detach())
                    d_loss = (self.criterion(real, torch.ones_like(real)) +
                              self.criterion(fake, torch.zeros_like(fake))) / 2
                    d_loss.backward()
                    self.optD.step()
                    # 固定 D 的参数及 BN 统计量，保留对生成图的梯度。
                    self.D.eval().requires_grad_(False)
                    fake = self.D(outputs)
                    adv = self.criterion(fake, torch.ones_like(fake))
                self.optimizer.zero_grad()
                error = (outputs - target).square()
                mse = error.mean()
                # 重叠带加权一次。保留未加权 MSE，便于比较训练曲线。
                rec = (error * self.weights).mean()
                loss = (1-w)*rec + w*adv
                loss.backward()
                self.optimizer.step()
                count += len(images)
                totals += torch.stack([loss, mse, adv, d_loss, rec]).detach() * len(images)
            values = (totals/count).tolist()
            psnr = self.validate()
            if psnr > self.best:
                self.best = psnr
                torch.save(dict(G=self.model.state_dict(), epoch=epoch+1, args=vars(self.args),
                                best=psnr), self.path/'best.pth')
            peak = torch.cuda.max_memory_allocated() // 2**20 if self.device.type == 'cuda' else 0
            row = ','.join(map(str, [epoch+1, *values, psnr, peak, round(time.perf_counter()-start, 2)]))
            print(row, flush=True)
            with (self.path/'train.csv').open('w' if epoch == 0 else 'a') as f:
                if epoch == 0:
                    print('epoch,G,MSE,adv,D,weighted_MSE,val_PSNR,peak_MiB,seconds', file=f)
                print(row, file=f)
            torch.save(dict(G=self.model.state_dict(), D=self.D.state_dict(), epoch=epoch+1,
                            best=self.best, opt=self.optimizer.state_dict(), optD=self.optD.state_dict(),
                            args=vars(self.args), rng=torch.get_rng_state()), self.path/'last.tmp')
            (self.path/'last.tmp').replace(self.path/'last.pth')
