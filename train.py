import configs.config_loader as cfg_loader
from model.context_encoder import generator
from model.training import Trainer
from dataset import MyDataset
import torch


def main():
    args = cfg_loader.get_config()
    torch.manual_seed(args.seed)
    model = generator(vars(args))
    TrainDataset = MyDataset(args, 'train')
    trainer = Trainer(model, TrainDataset, args)
    trainer.train_model()


if __name__ == '__main__':
    main()
