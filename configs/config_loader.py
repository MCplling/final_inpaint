import configargparse

def config_parser():
    parser = configargparse.ArgumentParser(description='Inpainting')

    parser.add_argument('--batch_size', type=int, default=64,
                        help='images per batch')

    parser.add_argument('--start_epoch', type=int, default=0,
                        help='manual epoch number (useful on restarts)')

    parser.add_argument('--epochs', type=int, default=25,
                        help='total number of training rounds')

    parser.add_argument('--model', choices=['ce','wave'], default='ce')
    parser.add_argument('--dataset', choices=['paris','cifar'], default='paris')
    parser.add_argument('--root')
    parser.add_argument('--run', required=True)
    parser.add_argument('--lr', type=float, default=0.0002)
    parser.add_argument('--adv', type=float, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--split', choices=['val','test'], default='val')
    parser.add_argument('--profile', choices=['course', 'paper', 'plain'], default='course')
    parser.add_argument('--nef', type=int, default=64)
    parser.add_argument('--ngf', type=int, default=64)
    parser.add_argument('--ndf', type=int, default=64)
    parser.add_argument('--nBottleneck', type=int, default=4000)
    parser.add_argument('--lr_g', type=float)
    parser.add_argument('--lr_d', type=float)
    parser.add_argument('--overlap', type=int)
    parser.add_argument('--overlap_weight', type=float, default=10.)
    parser.add_argument('--checkpoint', choices=['best','last'], default='last')
    parser.add_argument('--matched', action='store_true', help='evaluate only the actual training hole')
    return parser


def get_config():
    parser = config_parser()
    cfg = parser.parse_args()
    # 显式参数优先于预设。论文第 5.1 节规定 G:D 的学习率比为 10:1。
    if cfg.lr_g is None:
        cfg.lr_g = cfg.lr
    if cfg.lr_d is None:
        cfg.lr_d = cfg.lr_g / (10 if cfg.profile == 'paper' else 1)
    if cfg.overlap is None:
        cfg.overlap = dict(course=4, paper=7, plain=0)[cfg.profile]
    if cfg.adv is None:
        cfg.adv = 0.002 if cfg.profile == 'course' else 0.001
    if not (0 <= cfg.overlap < 32 and cfg.overlap_weight > 0 and
            min(cfg.nef, cfg.ngf, cfg.ndf, cfg.nBottleneck, cfg.lr_g, cfg.lr_d) > 0):
        parser.error('Invalid network, learning rate or overlap')
    if not (0 <= cfg.adv < 1 and cfg.lr > 0 and cfg.limit >= 0 and cfg.batch_size > 0 and 0 <= cfg.start_epoch < cfg.epochs):
        parser.error('Invalid training parameters')
    return cfg
