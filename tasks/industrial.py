import argparse
import logging
from pathlib import Path
import random

import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
import yaml

from coevol_no import CoEvolNO, CoEvolNOLatent, CoEvolNOSequence
from tasks.pde_benchmarks.train import set_seed
from utils.checkpoint import record_epoch, restore_checkpoint, save_checkpoint


MODELS = {cls.__name__: cls for cls in (CoEvolNO, CoEvolNOLatent, CoEvolNOSequence)}


def normalize(dataset, norm=False, coef_norm=None):
    if not dataset:
        raise ValueError('Empty mesh split')
    if norm and coef_norm is not None:
        raise ValueError('Provide training coefficients or fit them, not both')
    if norm:
        def stats(key):
            n = sum(len(d.x) for d in dataset)
            mean = (sum(d[key].sum(0, dtype=torch.float64) for d in dataset) / n).float()
            var = sum((d[key] - mean).square().sum(0, dtype=torch.float64) for d in dataset) / n
            return mean, var.sqrt().float()
        coef_norm = (*stats('x'), *stats('y'))
    if coef_norm is not None:
        mx, sx, my, sy = map(torch.as_tensor, coef_norm)
        for data in dataset:
            data.x = ((data.x - mx) / (sx + 1e-8)).float()
            data.y = ((data.y - my) / (sy + 1e-8)).float()
    return (dataset, coef_norm) if norm else dataset


class MeshModel(nn.Module):
    def __init__(self, backbone, out_dim=4):
        super().__init__()
        self.backbone = backbone
        width = backbone.output_feature_dim
        self.output_proj = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, out_dim))

    def forward(self, data):
        ptr = getattr(data, 'ptr', None)
        sizes = ptr.diff().tolist() if ptr is not None else [len(data.x)]
        if len(set(sizes)) == 1:
            features = self.backbone(pos=data.x.reshape(len(sizes), sizes[0], -1)).flatten(0, 1)
        else:
            features = torch.cat([self.backbone(pos=x[None])[0] for x in data.x.split(sizes)])
        return self.output_proj(features)


def arguments(task):
    parser = argparse.ArgumentParser(task)
    parser.add_argument('--config', required=True)
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--model_name', choices=MODELS)
    parser.add_argument('--weight', type=float, default=0.5 if task == 'car' else 1.)
    parser.add_argument('--save_path', default=f'results/{task}')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--resume_from')
    parser.add_argument('--eval', action='store_true')
    if task == 'airfoil':
        parser.add_argument('--task', choices=['full', 'scarce', 'reynolds', 'aoa'])
    else:
        parser.add_argument('--fold_id', type=int, default=0)
    args = parser.parse_args()
    args.data_path = str(Path(args.data_path).resolve())
    if args.eval and not args.resume_from:
        parser.error('--eval requires --resume_from')
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
    set_seed(args.seed)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
    return args


def subsample(data, count):
    if not count or count >= len(data.x):
        return data
    if count < 2:
        raise ValueError('At least two mesh points are required')
    idx = torch.tensor(random.sample(range(len(data.x)), count))
    if not data.surf[idx].any() or data.surf[idx].all():
        missing = torch.where(data.surf != data.surf[idx[0]])[0]
        if not len(missing):
            raise ValueError('Both surface and volume points are required')
        idx[0] = random.choice(missing)
    return Data(pos=data.pos[idx], x=data.x[idx], y=data.y[idx], surf=data.surf[idx])


def _loss(out, data, task):
    if out.shape != data.y.shape or data.surf.shape != out.shape[:1]:
        raise ValueError(f'Incompatible prediction, field, mask: {out.shape}, {data.y.shape}, {data.surf.shape}')
    surf = data.surf
    if not surf.any() or surf.all():
        raise ValueError('Both surface and volume points are required')
    error = (out - data.y).square()
    if task == 'car':
        return error[:, :3].mean(), error[surf, 3].mean()
    return error[~surf].mean(), error[surf].mean()


@torch.no_grad()
def evaluate(model, dataset, device, task, coef):
    model.eval()
    values = []
    for d in DataLoader(dataset, batch_size=1):
        d = d.to(device)
        out = model(d)
        field, wall = _loss(out, d, task)
        target = d.y
        if coef is not None:
            mean, std = (v.to(device) for v in coef[2:])
            target = target * (std + 1e-8) + mean
            out = out * (std + 1e-8) + mean
        def rel(mask, cols):
            y = target[mask, cols]
            return (out[mask, cols] - y).norm() / y.norm().clamp_min(1e-12)
        values.append(torch.stack((field, wall, rel(~d.surf, slice(None, 3 if task == 'car' else 2)),
                                    rel(d.surf, 3 if task == 'car' else 2))))
    keys = ('field_mse', 'wall_mse', 'volume_velocity_rel_l2', 'surface_pressure_rel_l2')
    return dict(zip(keys, torch.stack(values).mean(0).tolist()))


def fit(args, task, train, val, test, coef):
    cfg = yaml.safe_load(Path(args.config).read_text())
    model_cfg = dict(cfg['model'])
    cls = MODELS[args.model_name or model_cfg['name']]
    model_cfg.pop('name')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MeshModel(cls(**model_cfg)).to(device)
    train_cfg = cfg['training']
    epochs = args.epochs or train_cfg['epochs']
    batch = train_cfg['batch_size']
    lr = float(train_cfg['lr'])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs,
                steps_per_epoch=(len(train) + batch - 1) // batch, final_div_factor=1000. if task == 'car' else 1e4)
    save = Path(args.save_path)
    save.mkdir(parents=True, exist_ok=True)
    protocol = dict(config=cfg, model_name=cls.__name__, task=task, split=getattr(args, 'task', None),
                    fold=getattr(args, 'fold_id', None), root=args.data_path, weight=args.weight,
                    seed=args.seed, epochs=epochs, normalization=[v.tolist() for v in coef] if coef is not None else None)
    start = 0
    if args.resume_from:
        start, _ = restore_checkpoint(args.resume_from, model, opt, schedule, protocol, args.eval)
    if not args.eval:
        for epoch in range(start, epochs):
            model.train()
            sampled = [subsample(d, train_cfg.get('subsampling')) for d in train]
            loader = DataLoader(sampled, batch_size=batch, shuffle=True)
            total = 0.
            for d in loader:
                d = d.to(device)
                opt.zero_grad()
                field, wall = _loss(model(d), d, task)
                loss = field + args.weight * wall
                loss.backward()
                opt.step()
                schedule.step()
                total += loss.item()
            metrics = dict(epoch=epoch + 1, train_loss=total / len(loader))
            if val is not None and ((epoch + 1) % train_cfg.get('val_iter', 10) == 0 or epoch + 1 == epochs):
                metrics['validation'] = evaluate(model, val, device, task, coef)
            logging.info(record_epoch(save, task, metrics))
            save_checkpoint(save / f'{task}.pt', epoch, model, opt, schedule, protocol, metrics)
    result = evaluate(model, test, device, task, coef)
    logging.info(record_epoch(save, task + '_test', dict(epoch=start if args.eval else epochs, **result)))
