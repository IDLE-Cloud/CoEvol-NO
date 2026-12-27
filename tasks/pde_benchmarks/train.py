import logging
from pathlib import Path
import random
import time

import numpy as np
import scipy.io as scio
import torch
import torch.nn.functional as F
from einops import rearrange
from torch.utils.data import DataLoader, TensorDataset

from utils.checkpoint import record_epoch, restore_checkpoint, save_checkpoint
from utils.loss import TestLoss
from utils.normalizer import UnitTransformer


logger = logging.getLogger(__name__)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total Trainable Params: {total}')
    return total


def central_diff(x, h, resolution):
    x = rearrange(x, 'b (h w) c -> b h w c', h=resolution, w=resolution)
    x = F.pad(x, (0, 0, 1, 1, 1, 1), mode='constant', value=0.)
    grad_x = (x[:, 1:-1, 2:, :] - x[:, 1:-1, :-2, :]) / (2 * h)
    grad_y = (x[:, 2:, 1:-1, :] - x[:, :-2, 1:-1, :]) / (2 * h)
    return grad_x, grad_y


def _grid(size):
    axis = np.linspace(0, 1, size)
    x, y = np.meshgrid(axis, axis)
    return torch.tensor(np.c_[x.ravel(), y.ravel()], dtype=torch.float).unsqueeze(0)


def _check_split(ntrain, ntest, total):
    if min(ntrain, ntest) < 1 or ntrain + ntest > total:
        raise ValueError(f'Invalid split: {ntrain} train + {ntest} test from {total} samples')


def load_darcy(data_path, ntrain, ntest, downsample):
    def read(part, n):
        data = scio.loadmat(Path(data_path) / f'piececonst_r421_N1024_smooth{part}.mat',
                            variable_names=['coeff', 'sol'])
        fields = []
        for key in ('coeff', 'sol'):
            a = data[key]
            if n < 1 or len(a) < n or a.shape[1:] != (421, 421):
                raise ValueError(f'Invalid Darcy {key} shape {a.shape} for {n} samples')
            fields.append(torch.from_numpy(a[:n, ::downsample, ::downsample].reshape(n, -1)))
        coeff, sol = fields
        return coeff.float(), sol if sol.is_floating_point() else sol.float()

    size = 420 // downsample + 1
    x_train, y_train = read(1, ntrain)
    x_test, y_test = read(2, ntest)
    xn, yn = UnitTransformer(x_train), UnitTransformer(y_train)
    return {
        'x_train': xn.encode(x_train).unsqueeze(-1), 'y_train': yn.encode(y_train),
        'x_test': xn.encode(x_test).unsqueeze(-1), 'y_test': y_test,
        'pos': _grid(size), 'x_normalizer': xn, 'y_normalizer': yn,
        'resolution': size, 'in_channels': 1, 'coord_dim': 2,
        'task_type': 'grid', 'use_derivative_loss': True,
    }


def load_ns(data_path, ntrain, ntest, downsample, T_in=10, T_out=10):
    u = scio.loadmat(data_path, variable_names=['u'])['u']
    _check_split(ntrain, ntest, len(u))
    if u.ndim != 4 or u.shape[1:3] != (64, 64) or u.shape[-1] < T_in + T_out:
        raise ValueError(f'Invalid NS shape {u.shape}')
    size = 63 // downsample + 1
    u = torch.from_numpy(u[:, ::downsample, ::downsample, :T_in + T_out]).float().flatten(1, 2)
    return {
        'x_train': u[:ntrain, :, :T_in], 'y_train': u[:ntrain, :, T_in:],
        'x_test': u[-ntest:, :, :T_in], 'y_test': u[-ntest:, :, T_in:],
        'pos': _grid(size), 'resolution': size, 'in_channels': T_in, 'coord_dim': 2,
        'task_type': 'ns', 'T_out': T_out,
    }


def load_elasticity(data_path, ntrain, ntest):
    root = Path(data_path) / 'elasticity/Meshes'
    y = torch.tensor(np.load(root / 'Random_UnitCell_sigma_10.npy'), dtype=torch.float).T
    x = torch.tensor(np.load(root / 'Random_UnitCell_XY_10.npy'), dtype=torch.float).permute(2, 0, 1)
    _check_split(ntrain, ntest, len(x))
    if x.shape[:2] != y.shape:
        raise ValueError(f'Elasticity feature/label mismatch: {x.shape}, {y.shape}')
    yn = UnitTransformer(y[:ntrain])
    return {
        'x_train': x[:ntrain], 'y_train': yn.encode(y[:ntrain]),
        'x_test': x[-ntest:], 'y_test': y[-ntest:], 'y_normalizer': yn,
        'resolution': x.shape[1], 'in_channels': 0, 'coord_dim': 2, 'task_type': 'elasticity',
    }


def _load_mesh(data_path, ntrain, ntest, rx, ry, prefix, channel, task):
    def read(key):
        a = np.load(Path(data_path) / f'{prefix}_{key}.npy', mmap_mode='r')
        _check_split(ntrain, ntest, len(a))
        if key == 'Q':
            a = a[:, channel]
        return torch.tensor(a[:ntrain + ntest, ::rx, ::ry], dtype=torch.float)

    x = torch.stack((read('X'), read('Y')), dim=-1)
    y = read('Q')
    if x.shape[:3] != y.shape:
        raise ValueError(f'{prefix} feature/label mismatch: {x.shape}, {y.shape}')
    h, w = y.shape[1:]
    x, y = x.flatten(1, 2), y.flatten(1, 2)
    data = {'resolution': h, 'width': w, 'in_channels': 0, 'coord_dim': 2, 'task_type': task}
    if task == 'pipe':
        xn, yn = UnitTransformer(x[:ntrain]), UnitTransformer(y[:ntrain])
        x = xn.encode(x)
        data.update(x_normalizer=xn, y_normalizer=yn)
    data.update(x_train=x[:ntrain], x_test=x[ntrain:], y_test=y[ntrain:],
                y_train=yn.encode(y[:ntrain]) if task == 'pipe' else y[:ntrain])
    return data


def load_airfoil_pde(data_path, ntrain, ntest, downsamplex=1, downsampley=1):
    return _load_mesh(data_path, ntrain, ntest, downsamplex, downsampley, 'NACA_Cylinder', 4, 'airfoil_pde')


def load_pipe(data_path, ntrain, ntest, downsamplex=1, downsampley=1):
    return _load_mesh(data_path, ntrain, ntest, downsamplex, downsampley, 'Pipe', 0, 'pipe')


def _loader(data, split, batch_size):
    x, y = data['x_' + split], data['y_' + split]
    if 'pos' in data:
        dataset = TensorDataset(data['pos'].expand(len(x), -1, -1), x, y)
    else:
        dataset = TensorDataset(x, y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=split == 'train')


def _epoch(model, loader, data, device, noise_std=0., optimizer=None, step_lr=None,
           max_grad_norm=None, max_batches=None):
    train = optimizer is not None
    model.train(train)
    metric = TestLoss(size_average=False)
    yn = data.get('y_normalizer')
    ns = data['task_type'] == 'ns'
    total, full, seen = 0., 0., 0
    with torch.set_grad_enabled(train):
        for i, batch in enumerate(loader):
            pos, *features, target = (v.to(device) for v in batch)
            fx = features[0] if features else None
            if train:
                optimizer.zero_grad()
            if ns:
                if train and noise_std > 0:
                    scale = torch.sum(fx ** 2, dim=(1, 2), keepdim=True) ** 0.5 / fx[0].numel() ** 0.5
                    fx = fx + noise_std * scale * torch.randn_like(fx)
                loss, predictions = 0., []
                for t in range(data['T_out']):
                    truth = target[..., t:t + 1]
                    pred = model(fx, pos).reshape_as(truth)
                    loss = loss + metric(pred, truth)
                    fx = torch.cat((fx[..., 1:], truth if train else pred), dim=-1)
                    if not train:
                        predictions.append(pred)
                total += loss.detach().item() / data['T_out']
                if not train:
                    full += metric(torch.cat(predictions, dim=-1), target).item()
            else:
                out = model(fx, pos).reshape_as(target)
                if yn is not None:
                    out = yn.decode(out)
                    if train:
                        target = yn.decode(target)
                loss = metric(out, target)
                total += loss.detach().item()
                if train and data.get('use_derivative_loss'):
                    s = data['resolution']
                    inner = out.reshape(-1, s, s)[:, 1:-1, 1:-1]
                    padded = F.pad(inner, (1, 1, 1, 1)).reshape(len(out), -1, 1)
                    gx, gy = central_diff(target.unsqueeze(-1), 1. / s, s)
                    px, py = central_diff(padded, 1. / s, s)
                    loss = 0.1 * (metric(px, gx) + metric(py, gy)) + loss
            if train:
                loss.backward()
                if max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                if step_lr is not None:
                    step_lr.step()
            seen += len(pos)
            if max_batches and i + 1 >= max_batches:
                break
    if train:
        return {'train_loss': total / seen, 'train_samples': seen}
    if ns:
        return {'test_step_loss': total / seen, 'test_full_loss': full / seen, 'test_samples': seen}
    return {'rel_err': total / seen, 'test_samples': seen}


def train_pde(model, data_info, cfg):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        precision = cfg.get('matmul_precision', 'highest')
        if precision not in ('highest', 'high', 'medium'):
            raise ValueError(f'Unknown matmul precision: {precision}')
        torch.set_float32_matmul_precision(precision)
    model = model.to(device)
    if 'y_normalizer' in data_info:
        data_info['y_normalizer'].to(device)
    batch = cfg.get('batch_size', 8)
    train_loader = _loader(data_info, 'train', batch)
    test_loader = _loader(data_info, 'test', batch)
    epochs, lr = cfg.get('epochs', 500), float(cfg.get('lr', 1e-3))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(cfg.get('weight_decay', 1e-5)))
    one_cycle = cfg.get('scheduler', 'OneCycleLR') == 'OneCycleLR'
    if one_cycle:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=len(train_loader))
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    directory = Path(cfg.get('save_dir', './checkpoints'))
    directory.mkdir(parents=True, exist_ok=True)
    name = cfg.get('save_name', 'model')
    eval_only, resume = cfg.get('eval', False), cfg.get('resume_from')
    smoke = cfg.get('smoke_batches')
    if eval_only and not resume:
        raise ValueError('--eval requires --resume_from')
    if smoke and resume:
        raise ValueError('Smoke runs must start from scratch')
    runtime = {'resume_from', 'save_dir', 'save_name', 'eval', 'checkpoint_every', 'stop_after_epochs',
               'smoke_batches', 'time_limit', 'pause_file'}
    protocol = {k: v for k, v in cfg.items() if k not in runtime}
    if data_info.get('use_derivative_loss'):
        protocol['target_dtype'] = str(data_info['y_train'].dtype)
    start, best = 0, None
    if resume:
        start, best = restore_checkpoint(resume, model, optimizer, scheduler, protocol, eval_only)
    if eval_only:
        metrics = _epoch(model, test_loader, data_info, device)
        logger.info(record_epoch(directory, name + '_eval', dict(epoch=start, **metrics)))
        return model
    score = 'test_full_loss' if data_info['task_type'] == 'ns' else 'rel_err'
    last_path = directory / f'{name}.pt'
    best_path = directory / f'{name}_best.pt'
    if not smoke and not resume and any(p.exists() for p in (last_path, best_path, directory / f'{name}.jsonl')):
        raise FileExistsError(f'Existing run for {name}: use --resume_from or a new --save_dir')
    stop = min(epochs, cfg.get('stop_after_epochs') or epochs)
    every = cfg.get('checkpoint_every', 1)
    if every < 1 or (smoke is not None and smoke < 1):
        raise ValueError('Checkpoint interval and smoke batch count must be positive')
    logger.info('protocol=%s start=%d device=%s batch=%d train=%s test=%s', protocol, start, device, batch,
                data_info['x_train'].shape, data_info['x_test'].shape)
    for ep in range(start, stop):
        begin = time.monotonic()
        metrics = _epoch(model, train_loader, data_info, device, cfg.get('noise_std', 0.), optimizer,
                         scheduler if one_cycle else None, cfg.get('max_grad_norm'), smoke)
        if not one_cycle:
            scheduler.step()
        metrics.update(_epoch(model, test_loader, data_info, device, max_batches=smoke))
        metrics.update(epoch=ep + 1, lr=optimizer.param_groups[0]['lr'], seconds=time.monotonic() - begin,
                       peak_mib=torch.cuda.max_memory_allocated() / 2**20 if device.type == 'cuda' else 0.)
        if smoke:
            logger.info(record_epoch(directory, name + '_smoke', dict(smoke=True, **metrics)))
            break
        improved = best is None or metrics[score] < best[score]
        if improved:
            best = {'epoch': ep + 1, score: metrics[score]}
        logger.info(record_epoch(directory, name, metrics))
        pause = ((cfg.get('time_limit') and time.time() >= cfg['time_limit']) or
                 (cfg.get('pause_file') and Path(cfg['pause_file']).exists()))
        if improved:
            save_checkpoint(best_path, ep, model, optimizer, scheduler, protocol, metrics, best)
        if (ep + 1) % every == 0 or ep + 1 == stop or pause:
            save_checkpoint(last_path, ep, model, optimizer, scheduler, protocol, metrics, best)
        if pause:
            logger.info('Paused at epoch %d', ep + 1)
            break
    return model
