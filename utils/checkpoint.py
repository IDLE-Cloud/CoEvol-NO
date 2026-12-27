import json
import os
from pathlib import Path
import random

import numpy as np
import torch


def save_checkpoint(path, epoch, model, optimizer, scheduler, protocol, metrics, best=None):
    state = np.random.get_state()
    payload = {
        'epoch': epoch, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(), 'protocol': protocol, 'metrics': metrics, 'best': best,
        'rng': torch.get_rng_state(), 'python_rng': random.getstate(),
        'numpy_rng': (state[0], state[1].tolist(), *state[2:]),
        'cuda_rng': torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None,
    }
    temp = Path(path).with_suffix('.pt.tmp')
    torch.save(payload, temp)
    os.replace(temp, path)


def restore_checkpoint(path, model, optimizer, scheduler, protocol, eval_only=False):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if 'protocol' in state and state['protocol'] != protocol:
        raise ValueError('Checkpoint protocol differs from the requested configuration')
    model.load_state_dict(state.get('model', state))
    if eval_only:
        return state.get('epoch', -1) + 1, state.get('best')
    if not {'epoch', 'optimizer', 'scheduler', 'protocol', 'rng'} <= state.keys():
        raise ValueError('Checkpoints without training state and protocol can only be used with --eval')
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    torch.set_rng_state(state['rng'])
    random.setstate(state['python_rng'])
    np.random.set_state(state['numpy_rng'])
    if next(model.parameters()).is_cuda and state.get('cuda_rng') is not None:
        torch.cuda.set_rng_state(state['cuda_rng'])
    return state['epoch'] + 1, state.get('best') or state.get('metrics')


def record_epoch(directory, name, metrics):
    line = json.dumps(metrics, allow_nan=False)
    with (Path(directory) / f'{name}.jsonl').open('a') as f:
        f.write(line + '\n')
    return line
