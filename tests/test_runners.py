import json
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat
import torch
import yaml

from tasks.pde_benchmarks.run import build_model
from tasks.pde_benchmarks.train import _epoch, _loader, load_darcy, load_ns, set_seed, train_pde


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('path', sorted((ROOT / 'configs/pde').glob('*.yaml')), ids=lambda p: p.stem)
def test_public_config(path):
    cfg = yaml.safe_load(path.read_text())
    assert isinstance(cfg['training']['weight_decay'], float)
    task = cfg['data']['task']
    channels = {'darcy': 1, 'ns': 10}.get(task, 0)
    width = 3 if task == 'airfoil' else 5
    n = 23 if task == 'elasticity' else width * 5
    model = build_model(cfg, dict(task_type=task, in_channels=channels, resolution=5, width=width))
    out = model(torch.randn(1, n, channels) if channels else None, torch.randn(1, n, 2))
    assert out.shape == (1, n) and torch.isfinite(out).all()
    out.square().mean().backward()
    assert torch.isfinite(model.output_proj[-1].weight.grad).all()


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_darcy_resume_and_eval(tmp_path, dtype):
    rng = np.random.default_rng(7)
    for part in (1, 2):
        fields = {key: rng.normal(size=(2, 421, 421)) for key in ('coeff', 'sol')}
        if dtype == torch.float32:
            fields['sol'] = fields['sol'].astype('f')
        savemat(tmp_path / f'piececonst_r421_N1024_smooth{part}.mat', fields)
    assert load_darcy(tmp_path, 2, 2, 5)['x_train'].shape == (2, 7225, 1)
    data = load_darcy(tmp_path, 2, 2, 105)
    assert data['x_train'].dtype == data['x_test'].dtype == torch.float32
    assert data['y_train'].dtype == data['y_test'].dtype == dtype
    torch.testing.assert_close(data['y_test'], torch.from_numpy(fields['sol'][:, ::105, ::105].reshape(2, -1)), rtol=0, atol=0)
    cfg = dict(epochs=2, batch_size=1, save_dir=tmp_path)
    model = dict(model=dict(dim_tok=16, dim_lat=16, num_heads=2, num_latents=8, depth=2))
    set_seed(7)
    continuous = train_pde(build_model(model, data), data, dict(cfg, save_dir=tmp_path / 'continuous'))
    set_seed(7)
    train_pde(build_model(model, data), data, dict(cfg, stop_after_epochs=1))
    path = tmp_path / 'model.pt'
    cfg['resume_from'] = path
    resumed = train_pde(build_model(model, data), data, cfg)
    for x, y in zip(continuous.parameters(), resumed.parameters()):
        torch.testing.assert_close(x, y, atol=0, rtol=0)
    before = path.read_bytes()
    assert torch.load(path, map_location='cpu', weights_only=True)['protocol']['target_dtype'] == str(dtype)
    other = torch.float32 if dtype == torch.float64 else torch.float64
    with pytest.raises(ValueError, match='protocol'):
        train_pde(build_model(model, data), dict(data, y_train=data['y_train'].to(other)), cfg)
    train_pde(build_model(model, data), data, dict(cfg, eval=True))
    assert before == path.read_bytes()
    test = json.loads((tmp_path / 'model_eval.jsonl').read_text())
    assert test['epoch'] == 2 and test['test_samples'] == 2
    with pytest.raises(ValueError, match='protocol'):
        train_pde(build_model(model, data), data, dict(cfg, epochs=3))
    with pytest.raises(FileNotFoundError):
        train_pde(build_model(model, data), data, dict(cfg, resume_from=tmp_path / 'absent.pt'))


def test_ns_rollout_and_split(tmp_path):
    path = tmp_path / 'ns.mat'
    u = np.broadcast_to(np.arange(20), (3, 64, 64, 20)).copy()
    savemat(path, {'u': u})
    with pytest.raises(ValueError):
        load_ns(path, 2, 2, 1)
    d = load_ns(path, 2, 1, 8)
    assert d['x_test'].dtype == torch.float32
    inputs = []

    class Predictor(torch.nn.Module):
        def forward(self, fx, pos):
            inputs.append(fx[..., -1])
            return fx[..., -1] + 2

    result = _epoch(Predictor(), _loader(d, 'test', 1), d, 'cpu')
    assert len(inputs) == 10
    assert [x[0, 0].item() for x in inputs] == list(range(9, 29, 2))
    expected = torch.arange(1., 11.).norm() / torch.arange(10., 20.).norm()
    assert result['test_full_loss'] == pytest.approx(expected.item())


def test_ns_noise(tmp_path, monkeypatch):
    cfg = yaml.safe_load((ROOT / 'configs/pde/ns.yaml').read_text())
    assert cfg['training']['noise_std'] == 0.0
    path = tmp_path / 'ns.mat'
    savemat(path, {'u': np.random.default_rng(0).normal(size=(4, 64, 64, 20))})
    data = load_ns(path, 2, 2, 16)
    model = build_model({'model': {'depth': 1, 'dim_lat': 16, 'dim_tok': 16, 'num_latents': 4}}, data)
    args = dict(cfg['training'], save_name='ns', save_dir=tmp_path, stop_after_epochs=1)
    calls = []
    monkeypatch.setattr(torch, 'randn_like', lambda x: calls.append(x.shape) or torch.ones_like(x))
    train_pde(model, data, args)
    assert not calls
    path = tmp_path / 'ns.pt'
    state = torch.load(path, map_location='cpu', weights_only=True)
    assert state['protocol']['noise_std'] == 0.0
    with pytest.raises(ValueError, match='protocol'):
        train_pde(model, data, dict(args, noise_std=0.01, resume_from=path))
    train_pde(model, data, dict(args, noise_std=0.01, smoke_batches=1))
    assert calls == [data['x_train'].shape]


@pytest.mark.parametrize('ns', [False, True])
def test_best_checkpoint_survives_resume(tmp_path, monkeypatch, ns):
    data = {'task_type': 'ns' if ns else 'grid'}
    for split in ('train', 'test'):
        data['x_' + split] = data['y_' + split] = torch.ones(1, 1)
    key = 'test_full_loss' if ns else 'rel_err'
    scores = iter([0.200003, 0.200001, 0.200001, 0.3])

    def epoch(model, loader, data, device, noise_std=0., optimizer=None, *args, **kwargs):
        if optimizer is not None:
            optimizer.step()
            return {'train_loss': 0.}
        score = next(scores)
        return {key: score, 'test_step_loss': 1. - score} if ns else {key: score}

    monkeypatch.setattr('tasks.pde_benchmarks.train._epoch', epoch)
    cfg = dict(epochs=4, save_dir=tmp_path, scheduler='CosineAnnealingLR', checkpoint_every=3)
    train_pde(torch.nn.Linear(1, 1), data, dict(cfg, stop_after_epochs=2))
    latest, best = tmp_path / 'model.pt', tmp_path / 'model_best.pt'
    original = best.read_bytes()
    train_pde(torch.nn.Linear(1, 1), data, dict(cfg, resume_from=latest))
    assert best.read_bytes() == original
    state = torch.load(latest, weights_only=True, map_location='cpu')
    assert state['metrics']['epoch'] == 4
    assert state['best'] == {'epoch': 2, key: 0.200001}
    assert torch.load(best, weights_only=True, map_location='cpu')['metrics']['epoch'] == 2
    with pytest.raises(FileExistsError):
        train_pde(torch.nn.Linear(1, 1), data, cfg)


def test_mesh_batch_isolation():
    pytest.importorskip('torch_geometric')
    from torch_geometric.data import Data, Batch
    from tasks.industrial import MeshModel, normalize
    from coevol_no import CoEvolNO
    model = MeshModel(CoEvolNO(coord_dim=7, in_channels=0, dim_lat=16, dim_tok=16,
                               num_heads=2, num_latents=8, depth=2, x_exact_update=False)).eval()
    graphs = [Data(x=torch.randn(n, 7), y=torch.randn(n, 4)) for n in (13, 17, 13)]
    for other in graphs[1:]:
        result = model(Batch.from_data_list([graphs[0], other]))
        assert result.shape == (13 + len(other.x), 4)
        torch.testing.assert_close(result[:13], model(graphs[0]))
    _, stats = normalize(graphs[:2], norm=True)
    holdout = graphs[2].clone()
    normalize([holdout], coef_norm=stats)
    torch.testing.assert_close(holdout.y * (stats[3] + 1e-8) + stats[2], graphs[2].y)


def test_airfrans_inputs_independent_of_solution():
    pytest.importorskip('torch_geometric')
    pytest.importorskip('pyvista')
    from types import SimpleNamespace
    from tasks.airfoil_design.dataset import mesh_data
    p = np.array([[0., 1.], [1., 1.], [0., 0.]])
    mesh = SimpleNamespace(points=p, point_data={'U': p.copy(), 'p': p[:, 0].copy(),
                           'nut': p[:, 1].copy(), 'implicit_distance': np.array([0., -1., 0.])})
    wall = SimpleNamespace(points=p[[2, 0]], point_data={'Normals': p[[1, 0]]})
    before = mesh_data('foil_SST_12_30', mesh, wall)
    for key in ('U', 'p', 'nut'):
        mesh.point_data[key] += 7
    after = mesh_data('foil_SST_12_30', mesh, wall)
    assert torch.equal(before.x, after.x) and not torch.equal(before.y, after.y)
    assert after.x.shape == (3, 7) and after.surf.tolist() == [True, False, True]
    assert torch.equal(after.surf, before.surf)
    wall.points = p[[2, 2]]
    with pytest.raises(ValueError, match='surface'):
        mesh_data('foil_SST_12_30', mesh, wall)
