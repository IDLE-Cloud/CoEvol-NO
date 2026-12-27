"""AirfRANS mesh-node protocol with geometry-only surface identification."""

from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree
import torch
from torch_geometric.data import Data

from tasks.industrial import normalize


def mesh_data(name, internal, boundary):
    speed, alpha = map(float, name.split('_')[2:4])
    angle = alpha * np.pi / 180
    pos = np.asarray(internal.points[:, :2])
    dist, idx = cKDTree(pos).query(boundary.points[:, :2], k=2)
    if (not len(idx) or (dist[:, 0] > 1e-7).any() or (dist[:, 1] == dist[:, 0]).any()
            or len(np.unique(idx[:, 0])) != len(idx)):
        raise ValueError(f'{name}: ambiguous or missing surface coordinates')
    surface = idx[:, 0]
    surf = np.zeros(len(pos), dtype=bool)
    surf[surface] = True
    normal = np.zeros_like(pos)
    normal[surface] = -boundary.point_data['Normals'][:, :2]
    flow = np.broadcast_to(speed * np.array([np.cos(angle), np.sin(angle)]), pos.shape)
    fields = internal.point_data
    x = np.column_stack((pos, flow, -fields['implicit_distance'], normal))
    y = np.column_stack((fields['U'][:, :2], fields['p'], fields['nut']))
    return Data(pos=torch.tensor(pos, dtype=torch.float), x=torch.tensor(x, dtype=torch.float),
                y=torch.tensor(y, dtype=torch.float), surf=torch.from_numpy(surf))


def Dataset(data_list, norm=False, sample=None, coef_norm=None, my_path='.'):
    if sample is not None:
        raise ValueError('Only the mesh-node protocol (sample=None) is supported')
    dataset = []
    for name in data_list:
        base = Path(my_path) / name
        internal = pv.read(base / f'{name}_internal.vtu')
        boundary = pv.read(base / f'{name}_aerofoil.vtp')
        dataset.append(mesh_data(name, internal, boundary))
    return normalize(dataset, norm, coef_norm)
