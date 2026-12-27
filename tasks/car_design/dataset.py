"""ShapeNetCar: prepared tensor graphs or raw param0...param8 CFD folds."""

from pathlib import Path
import warnings

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch_geometric.data import Data

from tasks.industrial import normalize


class CarDataset(torch.utils.data.Dataset):
    def __init__(self, root, split='train', transform=None):
        self.files = sorted((Path(root) / split).glob('*.pt'))
        self.transform = transform
        if not self.files:
            raise FileNotFoundError(f'No .pt meshes in {root}/{split}')

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
        from torch_geometric.data.storage import GlobalStorage
        with torch.serialization.safe_globals([Data, DataEdgeAttr, DataTensorAttr, GlobalStorage]):
            obj = torch.load(self.files[idx], map_location='cpu', weights_only=True)
        data = Data(**obj) if isinstance(obj, dict) else obj
        data.x, data.y, data.surf = data.x.float(), data.y.float(), data.surf.bool().flatten()
        return self.transform(data) if self.transform else data


def _surface_normals(mesh):
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkFiltersGeometry import vtkDataSetSurfaceFilter
    from vtkmodules.vtkFiltersCore import vtkCellDataToPointData, vtkPolyDataNormals
    surface = vtkDataSetSurfaceFilter()
    surface.SetInputData(mesh)
    normals = vtkPolyDataNormals()
    normals.SetInputConnection(surface.GetOutputPort())
    normals.AutoOrientNormalsOn()
    normals.ConsistencyOn()
    normals.ComputeCellNormalsOn()
    normals.ComputePointNormalsOff()
    normals.Update()
    cells = normals.GetOutput().GetCellData().GetNormals()
    if cells.GetNumberOfTuples() != mesh.n_cells:
        raise ValueError('Unexpected ShapeNetCar surface topology')
    mesh.GetCellData().SetNormals(cells)
    convert = vtkCellDataToPointData()
    convert.SetInputData(mesh)
    convert.Update()
    n = vtk_to_numpy(convert.GetOutput().GetPointData().GetNormals()).astype(np.float64)
    n /= np.abs(n).max(axis=1, keepdims=True) + 1e-8
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-8)


def load_raw(folder):
    import pyvista as pv
    folder = Path(folder)
    volume = pv.read(folder / 'hexvelo_smpl.vtk')
    surface = pv.read(folder / 'quadpress_smpl.vtk')
    v, s = volume.points, surface.points
    velocity = np.asarray(volume.point_data.active_vectors)
    pressure = np.asarray(surface.point_data.active_scalars).reshape(-1)
    dist, nearest = cKDTree(s).query(v)
    ext = dist > 0
    normal = (v[ext] - s[nearest[ext]]) / (dist[ext, None] + 1e-8)
    wall_velocity = np.zeros((len(s), 3))
    wall_velocity[nearest[~ext]] = velocity[~ext]
    x = np.vstack((np.c_[v[ext], dist[ext], normal], np.c_[s, np.zeros(len(s)), _surface_normals(surface)]))
    y = np.vstack((np.c_[velocity[ext], np.zeros(ext.sum())], np.c_[wall_velocity, pressure]))
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f'Non-finite fields in {folder}')
    x = torch.tensor(x, dtype=torch.float)
    return Data(x=x, pos=x[:, :3], y=torch.tensor(y, dtype=torch.float), surf=torch.arange(len(x)) >= int(ext.sum()))


def load_splits(root, fold_id):
    root = Path(root)
    if (root / 'train').is_dir():
        return CarDataset(root), CarDataset(root, 'test'), None
    if not 0 <= fold_id <= 8:
        raise ValueError('fold_id must be in 0...8')
    train, test = [], []
    for i in range(9):
        folders = sorted(p for p in (root / f'param{i}').iterdir() if p.is_dir())
        paths = [p for p in folders if (p / 'quadpress_smpl.vtk').is_file() and (p / 'hexvelo_smpl.vtk').is_file()]
        if len(paths) != len(folders):
            warnings.warn(f'Incomplete VTK pairs excluded: {sorted(set(folders) - set(paths))}')
        if not paths:
            raise ValueError(f'No cases found in param{i}')
        (test if i == fold_id else train).extend(load_raw(p) for p in paths)
    train, coef = normalize(train, norm=True)
    return train, normalize(test, coef_norm=coef), coef
