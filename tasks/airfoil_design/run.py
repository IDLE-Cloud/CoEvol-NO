"""Train on the AirfRANS mesh-node benchmark."""

import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tasks.airfoil_design.dataset import Dataset
from tasks.industrial import MeshModel as AirfoilModel, arguments, fit


def split_names(manifest, task):
    train = manifest[task + '_train']
    test = manifest['full_test' if task == 'scarce' else task + '_test']
    n = max(1, len(train) // 10)
    if len(train) <= n or not test or len(set(train + test)) != len(train) + len(test):
        raise ValueError(f'Incomplete or overlapping AirfRANS {task} split')
    return train[:-n], train[-n:], test


def main():
    args = arguments('airfoil')
    args.task = args.task or ('scarce' if Path(args.config).stem == 'scarce' else 'full')
    manifest = json.loads((Path(args.data_path) / 'manifest.json').read_text())
    train, val, test = split_names(manifest, args.task)
    train, coef = Dataset(train, norm=True, my_path=args.data_path)
    val = Dataset(val, coef_norm=coef, my_path=args.data_path)
    test = Dataset(test, coef_norm=coef, my_path=args.data_path)
    fit(args, 'airfoil', train, val, test, coef)


if __name__ == '__main__':
    main()
