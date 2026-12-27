"""Train on ShapeNetCar prepared graphs or raw CFD folds."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tasks.car_design.dataset import load_splits
from tasks.industrial import MeshModel as CarModel, arguments, fit


def main():
    args = arguments('car')
    train, test, coef = load_splits(args.data_path, args.fold_id)
    fit(args, 'car', train, None, test, coef)


if __name__ == '__main__':
    main()
