import argparse
import numpy as np

def moef(conductivity, swelling, strain):
    values = np.asarray([conductivity, swelling, strain], dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("MOEF requires three positive, finite values")
    return (conductivity / 140) ** 0.5 * (20 / swelling) ** 0.3 * (strain / 30) ** 0.2



def save_predictions(output, directory, seed):
    """独占创建，重名时依次尝试 _1、_2 等后缀。"""
    index = 0
    while True:
        suffix = f"_{index}" if index else ""
        path = directory / f"test_predictions_{seed}{suffix}.csv"
        try:
            stream = path.open("x", encoding="utf-8", newline="")
        except FileExistsError:
            index += 1
            continue
        with stream:
            output.to_csv(stream, index=False)
        return path


def main(seed):
    import pandas as pd
    import torch
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import GroupShuffleSplit
    from aem_data import DATA, TARGETS, encode
    from aem_model import PARAMS, fit

    torch.set_num_threads(1)
    data = pd.read_csv(DATA, na_values=["-"])
    x, groups = encode(data)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    output = data[list(TARGETS)].copy()
    output.insert(0, "input_row", data.index + 2)
    for name, params in zip(TARGETS, PARAMS):
        rows = np.flatnonzero(data[name].notna())
        y = data[name].to_numpy(float)[rows]
        train, test = next(splitter.split(x[rows], groups=groups[rows]))
        pred = fit(x[rows], y, train, params, seed)
        actual, fitted = y[test], pred[test]
        output.loc[rows[test], "Predicted " + name] = fitted
        print(name, len(test), "R2", r2_score(actual, fitted),
              "MAE", mean_absolute_error(actual, fitted),
              "RMSE", mean_squared_error(actual, fitted) ** 0.5, flush=True)
    path = save_predictions(output, DATA.parent, seed)
    print(f"Saved: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=40)
    parser.add_argument("--moef", nargs=3, type=float, metavar=("CONDUCTIVITY", "SWELLING", "STRAIN"))
    args = parser.parse_args()
    if args.moef is None:
        main(args.seed)
    else:
        print(f"{moef(*args.moef):.8f}")
