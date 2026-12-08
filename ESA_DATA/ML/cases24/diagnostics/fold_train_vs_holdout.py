"""Recalculate training and held-out performance from the saved spatial models."""

import argparse
import csv
import sys

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

from ml_shap.config import FEATURE_SETS
from ml_shap.ensemble24 import load_data
from ml_shap.ensemble24_comparison import (
    EXPERIMENTS,
    load_estimator,
    model_directory,
    model_path,
    predict,
    training_positions,
)
from ml_shap.ensemble24_slide_results import MODELS, predictions


def compare(frame, algorithms, threads):
    actual = frame.R_raw.to_numpy()
    for algorithm in algorithms:
        for feature_set, buffer in EXPERIMENTS:
            x = frame[list(FEATURE_SETS[feature_set])]
            saved = predictions(frame, algorithm, feature_set, buffer).OOF_prediction.to_numpy()
            directory = model_directory(algorithm, feature_set, buffer)
            for fold in range(1, 6):
                train, test = training_positions(frame, fold, buffer)
                model = load_estimator(algorithm, model_path(directory, algorithm, fold), threads)
                fitted = predict(algorithm, model, x.iloc[train], threads)
                heldout = predict(algorithm, model, x.iloc[test], threads)
                np.testing.assert_allclose(heldout, saved[test], rtol=0, atol=1e-9)
                yield {
                    "model": algorithm, "feature_set": feature_set,
                    "buffer_grid_cells": buffer, "fold": fold,
                    "n_train": len(train), "n_test": len(test),
                    "train_rmse": np.sqrt(mean_squared_error(actual[train], fitted)),
                    "test_rmse": np.sqrt(mean_squared_error(actual[test], heldout)),
                    "train_r2": r2_score(actual[train], fitted),
                    "test_r2": r2_score(actual[test], heldout),
                }
                del model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(*MODELS, "all"), default="all")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    algorithms = MODELS if args.model == "all" else (args.model,)
    results = compare(load_data(), algorithms, args.threads)
    first = next(results)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(first), lineterminator="\n")
    writer.writeheader()
    writer.writerow(first)
    writer.writerows(results)


if __name__ == "__main__":
    main()
