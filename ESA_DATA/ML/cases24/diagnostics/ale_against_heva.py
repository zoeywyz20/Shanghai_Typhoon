"""Compare the highest H–E quantile-bin ALE with the direct HEVA formula."""

import csv
import sys

import numpy as np
import pandas as pd

from ml_shap.ensemble24 import load_data
from ml_shap.ensemble24_comparison import OUT
from ml_shap.ensemble24_slide_results import bin_average, quantile_bins, second_order_center


def main():
    frame = load_data()
    h, h_bin = quantile_bins(frame.F_H, 8)
    e, e_bin = quantile_bins(frame.F_E, 8)
    shape = (len(h) - 1, len(e) - 1)
    position = np.ravel_multi_index((h_bin, e_bin), shape)
    count = np.bincount(position, minlength=np.prod(shape)).reshape(shape)
    scale = frame.F_V.to_numpy() / np.maximum(frame.F_A.to_numpy(), 1e-6)
    np.testing.assert_allclose(frame.F_H * frame.F_E * scale, frame.R_raw, rtol=0, atol=1e-12)
    mixed = (h[h_bin + 1] - h[h_bin]) * (e[e_bin + 1] - e[e_bin]) * scale
    local = bin_average(position, mixed, count.ravel()).reshape(shape)
    reference = second_order_center(local, count)[-1, -1]

    saved = pd.read_csv(OUT / "ale_interaction_H_E.csv")
    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(["model", "records", "high_high_ale", "delta_vs_heva", "relative_delta_pct"])
    output.writerow(["HEVA", count[-1, -1], reference, 0, 0])
    for model, group in saved.groupby("model", sort=False):
        bins = group.sort_values(["h_bin", "e_bin"])
        np.testing.assert_array_equal(bins["count"].to_numpy().reshape(shape), count)
        for key, expected in {
            "h_lo": np.repeat(h[:-1], shape[1]), "h_hi": np.repeat(h[1:], shape[1]),
            "e_lo": np.tile(e[:-1], shape[0]), "e_hi": np.tile(e[1:], shape[0]),
        }.items():
            np.testing.assert_allclose(bins[key], expected, atol=1e-15, rtol=0)
        value = bins.ale.iloc[-1]
        output.writerow([model, count[-1, -1], value, value - reference, 100 * (value / reference - 1)])


if __name__ == "__main__":
    main()
