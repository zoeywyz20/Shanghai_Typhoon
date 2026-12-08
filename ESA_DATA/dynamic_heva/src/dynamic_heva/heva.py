from __future__ import annotations

import numpy as np


def weighted_index(indicators, weights):
    x = np.asarray(indicators, dtype=float)
    w = np.asarray(weights, dtype=float)
    if x.shape[-1] != w.size or not np.isclose(w.sum(), 1.0):
        raise ValueError("indicator dimension or weights are invalid")
    return np.sum(x * w, axis=-1)


def weighted_contributions(indicators, weights):
    x = np.asarray(indicators, dtype=float)
    w = np.asarray(weights, dtype=float)
    contributions = x * w
    total = contributions.sum(axis=-1, keepdims=True)
    shares = np.divide(contributions, total, out=np.zeros_like(contributions), where=total != 0)
    return contributions, shares


def compute_raw_risks(fhi, fei, fvi, fai, epsilon=1e-6):
    h, e, v, a = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (fhi, fei, fvi, fai)))
    a_safe = np.maximum(a, epsilon)
    return {"FRI_HE_raw": h * e, "FRI_HEV_raw": h * e * v, "FRI_HEVA_raw": h * e * v / a_safe, "FAI_safe": a_safe, "epsilon_affected": a < epsilon}


def effective_factors(fhi, fei, fvi, fai, omega, epsilon=1e-6):
    h, e, v, a, w = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (fhi, fei, fvi, fai, omega)))
    w = w / w.sum()
    h_ds = np.sum(w * h)
    he = np.sum(w * h * e)
    hev = np.sum(w * h * e * v)
    risk = np.sum(w * h * e * v / np.maximum(a, epsilon))
    if h_ds <= 0 or he <= 0 or hev <= 0:
        raise ValueError("effective factors require positive denominators")
    factors = {"H": h_ds, "E_eff": he / h_ds, "V_eff": hev / he, "Adef_eff": risk / hev, "R_raw_mean": risk}
    factors["identity_relative_error"] = abs(h_ds * factors["E_eff"] * factors["V_eff"] * factors["Adef_eff"] - risk) / max(abs(risk), np.finfo(float).tiny)
    return factors
