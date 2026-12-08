"""Exact path-dependent forest SHAP with a checked native batch evaluator."""

import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from .ensemble24 import sha
from .shap_analysis import heldout_shap


def native_evaluator():
    source = Path(__file__).with_suffix('.cpp')
    cache = Path(os.environ.get('HEVA_RF_NATIVE_CACHE', '/tmp/heva-rf-tree-shap'))
    cache.mkdir(parents=True, exist_ok=True)
    binary = cache / f'{sha(source)}.so'
    with binary.with_suffix('.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not binary.exists():
            temporary = binary.with_suffix('.tmp')
            subprocess.run(['g++', '-std=c++17', '-O3', '-march=native', '-fopenmp', '-fPIC',
                            '-shared', str(source), '-o', str(temporary)], check=True)
            temporary.replace(binary)

    native = ctypes.CDLL(str(binary)).heva_rf_tree_shap
    ints = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    native.argtypes = [ctypes.c_int, ints, ints, ints, doubles, doubles, doubles, ctypes.c_double,
                       ctypes.c_int, ctypes.c_int, doubles, doubles, doubles, doubles, ctypes.c_int]
    native.restype = None
    return native


def evaluate_forest(forest, x, threads, *, progress=False, checkpoint=None):
    native = native_evaluator()
    x_numeric = np.asarray(x, dtype=np.float32, order='C').astype(np.float64)
    rows, columns = x_numeric.shape
    if columns not in (4, 18) or not np.isfinite(x_numeric).all():
        raise ValueError('This evaluator requires the complete numeric 4- or 18-feature inputs')
    # The integrand for an individual feature has maximum degree p-1.
    nodes, weights = np.polynomial.legendre.leggauss(columns // 2)
    quadrature = (nodes + 1) / 2
    weights /= 2
    shap = np.zeros_like(x_numeric)
    expected = 0.
    completed = 0
    tree_weight = 1 / len(forest.estimators_)
    signature = None
    if checkpoint is not None:
        x_hash = hashlib.sha256(x_numeric.view(np.uint8)).hexdigest()
        signature = f'{sha(Path(__file__).with_suffix(".cpp"))}:{len(forest.estimators_)}:{x_hash}'
        if checkpoint.exists():
            with np.load(checkpoint, allow_pickle=False) as state:
                if state['signature'].item() != signature or state['values'].shape != shap.shape:
                    raise ValueError(f'Incompatible RF SHAP checkpoint: {checkpoint}')
                shap = state['values']
                expected = float(state['expected'].item())
                completed = int(state['completed'].item())
            if not 0 <= completed <= len(forest.estimators_) or not np.isfinite(shap).all():
                raise ValueError(f'Invalid RF SHAP checkpoint: {checkpoint}')
            print(f'Resuming RF SHAP after tree {completed}', flush=True)
    start = time.monotonic()
    for index, estimator in enumerate(forest.estimators_[completed:], completed + 1):
        tree = estimator.tree_
        value = np.ascontiguousarray(tree.value[:, 0, 0])
        native(tree.node_count, np.ascontiguousarray(tree.children_left, dtype=np.int64),
               np.ascontiguousarray(tree.children_right, dtype=np.int64),
               np.ascontiguousarray(tree.feature, dtype=np.int64),
               np.ascontiguousarray(tree.threshold), np.ascontiguousarray(tree.weighted_n_node_samples),
               value, tree_weight, rows, columns, x_numeric, shap, quadrature, weights, threads)
        expected += tree_weight * value[0]
        if checkpoint is not None and (index % 10 == 0 or index == len(forest.estimators_)):
            pending = checkpoint.with_name(f'.{checkpoint.name}.{os.getpid()}.tmp')
            try:
                with pending.open('wb') as stream:
                    np.savez(stream, values=shap, expected=expected, completed=index, signature=signature)
                pending.replace(checkpoint)
            finally:
                pending.unlink(missing_ok=True)
        if progress and (index == 10 or index % 100 == 0):
            print(f'RF SHAP trees {index}/{len(forest.estimators_)} in {time.monotonic() - start:.1f} s',
                  flush=True)
    return shap, expected


def explain_forest(forest, x, prediction, threads, checkpoint):
    sample = np.unique(np.r_[prediction.argmin(), prediction.argmax(),
                             np.random.default_rng(42).choice(len(x), 12, replace=False)])
    values, expected = evaluate_forest(forest, x, threads, progress=True, checkpoint=checkpoint)
    check, base, error = heldout_shap(forest, x.iloc[sample], prediction[sample])
    np.testing.assert_allclose(values[sample], check, atol=1e-9, rtol=0)
    np.testing.assert_allclose(expected, base, atol=1e-10, rtol=0)
    print('RF TreeSHAP reference verified', len(sample), float(np.abs(values[sample] - check).max()), flush=True)
    return values, expected, dict(
        method='Exact path-dependent SHAP by Gauss–Legendre integration of the tree game',
        reference='shap.TreeExplainer on the fitted scikit-learn RandomForestRegressor',
        reference_rows=len(sample), reference_max_abs_shap_delta=float(np.abs(values[sample] - check).max()),
        reference_max_additivity_error=float(error.max()),
    )
