#!/usr/bin/env bash
set -euo pipefail
ML24_ROOT=/home/wyz/wrf/ESA_DATA/ML
ML24_PY=/home/wyz/miniconda3/envs/sfincs_physics/bin/python
ML24_HEVA=/home/wyz/wrf/WRF-4.3.3/9-3-1-new/outputs/fdda_heva_24cases
export PYTHONPATH="${ML24_ROOT}/.deps:${ML24_ROOT}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=16
for stage in audit extract compute; do
  "${ML24_PY}" "${ML24_HEVA}/run.py" --stage "${stage}"
done
"${ML24_PY}" -m ml_shap.ensemble24 prepare
for level in dimension indicator; do
  taskset -c "${ML24_CPUS:-24-39}" "${ML24_PY}" -u -m ml_shap.ensemble24 train --feature-set "${level}"
done
taskset -c "${ML24_CPUS:-24-39}" "${ML24_PY}" -u -m ml_shap.ensemble24 train --feature-set dimension --buffer 5
"${ML24_PY}" -m ml_shap.ensemble24 summarize
"${ML24_PY}" -m ml_shap.ensemble24_report
"${ML24_PY}" -m ml_shap.ensemble24_figures
"${ML24_PY}" -m ml_shap.ensemble24_qa
