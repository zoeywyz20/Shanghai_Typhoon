#!/usr/bin/env bash
set -euo pipefail

ML_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
ML_PYTHON=${HEVA_ML_PYTHON:-/home/wyz/miniconda3/envs/sfincs_physics/bin/python}
PPT_PYTHON=${HEVA_PPT_PYTHON:-python}
THREADS=${HEVA_ML_THREADS:-12}
export PYTHONPATH="$ML_ROOT/.deps:$ML_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS="$THREADS"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/heva-24-comparison-mpl}"

for model in LGBM RF; do
  for task in 'dimension 0' 'indicator 0' 'dimension 5'; do
    read -r feature_set buffer <<< "$task"
    options=(--model "$model" --feature-set "$feature_set" --buffer "$buffer" --threads "$THREADS")
    for fold in 1 2 3 4 5; do
      "$ML_PYTHON" -m ml_shap.ensemble24_comparison fit "${options[@]}" --fold "$fold"
      "$ML_PYTHON" -m ml_shap.ensemble24_comparison explain "${options[@]}" --fold "$fold"
    done
    "$ML_PYTHON" -m ml_shap.ensemble24_comparison assemble "${options[@]}" --fold 1

    if [[ "$buffer" == 0 ]]; then
      "$ML_PYTHON" -m ml_shap.ensemble24_comparison fit "${options[@]}" --fold 0
      if [[ "$model" == 'LGBM' ]]; then
        "$ML_PYTHON" -m ml_shap.ensemble24_comparison explain "${options[@]}" --fold 0
        "$ML_PYTHON" -m ml_shap.ensemble24_comparison assemble "${options[@]}" --fold 0
      fi
    fi
  done
done

for evidence in metrics ale attribution; do
  "$ML_PYTHON" -m ml_shap.ensemble24_slide_results "$evidence" --threads "$THREADS"
done
for figure in validation shap_dimension shap_indicator spatial_attribution; do
  "$ML_PYTHON" -m ml_shap.ensemble24_comparison_figures "$figure"
done
"$PPT_PYTHON" -m ml_shap.ensemble24_comparison_ppt
