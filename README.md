# Shanghai_Typhoon

上海台风贝碧嘉的 24 组 WRF–FDDA 配置及 HEVA 风险建模源码。机器学习部分比较随机森林、XGBoost 和 LightGBM 在同一空间五折下重构 HEVA 原始风险的表现，并计算折外 SHAP、ALE 和潜在热点指标。

## 工作流

| 步骤 | 代码入口 |
| --- | --- |
| 上游 WRF 数据核对、风雨指标提取及 HEVA 计算 | [24 情景运行入口](WRF-4.3.3/9-3-1-new/outputs/fdda_heva_24cases/run.py) · [分析配置](WRF-4.3.3/9-3-1-new/outputs/fdda_heva_24cases/config/analysis_config.yaml) |
| 归一化、HEVA 计算与风险建模表 | [24 情景分析](WRF-4.3.3/9-3-1-new/outputs/fdda_heva_24cases/scripts/analysis.py) · [HEVA 源模块](ESA_DATA/dynamic_heva/src/dynamic_heva) |
| 建模表准备、空间五折及原 24 情景 XGBoost 结果 | [XGBoost 原流程](ESA_DATA/ML/cases24/run_all.sh) · [特征与折分](ESA_DATA/ML/ml_shap/spatial_cv.py) · [XGBoost 训练与汇总](ESA_DATA/ML/ml_shap/ensemble24.py) |
| 随机森林、LightGBM 训练，折外预测和 SHAP | [三模型对比入口](ESA_DATA/ML/cases24/run_three_models.sh) · [固定模型设置](ESA_DATA/ML/ml_shap/models.py) · [逐折训练与归因](ESA_DATA/ML/ml_shap/ensemble24_comparison.py) · [随机森林 SHAP 数值内核](ESA_DATA/ML/ml_shap/ensemble24_rf_shap.cpp) |
| 性能指标、ALE、空间归因和热点识别 | [结果分析脚本](ESA_DATA/ML/ml_shap/ensemble24_slide_results.py) |
| 对照图及五页结果 PPT | [对照图脚本](ESA_DATA/ML/ml_shap/ensemble24_comparison_figures.py) · [PPT 生成脚本](ESA_DATA/ML/ml_shap/ensemble24_comparison_ppt.py) |
| 补充诊断 | [训练与空间留出误差](ESA_DATA/ML/cases24/diagnostics/fold_train_vs_holdout.py) · [二阶 ALE 与 HEVA 公式对照](ESA_DATA/ML/cases24/diagnostics/ale_against_heva.py) |

## 运行所需输入与环境

- 上游流程读取本地 WRF 输出、冻结的 HEVA 静态基线、区划与建筑数据，以及已有风雨指标缓存。路径和来源由分析配置及脚本中的本地目录定义。上游生成 `data/case_grid_model_table.parquet` 后，用 `ml_shap.ensemble24 prepare` 整理训练输入和空间折。
- 三模型对比入口读取 `cases24/analyze/pooled_dataset.parquet`、已保存的 XGBoost 折索引和模型。提供这些前置文件后，在 `ESA_DATA/ML` 下运行 `bash cases24/run_three_models.sh`。输出按算法写入 `cases24` 下各模型目录，汇总表和图件写入 `cases24/analyze/three_models/`。
- 原分析使用 Python 3.11、scikit-learn 1.9.0、XGBoost 3.2.0、LightGBM 4.7.0 和 SHAP 0.50.0。上游还使用 NumPy、Pandas、SciPy、Xarray、netCDF4、PyArrow、GeoPandas、Rasterio 和 PyProj。图件使用 Matplotlib 和 PyMuPDF，幻灯片使用 python-pptx。随机森林精确 SHAP 需要支持 OpenMP 的 `g++`。
- 脚本保留了原运行环境的绝对路径。迁移到其他环境时按实际目录调整脚本和 YAML 中的路径，并配置冻结输入。对比入口支持 `HEVA_ML_PYTHON`、`HEVA_PPT_PYTHON` 和 `HEVA_ML_THREADS`。
- 图件与 PPT 核验用到的 Nature Skills 工具保存在 [third_party/nature-skills](third_party/nature-skills)。重现原质检环境时，将对应工具放到制图脚本引用的技能目录，或按实际环境调整其路径。工具来源为 [Yuan1z0825/nature-skills](https://github.com/Yuan1z0825/nature-skills)，附带 [上游许可](third_party/nature-skills/LICENSE)。
