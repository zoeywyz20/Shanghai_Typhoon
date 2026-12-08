"""Reopen outputs, independently verify identities, and write the Chinese report."""
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from .ensemble24 import ROOT, RELEASE, SOURCE23, CASES, N_GRID, TOP_N, dump, sha, metrics
from .config import ROOT as LEGACY_ROOT, FEATURE_SETS, INDICATORS


def main():
    frame = pd.read_parquet(ROOT / 'analyze/pooled_dataset.parquet')
    shares = pd.read_csv(ROOT / 'analyze/dimension_group_shares_by_scenario.csv')
    score = pd.read_csv(ROOT / 'analyze/model_metrics.csv')
    pairs = pd.read_csv(ROOT / 'analyze/exposure_cross_scenario_pairs.csv')
    diagnostics = pd.read_csv(ROOT / 'analyze/pre_model_diagnostics.csv')
    norms = pd.read_csv(ROOT / 'analyze/normalization_23_to_24.csv')
    checks = []
    def check(name, condition, detail=''):
        checks.append(dict(check=name, passed=bool(condition), detail=str(detail)))
        if not condition: raise ValueError((name, detail))
    check('24_scenarios_164928_rows', len(frame) == 164928 and set(frame.scenario) == set(CASES))
    check('all_versions_of_grid_in_one_fold', frame.groupby('grid_id').fold.nunique().max() == 1)
    check('all_versions_of_spatial_block_in_one_fold', frame.groupby('spatial_block').fold.nunique().max() == 1)
    check('shares_sum_to_one', np.allclose(shares.groupby(['scenario', 'feature_set', 'mapping', 'buffer']).share.sum(), 1))
    source = pd.read_parquet(RELEASE / 'data/case_grid_model_table.parquet')
    old23 = pd.read_parquet(SOURCE23 / 'data/case_grid_model_table.parquet')
    merged = old23.merge(source, on=['case_id', 'grid_index'], suffixes=('_old', '_new'), validate='one_to_one')
    prior_delta = float(np.abs(merged.R_raw_old - merged.R_raw_new).max())
    check('23_original_risk_fields_exactly_reproduced', prior_delta == 0, prior_delta)
    with xr.open_dataset(RELEASE / 'data/heva_all_cases.nc') as ds:
        check('24_case_heva_netcdf', ds.sizes['case'] == 24 and ds.sizes['grid'] == N_GRID)
        check('netcdf_table_risk_alignment', np.array_equal(ds.R_raw.to_numpy().ravel(), source.R_raw.to_numpy()))
    shap_errors, prediction_ranges = [], []
    for level, buffer, mapping in [('dimension', 0, 'oof'), ('indicator', 0, 'oof'), ('dimension', 5, 'oof'),
                                    ('dimension', 0, 'final'), ('indicator', 0, 'final')]:
        name = (f'pooled_XGB_{level}_raw' + (f'_buffer{buffer}' if buffer else '') if mapping == 'oof'
                else f'final_all24_XGB_{level}_raw')
        table = pd.read_parquet(ROOT / 'SHAP' / f'{name}.parquet')
        features = list(FEATURE_SETS[level])
        check(name + '_row_alignment', table[['scenario', 'grid_id']].equals(frame[['scenario', 'grid_id']]))
        check(name + '_features_match', np.array_equal(table[features], frame[features]))
        predcol = 'OOF_prediction' if mapping == 'oof' else 'fitted_prediction'
        prediction_ranges.append(dict(model=name, mapping=mapping, feature_set=level, buffer=buffer,
            n_rows=len(table), negative_prediction_n=int((table[predcol] < 0).sum()),
            negative_prediction_pct=float(100 * (table[predcol] < 0).mean()),
            prediction_min=float(table[predcol].min()), prediction_max=float(table[predcol].max())))
        values = table[['shap_' + f for f in features]].to_numpy()
        error = float(np.abs(table.expected_value.to_numpy() + values.sum(1) - table[predcol].to_numpy()).max())
        check(name + '_additivity', error < 1e-4, error)
        check(name + '_finite', np.isfinite(values).all() and np.isfinite(table[predcol]).all())
        check(name + '_common_baseline_within_grid', table.groupby('grid_id').expected_value.nunique().max() == 1)
        shap_errors.append(dict(model=name, max_additivity_error=error))
        if mapping == 'oof':
            reference = score[(score.scenario == 'pooled') & (score.feature_set == level) & (score.buffer == buffer)].iloc[0]
            for metric, value in metrics(table.R_raw, table.OOF_prediction).items():
                check(name + '_' + metric, abs(value - reference[metric]) < 1e-12)
        subpairs = pairs[(pairs.feature_set == level) & (pairs.mapping == mapping) & (pairs.buffer == buffer)]
        check(name + '_276_scenario_pairs', len(subpairs) == len(list(itertools.combinations(CASES, 2))))
        for metric in ['spearman', 'jaccard']:
            matrix = pd.read_csv(ROOT / 'analyze' / f'exposure_{mapping}_{level}_buffer{buffer}_{metric}_matrix.csv', index_col=0)
            check(name + '_' + metric + '_matrix_symmetric', np.allclose(matrix, matrix.to_numpy().T) and np.allclose(np.diag(matrix), 1))
    dump(ROOT / 'qa/numerical_verification.json', dict(status='PASS', checks=checks, shap_additivity=shap_errors))
    pd.DataFrame(prediction_ranges).to_csv(ROOT / 'analyze/prediction_range_diagnostics.csv', index=False)
    for item in prediction_ranges:
        if item['mapping'] == 'final':
            card_path = ROOT / 'XGBoost' / f'pooled_XGB_{item["feature_set"]}_raw' / 'model_card.json'
            card = json.loads(card_path.read_text())
            card['prediction_range_diagnostics'] = item
            card['low_risk_limitation'] = 'Unconstrained raw-risk regression can predict below zero; outputs retained for exact SHAP additivity. Prediction CLI flags negatives.'
            dump(card_path, card)
    # Comparison is explicitly across releases, not a controlled case-count-only test.
    previous = pd.read_csv(LEGACY_ROOT / 'paper_selected/dimension_fidelity.csv').rename(columns={'case': 'scenario'})
    previous['release'] = 'five_case_legacy'; previous['feature_set'] = 'dimension';previous['buffer'] = 0
    combined = pd.concat([previous, score[(score.feature_set == 'dimension') & (score.buffer == 0)].assign(release='24_case_current')])
    combined.to_csv(ROOT / 'analyze/five_vs_24_fidelity.csv', index=False)
    oldshare = pd.read_csv(LEGACY_ROOT / 'paper_selected/dimension_shares.csv')
    oldshare.to_csv(ROOT / 'analyze/previous_five_dimension_shares.csv', index=False)
    directions = pd.read_csv(ROOT / 'analyze/shap_direction_checks.csv')
    primary = shares[(shares.feature_set == 'dimension') & (shares.mapping == 'oof') & (shares.buffer == 0)]
    comparison = oldshare.rename(columns={'case': 'scenario', 'share': 'share_five_release'}).merge(
        primary[['scenario', 'dimension', 'share']].rename(columns={'share': 'share_24_release'}),
        on=['scenario', 'dimension'], validate='one_to_one')
    comparison['change_percentage_points'] = 100 * (comparison.share_24_release - comparison.share_five_release)
    comparison.to_csv(ROOT / 'analyze/five_vs_24_dimension_shares.csv', index=False)
    buffer_share = shares[(shares.feature_set == 'dimension') & (shares.mapping == 'oof') & (shares.buffer == 5)]
    supplemental = shares[(shares.feature_set == 'indicator') & (shares.mapping == 'oof') & (shares.buffer == 0)]
    ppairs = pairs[(pairs.feature_set == 'dimension') & (pairs.mapping == 'oof') & (pairs.buffer == 0)]
    bpairs = pairs[(pairs.feature_set == 'dimension') & (pairs.mapping == 'oof') & (pairs.buffer == 5)]
    lines = ['# 24 情景 HEVA—XGBoost—SHAP 更新结果', '',
        '本次使用 case01–case24 的完整 144 h 模拟，合并 24 × 6,872 = **164,928** 个情景—网格记录，训练 HEVA 原始风险代理模型。主分析为四维度 XGBoost 与空间留出 SHAP；18 指标模型作为补充。', '',
        '## 数据补全和计算口径', '',
        '- case24 已从 2024-09-12 00:00 至 09-18 00:00 UTC 的 289 帧半小时 D03 输出提取全部六项气象指标，并完成 HEVA 计算；24 组均通过输入时轴与完整性检查。',
        '- 延续已有 23 组分析：18 指标中 6 个随情景变化、12 个静态；H 含 6 个气象指标及 4 个静态修饰指标，各维度内部等权。ASSET 使用建筑轮廓×高度与网格相交的密度基线，12 个静态归一化端点固定。',
        '- 将 case24 加入后，重新拟合全 24 组共同气象端点及风险显示端点，再统一计算。case24 未扩大任何指标端点，原有 23 组的 R_raw 与原结果逐行完全一致（最大差 0）。',
        '- 输入使用原生 D03 行列与 grid_id，分析网格 291×327 内固定 6,872 格；全情景同一网格的坐标与静态特征一致。case20 延续历史归档及已有强迫身份警示，成员集合属于同一次台风的 FDDA 配置扰动。', '',
        '## 模型与留出设计', '',
        '复用旧脚本的 XGBRegressor：600 棵树，max_depth=4，learning_rate=0.03，min_child_weight=5，subsample=0.8，colsample_bytree=0.8，reg_lambda=1，reg_alpha=0，hist，random_state=42。未搜索参数或施加单调约束。',
        '四维度输入为 FHI、FEI、FVI、FAI（模型字段 F_H/F_E/F_V/F_A）；补充模型输入 18 个归一化指标。scenario、FDDA 系数、网格编号、坐标、区代码、风险及裕度等均不作为预测特征。',
        '沿用 10×10 网格空间块与五折 GroupKFold，共 107 块；一个空间块及同格全部 24 个情景版本只属于一个留出折。每行恰有一份 OOF 预测及相应训练折模型的 TreeSHAP。另以相同测试折排除距离测试格 ≤5 个格距的训练行，得到约 5 km 缓冲验证。', '',
        '| 模型 | 空间缓冲 | OOF R² | MAE | RMSE | Spearman | 各情景热点 Jaccard 范围 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for level, buffer in [('dimension', 0), ('indicator', 0), ('dimension', 5)]:
        m = score[(score.scenario == 'pooled') & (score.feature_set == level) & (score.buffer == buffer)].iloc[0]
        per = score[(score.scenario != 'pooled') & (score.feature_set == level) & (score.buffer == buffer)]
        lines.append(f'| {"四维度" if level == "dimension" else "18 指标"} | {buffer} km | {m.r2:.6f} | {m.mae:.6f} | {m.rmse:.6f} | {m.spearman:.6f} | {per.hotspot_jaccard.min():.3f}–{per.hotspot_jaccard.max():.3f} |')
    primary_range = prediction_ranges[0]
    lines += ['', '热点在每个情景内分别取 688 格；并列时按现有 HEVA 口径优先较大原生 grid_id。所有指标均由 OOF 预测计算。',
        f'低风险端诊断：原始 HEVA 风险均为正，但无输出约束的主模型有 **{primary_range["negative_prediction_n"]:,} 行（{primary_range["negative_prediction_pct"]:.2f}%）** OOF 预测小于零，最小值 {primary_range["prediction_min"]:.6f}。最终全数据四维度模型也存在此现象，完整计数见 prediction_range_diagnostics.csv。保留未截断输出以维护原模型与 SHAP 加性；这些负值应作为代理近零误差标记，不能解释为负的实际风险。预测命令额外输出 HEVA_surrogate_negative 标记。重建图显示包括负预测在内的完整范围。', '',
        '## SHAP 的重要性和分布', '',
        '维度重要性为 mean(abs(SHAP))，四项归一化后相加为 1；18 指标分组先在每行内求带符号 SHAP 和，再计算组的 mean(abs(group sum))，避免将组内相反贡献重复计入。', '',
        '| 情景 | H | E | V | A | 最大维度 |', '|---|---:|---:|---:|---:|---|']
    for case in CASES:
        row = primary[primary.scenario == case].set_index('dimension').share
        lines.append(f'| {case} | {row.H:.3%} | {row.E:.3%} | {row.V:.3%} | {row.A:.3%} | {row.idxmax()} |')
    for label, table in [('主四维度模型', primary), ('18 指标分组模型', supplemental), ('5 km 缓冲四维度模型', buffer_share)]:
        sub = table[table.scenario != 'pooled'].pivot(index='scenario', columns='dimension', values='share')
        count = int(sub.idxmax(axis=1).eq('E').sum())
        lines.append(f'\n{label}中，Exposure 在 **{count}/24** 个情景中最大，E 份额范围 **{sub.E.min():.2%}–{sub.E.max():.2%}**。')
    global_shares = primary[primary.scenario == 'pooled'].set_index('dimension').share
    lines += ['', '全体主模型 OOF 记录的重要性份额：' + '，'.join(f'{g}={global_shares[g]:.2%}' for g in 'HEVA') + '。',
        '主图中四维度各含 164,928 个 SHAP 点；补充 18 指标蜂群图共 2,968,704 个贡献值。全部记录参与，点层仅栅格化，不抽样。红色表示输入值高，蓝色表示输入值低；横轴为相对折基线的有符号贡献，不是事件概率或独立观测效应。', '',
        '## 跨情景空间稳定性', '',
        f'主四维度 OOF 模型的 276 个情景对中，Exposure SHAP 空间 Spearman 为 **{ppairs.spearman.min():.3f}–{ppairs.spearman.max():.3f}**，正向最大 688 格的 Jaccard 为 **{ppairs.top688_jaccard.min():.3f}–{ppairs.top688_jaccard.max():.3f}**。',
        f'5 km 缓冲模型对应 Spearman 为 **{bpairs.spearman.min():.3f}–{bpairs.spearman.max():.3f}**，Jaccard 为 **{bpairs.top688_jaccard.min():.3f}–{bpairs.top688_jaccard.max():.3f}**。两种特征层级及最终单模型的矩阵分别保存，未混用补充模型统计。', '',
        '## 方向检查及解释范围', '',
        '公式 R=H×E×V/max(A,1e-6) 是输入的确定性函数，高 R² 表示对当前 HEVA 方程表面的逼近能力。共同归一化使用完整情景集合，原分块无相邻缓冲；这些结果不构成未知台风或真实灾损的独立预测检验。缓冲 SHAP 已另行计算，保留其不同基线。', '',
        '| 维度 | 主模型输入—SHAP Spearman | 公式期望方向 |', '|---|---:|---|']
    for g in 'HEVA':
        row = directions[(directions.scenario == 'pooled') & (directions.mapping == 'oof') & (directions.buffer == 0) & (directions.dimension == g)].iloc[0]
        lines.append(f'| {g} | {row.feature_shap_spearman:.3f} | {"递减" if g == "A" else "递增"} |')
    lines += ['', 'SHAP 依赖关联不能证明严格单调响应或因果关系；未通过强行约束得到 Exposure 排序。跨情景重要性与地图稳定性支持将 Exposure 描述为这套 HEVA 风险表面的持续空间贡献来源。', '',
        '## 与旧五情景结果比较', '',
        f'旧主模型 pooled R²={previous.loc[previous.scenario == "pooled", "r2"].iloc[0]:.6f}，本次24情景主模型 R²={score.loc[(score.scenario == "pooled") & (score.feature_set == "dimension") & (score.buffer == 0), "r2"].iloc[0]:.6f}。',
        '旧五情景发布版与当前24情景基线还存在共同气象端点范围和 ASSET 质心分配/网格相交口径差异。对照数值作为两个发布版本的描述，不将全部差异归因于情景数量。旧五情景模型与结果保持原样。', '',
        '## 可加载模型与结果文件', '',
        '- `XGBoost/pooled_XGB_dimension_raw/final_all24.ubj`：全部 24 情景拟合的四维度代理模型；同目录 model_card.json 包含特征顺序、参数及数据指纹。',
        '- `XGBoost/pooled_XGB_indicator_raw/final_all24.ubj`：18 指标代理模型。两者都可用 XGBRegressor.load_model() 加载。',
        '- `SHAP/pooled_*.parquet`：用于验证和主分析的留出预测及 SHAP；`SHAP/final_all24_*.parquet`：统一最终模型在全部行上的拟合预测及 SHAP，两类映射分别标注。最终模型训练拟合指标不替代 OOF 验证指标。',
        '- `analyze/`：数据、折分、24 情景性能、重要性、276 对空间稳定性、完整矩阵及本汇总；`figures/`：PDF、SVG、600 dpi PNG/TIFF；`qa/`：数据、加性和图件核验。', '',
        f'数值完整性检查 **{len(checks)} 项通过**；所有 SHAP 最大加性误差小于 1e-4，具体值见 qa/numerical_verification.json。图件核验另见 qa/figure_qa.csv。', '']
    (ROOT / 'analyze/results_summary.md').write_text('\n'.join(lines))
    print('VERIFIED', len(checks), 'checks; report written', flush=True)


if __name__ == '__main__':
    main()
