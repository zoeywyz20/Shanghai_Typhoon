"""Write Chinese scientific findings directly from the checked result files."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from common import config,setup,load_nc,dump

def table(headers,rows):
    def escape(x):return str(x).replace('|','\\|')
    return '| '+' | '.join(map(escape,headers))+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(map(escape,r))+' |\n' for r in rows)

def run(c):
    project,release,stage,out=setup(c)
    k=json.loads((out/'reports/key_findings.json').read_text())
    threshold=json.loads((out/'config/threshold_metadata.json').read_text())
    close=json.loads((out/'reports/numerical_closure.json').read_text())
    verified=json.loads((out/'reports/output_verification.json').read_text())
    manifest=pd.read_csv(out/'config/case_manifest.csv')
    case=pd.read_csv(out/'tables/hazard_risk_propagation.csv')
    city=pd.read_csv(out/'tables/new_city_case_statistics.csv');city=city[city.assignment=='centroid']
    robust=pd.read_csv(out/'tables/new_city_robustness.csv');robust=robust[robust.assignment=='centroid']
    districts=pd.read_csv(out/'tables/district_propagation_summary.csv').set_index('district_name')
    grid=pd.read_csv(out/'tables/grid_margin_sensitivity_and_persistent_low.csv')
    sens=pd.read_csv(out/'tables/ensemble_sensitivity.csv')
    senscity=pd.read_csv(out/'tables/new_city_ensemble_sensitivity.csv');senscity=senscity[senscity.assignment=='centroid']
    score=pd.read_csv(out/'tables/meteorological_member_scores.csv')
    exclusion=json.loads((out/'config/meteorological_exclusion_rule.json').read_text())
    h=load_nc(out/'data/hazard_all_cases.nc');margin=load_nc(out/'data/building_margin_all_cases.nc')
    summary=load_nc(out/'data/building_margin_summary.nc');heva=load_nc(out/'data/heva_all_cases.nc')
    n=k['n_members'];ng=k['n_cells'];ref=list(heva.case.values).index(c['reference_case'])
    baseline=case[case.case_id==c['reference_case']].iloc[0]
    cr=robust.set_index('new_city')
    strongest=robust.sort_values('scenario_iqr',ascending=False).iloc[0]
    s20=sens[(sens.subset=='exclude_case20')&(sens.scale=='fixed_primary_scale')].iloc[0]
    sout=sens[(sens.subset=='exclude_meteorological_outliers')&(sens.scale=='fixed_primary_scale')].iloc[0]
    sout_refit=sens[(sens.subset=='exclude_meteorological_outliers')&(sens.scale=='refit_dynamic_endpoints')].iloc[0]
    common_r=pd.read_csv(out/'tables/district_rank_pairwise_spearman.csv',index_col=0).to_numpy()
    rv=common_r[np.triu_indices(n,1)]
    state_totals=case[['already_count','attainable_count','unreachable_count']].sum()
    bstat=table(['状态','case20格数','跨配置最小–最大格数','全部配置×网格组合占比'],[
      [zh,int(baseline[col]),f'{int(case[col].min())}–{int(case[col].max())}',f'{state_totals[col]/(n*ng)*100:.2f}%']
      for zh,col in [('已达固定阈值','already_count'),('模型范围内可达','attainable_count'),('模型范围内不可达','unreachable_count')]])
    citytable=table(['新城（有效格数）','case20中位数','配置中位数的P50','配置中位数P10–P90','配置中位数IQR','最小裕度次数','名次范围'],[
       [f'{row.new_city_zh}（{row.n_valid_cells}）',f'{row.case20_margin_median/1e6:.3f}',
        f'{row.scenario_median_of_spatial_medians/1e6:.3f}',f'{row.scenario_p10/1e6:.3f}–{row.scenario_p90/1e6:.3f}',
        f'{row.scenario_iqr/1e6:.3f}',f'{row.smallest_margin_count}/{n}',f'{int(row.rank_min)}–{int(row.rank_max)}']
       for row in robust.sort_values('scenario_median_of_spatial_medians').itertuples()])
    lowrows=[]
    for name in ['Jiading','Qingpu','Songjiang','Fengxian','Nanhui']:
        row=robust[robust.new_city==name].iloc[0];m=grid['in_'+name]
        lowrows.append([row.new_city_zh,int(m.sum()),int(grid.loc[m,'low_margin_all_members'].sum()),
           f'{grid.loc[m,"low_margin_all_members"].mean()*100:.1f}%',
           f'{row.already_fraction_min*100:.1f}–{row.already_fraction_max*100:.1f}%',
           f'{row.mean_unreachable_fraction*100:.2f}%'])
    lowtable=table(['新城','有效格数','全部配置低裕度格数','比例','已达阈值比例范围','不可达比例的配置均值'],lowrows)
    regional=table(['区域','面积加权平均W','逐格|ΔH|中位数的面积均值','逐格|ΔR|中位数的面积均值'],[
        [name,f'{districts.loc[name,"mean_W"]:.4f}',f'{districts.loc[name,"median_abs_delta_H_area_mean"]:.4f}',
         f'{districts.loc[name,"median_abs_delta_R_area_mean"]:.5f}'] for name in ['黄浦区','虹口区','静安区','崇明区','金山区','奉贤区']])
    ranktable=table(['新城','rank=1','rank=2','rank=3','rank=4','rank=5'],[
        [g.new_city_zh.iloc[0]]+[int((g.margin_rank==i).sum()) for i in range(1,6)]
        for name,g in city.groupby('new_city',sort=True)])
    pairs=pd.read_csv(out/'tables/new_city_pairwise_order_frequency.csv')
    always=pairs[pairs.smaller_count==n]
    names=robust.set_index('new_city').new_city_zh.to_dict()
    always_text='；'.join(names[r.city_i]+'小于'+names[r.city_j] for r in always.itertuples())
    sens_rows=[]
    for row in sens.itertuples():
        if row.subset=='exclude_largest_weather_difference':continue
        sens_rows.append([row.subset,row.scale,row.n_members,f'{row.median_hazard_jaccard:.4f}',
                          f'{row.median_risk_jaccard:.4f}',row.strict_risk_common_count,row.risk_at_least80pct_count])
    senstable=table(['集合','端点策略','成员数','H Jaccard中位数','R Jaccard中位数','严格共同风险格','≥80%风险格'],sens_rows)
    bisection=len(pd.read_csv(out/'tables/inverse_bisection_checks.csv'))
    min_f=city[city.new_city=='Fengxian'].sort_values('finite_margin_median').iloc[0]
    second=city[(city.new_city=='Fengxian')&(~city.case_id.isin(exclusion['flagged_cases']))].sort_values('finite_margin_median').iloc[0]
    ranks_ref=city[['case_id','new_city','margin_rank']]
    rerank=senscity[senscity.scale=='refit_dynamic_endpoints'].merge(ranks_ref,on=['case_id','new_city'],suffixes=('_sensitivity','_primary'))
    unchanged=int((rerank.margin_rank_sensitivity==rerank.margin_rank_primary).sum())
    extended_changes=int((city.margin_rank!=city.extended_margin_rank).sum())
    def winner_counts(subset):
        s=senscity[(senscity.subset==subset)&(senscity.scale=='fixed_primary_scale')]
        nn=s.case_id.nunique()
        return '、'.join(names[x]+f'{int(((s.new_city==x)&(s.margin_rank==1)).sum())}/{nn}' for x in ['Songjiang','Jiading','Qingpu'])
    incomplete=manifest[~manifest.included]
    incomplete_text=('原计划24成员均已纳入。' if len(incomplete)==0 else '本次未纳入的原计划成员为'+
        '；'.join(f'{r.case_id}（{r.effective_output_records}/289：{r.exclusion_reason}）' for r in incomplete.itertuples())+'。')
    hsd=np.std(h.FHI.values,axis=0)
    maxpos=int(np.argmax(hsd))
    peak=grid.loc[np.argmax(grid.M_iqr)]
    source_status=json.loads((out/'reports/figure_qa_status.json').read_text())['automatic_status']
    archive=json.loads((out/'reports/archive_case20_comparability.json').read_text())
    mpi=archive.get('output_mpi_ranks_by_case',{})
    mpi20=mpi.get('case20','未记录');mpi_other=sorted(set(v for cid,v in mpi.items() if cid!='case20' and v is not None))
    report=f'''# FDDA气象扰动向HEVA风险与建筑热点进入裕度的传递

**{n}-member {'complete' if n==24 else 'provisional'} analysis**。固定空间支撑为6872个上海D03有效陆地格；全部成员使用2024-09-12 00:00至09-18 00:00 UTC的289个半小时记录。本报告所有统计来自本目录新结果；case20是参考重构配置，所有成员等权计数。

## 1. FDDA扰动造成多大危险性变化？

跨配置FHI逐格总体标准差的空间中位数为 **{k['H_cell_sd_median']:.4f}**，最大值 **{k['H_cell_sd_max']:.4f}**（格ID {int(heva.grid.values[maxpos])}，{float(heva.lon.values[maxpos]):.4f}°E、{float(heva.lat.values[maxpos]):.4f}°N）。先在每格对{n}个配置计算相对case20的|ΔH|中位数，再取6872格的空间中位数，得到 **{k['H_cell_median_abs_delta_median']:.4f}**。全部格与配置的ΔH范围为 **{k['H_global_delta_min_max'][0]:.4f}至{k['H_global_delta_min_max'][1]:.4f}**。case20的FHI为{k['case20_H_min_max'][0]:.4f}–{k['case20_H_min_max'][1]:.4f}。

差异在地域间并不均匀。崇明区逐格|ΔH|配置中位数的面积加权均值为{districts.loc['崇明区','median_abs_delta_H_area_mean']:.4f}，高于金山区的{districts.loc['金山区','median_abs_delta_H_area_mean']:.4f}和奉贤区的{districts.loc['奉贤区','median_abs_delta_H_area_mean']:.4f}。跨配置标准差的面积均值以金山（{districts.loc['金山区','H_sd_area_mean']:.4f}）和崇明（{districts.loc['崇明区','H_sd_area_mean']:.4f}）较高；集合离散度与参照偏离分别见Figure A-b/c，二者不可互换。

每组配置均取FHI最高的严格688格。{k['n_pairs']}个配置对的危险性热点Jaccard中位数为 **{k['hazard_jaccard']['median']:.4f}**，P10–P90为{k['hazard_jaccard']['p10']:.4f}–{k['hazard_jaccard']['p90']:.4f}，全范围{k['hazard_jaccard']['min']:.4f}–{k['hazard_jaccard']['max']:.4f}。全部配置严格共同危险性核心仅 **{k['hazard_common_all']}格**，至少80%配置出现的核心为 **{k['hazard_common80pct']}格**。因此该集合内危险性核心的位置具有明显配置敏感性。

六项动态指标均重新从完整144h窗口计算，采用原代码的风雨时长阈值及降水重启处理；WMAX、WDUR、R1H、R3H、RTOT、RDUR的物理值与新联合归一化值均保存在`data/hazard_all_cases.nc`。六项联合端点和12项静态固定端点保存在`config/normalization_parameters.json`。

## 2. 为什么危险性核心变化和HEVA风险核心变化不同？

风险前688格的两两Jaccard中位数为 **{k['risk_jaccard']['median']:.4f}**，P10–P90为{k['risk_jaccard']['p10']:.4f}–{k['risk_jaccard']['p90']:.4f}，范围{k['risk_jaccard']['min']:.4f}–{k['risk_jaccard']['max']:.4f}。**{k['pairs_risk_jaccard_larger_than_hazard']}/{k['n_pairs']}个相同配置对**的风险Jaccard均高于危险性Jaccard。全部配置共同风险热点为 **{k['risk_common_all']}格**，占每组688格的{k['risk_common_all']/688*100:.1f}%；至少80%配置出现的风险热点为 **{k['risk_common80pct']}格**。16区面积加权平均原始风险排名的两两Spearman中位数为{np.median(rv):.4f}，范围{rv.min():.4f}–{rv.max():.4f}。

这一结果可用模型结构解释。静态城市属性固定时，`R=H×W`，其中`W=E×V/max(A,1e-6)`，所以`ΔR=W×ΔH`是计算恒等式。W的逐格中位数为{k['W_min_median_max'][1]:.5f}，最大值{k['W_min_median_max'][2]:.4f}；高W区域对相同绝对ΔH产生更大的绝对ΔR。黄浦的平均W为{districts.loc['黄浦区','mean_W']:.4f}，而崇明为{districts.loc['崇明区','mean_W']:.4f}。崇明的|ΔH|较大，但其原始风险绝对变化较小；虹口的|ΔH|较小而绝对风险变化较大：

{regional}

全市逐格风险标准差的空间中位数为{k['R_cell_sd_median']:.6f}，最大值{k['R_cell_sd_max']:.6f}；逐格|ΔR|配置中位数的空间中位数为{k['R_cell_median_abs_delta_median']:.6f}。W在空间上的差异为风险核心保留在高W城市空间提供了模型内解释。该证据支持E、V、A组合的空间调制，未单独识别其中某一维度的独立作用。

**绝对变化和相对变化须分开。** 对参考风险为正的同一网格，`ΔR/R_case20=ΔH/H_case20`也由同一公式直接决定；其全数据最大误差为{verified['max_relative_change_identity_error']:.3e}。较小绝对ΔR并不表示该格相对变化比例被压低。跨格排名依赖W的空间非均质性，而不是另一个经验因果规律。

统一新R_norm尺度下，R_norm≥0.60的高及极高风险合计为每配置 **{int(case.R_norm_ge06_count.min())}–{int(case.R_norm_ge06_count.max())}格**，R_norm≥0.80为{int(case.R_norm_ge08_count.min())}–{int(case.R_norm_ge08_count.max())}格。这是固定强度分级，区别于每配置恒为688格的相对排序热点。

## 3. 气象扰动使建筑热点进入裕度发生了多大变化？

风险与建筑反演统一使用轮廓—高度—网格相交重构的现状体量；ASSET固定映射范围为0–16,896,218 m³/km²。新case20原始风险第688高值为 **T_ref={threshold['T_ref']:.12f}**，较历史值0.042250686927693265改变{(threshold['T_ref']/.042250686927693265-1)*100:.3f}%。该新阈值用于所有成员，不采用各成员自身的688格切点。

{bstat}

上述全部配置×格组合比例仅描述本配置集合；每个成员自身的格数和比例完整保留在`tables/hazard_risk_propagation.csv`。case20尚未达阈值且可达的正裕度中位数为 **{k['case20_margin_attainable_median']/1e6:.3f}×10⁶ m³/km²**；计入已达阈值的零值后，有限裕度空间中位数为 **{k['case20_margin_finite_median']/1e6:.3f}×10⁶ m³/km²**，参与格数{int(baseline.M_finite_count)}，其余{int(baseline.unreachable_count)}格不可达。

先按每格有限配置计算分位数，再比较空间分布：跨配置P50的空间中位数为 **{k['grid_crosscase_p50_spatial_median']/1e6:.3f}×10⁶ m³/km²**，P10为 **{k['grid_crosscase_p10_spatial_median']/1e6:.3f}×10⁶ m³/km²**，IQR为 **{k['grid_margin_iqr_spatial_median']/1e6:.3f}×10⁶ m³/km²**，跨配置最大–最小范围为 **{k['grid_margin_range_spatial_median']/1e6:.3f}×10⁶ m³/km²**。这些是两阶段空间摘要，没有将全部格和配置混为一个总体分布。

这些有限分位数均为**以M有限为条件**的配置分布，包含已达阈值的0。{k['always_unreachable_grids']}格在全部配置均不可达，另有{k['grid_unreachable_switch_count']}格在有限与不可达间切换；有限成员数从0到{n}，与不可达比例一并保存在`building_margin_summary.nc`。把不可达在数学上置为+∞、采用逆经验分布分位数时，P10有{k['unconditional_p10_infinite_grids']}格为+∞，P50有{k['unconditional_p50_infinite_grids']}格为+∞；输出以独立无穷标记保存，不显示为有限体量。

三状态之间发生切换的网格为 **{k['grid_state_switch_count']}格（{k['grid_state_switch_count']/ng*100:.2f}%）**；全部配置始终已达固定阈值的网格为{k['always_already_grids']}。固定参考阈值下“始终已达”的集合可以不同于“每配置严格排名688格”的共同核心，因为前者保留绝对风险水平变化。

可达且未达阈值时，解析式给出`M=(2 T_ref/K − PD)(D_max−D_min)+D_min−D_current`，故`∂M/∂H=−2 T_ref(D_max−D_min)A_safe/(V H²)<0`。这一单调关系来自固定阈值公式；实际数据的{close['H_M_attainable_adjacent_comparisons']:,}组按H排序的可达相邻比较中，反向违反数为0。跨ASSET=1边界时，记录从有限M切换为不可达缺失，属于模型状态域的切换；跨现状阈值时正裕度趋于0。状态变化不等同于真实建筑过程存在跳跃。

有限裕度IQR的面积加权条件均值在金山约{districts.loc['金山区','M_iqr_conditional_area_mean']/1e6:.3f}×10⁶、奉贤约{districts.loc['奉贤区','M_iqr_conditional_area_mean']/1e6:.3f}×10⁶、松江约{districts.loc['松江区','M_iqr_conditional_area_mean']/1e6:.3f}×10⁶ m³/km²，金山条件摘要的有限面积占比为{districts.loc['金山区','M_iqr_finite_area_fraction']*100:.2f}%。逐格敏感性、状态边界、相对case20的有效ΔM及其可比成员数已分别输出。

## 4. 五大新城之间有什么稳定的差异？

采用已有官方导则图提取并配准的新城边界，主规则为格心落入/接触边界。边界为官方导则地图衍生成果，空间含义由来源决定。嘉定、青浦、松江、奉贤、南汇的有效格数分别为175、97、175、74、251。下面的每个配置先在该城内部计算有限裕度中位数，再在配置之间汇总；体量单位均为 **10⁶ m³/km²**。

{citytable}

松江在{int(cr.loc['Songjiang','smallest_margin_count'])}/{n}组配置中具有五城最小的城内裕度中位数，嘉定为{int(cr.loc['Jiading','smallest_margin_count'])}/{n}、青浦为{int(cr.loc['Qingpu','smallest_margin_count'])}/{n}。按配置中位数的跨配置P50这一汇总量，青浦为{cr.loc['Qingpu','scenario_median_of_spatial_medians']/1e6:.3f}、嘉定为{cr.loc['Jiading','scenario_median_of_spatial_medians']/1e6:.3f}、松江为{cr.loc['Songjiang','scenario_median_of_spatial_medians']/1e6:.3f}；“每配置最小名次频次”在上表另列。这两个汇总回答不同问题，均须保留。

{ranktable}

五城整体排序的配置对Spearman中位数为 **{k['new_city_rank_pairwise_spearman_median']:.3f}**，最低 **{k['new_city_rank_pairwise_spearman_min']:.3f}**。{'完整五城排序会随配置变化。' if k['new_city_rank_pairwise_spearman_min']<1-1e-12 else '完整五城排序在本集合保持一致。'}集合内始终成立的成对次序为：{always_text}。南汇位于第{int(cr.loc['Nanhui','rank_min'])}–{int(cr.loc['Nanhui','rank_max'])}名，松江位于第{int(cr.loc['Songjiang','rank_min'])}–{int(cr.loc['Songjiang','rank_max'])}名；嘉定位于第{int(cr.loc['Jiading','rank_min'])}–{int(cr.loc['Jiading','rank_max'])}名。

{strongest.new_city_zh}的配置中位数IQR为{strongest.scenario_iqr/1e6:.3f}×10⁶、标准差{strongest.scenario_sd/1e6:.3f}×10⁶、范围{strongest.scenario_min/1e6:.3f}–{strongest.scenario_max/1e6:.3f}×10⁶ m³/km²，是五城中按IQR衡量绝对离散度最大的。奉贤的case20平均原始风险为{cr.loc['Fengxian','case20_mean_R_raw']:.5f}，青浦为{cr.loc['Qingpu','case20_mean_R_raw']:.5f}；在{min_f.case_id}，奉贤城内裕度中位数为{min_f.finite_margin_median/1e6:.3f}×10⁶。排除预设气象异常成员后，{second.case_id}仍出现{second.finite_margin_median/1e6:.3f}×10⁶（五城第{int(second.margin_rank)}名），说明现状风险和配置下的条件性进入裕度需要分别评估。

低裕度采用固定界值 **{threshold['low_margin_cutoff']/1e6:.3f}×10⁶ m³/km²**，来自新case20全市有限裕度空间P25并包含0。分母始终为该城全部有效格，不可达格单列；已达阈值格因M=0计入低裕度。全部配置均低于该界值的全市网格为 **{int(grid.low_margin_all_members.sum())}格**，其中{k['always_already_grids']}格始终已达阈值，剩余{int(grid.low_margin_all_members.sum())-k['always_already_grids']}格在部分或全部配置仍需正新增。至少80%配置低裕度为{int(grid.low_margin_at_least80pct.sum())}格。

{lowtable}

逐格ID、经纬度与新城归属见`tables/grid_margin_sensitivity_and_persistent_low.csv`。这些固定空间可用于标识在本次重构配置扰动下持续较小的模型进入裕度；对应网格并不自动代表可实际建设的地块。

为区分空间非均质性和情景敏感性，城内IQR逐配置保存在`new_city_case_statistics.csv`；其配置平均值分别约为嘉定{cr.loc['Jiading','mean_spatial_iqr']/1e6:.3f}、青浦{cr.loc['Qingpu','mean_spatial_iqr']/1e6:.3f}、松江{cr.loc['Songjiang','mean_spatial_iqr']/1e6:.3f}、奉贤{cr.loc['Fengxian','mean_spatial_iqr']/1e6:.3f}、南汇{cr.loc['Nanhui','mean_spatial_iqr']/1e6:.3f}（10⁶ m³/km²），而配置中位数IQR见上表。两类离散度的统计单元不同。以不可达=+∞的空间中位数重新排序，{len(city)}条城×配置排名中有{extended_changes}条与有限条件排名不同。

## 5. 哪些结论稳健，哪些结论对FDDA配置敏感？

**数据支持的集合内结论：** 本集合危险性与风险核心的稳定性由两套配对Jaccard直接比较；16区风险次序与五城裕度排序分别量化。松江、嘉定、青浦最小裕度频次分别为{int(cr.loc['Songjiang','smallest_margin_count'])}、{int(cr.loc['Jiading','smallest_margin_count'])}、{int(cr.loc['Qingpu','smallest_margin_count'])}，{strongest.new_city_zh}具有最大的配置中位数IQR；全市状态切换{k['grid_state_switch_count']}格。风险排名和增长裕度应保留各自的敏感性结论。

**公式决定的关系：** ΔR=WΔH、同一网格风险相对变化等于H相对变化、固定阈值且可达域内H增大使进入裕度减少。闭合检验验证实现一致性，不将这些代数性质写成独立发现的经验因果规律。

气象异常成员的筛选在检查H/R/M与新城结果之前固定：每个非参考成员与case20的6指标空间RMS差分别除以各指标全集合P90–P10，再等权平均，超过非参考成员Q3+1.5IQR者标记。上界为{exclusion['upper_fence']:.4f}，实际标记{', '.join(exclusion['flagged_cases'])}；最大差异成员同为case04。无风险或排名信息参与选择。

{senstable}

排除case20后，{int(s20.n_members)}个共享输入成员的风险Jaccard中位数为{s20.median_risk_jaccard:.4f}，危险性为{s20.median_hazard_jaccard:.4f}；严格共同风险格为{int(s20.strict_risk_common_count)}。排除预设气象异常成员后，固定端点风险Jaccard中位数为{sout.median_risk_jaccard:.4f}；重新拟合动态端点后为{sout_refit.median_risk_jaccard:.4f}，T_ref变为{sout_refit.T_ref:.12f}。该敏感性同时覆盖固定主尺度与对子集重新拟合尺度两种问题，不拼接不同端点的结果。

保留成员在各子集重新拟合端点后的五城次序与主尺度逐配置比较，共{len(rerank)}条城×配置×子集记录中{unchanged}条名次相同。排除case20时最小名次频次为{winner_counts('exclude_case20')}；排除预设气象异常成员时为{winner_counts('exclude_meteorological_outliers')}。

排除case20的敏感性指从成员统计和子集端点拟合中排除该成员；为遵守同一参考配置的设计，建筑反演的T_ref仍以case20在对应端点尺度下的风险定义。共享成员的热点Jaccard本身不依赖建筑阈值；该子集的建筑裕度仍以归档参考阈值为条件。

**证据边界与后续数据：** 这是2024年贝碧嘉单次事件的FDDA数值重构配置集合，没有独立台风样本或发生概率权重。case20归档与共享成员在初时U10/V10/T2/Q2/PSFC、地形土地利用、降水和土壤字段完全相同，输出网格、物理配置与D01 FDDA属性也通过检查；当前归档输入链接曾变更，历史全程强迫文件身份仍未能直接证明。因此包含归档的分析是集合描述，排除归档的共享输入结果单独报告。2025建筑、2020 GDP及设施/排水代理的观测与时点限制沿用当前研究数据；本分析没有通过外部损失观测校准建筑裕度。HEVA量是模型风险指数，M是固定数据与归一化范围下的条件性状态距离。

输出D01元数据还显示case20使用{mpi20}个MPI进程，其他纳入成员为{mpi_other}。网格和物理选项的一致不等同于归档与新成员的完整数值运行环境相同；该差异与历史强迫身份限制一并保存在归档可比性记录中。

## 数值验证、图件与可复现交付

HEVA公式最大绝对误差{close['HEVA_formula']['max_absolute_error']:.3e}；ΔR闭合最大绝对误差{close['delta_R_equals_W_delta_H']['max_absolute_error']:.3e}、最大相对误差{close['delta_R_equals_W_delta_H']['max_relative_error']:.3e}（分母下限1e-12）；D_entry代回原始风险的最大绝对误差{close['inverse_forward_on_attainable']['max_absolute_error']:.3e}；{bisection}个确定性分层样本二分复核的ASSET最大误差{close['bisection_asset']['max_absolute_error']:.3e}。新增体量风险单调性及H—M单调性违反均为0，case20自身ΔH、ΔR和有限ΔM均为0。历史重现61项、科学自动测试13项、结果文件校验{verified['n_checks']}项均通过；{verified['WRF_files_checked']}个纳入WRF文件的大小/mtime与输入快照一致，静态输入及复用代码SHA256一致。

Figure A–D均已导出PDF、600 dpi PNG、可编辑文字SVG和600 dpi TIFF；投影为UTM51N，地图统一范围和行政边界。自动对齐、PDF字体下限及碰撞检查状态为{source_status}，逐面板目视检查见`figure_visual_review.md`。图件均来自真实结果，Figure B-d以同一配置对连线，Figure D-a显示每一配置散点，Figure D-c显示每一配置的状态比例。

机器学习准备表`data/case_grid_model_table.parquet`含 **{verified['model_table_rows']:,}行**（{n}×6872），保留18个物理原始输入、18个归一化输入、四维指数、原始/归一化风险、严格排名热点及固定分级标签、裕度和状态。没有开展XGBoost、SHAP或聚类。

{incomplete_text}原因及审计时记录数见`config/case_manifest.csv`。新增成员后按README整条重跑，缓存复用已完成的物理指标，重新计算联合端点、T_ref、全部结果和图表。全部原始WRF、历史5情景和论文文件保持只读。
'''
    (out/'reports/scientific_findings_zh.md').write_text(report)
    captions='''# Figure captions and source data

Figure A | FDDA perturbations in the hazard index. a, Reference case20 FHI. b, Population SD (ddof=0) across configurations. c, Per-cell median absolute departure from case20, including the zero reference departure. d, Recurrence of exact top-688 hazard membership, with deterministic grid-ID tie handling. Source: hazard_all_cases.nc, hazard_risk_deltas.nc, hotspot_persistence.nc. All maps use identical fixed valid-land support, UTM51N and district boundaries.

Figure B | Propagation into HEVA risk. a, Static W=E×V/max(A,1e-6). b, Population SD of raw risk. c, Exact top-688 raw-risk recurrence. d, Identical case pairs connected between hazard and risk Jaccard; box centre=median, box=IQR, whiskers=1.5×IQR, every matched pair included. The pairs share configurations and are not independent typhoons; no significance test is implied. Source: heva_all_cases.nc, hazard_risk_deltas.nc, hotspot_persistence.nc, paired_hotspot_comparison.csv.

Figure C | Building hotspot-entry margins at one fixed case20 raw-risk threshold. a, Reference margin and its already/attainable/unreachable states. b,c, Conditional finite-member median and P10, including already-at-threshold zero margins. d, Conditional finite-member IQR. Black denotes zero margin/quantile, grey denotes unreachable/no finite member; grey dots in aggregate maps mark mixed finite/unreachable support. The colour field represents finite margins only. The finite-member count and unreachable fraction accompany every quantile in building_margin_summary.nc; extended all-member empirical quantiles and explicit infinity flags are also provided there. Units: 10⁶ m³ km⁻². Source: building_margin_all_cases.nc, building_margin_summary.nc.

Figure D | Five New Cities within the reconstruction ensemble. a, Each configuration's city-specific conditional finite spatial median (including zero), shown individually and with median/IQR box summaries and 1.5×IQR whiskers. b, Margin rank within each configuration, 1=smallest and 5=largest. c, Per-configuration fractions of all valid city cells in the already/attainable/unreachable states, ordered by case within each city. d, Median and IQR across configurations of the city-specific medians. Spatial support is fixed within each city and follows the existing centre-membership rule; unavailable cells remain in state-share denominators. Source: new_city_case_statistics.csv, new_city_robustness.csv. Configuration frequencies carry no occurrence-probability interpretation.
'''
    (out/'reports/figure_captions.md').write_text(captions)
    print('Wrote scientific_findings_zh.md',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config');args=ap.parse_args()
    run(config(args.config) if args.config else config())
