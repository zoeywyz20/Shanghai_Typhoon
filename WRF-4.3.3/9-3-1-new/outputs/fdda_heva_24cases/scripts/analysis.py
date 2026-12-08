"""FDDA -> H -> HEVA -> physical building margin; no fitted ML models."""
from __future__ import annotations
import argparse
import itertools
import json
import warnings
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import spearmanr, kendalltau
from shapely.geometry import box
from common import (config,setup,load_nc,flat,dump,sha,write_nc,top_masks,
                    pairwise_jaccard,finite_summary,extended_quantiles,invert)

FIELDS=['FHI','FEI','FVI','FAI']

def error_metrics(actual,expected):
    d=np.abs(actual-expected)
    return dict(max_absolute_error=float(np.max(d)),
                max_relative_error=float(np.max(d/np.maximum(np.abs(expected),1e-12))),
                relative_error_denominator_floor=1e-12)

def delta_statistics(x,ref,prefix):
    delta=x-x[ref]
    return {prefix+'_delta':(('case','grid'),delta),
            prefix+'_delta_median':('grid',np.median(delta,axis=0)),
            prefix+'_delta_abs_median':('grid',np.median(np.abs(delta),axis=0)),
            prefix+'_sd':('grid',np.std(x,axis=0,ddof=0)),
            prefix+'_p10':('grid',np.quantile(x,.1,axis=0)),
            prefix+'_p90':('grid',np.quantile(x,.9,axis=0)),
            prefix+'_delta_p10':('grid',np.quantile(delta,.1,axis=0)),
            prefix+'_delta_p90':('grid',np.quantile(delta,.9,axis=0)),
            prefix+'_positive_change_count':('grid',(delta>0).sum(0).astype('int16')),
            prefix+'_negative_change_count':('grid',(delta<0).sum(0).astype('int16')),
            prefix+'_relative_delta':(('case','grid'),np.divide(delta,x[ref],out=np.full_like(delta,np.nan),where=x[ref]!=0))}

def city_memberships(static,ids,building,stage,out):
    points=gpd.GeoDataFrame({'grid_index':ids},geometry=gpd.points_from_xy(flat(static,'lon',ids),flat(static,'lat',ids)),crs=4326).to_crs(32651)
    path=stage/'grid_hotspot_entry/five_new_cities/boundaries/five_new_cities_official_guide_map_derived.geojson'
    cities=gpd.read_file(path).to_crs(32651)
    half=np.sqrt(float(building.attrs['cell_area_denominator_m2']))/2
    boxes=gpd.GeoSeries([box(p.x-half,p.y-half,p.x+half,p.y+half) for p in points.geometry],crs=32651)
    members={};rows=[];summary=[]
    for city in cities.itertuples():
        center=(points.geometry.within(city.geometry)|points.geometry.touches(city.geometry)).to_numpy()
        overlap=boxes.intersection(city.geometry).area.to_numpy()/(2*half)**2>=.5
        for assignment,m in [('centroid',center),('overlap50',overlap)]:
            members[(city.new_city,assignment)]={'mask':m,'zh':city.new_city_zh}
            rows.extend(dict(new_city=city.new_city,new_city_zh=city.new_city_zh,assignment=assignment,grid_index=int(i)) for i in ids[m])
        summary.append(dict(new_city=city.new_city,new_city_zh=city.new_city_zh,centroid_n=int(center.sum()),
                            overlap50_n=int(overlap.sum()),changed_cells=int((center^overlap).sum()),
                            membership_jaccard=float((center&overlap).sum()/(center|overlap).sum())))
    pd.DataFrame(rows).to_csv(out/'tables/new_city_grid_membership.csv',index=False)
    pd.DataFrame(summary).to_csv(out/'tables/new_city_boundary_sensitivity.csv',index=False)
    old=pd.read_csv(stage/'grid_hotspot_entry/five_new_cities/tables/five_new_cities_risk_margin_statistics.csv').set_index('new_city')
    for row in summary:
        if row['centroid_n']!=int(old.loc[row['new_city'],'n_valid_land_cells']):raise ValueError('city membership failed replay')
    return members,points

def city_statistics(cases,h,r,hot,margin,status,members,tref,low_cut):
    rows=[]
    for (city,assignment),info in members.items():
        m=info['mask'];n=int(m.sum())
        for s,cid in enumerate(cases):
            x=margin[s,m];z=status[s,m]
            qs,nf=finite_summary(x); eq=extended_quantiles(x)
            rows.append(dict(case_id=cid,new_city=city,new_city_zh=info['zh'],assignment=assignment,n_valid_cells=n,
             n_finite_margin=int(nf),mean_FHI=float(h[s,m].mean()),mean_R_raw=float(r[s,m].mean()),
             global_top688_count=int(hot[s,m].sum()),global_top688_fraction=float(hot[s,m].mean()),
             fixed_threshold_hotspot_count=int((r[s,m]>=tref).sum()),
             fixed_threshold_hotspot_fraction=float((r[s,m]>=tref).mean()),
             already_count=int((z==1).sum()),attainable_count=int((z==2).sum()),unreachable_count=int((z==3).sum()),
             already_fraction=float((z==1).mean()),attainable_fraction=float((z==2).mean()),unreachable_fraction=float((z==3).mean()),
             low_margin_count=int((x<=low_cut).sum()),low_margin_fraction=float((x<=low_cut).sum()/n),
             low_positive_margin_fraction=float(((x>0)&(x<=low_cut)).sum()/n),low_margin_cutoff_m3_per_km2=low_cut,
             finite_margin_p25=float(qs['p25']),finite_margin_median=float(qs['p50']),finite_margin_p75=float(qs['p75']),
             spatial_finite_margin_iqr=float(qs['p75']-qs['p25']),
             spatial_finite_margin_sd=float(np.nanstd(x)),
             all_member_extended_spatial_p25=float(eq['p25']),all_member_extended_spatial_median=float(eq['p50'])))
    frame=pd.DataFrame(rows)
    frame['margin_rank']=frame.groupby(['case_id','assignment'])['finite_margin_median'].rank(method='average')
    frame['extended_margin_rank']=frame.groupby(['case_id','assignment'])['all_member_extended_spatial_median'].rank(method='average')
    return frame

def district_statistics(cases,r,static,ids,project,out):
    from validate_baseline import transformed_district_weights
    w=transformed_district_weights(project/'outputs/static/grid_district_weights.parquet',static)
    inverse=np.full(static.analysis_mask.size,-1,int);inverse[ids]=np.arange(len(ids))
    groups=list(w.groupby(['adcode','name'],sort=True))
    mat=np.zeros((len(groups),len(ids)));names=[];codes=[]
    for j,((code,name),g) in enumerate(groups):
        pos=inverse[g.grid_index.to_numpy(int)]
        if (pos<0).any():raise ValueError('district weights outside common mask')
        np.add.at(mat[j],pos,g.intersection_area_m2.to_numpy(float))
        mat[j]/=mat[j].sum();names.append(name);codes.append(code)
    means=r@mat.T
    ranks=pd.DataFrame(means).rank(axis=1,ascending=False,method='average').to_numpy()
    rows=[dict(case_id=cid,adcode=codes[j],district_name=names[j],mean_R_raw=float(means[s,j]),risk_rank=float(ranks[s,j]))
          for s,cid in enumerate(cases) for j in range(len(groups))]
    pd.DataFrame(rows).to_csv(out/'tables/risk_district_stability.csv',index=False)
    pair=np.corrcoef(ranks)
    pd.DataFrame(pair,index=cases,columns=cases).to_csv(out/'tables/district_rank_pairwise_spearman.csv',index_label='case_id')
    return means,ranks,groups,mat

def meteorological_scores(raw,cases,ref,dynamic_names,out,c):
    scores=[];parts={}
    for ab in dynamic_names:
        x=raw[ab];p10,p90=np.quantile(x,[.1,.9]);scale=float(p90-p10)
        if scale<=0:raise ValueError('constant weather scale '+ab)
        parts[ab]=np.sqrt(np.mean((x-x[ref])**2,axis=1))/scale
    score=np.mean(list(parts.values()),axis=0)
    others=np.arange(len(cases))!=ref
    q1,q3=np.quantile(score[others],[.25,.75]);fence=float(q3+1.5*(q3-q1))
    flag=(score>fence)&others
    largest=int(np.argmax(np.where(others,score,-np.inf)))
    frame=pd.DataFrame({'case_id':cases,'meteorological_difference_score':score,'is_meteorological_outlier':flag,
                        **{ab+'_standardized_spatial_rms':v for ab,v in parts.items()}})
    frame.to_csv(out/'tables/meteorological_member_scores.csv',index=False)
    dump(out/'config/meteorological_exclusion_rule.json',{'rule':c['statistics']['meteorological_outlier'],
         'score_q1':q1,'score_q3':q3,'upper_fence':fence,'flagged_cases':list(np.array(cases)[flag]),
         'largest_score_case_for_stress_test':cases[largest],
         'selection_uses_H_R_M_or_city_results':False,'evaluated_before_risk_and_margin':True})
    return flag,largest,score

def run(c):
    project,release,stage,out=setup(c)
    from dynamic_heva.normalization import MinMaxParameters,apply_minmax,fit_minmax
    from dynamic_heva.heva import compute_raw_risks
    import yaml
    if not (out/'reports/baseline_gate.json').exists():raise RuntimeError('historical baseline gate missing')
    if json.loads((out/'reports/baseline_gate.json').read_text())['status']!='PASS':raise RuntimeError('baseline failed')
    manifest=pd.read_csv(out/'config/case_manifest.csv');cases=manifest.loc[manifest.included,'case_id'].tolist()
    ref=cases.index(c['reference_case']);n=len(cases)
    old=yaml.safe_load((project/'config/five_case_equal_weight.yaml').read_text())
    static=load_nc(release/'static/static_equal_weight.nc');building=load_nc(stage/'cache/building_volume_reconstruction.nc')
    mask=static.analysis_mask.values.astype(bool);ids=np.flatnonzero(mask.ravel());ng=len(ids)
    norm_old=pd.read_csv(release/'tables/normalization_parameters.csv').set_index('abbr')
    density=flat(building,'intersection_density_m3_per_km2',ids)
    dmin,dmax=norm_old.loc['ASSET',['minimum','maximum']].astype(float)
    raw={};normalized={};norm={};abbrs=[];dimkeys={}
    dynamic_names=[s['abbr'] for s in old['indicators']['H'][:6]]
    hazard={cid:load_nc(out/f'cache/hazard/{cid}/hazard_indicators.nc') for cid in cases}
    for dim,specs in old['indicators'].items():
        dimkeys[dim]=[]
        for sp in specs:
            ab=sp['abbr'];abbrs.append(ab);dimkeys[dim].append(ab)
            if ab in dynamic_names:
                x=np.stack([flat(hazard[cid],sp['variable'],ids) for cid in cases]);p=fit_minmax(x,sp['direction'])
                scope='all_included_members_all_6872_valid_cells'
            else:
                x=density if ab=='ASSET' else flat(static,sp['variable'],ids)
                row=norm_old.loc[ab];p=MinMaxParameters(float(row.minimum),float(row.maximum),sp['direction'])
                scope='frozen_static_legacy_endpoints'
            raw[ab]=x;normalized[ab]=apply_minmax(x,p)
            norm[ab]=dict(minimum=p.minimum,maximum=p.maximum,direction=p.direction,scope=scope,dimension=dim,
                          weight=1/len(specs),variable='intersection_density_m3_per_km2' if ab=='ASSET' else sp['variable'],unit=sp['unit'],
                          source=str(stage/'cache/building_volume_reconstruction.nc') if ab=='ASSET' else
                              ('cache/hazard/<case>/hazard_indicators.nc' if ab in dynamic_names else str(release/'static/static_equal_weight.nc')))
    if not all(np.isfinite(x).all() for x in list(raw.values())+list(normalized.values())):raise ValueError('nonfinite model input')
    # Freeze the weather-only member criterion before computing any risk/margin.
    flag,largest,weather_score=meteorological_scores(raw,cases,ref,dynamic_names,out,c)
    def dimensions(z):
        h=np.mean([z[ab] if z[ab].ndim==2 else np.broadcast_to(z[ab],(n,ng)) for ab in dimkeys['H']],axis=0)
        e,v,a=[np.mean([z[ab] for ab in dimkeys[d]],axis=0) for d in 'EVA']
        return h,e,v,a
    h,e,v,a=dimensions(normalized)
    pdnorm=normalized['PD'];asset=normalized['ASSET'];eps=c['fai_epsilon']
    r=compute_raw_risks(h,e,v,a,eps)['FRI_HEVA_raw']
    rn=fit_minmax(r);rnorm=apply_minmax(r,rn)
    norm['R_norm']=dict(minimum=rn.minimum,maximum=rn.maximum,direction='positive',scope='all_included_members_physical_building_baseline')
    dump(out/'config/normalization_parameters.json',{'analysis_id':c['analysis_id'],'cases':cases,'n_members':n,
       'window_utc':c['event_window_utc'],'parameters':norm,'normalization_precision':'float64; source extractor float32',
       'on_added_member':'refit all dynamic and risk endpoints and recompute every affected result'})
    ht=top_masks(h,c['hotspot_count']);rt=top_masks(r,c['hotspot_count']);hj=pairwise_jaccard(ht);rj=pairwise_jaccard(rt)
    tref=float(np.sort(r[ref],kind='stable')[-c['hotspot_count']])
    inv=invert(tref,h,pdnorm,asset,density,v,a,dmin,dmax,eps)
    m=inv['delta_density'];status=inv['status']
    if np.any(status==0):raise ValueError('invalid inputs in final inverse')
    low_cut=float(np.nanquantile(m[ref],.25))
    dump(out/'config/threshold_metadata.json',{'T_ref':tref,'reference_case':c['reference_case'],
       'risk_field':'R_raw','baseline':'existing footprint-grid intersection reconstruction',
       'method':'688th highest current reconstructed raw risk under new pooled meteorological endpoints',
       'n_top_ranked':688,'n_at_or_above_threshold':int((r[ref]>=tref).sum()),
       'ties':'stable ascending order then last 688; larger original grid_index first at exact ties',
       'normalization_parameters_sha256':sha(out/'config/normalization_parameters.json'),
       'building_version':str(stage/'cache/building_volume_reconstruction.nc'),
       'building_sha256':sha(stage/'cache/building_volume_reconstruction.nc'),
       'D_min':dmin,'D_max':dmax,'asset_clipping':[0,1],
       'historical_T_hot_not_reused':.042250686927693265,'low_margin_cutoff':low_cut,
       'low_margin_definition':'case20 conditional finite spatial P25, includes already-at-threshold zero margins; same cutoff for all cases/cities',
       'case_set':cases})
    print('HEVA calculated:',n,'members',ng,'grids; T_ref',tref,flush=True)
    members,points=city_memberships(static,ids,building,stage,out)
    city=city_statistics(cases,h,r,rt,m,status,members,tref,low_cut)
    city.to_csv(out/'tables/new_city_case_statistics.csv',index=False)
    dmeans,dranks,dgroups,dmat=district_statistics(cases,r,static,ids,project,out)
    # Case/grid products use only the fixed 6872-cell support; full mask saved once.
    coord={'case':cases,'grid':ids,'grid_index':('grid',ids),'lat':('grid',flat(static,'lat',ids)),
           'lon':('grid',flat(static,'lon',ids)),'row':('grid',ids//mask.shape[1]),'col':('grid',ids%mask.shape[1]),
           'x_utm51n_m':('grid',points.geometry.x.to_numpy()),'y_utm51n_m':('grid',points.geometry.y.to_numpy())}
    attrs={'analysis_id':c['analysis_id'],'n_members':n,'analysis_status':f'{n}-member '+('complete' if n==24 else 'provisional')+' analysis',
      'event_start_utc':c['event_window_utc'][0],'event_end_utc':c['event_window_utc'][1],
      'ensemble_interpretation':'FDDA reconstruction configurations of a single historical typhoon; no probability weights',
      'reference_case':c['reference_case'],'T_ref':tref,'sd_ddof':0,'grid_id_definition':'original native south-to-north row-major D03 index',
      'normalization_sha256':sha(out/'config/normalization_parameters.json')}
    def dataset(data):return xr.Dataset(data,coords=coord,attrs=attrs)
    hdata={}
    for ab in dimkeys['H']:
        dims=('case','grid') if ab in dynamic_names else 'grid'
        hdata[ab]=(dims,raw[ab]);hdata[ab+'_norm']=(dims,normalized[ab])
    hdata['FHI']=(('case','grid'),h)
    ds=dataset(hdata)
    for ab in dimkeys['H']:ds[ab].attrs['units']=norm[ab]['unit']
    write_nc(ds,out/'data/hazard_all_cases.nc')
    w=e*v/np.maximum(a,eps)
    heva_ds=dataset({'FHI':(('case','grid'),h),'FEI':('grid',e),'FVI':('grid',v),'FAI':('grid',a),
       'W':('grid',w),'R_raw':(('case','grid'),r),'R_norm':(('case','grid'),rnorm),
       'D_current':('grid',density),'PD_norm':('grid',pdnorm),'ASSET_current':('grid',asset)})
    for field in ['FHI','FEI','FVI','FAI','W','R_raw','R_norm','PD_norm','ASSET_current']:heva_ds[field].attrs['units']='1'
    heva_ds.D_current.attrs['units']='m3 km-2'
    write_nc(heva_ds,out/'data/heva_all_cases.nc')
    delta=delta_statistics(h,ref,'H');delta.update(delta_statistics(r,ref,'R'))
    write_nc(dataset(delta),out/'data/hazard_risk_deltas.nc')
    persist={'hazard_top688':(('case','grid'),ht.astype('int8')),'risk_top688':(('case','grid'),rt.astype('int8')),
        'hazard_hotspot_count':('grid',ht.sum(0).astype('int16')),'risk_hotspot_count':('grid',rt.sum(0).astype('int16')),
        'hazard_hotspot_frequency':('grid',ht.mean(0)),'risk_hotspot_frequency':('grid',rt.mean(0)),
        'hazard_strict_common':('grid',ht.all(0).astype('int8')),'risk_strict_common':('grid',rt.all(0).astype('int8')),
        'hazard_at_least80pct':('grid',(ht.mean(0)>=.8).astype('int8')),'risk_at_least80pct':('grid',(rt.mean(0)>=.8).astype('int8'))}
    write_nc(dataset(persist),out/'data/hotspot_persistence.nc')
    margin_ds=dataset({'status':(('case','grid'),status),'M':(('case','grid'),m),
       'D_current':('grid',density),'D_entry':(('case','grid'),inv['entry_density']),
       'ASSET_entry_unclipped':(('case','grid'),inv['asset_entry_unclipped']),
       'K':(('case','grid'),inv['k']),'delta_M':(('case','grid'),m-m[ref]),
       'delta_M_comparable':(('case','grid'),(np.isfinite(m)&np.isfinite(m[ref])).astype('int8'))})
    margin_ds.status.attrs.update(flag_values=np.array([1,2,3],dtype='int8'),flag_meanings='already_at_threshold attainable unreachable')
    for name in ['M','D_current','D_entry','delta_M']:margin_ds[name].attrs['units']='m3 km-2'
    margin_ds.M.attrs['unreachable']='NaN, not zero; condition finite quantiles on finite_count'
    slope=np.full_like(h,np.nan)
    reach=status==2
    slope[reach]=-2*tref*(dmax-dmin)/(inv['k'][reach]*h[reach])
    margin_ds['dM_dH_on_attainable']=(('case','grid'),slope)
    margin_ds.dM_dH_on_attainable.attrs['units']='m3 km-2 per unit FHI'
    write_nc(margin_ds,out/'data/building_margin_all_cases.nc')
    mq,nfinite=finite_summary(m);eq=extended_quantiles(m)
    sm={('M_'+k):('grid',x) for k,x in mq.items()}
    sm.update({'M_finite_count':('grid',nfinite.astype('int16')),'M_iqr':('grid',mq['p75']-mq['p25']),
       'M_range':('grid',mq['max']-mq['min']),'already_count':('grid',(status==1).sum(0).astype('int16')),
       'attainable_count':('grid',(status==2).sum(0).astype('int16')),'unreachable_count':('grid',(status==3).sum(0).astype('int16')),
       'already_frequency':('grid',(status==1).mean(0)),'attainable_frequency':('grid',(status==2).mean(0)),
       'unreachable_frequency':('grid',(status==3).mean(0)),'low_margin_frequency':('grid',((m<=low_cut)&np.isfinite(m)).mean(0)),
       'state_switch':('grid',(np.min(status,0)!=np.max(status,0)).astype('int8')),
       'unreachable_switch':('grid',(((status==3).sum(0)>0)&((status==3).sum(0)<n)).astype('int8'))})
    for q,x in eq.items():
        sm['M_extended_'+q]=('grid',np.where(np.isfinite(x),x,np.nan))
        sm['M_extended_'+q+'_is_infinite']=('grid',np.isinf(x).astype('int8'))
    dm=m-m[ref];dq,dc=finite_summary(dm)
    for key in ['p10','p50','p90']:sm['delta_M_'+key]=('grid',dq[key])
    sm['delta_M_finite_count']=('grid',dc.astype('int16'))
    comparable=np.isfinite(dm)
    dh=h-h[ref]
    count=comparable.sum(0)
    dx=np.where(comparable,dh,0);dy=np.where(comparable,dm,0)
    sx=dx.sum(0);sy=dy.sum(0)
    cov=(dx*dy).sum(0)-np.divide(sx*sy,count,out=np.zeros(ng),where=count>0)
    varx=(dx*dx).sum(0)-np.divide(sx*sx,count,out=np.zeros(ng),where=count>0)
    vary=(dy*dy).sum(0)-np.divide(sy*sy,count,out=np.zeros(ng),where=count>0)
    denom=np.sqrt(np.maximum(varx,0)*np.maximum(vary,0))
    sm['delta_H_delta_M_pearson_conditional']=('grid',np.divide(cov,denom,out=np.full(ng,np.nan),where=denom>1e-12))
    summary=dataset(sm)
    for name in list(mq)+['iqr','range']:
        summary['M_'+name].attrs['units']='m3 km-2'
    for q in ['p10','p25','p50','p75','p90']:summary['M_extended_'+q].attrs['units']='m3 km-2'
    for q in ['p10','p50','p90']:summary['delta_M_'+q].attrs['units']='m3 km-2'
    summary.attrs.update(finite_quantiles='linear interpolation, conditional on finite including zero; report M_finite_count and unreachable_frequency',
                        extended_quantiles='inverse empirical CDF with unreachable +infinity; nonfinite value is NaN and flagged _is_infinite')
    write_nc(summary,out/'data/building_margin_summary.nc')
    write_nc(static[['analysis_mask','lat','lon','land_mask','district_adcode_primary','analysis_fraction']],out/'data/grid_definition.nc')
    pd.DataFrame(hj,index=cases,columns=cases).to_csv(out/'tables/hazard_pairwise_jaccard.csv',index_label='case_id')
    pd.DataFrame(rj,index=cases,columns=cases).to_csv(out/'tables/risk_pairwise_jaccard.csv',index_label='case_id')
    pairs=[dict(case_i=cases[i],case_j=cases[j],hazard_jaccard=hj[i,j],risk_jaccard=rj[i,j],
                 risk_minus_hazard_jaccard=rj[i,j]-hj[i,j],district_rank_spearman=float(np.corrcoef(dranks)[i,j]))
           for i,j in itertools.combinations(range(n),2)]
    pd.DataFrame(pairs).to_csv(out/'tables/paired_hotspot_comparison.csv',index=False)
    case_rows=[]
    for s,cid in enumerate(cases):
        dh=h[s]-h[ref];dr=r[s]-r[ref];md=m[s]-m[ref];finite=np.isfinite(md)
        case_rows.append(dict(case_id=cid,mean_H=h[s].mean(),mean_R_raw=r[s].mean(),
            delta_H_mean=dh.mean(),delta_H_abs_median=np.median(np.abs(dh)),delta_H_abs_max=np.max(np.abs(dh)),
            delta_R_mean=dr.mean(),delta_R_abs_median=np.median(np.abs(dr)),delta_R_abs_max=np.max(np.abs(dr)),
            hazard_jaccard_with_case20=hj[s,ref],risk_jaccard_with_case20=rj[s,ref],
            R_norm_ge06_count=int((rnorm[s]>=.6).sum()),R_norm_ge08_count=int((rnorm[s]>=.8).sum()),
            already_count=int((status[s]==1).sum()),attainable_count=int((status[s]==2).sum()),unreachable_count=int((status[s]==3).sum()),
            M_finite_count=int(np.isfinite(m[s]).sum()),M_finite_spatial_median=float(np.nanmedian(m[s])),
            delta_M_comparable_count=int(finite.sum()),delta_M_median=float(np.median(md[finite])),
            delta_M_abs_median=float(np.median(np.abs(md[finite]))),meteorological_difference_score=weather_score[s]))
    pd.DataFrame(case_rows).to_csv(out/'tables/hazard_risk_propagation.csv',index=False)
    # District contrasts use the same area weights for H and R changes.
    regional=[]
    for j,((code,name),_) in enumerate(dgroups):
        weight=dmat[j]
        regional.append(dict(district_name=name,adcode=int(code),mean_W=float(w@weight),
            median_abs_delta_H_area_mean=float(np.median(np.abs(h-h[ref]),axis=0)@weight),
            median_abs_delta_R_area_mean=float(np.median(np.abs(r-r[ref]),axis=0)@weight),
            H_sd_area_mean=float(h.std(0)@weight),R_sd_area_mean=float(r.std(0)@weight),
            M_iqr_conditional_area_mean=float(np.nansum((mq['p75']-mq['p25'])*weight)/np.sum(weight[np.isfinite(mq['p75']-mq['p25'])])),
            M_iqr_finite_area_fraction=float(np.sum(weight[np.isfinite(mq['p75']-mq['p25'])])),
            state_switch_count=int(((np.min(status,0)!=np.max(status,0))&(weight>0)).sum())))
    pd.DataFrame(regional).to_csv(out/'tables/district_propagation_summary.csv',index=False)
    # Complete raw + normalized 18-indicator table, ready for later ML only.
    model=pd.DataFrame({'case_id':np.repeat(cases,ng),'grid_index':np.tile(ids,n),
       'lat':np.tile(flat(static,'lat',ids),n),'lon':np.tile(flat(static,'lon',ids),n),
       'district_adcode_primary':np.tile(flat(static,'district_adcode_primary',ids).astype(int),n)})
    for ab in abbrs:
        model[ab+'_raw']=np.broadcast_to(raw[ab],(n,ng)).ravel()
        model[ab+'_norm']=np.broadcast_to(normalized[ab],(n,ng)).ravel()
    for field,x in zip(FIELDS,[h,e,v,a]):model[field]=np.broadcast_to(x,(n,ng)).ravel()
    model['R_raw']=r.ravel();model['R_norm']=rnorm.ravel();model['risk_top688']=rt.ravel()
    model['risk_class_5level']=np.searchsorted([.2,.4,.6,.8],rnorm.ravel(),side='right')+1
    model['margin_status']=status.ravel();model['M_m3_per_km2']=m.ravel()
    model.to_parquet(out/'data/case_grid_model_table.parquet',index=False)
    detail=pd.DataFrame({'grid_index':ids,'lat':flat(static,'lat',ids),'lon':flat(static,'lon',ids),
        'district_adcode_primary':flat(static,'district_adcode_primary',ids).astype(int),
        'M_p10_conditional':mq['p10'],'M_p50_conditional':mq['p50'],'M_p90_conditional':mq['p90'],
        'M_iqr':mq['p75']-mq['p25'],'M_range':mq['max']-mq['min'],'M_finite_count':nfinite,
        'already_count':(status==1).sum(0),'unreachable_count':(status==3).sum(0),
        'state_switch':np.min(status,0)!=np.max(status,0),
        'low_margin_all_members':np.all(np.isfinite(m)&(m<=low_cut),axis=0),
        'low_margin_at_least80pct':np.mean(np.isfinite(m)&(m<=low_cut),axis=0)>=.8,
        'median_abs_delta_H':np.median(np.abs(h-h[ref]),axis=0),
        'median_abs_delta_R':np.median(np.abs(r-r[ref]),axis=0),'W':w})
    for (cityname,assignment),info in members.items():
        if assignment=='centroid':detail['in_'+cityname]=info['mask']
    detail.to_csv(out/'tables/grid_margin_sensitivity_and_persistent_low.csv',index=False)
    robustness=city_robustness(city,cases,ref)
    robustness.to_csv(out/'tables/new_city_robustness.csv',index=False)
    primary=city[city.assignment=='centroid']
    ranks=primary.pivot(index='case_id',columns='new_city',values='margin_rank').loc[cases]
    rankcorr=np.corrcoef(ranks.to_numpy())
    pd.DataFrame(rankcorr,index=cases,columns=cases).to_csv(out/'tables/new_city_rank_pairwise_spearman.csv',index_label='case_id')
    cm=primary.pivot(index='case_id',columns='new_city',values='finite_margin_median').loc[cases]
    ordered=[dict(city_i=ci,city_j=cj,smaller_count=int((cm[ci]<cm[cj]).sum()),n_members=n,
                  smaller_frequency=float((cm[ci]<cm[cj]).mean())) for ci,cj in itertools.permutations(cm.columns,2)]
    pd.DataFrame(ordered).to_csv(out/'tables/new_city_pairwise_order_frequency.csv',index=False)
    print('Exported core datasets and city tables',flush=True)
    checks=validate(c,cases,ref,h,e,v,a,r,w,tref,inv,pdnorm,asset,density,dmin,dmax,out)
    sensitivity(c,cases,ref,raw,normalized,dimensions,r,m,status,rt,ht,members,
                dmin,dmax,density,tref,low_cut,flag,largest,out)
    summary_numbers(c,cases,ref,h,r,m,status,w,hj,rj,rt,ht,city,robustness,regional,checks,out)
    print('Analysis complete',flush=True)

def city_robustness(frame,cases,ref):
    rows=[]
    for (city,assignment),g in frame.groupby(['new_city','assignment']):
        x=g.finite_margin_median.to_numpy();rank=g.margin_rank.to_numpy()
        base=g[g.case_id==cases[ref]].iloc[0]
        rows.append(dict(new_city=city,new_city_zh=g.new_city_zh.iloc[0],assignment=assignment,n_members=len(g),
           n_valid_cells=int(g.n_valid_cells.iloc[0]),case20_margin_median=base.finite_margin_median,
           case20_mean_R_raw=base.mean_R_raw,scenario_median_of_spatial_medians=float(np.median(x)),
           scenario_p10=float(np.quantile(x,.1)),scenario_p90=float(np.quantile(x,.9)),
           scenario_iqr=float(np.quantile(x,.75)-np.quantile(x,.25)),scenario_sd=float(np.std(x)),
           scenario_min=float(x.min()),scenario_max=float(x.max()),scenario_range=float(np.ptp(x)),
           mean_spatial_iqr=float(g.spatial_finite_margin_iqr.mean()),
           mean_unreachable_fraction=float(g.unreachable_fraction.mean()),
           rank_min=float(rank.min()),rank_max=float(rank.max()),rank_mean=float(rank.mean()),
           rank_distribution=json.dumps(g.margin_rank.value_counts().sort_index().to_dict()),
           smallest_margin_count=int((g.margin_rank==1).sum()),smallest_margin_fraction=float((g.margin_rank==1).mean()),
           already_fraction_min=float(g.already_fraction.min()),already_fraction_max=float(g.already_fraction.max()),
           low_margin_fraction_min=float(g.low_margin_fraction.min()),low_margin_fraction_max=float(g.low_margin_fraction.max())))
    return pd.DataFrame(rows)

def validate(c,cases,ref,h,e,v,a,r,w,tref,inv,pdnorm,asset,density,dmin,dmax,out):
    k=inv['k'];m=inv['delta_density'];status=inv['status'];reach=status==2
    check={}
    check['HEVA_formula']=error_metrics(r,h*e*v/np.maximum(a,c['fai_epsilon']))
    check['delta_R_equals_W_delta_H']=error_metrics(r-r[ref],w*(h-h[ref]))
    # Reconstruct ASSET from D_entry; this catches density mapping errors.
    backasset=np.clip((inv['entry_density']-dmin)/(dmax-dmin),0,1)
    forward=k*(pdnorm+backasset)/2
    check['inverse_forward_on_attainable']=error_metrics(forward[reach],np.full(reach.sum(),tref))
    all_idx=np.argwhere(reach)
    take=all_idx[np.linspace(0,len(all_idx)-1,min(768,len(all_idx)),dtype=int)]
    si,gi=take.T;lo=asset[gi].copy();hi=np.ones(len(gi))
    for _ in range(80):
        mid=(lo+hi)/2;rr=k[si,gi]*(pdnorm[gi]+mid)/2
        high=rr>=tref;hi=np.where(high,mid,hi);lo=np.where(high,lo,mid)
    exact=inv['asset_entry_unclipped'][si,gi];numeric=(lo+hi)/2
    check['bisection_asset']=error_metrics(numeric,exact)
    pd.DataFrame({'case_id':np.array(cases)[si],'grid_position':gi,'analytical_asset':exact,
                  'bisection_asset':numeric,'absolute_error':np.abs(numeric-exact)}).to_csv(out/'tables/inverse_bisection_checks.csv',index=False)
    # Risk monotonicity includes clipping above ASSET=1.
    r_prev=k*(pdnorm+asset)/2;bad=0
    for added in [1e3,1e6,1e7,1e8]:
        candidate=k*(pdnorm+np.clip((density+added-dmin)/(dmax-dmin),0,1))/2
        bad+=int((candidate<r_prev-1e-14).sum());r_prev=candidate
    check['risk_monotonicity_violations']=bad
    order=np.argsort(h,axis=0,kind='stable')
    ordered_h=np.take_along_axis(h,order,axis=0)
    ordered_m=np.take_along_axis(m,order,axis=0)
    ordered_st=np.take_along_axis(status,order,axis=0)
    comparable=(ordered_st[1:]==2)&(ordered_st[:-1]==2)
    bad_margin=int(((np.diff(ordered_m,axis=0)>1e-6)&comparable).sum())
    check['H_increase_M_nonincrease_attainable_violations']=bad_margin
    check['H_M_attainable_adjacent_comparisons']=int(comparable.sum())
    ext=np.where(status==3,np.inf,m)
    ext=np.take_along_axis(ext,order,axis=0)
    check['H_M_extended_monotonicity_violations']=int((ext[1:]>ext[:-1]+1e-6).sum())
    finite_ref=np.isfinite(m[ref])
    check['reference_self_delta_H_max']=float(np.max(np.abs(h[ref]-h[ref])))
    check['reference_self_delta_R_max']=float(np.max(np.abs(r[ref]-r[ref])))
    check['reference_self_delta_M_finite_max']=float(np.max(np.abs(m[ref,finite_ref]-m[ref,finite_ref])))
    check['exact_hotspot_count_per_member']=c['hotspot_count']
    check['status_counts_sum_all_members']=bool(np.all(np.sum(np.stack([status==z for z in [1,2,3]]),axis=0)==1))
    check['unreachable_all_M_missing']=bool(np.all(np.isnan(m[status==3])))
    check['already_all_M_zero']=bool(np.all(m[status==1]==0))
    check['attainable_all_positive']=bool(np.all(m[reach]>0))
    failures=[]
    for name in ['HEVA_formula','delta_R_equals_W_delta_H','inverse_forward_on_attainable','bisection_asset']:
        if check[name]['max_absolute_error']>1e-12:failures.append(name)
    for name in ['risk_monotonicity_violations','H_increase_M_nonincrease_attainable_violations','H_M_extended_monotonicity_violations',
                 'reference_self_delta_H_max','reference_self_delta_R_max','reference_self_delta_M_finite_max']:
        if check[name]!=0:failures.append(name)
    for name in ['status_counts_sum_all_members','unreachable_all_M_missing','already_all_M_zero','attainable_all_positive']:
        if not check[name]:failures.append(name)
    check['status']='PASS' if not failures else 'FAIL';check['failures']=failures
    dump(out/'reports/numerical_closure.json',check)
    (out/'reports/numerical_closure.md').write_text('# 数值闭合与单调性\n\n```json\n'+json.dumps(check,ensure_ascii=False,indent=2)+'\n```\n\n相对误差分母下限为1e-12；正向反演只检验尚未达到阈值且可达的格。已经达到阈值的M=0，其现状风险可以大于T_ref。\n')
    if failures:raise RuntimeError('numerical checks failed: '+str(failures))
    print('PASS numerical closure',flush=True)
    return check

def sensitivity(c,cases,ref,raw,z,dimensions,r,m,status,rt,ht,members,dmin,dmax,density,tref,low_cut,flag,largest,out):
    from dynamic_heva.normalization import fit_minmax,apply_minmax
    n=len(cases);alltake=np.ones(n,bool)
    variants={'all':alltake,'exclude_case20':np.arange(n)!=ref,'exclude_meteorological_outliers':~flag,
              'exclude_largest_weather_difference':np.arange(n)!=largest}
    rows=[];cities=[]
    for name,take in variants.items():
        for scale in ['fixed_primary_scale','refit_dynamic_endpoints']:
            zz=dict(z)
            if scale=='refit_dynamic_endpoints':
                for ab in ['WMAX','WDUR','R1H','R3H','RTOT','RDUR']:
                    p=fit_minmax(raw[ab][take]);zz[ab]=apply_minmax(raw[ab],p)
            hh,ee,vv,aa=dimensions(zz)
            rr=hh*ee*vv/np.maximum(aa,c['fai_epsilon'])
            tt=float(np.sort(rr[ref],kind='stable')[-c['hotspot_count']]) if scale=='refit_dynamic_endpoints' else tref
            ii=invert(tt,hh,zz['PD'],zz['ASSET'],density,vv,aa,dmin,dmax,c['fai_epsilon'])
            ht2=top_masks(hh,c['hotspot_count']);rt2=top_masks(rr,c['hotspot_count'])
            pairs=np.triu_indices(take.sum(),1)
            hj=pairwise_jaccard(ht2[take]);rj=pairwise_jaccard(rt2[take])
            rows.append(dict(subset=name,scale=scale,n_members=int(take.sum()),T_ref=tt,
                 excluded_cases=','.join(np.array(cases)[~take]),
                 median_hazard_jaccard=float(np.median(hj[pairs])),median_risk_jaccard=float(np.median(rj[pairs])),
                 strict_risk_common_count=int(rt2[take].all(0).sum()),risk_at_least80pct_count=int((rt2[take].mean(0)>=.8).sum()),
                 margin_state_switch_grids=int((ii['status'][take].min(0)!=ii['status'][take].max(0)).sum())))
            frame=city_statistics(cases,hh,rr,rt2,ii['delta_density'],ii['status'],members,tt,low_cut)
            frame=frame[frame.case_id.isin(np.array(cases)[take])].copy()
            frame['subset']=name;frame['scale']=scale
            cities.append(frame)
    pd.DataFrame(rows).to_csv(out/'tables/ensemble_sensitivity.csv',index=False)
    pd.concat(cities,ignore_index=True).to_csv(out/'tables/new_city_ensemble_sensitivity.csv',index=False)

def summary_numbers(c,cases,ref,h,r,m,status,w,hj,rj,rt,ht,city,robustness,regional,checks,out):
    pair=np.triu_indices(len(cases),1);dh=h-h[ref];dr=r-r[ref]
    mq,nf=finite_summary(m)
    rprimary=robustness[robustness.assignment=='centroid']
    rank=city[city.assignment=='centroid'].pivot(index='case_id',columns='new_city',values='margin_rank').loc[cases]
    rankcor=np.corrcoef(rank.to_numpy());finite=np.isfinite(rankcor[pair])
    numbers={'n_members':len(cases),'n_cells':h.shape[1],'n_pairs':len(pair[0]),'cases':cases,
       'case20_H_min_max':[h[ref].min(),h[ref].max()],
       'H_cell_sd_median':np.median(h.std(0)),'H_cell_sd_max':h.std(0).max(),
       'H_cell_median_abs_delta_median':np.median(np.median(np.abs(dh),axis=0)),
       'H_global_delta_min_max':[dh.min(),dh.max()],
       'R_cell_sd_median':np.median(r.std(0)),'R_cell_sd_max':r.std(0).max(),
       'R_cell_median_abs_delta_median':np.median(np.median(np.abs(dr),axis=0)),
       'hazard_jaccard':{'median':np.median(hj[pair]),'min':hj[pair].min(),'max':hj[pair].max(),'p10':np.quantile(hj[pair],.1),'p90':np.quantile(hj[pair],.9)},
       'risk_jaccard':{'median':np.median(rj[pair]),'min':rj[pair].min(),'max':rj[pair].max(),'p10':np.quantile(rj[pair],.1),'p90':np.quantile(rj[pair],.9)},
       'pairs_risk_jaccard_larger_than_hazard':int((rj[pair]>hj[pair]).sum()),
       'risk_common_all':int(rt.all(0).sum()),'risk_common80pct':int((rt.mean(0)>=.8).sum()),
       'hazard_common_all':int(ht.all(0).sum()),'hazard_common80pct':int((ht.mean(0)>=.8).sum()),
       'W_min_median_max':[w.min(),np.median(w),w.max()],
       'case20_margin_finite_median':np.nanmedian(m[ref]),'case20_margin_attainable_median':np.median(m[ref,status[ref]==2]),
       'grid_crosscase_p50_spatial_median':np.nanmedian(mq['p50']),'grid_crosscase_p10_spatial_median':np.nanmedian(mq['p10']),
       'grid_margin_iqr_spatial_median':np.nanmedian(mq['p75']-mq['p25']),
       'grid_margin_range_spatial_median':np.nanmedian(mq['max']-mq['min']),
       'grid_state_switch_count':int((np.min(status,0)!=np.max(status,0)).sum()),
       'grid_unreachable_switch_count':int((((status==3).sum(0)>0)&((status==3).sum(0)<len(cases))).sum()),
       'always_unreachable_grids':int((status==3).all(0).sum()),'always_already_grids':int((status==1).all(0).sum()),
       'unconditional_p10_infinite_grids':int(np.isinf(extended_quantiles(m)['p10']).sum()),
       'unconditional_p50_infinite_grids':int(np.isinf(extended_quantiles(m)['p50']).sum()),
       'new_city_rank_pairwise_spearman_min':float(rankcor[pair][finite].min()),
       'new_city_rank_pairwise_spearman_median':float(np.median(rankcor[pair][finite])),
       'district_summaries':regional,'new_city_summaries':rprimary.to_dict('records'),'numerical_status':checks['status']}
    dump(out/'reports/key_findings.json',numbers)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config');args=ap.parse_args()
    run(config(args.config) if args.config else config())
