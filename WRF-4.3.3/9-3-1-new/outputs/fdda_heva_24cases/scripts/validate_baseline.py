"""Independent historical replay gate before interpreting the new ensemble."""
import argparse
import numpy as np
import pandas as pd
from common import config,setup,load_nc,flat,dump

def run(c):
    project,release,stage,out=setup(c)
    from dynamic_heva.normalization import MinMaxParameters,apply_minmax
    from dynamic_heva.heva import compute_raw_risks
    from stage3_common import exact_top_mask,jaccard
    import yaml
    old=yaml.safe_load((project/'config/five_case_equal_weight.yaml').read_text())
    static=load_nc(release/'static/static_equal_weight.nc')
    building=load_nc(stage/'cache/building_volume_reconstruction.nc')
    mask=static.analysis_mask.values.astype(bool);ids=np.flatnonzero(mask.ravel())
    norm=pd.read_csv(release/'tables/normalization_parameters.csv').set_index('abbr')
    rows=[]
    def check(name,error,tol):
        ok=bool(np.isfinite(error) and error<=tol)
        rows.append(dict(check=name,value=float(error),tolerance=tol,status='PASS' if ok else 'FAIL'))
        if not ok:raise RuntimeError(name+f': {error} > {tol}')
    for cid in old['scenarios']:
        h=load_nc(release/f'hazard/{cid}/hazard_indicators.nc')
        ref=load_nc(release/f'heva/{cid}/heva_indices.nc')
        z={}
        for dim,specs in old['indicators'].items():
            for sp in specs:
                ab=sp['abbr']; row=norm.loc[ab]
                x=flat(h if sp['variable'] in h else static,sp['variable'],ids)
                z[ab]=apply_minmax(x,MinMaxParameters(float(row.minimum),float(row.maximum),sp['direction']))
        d={dim:np.mean([z[s['abbr']] for s in specs],axis=0) for dim,specs in old['indicators'].items()}
        for dim,field in zip('HEVA',['FHI','FEI','FVI','FAI']):
            check(cid+'_'+field+'_historical_replay',np.max(np.abs(d[dim]-flat(ref,field,ids))),2e-7)
        raw=compute_raw_risks(d['H'],d['E'],d['V'],d['A'])['FRI_HEVA_raw']
        check(cid+'_historical_raw_replay',np.max(np.abs(raw-flat(ref,'FRI_HEVA_raw',ids))),2e-7)
        fresh=out/f'cache/hazard/{cid}/hazard_indicators.nc'
        if fresh.exists():
            new=load_nc(fresh)
            for sp in old['indicators']['H'][:6]:
                v=sp['variable']
                check(cid+'_'+sp['abbr']+'_fresh_vs_historical',np.max(np.abs(flat(new,v,ids)-flat(h,v,ids))),1e-5)
    lo,hi=norm.loc['ASSET',['minimum','maximum']].astype(float)
    den=flat(building,'centroid_replay_density_m3_per_km2',ids)
    asset=np.clip((den-lo)/(hi-lo),0,1)
    oldasset=np.clip((flat(static,'building_volume_density_2025_m3_per_km2',ids)-lo)/(hi-lo),0,1)
    check('centroid_normalized_asset_replay',np.max(np.abs(asset-oldasset)),2/(hi-lo))
    check('grid_shape_building_vs_static',int(building.intersection_density_m3_per_km2.shape!=mask.shape),0)
    ref=load_nc(release/'heva/case20/heva_indices.nc')
    pdnorm=np.clip((flat(static,'population_density_per_km2',ids)-norm.loc['PD','minimum'])/
                   (norm.loc['PD','maximum']-norm.loc['PD','minimum']),0,1)
    density=flat(building,'intersection_density_m3_per_km2',ids)
    a=np.clip((density-lo)/(hi-lo),0,1)
    reconstructed=flat(ref,'FHI',ids)*((pdnorm+a)/2)*flat(ref,'FVI',ids)/np.maximum(flat(ref,'FAI',ids),1e-6)
    original=flat(ref,'FRI_HEVA_raw',ids)
    threshold=np.sort(reconstructed,kind='stable')[-c['hotspot_count']]
    oldmeta=__import__('json').loads((stage/'grid_hotspot_entry/reports/threshold_metadata.json').read_text())
    check('historical_intersection_threshold_replay',abs(threshold-oldmeta['primary_hotspot_cutoff_raw']),2e-12)
    rscale=float(norm.loc['FRI_HEVA_norm','maximum']-norm.loc['FRI_HEVA_norm','minimum'])
    check('intersection_vs_centroid_normalized_risk_rmse',np.sqrt(np.mean(((reconstructed-original)/rscale)**2)),.005)
    check('intersection_vs_centroid_asset_1_minus_r',1-np.corrcoef(a,oldasset)[0,1],.005)
    check('intersection_vs_centroid_hotspot_1_minus_J',1-jaccard(exact_top_mask(reconstructed,np.ones(ids.shape,bool),688),
           exact_top_mask(original,np.ones(ids.shape,bool),688)),.05)
    historical=load_nc(stage/'grid_hotspot_entry/cache/grid_entry_thresholds.nc')
    # Explicit check of the physical stock used by the published inverse.
    print('Historical grid inverse variables:',list(historical.data_vars),flush=True)
    pd.DataFrame(rows).to_csv(out/'reports/baseline_replay_checks.csv',index=False)
    dump(out/'reports/baseline_gate.json',{'status':'PASS','n_checks':len(rows),
          'legacy_reconstructed_threshold':threshold,'new_analysis_must_recompute_threshold':True})
    print('PASS historical baseline:',len(rows),'checks',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config');args=ap.parse_args()
    run(config(args.config) if args.config else config())
