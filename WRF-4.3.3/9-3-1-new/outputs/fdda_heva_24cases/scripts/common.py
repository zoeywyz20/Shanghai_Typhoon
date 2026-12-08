"""Shared I/O and explicit reuse of the established HEVA model."""
from __future__ import annotations
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'config/analysis_config.yaml'
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'cache/matplotlib'))
sys.dont_write_bytecode = True

def config(path=DEFAULT_CONFIG):
    c = yaml.safe_load(Path(path).read_text())
    c['_config_path'] = str(Path(path).resolve())
    return c

def setup(c):
    project = Path(c['paths']['legacy_project'])
    release = Path(c['paths']['legacy_release'])
    stage = release / 'stage3_building_capacity'
    sys.path.insert(0, str(project / 'src'))
    sys.path.insert(0, str(stage / 'scripts'))
    sys.path.insert(0, str(stage / 'grid_hotspot_entry/scripts'))
    for name in ['config','data','tables','figures','reports','scripts','tests','cache','logs']:
        (Path(c['paths']['output_root']) / name).mkdir(parents=True, exist_ok=True)
    return project, release, stage, Path(c['paths']['output_root'])

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()

def clean(value):
    if isinstance(value, dict): return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, Path): return str(value)
    if isinstance(value, float) and not np.isfinite(value): return None
    return value

def dump(path, value):
    Path(path).write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def load_nc(path):
    with xr.open_dataset(path) as d: return d.load()

def write_nc(ds, path):
    path = Path(path)
    tmp = path.with_suffix('.partial.nc')
    enc = {n:{'zlib':True,'complevel':4} for n in ds.data_vars if ds[n].dtype.kind in 'fiu'}
    ds.to_netcdf(tmp,engine='netcdf4',encoding=enc)
    tmp.replace(path)

def flat(ds, name, ids): return ds[name].values.ravel()[ids].astype(float)

def require_same_grid(lat,lon,reference_lat,reference_lon,ids=None,reference_ids=None):
    for x,y in [(lat,reference_lat),(lon,reference_lon)]:
        if np.shape(x)!=np.shape(y) or not np.allclose(x,y,rtol=0,atol=2e-5):
            raise ValueError('grid coordinates differ')
    if ids is not None and not np.array_equal(ids,reference_ids):raise ValueError('grid IDs or order differ')

def top_masks(values, count):
    """Legacy stable ascending order; larger grid ID wins an exact tie."""
    a=np.atleast_2d(values)
    if not np.isfinite(a).all() or not 0<count<=a.shape[1]: raise ValueError('invalid top-k input')
    order=np.argsort(a,axis=1,kind='stable')[:,-count:]
    out=np.zeros(a.shape,bool)
    np.put_along_axis(out,order,True,axis=1)
    return out

def pairwise_jaccard(masks):
    x=masks.astype(np.int64)
    inter=x @ x.T
    union=x.sum(1)[:,None]+x.sum(1)[None,:]-inter
    return np.divide(inter,union,out=np.ones(inter.shape,float),where=union!=0)

def finite_summary(values, axis=0):
    """Unreachable is NaN; zeros for already-at-threshold remain in quantiles."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        q=np.nanquantile(values,[0,.1,.25,.5,.75,.9,1],axis=axis,method='linear')
    return dict(zip(['min','p10','p25','p50','p75','p90','max'],q)), np.isfinite(values).sum(axis=axis)

def extended_quantiles(margins, axis=0):
    """Inverse empirical CDF: no interpolation across infinity."""
    a=np.moveaxis(np.where(np.isnan(margins),np.inf,margins),axis,0)
    a=np.sort(a,axis=0)
    return {f'p{int(100*q)}':a[max(0,int(np.ceil(q*len(a)))-1)] for q in [.1,.25,.5,.75,.9]}

def invert(threshold, h, pd_norm, asset, density, v, a, dmin, dmax, epsilon=1e-6):
    """Call the existing production inverse, preserving its three states."""
    from compute_grid_entry_thresholds import invert_threshold
    h=np.atleast_2d(h)
    outputs=[]
    for hs in h:
        k=hs*v/np.maximum(a,epsilon)
        current=k*(pd_norm+asset)/2
        valid=np.isfinite(hs)&np.isfinite(pd_norm)&np.isfinite(asset)&np.isfinite(density)&np.isfinite(v)&np.isfinite(a)
        o=invert_threshold(threshold,current,asset,density,density,pd_norm,k,valid,dmin,dmax,1.)
        # In the production inverse nonpositive K is unreachable; nonfinite
        # model inputs are invalid, never silently classed as finite margins.
        o['k']=k
        outputs.append(o)
    return {k:np.stack([o[k] for o in outputs]) for k in outputs[0]}
