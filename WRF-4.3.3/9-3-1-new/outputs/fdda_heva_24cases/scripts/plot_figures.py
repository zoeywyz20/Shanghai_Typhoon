"""Four source-data-driven publication figures; explicit comparable panels."""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[1]/'cache/matplotlib'))
import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from pyproj import Transformer
from common import config,setup,load_nc,dump

SKILL=Path('/home/wyz/.codex/skills/nature-figure/scripts')
sys.path.insert(0,str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment

plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],
    'font.size':7.2,'axes.titlesize':8,'axes.labelsize':7.2,'xtick.labelsize':6.3,'ytick.labelsize':6.3,
    'legend.fontsize':6.2,'axes.linewidth':.6,'axes.spines.top':False,'axes.spines.right':False,
    'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})

CITY_ORDER=['Jiading','Qingpu','Songjiang','Fengxian','Nanhui']
COLORS=['#607D9A','#B6A36A','#81A8A0','#AC849A','#8C95B8']
ALREADY='#252525';UNREACHABLE='#c6c9cd'

def run(c):
    project,release,stage,out=setup(c)
    h=load_nc(out/'data/hazard_all_cases.nc');heva=load_nc(out/'data/heva_all_cases.nc')
    delta=load_nc(out/'data/hazard_risk_deltas.nc');hot=load_nc(out/'data/hotspot_persistence.nc')
    margins=load_nc(out/'data/building_margin_all_cases.nc');summary=load_nc(out/'data/building_margin_summary.nc')
    grid=load_nc(out/'data/grid_definition.nc')
    cities=pd.read_csv(out/'tables/new_city_case_statistics.csv');cities=cities[cities.assignment=='centroid']
    robust=pd.read_csv(out/'tables/new_city_robustness.csv');robust=robust[robust.assignment=='centroid'].set_index('new_city').loc[CITY_ORDER]
    pairs=pd.read_csv(out/'tables/paired_hotspot_comparison.csv')
    ids=heva.grid.values.astype(int);shape=grid.analysis_mask.shape;mask=grid.analysis_mask.values.astype(bool)
    ref=list(h.case.values).index(c['reference_case']);n=h.sizes['case']
    x,y=Transformer.from_crs(4326,32651,always_xy=True).transform(grid.lon.values,grid.lat.values)
    x=x/1000;y=y/1000
    bounds=(float(x[mask].min()-2),float(x[mask].max()+2),float(y[mask].min()-2),float(y[mask].max()+2))
    ratio=(bounds[3]-bounds[2])/(bounds[1]-bounds[0])
    districts=gpd.read_file(project/'outputs/static/shanghai_districts_16_qc.geojson').to_crs(32651)
    def field(a):
        a=np.asarray(a);f=np.full(shape,np.nan);f.ravel()[ids]=a;return f
    def panel(ax,label,title):
        ax.set_gid('panel_'+label)
        ax.set_title(title,loc='left',pad=8)
        ax.annotate(label,xy=(0,1),xycoords='axes fraction',xytext=(-17,8),textcoords='offset points',
                    ha='left',va='bottom',weight='bold',fontsize=9)
    def canvas(height=182):
        fig=plt.figure(figsize=(180/25.4,height/25.4))
        gs=fig.add_gridspec(2,2,left=.13,right=.97,bottom=.16,top=.94,wspace=.38,hspace=.62)
        axes=np.array([fig.add_subplot(gs[i,j]) for i in range(2) for j in range(2)]).reshape(2,2)
        for ax in axes.ravel():ax.set_box_aspect(ratio)
        return fig,axes
    def draw_map(ax,a,vmin=None,vmax=None,cmap='viridis',norm=None):
        a=np.asarray(a)
        img=ax.pcolormesh(x,y,field(a),shading='nearest',cmap=cmap,vmin=vmin,vmax=vmax,norm=norm,rasterized=True)
        # All maps use UTM51N and the exact same Shanghai extent.
        for geom in districts.geometry:
            polys=list(geom.geoms) if hasattr(geom,'geoms') else [geom]
            for poly in polys:
                xx,yy=poly.exterior.xy
                ax.plot(np.asarray(xx)/1000,np.asarray(yy)/1000,color='#555555',lw=.35)
        ax.set_xlim(bounds[:2]);ax.set_ylim(bounds[2:]);ax.set_aspect('equal',adjustable='box')
        ax.set_xlabel('Easting (km)',labelpad=2);ax.set_ylabel('Northing (km)',labelpad=2)
        ax.tick_params(length=2.5,pad=2)
        ax.locator_params(axis='both',nbins=3)
        return img
    def colorbar(fig,ax,img,label,ticks=None):
        fig.canvas.draw();p=ax.get_position()
        ca=fig.add_axes([p.x0,p.y0-.077,p.width,.013],label='colorbar_'+str(len(fig.axes)))
        cb=fig.colorbar(img,cax=ca,orientation='horizontal',ticks=ticks)
        cb.set_label(label,labelpad=2,fontsize=7)
        cb.ax.tick_params(labelsize=6,length=2,pad=1)
        return ca
    def save(fig,axes,name,excluded):
        fig.canvas.draw()
        require_matplotlib_panel_alignment(fig,json_out=out/f'reports/{name}.alignment.json',
            overlay_svg=out/f'reports/{name}.alignment.svg',exclude_axes=excluded,strict=True,
            require_panel_labels=True,tolerance_pt=1.5,gutter_tolerance_pt=1.5)
        fig.savefig(out/f'figures/{name}.pdf')
        fig.savefig(out/f'figures/{name}.svg')
        fig.savefig(out/f'figures/{name}.png',dpi=600)
        fig.savefig(out/f'figures/{name}.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
        plt.close(fig)
        print('Rendered',name,flush=True)
    contract={
      'backend':'Python/matplotlib; source-data maps and observed configuration points only',
      'width_mm':180,'minimum_glyph_pt':5,'map_projection':'EPSG:32651','map_extent_km':bounds,
      'archetype':'quantitative grid',
      'A':{'question':'Where and by how much do FDDA configurations change H?',
           'panels':['reference field','ensemble spread','matched absolute departure','top688 core recurrence']},
      'B':{'question':'Does spatial modulation make risk-core recurrence differ from hazard-core recurrence?',
           'panels':['fixed transfer factor W','absolute risk spread','risk-core recurrence','paired hazard/risk Jaccard across identical case pairs']},
      'C':{'question':'How do finite entry margins and unattainability vary across configurations?',
           'panels':['case20 states and margin','conditional finite median','conditional conservative P10','finite IQR and unavailable support']},
      'D':{'question':'Which new-city comparisons persist within the configuration ensemble?',
           'panels':['distribution of per-case spatial medians','per-case rank','per-case state shares','typical margin vs configuration IQR']}}
    dump(out/'reports/figure_contract.json',contract)

    fig,axes=canvas();cb=[]
    values=[h.FHI.values[ref],delta.H_sd.values,delta.H_delta_abs_median.values,hot.hazard_hotspot_frequency.values]
    titles=['case20 hazard index','Hazard spread across configurations','Median absolute change from case20','Hazard top-688 recurrence']
    labels=['FHI','Population SD of FHI','Median |ΔFHI|','Fraction of configurations']
    cmaps=['YlOrBr','magma','magma','viridis']
    for i,(ax,a) in enumerate(zip(axes.ravel(),values)):
        panel(ax,'abcd'[i],titles[i]);img=draw_map(ax,a,vmin=0,vmax=1 if i==3 else None,cmap=cmaps[i])
        cb.append(colorbar(fig,ax,img,labels[i]))
    fig.text(.13,.025,f'{n} FDDA configurations; 6,872 fixed land cells; 12–18 September 2024 UTC',fontsize=7)
    save(fig,axes,'figure_A_hazard_propagation',cb)

    fig,axes=canvas();cb=[]
    for i,(a,title,label,cmap) in enumerate([
        (heva.W.values,'Static transfer factor','W = FEI × FVI / max(FAI, 10⁻⁶)','YlGnBu'),
        (delta.R_sd.values,'Raw risk spread','Population SD of raw HEVA risk','magma'),
        (hot.risk_hotspot_frequency.values,'Risk top-688 recurrence','Fraction of configurations','viridis')]):
        ax=axes.ravel()[i];panel(ax,'abcd'[i],title);im=draw_map(ax,a,vmin=0,vmax=1 if i==2 else None,cmap=cmap)
        cb.append(colorbar(fig,ax,im,label))
    ax=axes[1,1];panel(ax,'d','Matched configuration pairs')
    # Each thin segment preserves the pairing; lines sit behind the summaries.
    for row in pairs.itertuples():ax.plot([1,2],[row.hazard_jaccard,row.risk_jaccard],color='#b8bec3',alpha=.16,lw=.35,zorder=1)
    bp=ax.boxplot([pairs.hazard_jaccard,pairs.risk_jaccard],positions=[1,2],widths=.34,patch_artist=True,
        showfliers=False,medianprops={'color':'#222222','lw':1.2},boxprops={'linewidth':.7},whiskerprops={'linewidth':.7},capprops={'linewidth':.7})
    for b,color in zip(bp['boxes'],['#cba578','#7da4b7']):b.set_facecolor(color)
    ax.set_xticks([1,2],['Hazard','HEVA risk']);ax.set_ylabel('Top-688 Jaccard');ax.set_xlim(.5,2.5);ax.set_ylim(0,1.02)
    ax.grid(axis='y',lw=.4,color='#e8e8e8');ax.set_axisbelow(True)
    fig.text(.13,.025,f'{len(pairs)} matched case pairs; boxes: median and IQR; whiskers: 1.5 × IQR',fontsize=7)
    save(fig,axes,'figure_B_risk_propagation',cb)

    fig,axes=canvas(190);cb=[]
    state=margins.status.values;finite=summary.M_finite_count.values
    data=[margins.M.values[ref]/1e6,summary.M_p50.values/1e6,summary.M_p10.values/1e6,summary.M_iqr.values/1e6]
    vmax=float(np.nanmax(np.stack(data[:3])));sdmax=float(np.nanmax(data[3]))
    titles=['case20 entry margin','Finite-member median margin','Finite-member P10 margin','Finite-member IQR and support']
    for i,(ax,a) in enumerate(zip(axes.ravel(),data)):
        panel(ax,'abcd'[i],titles[i]);image=draw_map(ax,a,vmin=0,vmax=vmax if i<3 else sdmax,cmap='viridis' if i<3 else 'magma')
        already=(state[ref]==1) if i==0 else (a==0)&((state==1).any(0))
        unavailable=(state[ref]==3) if i==0 else finite==0
        for take,color in [(already,ALREADY),(unavailable,UNREACHABLE)]:
            if take.any():ax.pcolormesh(x,y,field(np.where(take,1,np.nan)),shading='nearest',cmap=ListedColormap([color]),vmin=0,vmax=1,rasterized=True)
        if i>0:
            mixed=(finite>0)&(finite<n)
            ax.scatter(heva.x_utm51n_m.values[mixed]/1000,heva.y_utm51n_m.values[mixed]/1000,
                       s=.8,color='#777777',marker='.',linewidths=0,rasterized=True)
        cb.append(colorbar(fig,ax,image,'Margin (10⁶ m³ km⁻²)' if i<3 else 'Margin IQR (10⁶ m³ km⁻²)'))
    fig.legend(handles=[Patch(facecolor=ALREADY,label='At reference level / zero quantile'),
                        Patch(facecolor=UNREACHABLE,label='Unreachable / no finite member')],
               loc='lower left',bbox_to_anchor=(.10,.027),ncol=2,frameon=False,columnspacing=1.5)
    fig.text(.13,.018,'Grey dots: some members unreachable. Quantiles condition on finite members, including zero.',fontsize=6.5)
    save(fig,axes,'figure_C_building_margins',cb)

    fig=plt.figure(figsize=(180/25.4,151/25.4))
    gs=fig.add_gridspec(2,2,left=.13,right=.97,bottom=.15,top=.93,wspace=.48,hspace=.74)
    axes=np.array([fig.add_subplot(gs[i,j]) for i in range(2) for j in range(2)]).reshape(2,2)
    ax=axes[0,0];panel(ax,'a','Per-configuration spatial medians')
    vals=[cities.loc[cities.new_city==city,'finite_margin_median'].to_numpy()/1e6 for city in CITY_ORDER]
    b=ax.boxplot(vals,positions=np.arange(5),widths=.5,showfliers=False,patch_artist=True,
        medianprops={'color':'#222222','lw':1},boxprops={'linewidth':.6},whiskerprops={'linewidth':.6},capprops={'linewidth':.6})
    for j,(a,color) in enumerate(zip(vals,COLORS)):
        b['boxes'][j].set_facecolor(color)
        # Deterministic ordered offsets show every configuration, without random jitter.
        ax.scatter(j+np.linspace(-.17,.17,len(a)),a,s=7,color='#333333',alpha=.6,linewidths=0,zorder=3)
    ax.set_xticks(range(5),CITY_ORDER,rotation=35,ha='right',rotation_mode='anchor')
    ax.set_ylabel('Finite spatial median (10⁶ m³ km⁻²)');ax.grid(axis='y',color='#ececec',lw=.5);ax.set_axisbelow(True)
    ax=axes[0,1];panel(ax,'b','New-city margin ranks')
    rank=cities.pivot(index='new_city',columns='case_id',values='margin_rank').loc[CITY_ORDER,h.case.values]
    im=ax.imshow(rank.to_numpy(),vmin=.5,vmax=5.5,cmap=ListedColormap(['#8f4d48','#c88c64','#decbb0','#a8bdc5','#657f9c']),aspect='auto')
    ax.set_yticks(range(5),CITY_ORDER);ax.set_xticks(range(n),[str(int(x.replace('case',''))) for x in h.case.values],rotation=90)
    ax.set_xlabel('FDDA case');ax.tick_params(axis='x',labelsize=5.5,length=0);ax.tick_params(axis='y',length=0)
    for text in ax.get_xticklabels():text.set_rotation_mode('anchor')
    ax.spines[['left','bottom']].set_visible(False)
    # Legend separate from heatmap avoids squeezing its plot rectangle.
    for i in range(5):
        for j in range(n):
            value=rank.iloc[i,j]
            ax.text(j,i,str(int(value)),ha='center',va='center',fontsize=5.5,
                    color='white' if value in [1,5] else '#242424')
    ax=axes[1,0];panel(ax,'c','State shares in every configuration')
    for j,city in enumerate(CITY_ORDER):
        g=cities[cities.new_city==city].set_index('case_id').loc[h.case.values]
        xpos=j+np.linspace(-.31,.31,n);bottom=np.zeros(n)
        for col,color,label in [('already_fraction',ALREADY,'Already'),('attainable_fraction','#83a9a5','Attainable'),('unreachable_fraction',UNREACHABLE,'Unreachable')]:
            vv=g[col].to_numpy()*100
            ax.bar(xpos,vv,bottom=bottom,width=.62/n,color=color,edgecolor='none',label=label if j==0 else None)
            bottom+=vv
    ax.set_xticks(range(5),CITY_ORDER,rotation=35,ha='right',rotation_mode='anchor');ax.set_ylabel('Share of valid city cells (%)');ax.set_ylim(0,101)
    fig.legend(handles=[Patch(facecolor=ALREADY,label='Already'),Patch(facecolor='#83a9a5',label='Attainable'),
                        Patch(facecolor=UNREACHABLE,label='Unreachable')],
               loc='lower left',bbox_to_anchor=(.12,.050),ncol=3,frameon=False,handlelength=.8,columnspacing=1.2)
    ax=axes[1,1];panel(ax,'d','Typical margin and scenario spread')
    xx=robust.scenario_median_of_spatial_medians.to_numpy()/1e6;yy=robust.scenario_iqr.to_numpy()/1e6
    ax.scatter(xx,yy,c=COLORS,s=32,edgecolors='white',linewidths=.5)
    # Direct labels use offsets beyond the data marks; no opaque text mask.
    order=np.argsort(yy)
    for j in range(5):
        ax.annotate(CITY_ORDER[j],(xx[j],yy[j]),xytext=(8,8),textcoords='offset points',fontsize=6.3)
    ax.set_xlim(max(0,xx.min()-.5),xx.max()+1.7);ax.set_ylim(max(0,yy.min()-.08),yy.max()+.14)
    ax.set_xlabel('Median of city medians (10⁶ m³ km⁻²)');ax.set_ylabel('IQR of city medians (10⁶ m³ km⁻²)')
    sizes=' / '.join(str(int(x)) for x in robust.n_valid_cells)
    fig.text(.13,.018,f'Centre membership: {sizes} cells; {n} configurations. Rank 1 = smallest margin.',fontsize=6.5)
    save(fig,axes,'figure_D_new_city_robustness',[])

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config');args=ap.parse_args()
    run(config(args.config) if args.config else config())
