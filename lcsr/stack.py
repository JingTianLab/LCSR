"""General ordered-section adapter for the original whole-brain KNN score."""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pandas as pd
import yaml
from .projection import read,write,require
from ._core import wholebrain_3d as wb


def stack(a):
    import plotly.graph_objects as go
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from .visualization import CMAP,save
    manifest=Path(a.manifest).resolve(); m=read(manifest,dtype={'section':str,'run_dir':str}); require({'section','position','run_dir'}<=set(m),'Manifest requires section, position, run_dir.'); require(len(m)>=2 and m.section.is_unique,'At least two unique sections required.'); m['position']=pd.to_numeric(m.position,errors='raise'); require(np.isfinite(m.position).all() and m.position.is_unique,'Positions must be finite and unique.'); m=m.sort_values('position'); require(len({str((manifest.parent/x).resolve()) for x in m.run_dir})==len(m),'Each section must have a distinct run directory.')
    require(a.knn>=8 and a.threads>0 and a.section_gap>0,'Invalid KNN options.')
    out=Path(a.out).resolve(); out.mkdir(parents=True,exist_ok=False); slices=[]; frames=[]; configs=[]
    for rank,r in enumerate(m.itertuples(index=False)):
        run=(manifest.parent/r.run_dir).resolve(); cfg=yaml.safe_load((run/'run_config.yaml').read_text()); require(cfg['status']=='COMPLETE','Every section must be complete.'); configs.append(cfg)
        s=read(run/'evidence/spot_mass.tsv.gz',dtype={'spot':str,'annotation':str}); xy=s[['x','y']].to_numpy(float); q=np.quantile(xy,[.01,.99],axis=0); span=float(np.max(q[1]-q[0])); require(span>0 and np.isfinite(xy).all(),'Degenerate coordinates.')
        require(s.spot.is_unique and np.isclose(s.P_SPOT.sum(),1,atol=1e-8) and np.allclose(s.ENRICHMENT_VS_UNIFORM,len(s)*s.P_SPOT,atol=1e-8),'Invalid section mass proportions.')
        slices.append({'xy_raw':xy,'center':q.mean(axis=0),'span':span,'section':r.section,'position':r.position,'rank':rank,'table':s})
    require(len({c['trait'] for c in configs})==1 and len({c['backend'] for c in configs})==1,'All sections must share trait and backend.')
    require(np.allclose([c['total_signal_mass'] for c in configs],configs[0]['total_signal_mass'],rtol=1e-9),'Sections must reuse the same total genetic mass.')
    # Same signal identities/weights are required, not merely equal total H.
    import hashlib
    fingerprints=[]
    for r in m.itertuples(index=False):
        e=(manifest.parent/r.run_dir).resolve()/'evidence'; s=read(e/'signals.tsv.gz',dtype=str); h=read(e/'signal_mass.tsv',dtype=str)
        g=read(e/'gene_mass.tsv.gz',dtype=str); fingerprints.append(hashlib.sha256((s.sort_values(['locus','signal_id','SNP']).to_csv(index=False)+h.sort_values(['locus','signal_id']).to_csv(index=False)+g.sort_values('gene').to_csv(index=False)).encode()).hexdigest())
    require(len(set(fingerprints))==1,'Sections must reuse identical accepted fine-mapping signals.')
    scale=float(np.quantile([x['span'] for x in slices],.95))
    for s in slices:s['xy_kernel']=(s['xy_raw']-s['center'])/scale
    nn=wb.estimate_xy_nearest_neighbor(slices,a.threads); lo=float(m.position.min()); span=max(float(m.position.max()-lo),1.)
    for s in slices:
        f=s['table'].copy(); n=len(f); xy=s['xy_kernel']; f['section']=s['section']; f['slice_rank']=s['rank']; f['slice_observation_n']=n; f['RD_within_slice']=f.ENRICHMENT_VS_UNIFORM; f['kernel_section']=(s['position']-lo)*nn*a.section_gap; f['kernel_spatial_x']=xy[:,0]; f['kernel_spatial_y']=xy[:,1]; f['section_axis']=((s['position']-lo)/span-.5)*1.35; f['spatial_x']=np.clip(xy[:,0],-.55,.55); f['spatial_y']=np.clip(xy[:,1],-.55,.55); frames.append(f)
    data=pd.concat(frames,ignore_index=True); wb.ARGS=SimpleNamespace(knn=a.knn,knn_workers=a.threads,batch_size=20000,bandwidth_quantile=.5)
    audit=wb.compute_wholebrain_local_score(data); write(data,out/'wholebrain_spot_scores.tsv.gz'); log=np.log2(np.maximum(data.WB_local_RD.to_numpy(float),1e-12)); limit=max(float(np.quantile(np.abs(log),.99)),1e-8)
    custom=data[['section','spot','annotation','RD_within_slice','WB_local_RD']].to_numpy(); fig=go.Figure(go.Scatter3d(x=data.section_axis,y=data.spatial_x,z=data.spatial_y,mode='markers',marker={'size':2,'color':log,'colorscale':[[0,'#356AA3'],[.5,'#F7F7F7'],[1,'#BE1826']],'cmin':-limit,'cmax':limit,'colorbar':{'title':'log2 local RD'}},customdata=custom,hovertemplate='Section %{customdata[0]}<br>Spot %{customdata[1]}<br>Annotation %{customdata[2]}<br>Within-section RD %{customdata[3]:.4f}<br>Local RD %{customdata[4]:.4f}<extra></extra>')); fig.update_layout(title=configs[0]['trait']+' | ordered-section local relative enrichment',scene={'xaxis_title':'Section order','yaxis_title':'Aligned x','zaxis_title':'Aligned y','aspectmode':'data'}); fig.write_html(out/'wholebrain_interactive.html',include_plotlyjs=True)
    p=plt.figure(figsize=(9,6)); ax=p.add_subplot(projection='3d'); sc=ax.scatter(data.section_axis,data.spatial_x,data.spatial_y,c=log,cmap=CMAP,norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit),s=.7,linewidths=0,rasterized=True); ax.set_axis_off(); ax.set_title(configs[0]['trait']); p.colorbar(sc,ax=ax,label='log2 local RD',shrink=.65); save(p,out/'wholebrain')
    (out/'stack_audit.json').write_text(json.dumps({'knn':min(a.knn,len(data)),'section_gap':a.section_gap,'common_scale':scale,'median_xy_nn':nn,'color_limit_abs_log2':limit,'cross_section_audit':audit,'interpretation':'Ordered sections, not physical anatomical registration; uniform-within-section local relative density, not pooled absolute mass or spot significance.'},indent=2)); print('[LCSR] 3D stack complete.')
