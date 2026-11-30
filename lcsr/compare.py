"""Descriptive cross-trait heatmap of matched-null annotation enrichment."""
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from .projection import read,write,require
from .visualization import CMAP,save
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


def compare(manifest,out):
    mpath=Path(manifest).resolve(); m=read(mpath,dtype={'trait':str,'run_dir':str}); require({'trait','run_dir'}<=set(m) and len(m)>0 and m.trait.is_unique,'Manifest requires unique trait and run_dir columns.')
    frames=[]; backends=set(); annotations=set()
    for row in m.itertuples(index=False):
        d=(mpath.parent/row.run_dir).resolve(); cfg=yaml.safe_load((d/'run_config.yaml').read_text()); require(cfg['status'] in ('COMPLETE','NO_SIGNAL'),'Incomplete input run.'); backends.add(cfg['backend']); t=read(d/'lcsr.tsv',dtype={'annotation':str}); require(t.annotation.is_unique,'Duplicate annotation in result.'); annotations.update(t.annotation); t['trait']=row.trait; frames.append(t) if len(t) else None
    require(len(backends)==1,'Use one spatial backend per comparison.'); require(bool(annotations),'No tested annotations.')
    df=pd.concat(frames,ignore_index=True); out=Path(out).resolve(); out.mkdir(parents=True,exist_ok=False); write(df,out/'associations.tsv')
    df['log2_O_E']=np.log2(pd.to_numeric(df.O_E,errors='coerce').where(pd.to_numeric(df.O_E,errors='coerce')>0))
    order=m.trait.tolist(); ann=sorted(annotations); z=df.pivot(index='trait',columns='annotation',values='log2_O_E').reindex(index=order,columns=ann); sig=df.assign(sig=df.significant_FDR05.astype(str).str.lower().eq('true')).pivot(index='trait',columns='annotation',values='sig').reindex(index=order,columns=ann).eq(True)
    v=z.to_numpy(float); finite=np.isfinite(v); limit=max(float(np.max(np.abs(v[finite]))) if finite.any() else 0.,1e-8); cmap=CMAP.copy(); cmap.set_bad('#dddddd')
    fig,ax=plt.subplots(figsize=(max(7,len(ann)*.48),max(3,len(order)*.5+2))); im=ax.imshow(np.ma.masked_invalid(v),cmap=cmap,norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit),aspect='auto'); y,x=np.where(sig.to_numpy(bool)&finite); ax.scatter(x,y,c='black',s=13); ax.set_xticks(range(len(ann)),ann,rotation=45,ha='right'); ax.set_yticks(range(len(order)),order); ax.set_title('Annotation enrichment | dots: within-run FDR < 0.05'); fig.colorbar(im,ax=ax,label='log2(O/E)'); save(fig,out/'multi_trait_heatmap'); print('[LCSR] Multi-trait comparison complete.')
