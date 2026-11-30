"""Standard, publication-friendly figures and a local HTML report."""
import html
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from .projection import read

CMAP=LinearSegmentedColormap.from_list('LCSR',['#356AA3','#74A1CC','#F7F7F7','#EC7B70','#BE1826'])
plt.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none','font.family':'DejaVu Sans','figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})

def save(fig,stem,dpi=300):
    for ext in ['png','pdf','svg']:
        fig.savefig(str(stem)+'.'+ext,dpi=dpi,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def spatial(df,trait,stem,point_size=2.0,dpi=300,value='ENRICHMENT_VS_UNIFORM',label='Relative evidence density'):
    v=df[value].to_numpy(float); lo=float(v.min()); hi=float(v.max())
    norm=TwoSlopeNorm(vmin=min(lo,1-1e-9),vcenter=1,vmax=max(hi,1+1e-9)); order=np.argsort(v,kind='stable')
    fig,ax=plt.subplots(figsize=(7.5,9.6)); sc=ax.scatter(df.x.to_numpy()[order],df.y.to_numpy()[order],c=v[order],cmap=CMAP,norm=norm,s=point_size,linewidths=0,rasterized=True)
    ax.set_aspect('equal'); ax.invert_yaxis(); ax.axis('off'); ax.set_title(trait,fontsize=24,fontweight='bold',pad=15)
    cb=fig.colorbar(sc,ax=ax,shrink=.76,pad=.035); ticks=sorted(set([lo, (lo+1)/2,1.,(hi+1)/2,hi])) if lo<1<hi else [1.]
    cb.set_ticks(ticks); cb.set_ticklabels([f'{x:.3f}' for x in ticks]); cb.set_label(label,fontsize=13); cb.ax.axhline(1,color='black',lw=.7)
    save(fig,stem,dpi)

def render(out,trait,point_size=2.,dpi=300,top=10):
    figs=out/'figures'; figs.mkdir(exist_ok=True); ev=out/'evidence'; stat=read(out/'lcsr.tsv'); con=read(ev/'conservation.tsv')
    spatial(read(ev/'spot_mass.tsv.gz'),trait,figs/'spatial',point_size,dpi)
    st=stat.sort_values('P_LCSR_empirical'); x=np.arange(len(st)); sig=st.significant_FDR05.astype(str).str.lower().eq('true')
    fig,ax=plt.subplots(figsize=(max(6,min(20,len(st)*.45)),4.8)); ax.scatter(x,-np.log10(st.P_LCSR_empirical),c=np.where(sig,'#BE1826','#356AA3'),s=35,zorder=3); ax.axhline(-np.log10(.05),ls='--',color='.45',lw=1); ax.set_xticks(x,st.annotation,rotation=45,ha='right'); ax.set_ylabel(r'$-\log_{10}(P)$'); ax.set_title(trait+' | annotation associations'); save(fig,figs/'annotation_rank',dpi)
    fig,ax=plt.subplots(figsize=(8,4)); ax.plot(np.arange(len(con)),con.mass,'o-',color='#356AA3',lw=2); ax.set_xticks(np.arange(len(con)),con.stage,rotation=25,ha='right'); ax.set_ylabel('Genetic evidence mass'); ax.set_title('Conservation across routing stages'); ax.set_ylim(0,max(con.mass)*1.15); save(fig,figs/'conservation',dpi)
    genes=read(ev/'gene_annotation.tsv.gz'); selected=st.loc[sig & (pd.to_numeric(st.O_E,errors='coerce')>1),'annotation'].tolist()
    # A clear non-significant fallback is exploratory, not a positive result.
    if not selected: selected=st.annotation.head(1).tolist()
    for k,a in enumerate(selected,1):
        g=genes[genes.annotation==a].head(top).sort_values('M_GENE_ANNOTATION'); fig,ax=plt.subplots(figsize=(6,max(3,len(g)*.36))); ax.barh(g.gene,g.M_GENE_ANNOTATION,color='#356AA3'); ax.set_xlabel('Genetic evidence mass'); ax.set_title(a + (' | FDR < 0.05' if a in st.loc[sig,'annotation'].tolist() else ' | exploratory (not significant)')); save(fig,figs/f'candidate_genes_{k:03d}',dpi)
    return selected

def report(out,trait,config,selected):
    st=read(out/'lcsr.tsv'); con=read(out/'evidence/conservation.tsv') if (out/'evidence/conservation.tsv').exists() else pd.DataFrame(); figs=sorted((out/'figures').glob('*.png')) if (out/'figures').exists() else []
    heading=html.escape(trait); mode=html.escape(str(config.get('mode',''))); status=html.escape(str(config['status']))
    gallery=''.join(f'<figure><img src="figures/{html.escape(p.name)}" alt="{html.escape(p.stem)}"><figcaption>{html.escape(p.stem.replace("_"," "))}</figcaption></figure>' for p in figs)
    note='No accepted signals; no association or spatial density was inferred.' if config['status']=='NO_SIGNAL' else 'RD is relative to uniform within-section allocation; annotation O/E and empirical P use the matched LD-block null. Mass is not a causal effect or mediation probability.'
    (out/'report.html').write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>{heading} | LCSR</title><style>body{{font:16px system-ui;color:#17243a;max-width:1100px;margin:35px auto;padding:20px}}h1{{color:#243e60}}table{{border-collapse:collapse;font-size:13px;width:100%}}td,th{{padding:8px;border-bottom:1px solid #ddd;text-align:left}}img{{max-width:100%;max-height:670px}}figure{{margin:20px 0}}.note{{background:#f2f5fa;padding:14px}}</style><h1>{heading} · LCSR</h1><p>{mode} | {status}</p><div class="note">{note}</div><h2>Annotation associations</h2><p><a href="lcsr.tsv">Download lcsr.tsv</a> · <a href="run_config.yaml">Run configuration</a></p>{st.to_html(index=False,escape=True)}<h2>Conservation</h2>{con.to_html(index=False,escape=True) if len(con) else 'Not applicable.'}<h2>Figures</h2>{gallery}<p>Candidate gene annotations: {html.escape(', '.join(selected))}</p></html>''',encoding='utf-8')
