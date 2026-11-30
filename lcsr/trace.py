"""On-demand exact route decomposition and selected-route Sankey."""
from pathlib import Path
import numpy as np
import pandas as pd
from .projection import read,write,require,read_spots,spatial_profiles


def trace(run,out,annotation=None,locus=None,signal=None,gene=None,top=30,spatial_map=False):
    import yaml
    import plotly.graph_objects as go
    run=Path(run); out=Path(out); out.mkdir(parents=True,exist_ok=False)
    config=yaml.safe_load((run/'run_config.yaml').read_text()); require(config['status']=='COMPLETE','Completed signal-bearing run required.')
    ev=run/'evidence'; inter=run/'intermediate'
    s=read(ev/'signals.tsv.gz',dtype={'locus':str,'signal_id':str,'SNP':str}); h=read(ev/'signal_mass.tsv',dtype={'locus':str,'signal_id':str})
    if locus: s=s[s.locus==locus]
    if signal: s=s[s.signal_id==signal]
    s=s.merge(h[['locus','signal_id','H_signal']],on=['locus','signal_id'],validate='many_to_one'); require(len(s)>0,'No matching signals.')
    s['M_SIGNAL_SNP']=s.H_signal*s.P_SNP_GIVEN_SIGNAL
    parts=[]; snps=set(s.SNP)
    for c in read(inter/'snp_gene.tsv.gz',dtype={'SNP':str,'gene':str},usecols=['SNP','gene','P_GENE_GIVEN_SNP'],chunksize=500000):
        c=c[c.SNP.isin(snps)]
        if gene: c=c[c.gene==gene]
        if len(c): parts.append(c)
    require(bool(parts),'No matching SNP-to-gene edges.')
    x=s.merge(pd.concat(parts,ignore_index=True),on='SNP',validate='many_to_many'); x['M_SNP_GENE']=x.M_SIGNAL_SNP*x.P_GENE_GIVEN_SNP
    ga=read(inter/'gene_annotation_weights.tsv.gz',dtype={'gene':str,'annotation':str}); ga=ga[ga.gene.isin(x.gene)]
    if annotation: ga=ga[ga.annotation==annotation]
    require(len(ga)>0,'No matching annotation.')
    # Filtered exact route output. Limit in-memory expansion, not path content.
    path=out/'routing_paths.tsv.gz'; total=0.; count=0; best=pd.DataFrame(); first=True
    full_H=float(h.H_signal.sum())
    for start in range(0,len(x),max(1,500000//max(1,ga.annotation.nunique()))):
        w=x.iloc[start:start+max(1,500000//max(1,ga.annotation.nunique()))].merge(ga,on='gene',validate='many_to_many')
        w['M_SNP_GENE_ANNOTATION']=w.M_SNP_GENE*w.P_ANNOTATION_GIVEN_GENE
        w['Path_share_of_signal']=w.M_SNP_GENE_ANNOTATION/w.H_signal
        w['Path_share_of_trait']=w.M_SNP_GENE_ANNOTATION/full_H
        total+=float(w.M_SNP_GENE_ANNOTATION.sum()); count+=len(w)
        w.to_csv(path,sep='\t',index=False,compression='gzip',mode='w' if first else 'a',header=first); first=False
        best=pd.concat([best,w.nlargest(top,'M_SNP_GENE_ANNOTATION')],ignore_index=True).nlargest(top,'M_SNP_GENE_ANNOTATION')
    # Aggregate top routes only; deliberately no fictional Other edges.
    best=best[best.M_SNP_GENE_ANNOTATION>0]; captured=float(best.M_SNP_GENE_ANNOTATION.sum())
    if len(best):
        best=best.copy(); best['signal_key']=best.locus.astype(str)+':'+best.signal_id.astype(str)
        stages=['signal_key','SNP','gene','annotation']; names=[]; indices={}; edges={}
        for r in best.itertuples(index=False):
            nodes=[]
            for stage in stages:
                key=(stage,str(getattr(r,stage)))
                if key not in indices: indices[key]=len(names); names.append(key[1])
                nodes.append(indices[key])
            for a,b in zip(nodes,nodes[1:]): edges[a,b]=edges.get((a,b),0.)+r.M_SNP_GENE_ANNOTATION
        fig=go.Figure(go.Sankey(node={'label':names,'pad':13},link={'source':[a for a,b in edges],'target':[b for a,b in edges],'value':list(edges.values())})); fig.update_layout(title=f'Top {len(best)} selected paths | {captured/total:.1%} of selected mass (not all routes)'); fig.write_html(out/'sankey.html',include_plotlyjs=True)
    write(pd.DataFrame([{'selected_route_n':count,'selected_mass':total,'share_of_trait':total/full_H,'displayed_mass':captured,'displayed_share_of_selected':captured/total if total else 0}]),out/'trace_summary.tsv')
    if spatial_map:
        require(annotation is None,'Spatial map requires no annotation filter; use locus, signal or gene.')
        gm=x.groupby('gene').M_SNP_GENE.sum(); spots=read_spots(inter/'spot_annotation.tsv')
        kernel=config['kernel_file']; k=Path(kernel); k=k if k.is_absolute() else run/k
        _,_,m,_=spatial_profiles(k,config['backend'],spots,gm.index,gm.to_numpy(float)); H=float(gm.sum()); require(H>0,'No positive selected evidence.')
        spots['M_SPOT']=m; spots['P_SPOT']=m/H; spots['ENRICHMENT_VS_UNIFORM']=len(spots)*m/H; write(spots,out/'spot_mass.tsv.gz')
        from .visualization import spatial
        spatial(spots,'Selected genetic evidence',out/'spatial')
