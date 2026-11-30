"""Target-conditioned evidence routing from a completed LCSR v1 run.

No inference, kernel recomputation, or re-normalization is performed. The
three-column figure follows the MouseFull shared-gene Sankey style; exact
positive Signal-SNP-Gene-Annotation paths are exported separately.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from .provenance import output_manifest

KEY = ['locus', 'signal_id']
SGKEY = KEY + ['gene']
P_SNP = 'P_SNP_GIVEN_SIGNAL'
P_GENE = 'P_GENE_GIVEN_SNP'
P_ANN = 'P_ANNOTATION_GIVEN_GENE'
M_TARGET = 'M_SIGNAL_GENE_TARGET'
RTOL, ATOL = 1e-9, 1e-8
GENE_COLORS = ['#C15D69','#4D907A','#6F89A5','#C09242','#9C7396',
               '#9A984E','#7B71A7','#488F8A','#5C929E','#B26F87',
               '#8B9572','#B9785C','#7E82A0','#8DADA0','#B3A368']
CELL_COLORS = dict(zip([
    'Telencephalon excitatory neurons','Astrocytes',
    'Vascular and leptomeningeal cells','Oligodendrocytes',
    'Telencephalon inhibitory neurons','Microglia',
    'Di- and mesencephalon neurons','Endothelial cells',
    'Rhombencephalon neurons','Olfactory bulb inhibitory neurons',
    'Ependymal cells','Cholinergic, monoaminergic, peptidergic neurons',
    'Oligodendrocyte precursor cells','Choroid plexus epithelial cells',
    'Olfactory bulb excitatory neurons','Dentate gyrus granule neurons',
    'Olfactory ensheathing cells','Hypendymal cells','Cerebral nuclei neuroblasts'],
    ['#C55A67','#D1A24A','#4D967D','#8875B2','#4B7DA8','#A5B45B',
     '#D3B56D','#3F989D','#B477A1','#72A45D','#C08A61','#5B9584',
     '#929E50','#A78BC1','#7F6AA7','#A79779','#84A98A','#D1B88C','#AD7D98']))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, columns=None, **kwargs):
    dtypes = {k: str for k in ('locus','signal_id','SNP','gene','annotation','CHR','LD_BLOCK','anchor_SNP')}
    return pd.read_csv(path, sep='\t', dtype=dtypes, usecols=columns,
                       keep_default_na=False, **kwargs)


def write(df, path):
    df.to_csv(path, sep='\t', index=False, compression='infer')


def numeric(df, cols, probability=()):
    for c in cols:
        a = pd.to_numeric(df[c], errors='raise').to_numpy(float)
        require(np.isfinite(a).all() and (a >= 0).all(), f'Invalid {c}')
        if c in probability:
            require((a <= 1 + ATOL).all(), f'Probability > 1: {c}')
        df[c] = a
    return df


def unique(df, cols, name):
    require(not df.duplicated(cols).any(), f'Duplicate {name}: {cols}')
    for c in cols:
        require(df[c].astype(str).str.len().gt(0).all(), f'Empty key: {name}/{c}')


def agree(a, b, name, audit):
    a, b = np.asarray(a, float), np.asarray(b, float)
    require(a.shape == b.shape, f'{name}: shape mismatch')
    err = float(np.max(np.abs(a-b))) if a.size else 0.
    require(np.allclose(a, b, rtol=RTOL, atol=ATOL),
            f'{name}: mismatch, max absolute error {err:.12g}')
    audit.append({'check': name, 'max_absolute_error': err, 'status': 'PASS'})


def aligned(source, expected_index, name):
    require(source.index.is_unique, f'{name}: duplicate key')
    require(source.index.difference(expected_index).empty and expected_index.difference(source.index).empty,
            f'{name}: incompatible keys')
    return source.reindex(expected_index).to_numpy(float)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def genomic_order(chrom, bp, locus, sid):
    c = str(chrom).removeprefix('chr').upper()
    rank = int(c) if c.isdigit() else {'X':23,'Y':24,'M':25,'MT':25}.get(c,99)
    return rank, c, int(bp), str(locus), str(sid)


def analyze(run, out, annotation, top_genes, top_signals, dpi, font_family, chunksize):
    require(top_genes > 0 and top_signals > 0 and dpi > 0 and chunksize > 0,
            'All numerical options must be positive.')
    require(annotation.strip(), 'Annotation must not be empty.')
    run, out = Path(run).expanduser().resolve(), Path(out).expanduser().resolve()
    require(out.is_dir() and not any(out.iterdir()), f'Staging directory must be empty: {out}')
    ev, inter = run/'evidence', run/'intermediate'
    files = dict(config=run/'run_config.yaml', results=run/'lcsr.tsv',
                 signal_mass=ev/'signal_mass.tsv', signal_snp=ev/'signal_snp.tsv.gz',
                 signal_gene=ev/'signal_gene.tsv.gz', gene_mass=ev/'gene_mass.tsv.gz',
                 gene_annotation=ev/'gene_annotation.tsv.gz',
                 prepared=inter/'prepared.tsv.gz', snp_gene=inter/'snp_gene.tsv.gz')
    for k,p in files.items():
        require(p.is_file(), f'Missing {k}: {p}')
    cfg=yaml.safe_load(files['config'].read_text(encoding='utf-8'))
    require(cfg.get('status') == 'COMPLETE', 'A completed signal-bearing LCSR run is required.')
    require(cfg.get('backend') in {'SGK','GSS'}, 'Unknown spatial backend.')
    results=read(files['results'])
    unique(results,['annotation'],'annotation statistics')
    if annotation not in set(results.annotation):
        raise ValueError(f'Unknown annotation {annotation!r}. Available: {list(results.annotation)}')
    result=results.set_index('annotation').loc[annotation]
    observed=float(result.observed_mass)
    require(np.isfinite(observed) and observed>0, 'Target has no positive observed evidence mass.')
    audit=[]
    h=numeric(read(files['signal_mass'],KEY+['H_signal']),['H_signal'])
    unique(h,KEY,'signal mass'); require(len(h)>0 and (h.H_signal>0).all(),'Invalid signal masses')
    H=float(h.H_signal.sum())
    agree(H,float(cfg['total_signal_mass']),'input_signal_mass_vs_config',audit)
    s=numeric(read(files['signal_snp'],KEY+['SNP',P_SNP,'H_signal','M_SIGNAL_SNP']),
              [P_SNP,'H_signal','M_SIGNAL_SNP'],[P_SNP])
    unique(s,KEY+['SNP'],'signal SNP')
    s=s.merge(h.rename(columns={'H_signal':'H_frozen'}),on=KEY,how='left',validate='many_to_one')
    agree(s.H_signal,s.H_frozen,'signal_snp_H',audit)
    s=s.drop(columns='H_frozen')
    hi=h.set_index(KEY).H_signal
    agree(aligned(s.groupby(KEY)[P_SNP].sum(),hi.index,'SNP posterior'),np.ones(len(h)),
          'SNP_posterior_per_signal',audit)
    agree(s.M_SIGNAL_SNP,s.H_signal*s[P_SNP],'signal_snp_mass',audit)
    sg=numeric(read(files['signal_gene'],SGKEY+['P_GENE_GIVEN_SIGNAL','H_signal','M_SIGNAL_GENE']),
               ['P_GENE_GIVEN_SIGNAL','H_signal','M_SIGNAL_GENE'],['P_GENE_GIVEN_SIGNAL'])
    unique(sg,SGKEY,'signal gene')
    sg=sg.merge(h.rename(columns={'H_signal':'H_frozen'}),on=KEY,how='left',validate='many_to_one')
    agree(sg.H_signal,sg.H_frozen,'signal_gene_H',audit); sg=sg.drop(columns='H_frozen')
    agree(sg.M_SIGNAL_GENE,sg.H_signal*sg.P_GENE_GIVEN_SIGNAL,'signal_gene_mass',audit)
    agree(aligned(sg.groupby(KEY).M_SIGNAL_GENE.sum(),hi.index,'signal gene sum'),hi.values,
          'signal_to_gene_per_signal',audit)
    gm=numeric(read(files['gene_mass'],['gene','TRAIT_GENE_MASS']),['TRAIT_GENE_MASS'])
    unique(gm,['gene'],'gene mass'); gmi=gm.set_index('gene').TRAIT_GENE_MASS
    agree(aligned(sg.groupby('gene').M_SIGNAL_GENE.sum(),gmi.index,'gene total'),gmi.values,
          'signal_gene_vs_gene_mass',audit)
    # Read the original projected probabilities; never condition them to sum to one on the target.
    ga_parts=[]
    for c in read(files['gene_annotation'],chunksize=chunksize):
        t=c.loc[c.annotation.eq(annotation), ['gene','annotation',P_ANN,'TRAIT_GENE_MASS','M_GENE_ANNOTATION','uniform_fallback']]
        if len(t): ga_parts.append(t)
    require(bool(ga_parts),'No target gene probabilities')
    ga=numeric(pd.concat(ga_parts,ignore_index=True),[P_ANN,'TRAIT_GENE_MASS','M_GENE_ANNOTATION'],[P_ANN])
    unique(ga,['gene'],'target gene')
    agree(aligned(ga.set_index('gene').TRAIT_GENE_MASS,gmi.index,'target gene mass'),gmi.values,
          'target_gene_mass_vs_frozen',audit)
    agree(ga.M_GENE_ANNOTATION,ga.TRAIT_GENE_MASS*ga[P_ANN],'gene_target_mass',audit)
    M=float(ga.M_GENE_ANNOTATION.sum())
    agree(M,observed,'target_mass_vs_observed',audit)
    require(M>0,'No positive target mass')
    sg=sg.merge(ga[['gene',P_ANN,'uniform_fallback']],on='gene',how='left',validate='many_to_one')
    require(sg[P_ANN].notna().all(),'Missing target weight')
    sg[M_TARGET]=sg.M_SIGNAL_GENE*sg[P_ANN]
    agree(aligned(sg.groupby('gene')[M_TARGET].sum(),ga.set_index('gene').index,'target gene'),
          ga.M_GENE_ANNOTATION,'signal_gene_target_vs_gene_target',audit)
    agree(sg[M_TARGET].sum(),M,'signal_gene_target_total',audit)
    # Get real coordinates for all signal SNPs from this run, not external data.
    needed=set(s.SNP); pos=[]
    for c in read(files['prepared'],['SNP','CHR','BP','LD_BLOCK'],chunksize=chunksize):
        t=c[c.SNP.isin(needed)]
        if len(t): pos.append(t)
    require(bool(pos),'No signal SNP coordinates')
    pos=pd.concat(pos,ignore_index=True); unique(pos,['SNP'],'prepared SNP')
    require(set(pos.SNP)==needed,'Missing prepared SNP')
    bp=pd.to_numeric(pos.BP,errors='raise').to_numpy(float)
    require(np.isfinite(bp).all() and (bp>0).all() and np.equal(bp,np.floor(bp)).all(),'Invalid genomic position')
    pos['BP']=bp.astype('int64')
    s=s.merge(pos,on='SNP',validate='many_to_one')
    require(s.locus.eq(s.LD_BLOCK).all(),'Signal SNP LD block mismatch')
    s=s.drop(columns='LD_BLOCK')
    # Label source signals by the highest posterior SNP, not by the H anchor.
    lead=s.sort_values(KEY+[P_SNP,'SNP'],ascending=[True,True,False,True],kind='stable').drop_duplicates(KEY)
    lead=lead[KEY+['SNP','CHR','BP',P_SNP]].rename(columns={'SNP':'Lead_SNP','CHR':'Lead_CHR','BP':'Lead_BP',P_SNP:'Lead_posterior'})
    lead['Signal_label']=[f"chr{str(c).removeprefix('chr')}:{int(b):,} ({v})" for c,b,v in zip(lead.Lead_CHR,lead.Lead_BP,lead.Lead_SNP)]
    st=h.merge(lead,on=KEY,validate='one_to_one').merge(sg.groupby(KEY,as_index=False)[M_TARGET].sum(),on=KEY,validate='one_to_one')
    st=st.rename(columns={M_TARGET:'M_SIGNAL_TARGET'})
    st['P_TARGET_GIVEN_SIGNAL']=st.M_SIGNAL_TARGET/st.H_signal
    st['Share_of_target']=st.M_SIGNAL_TARGET/M
    st['Share_of_trait']=st.M_SIGNAL_TARGET/H
    st=st.sort_values(['M_SIGNAL_TARGET']+KEY,ascending=[False,True,True],kind='stable')
    st.insert(0,'Rank',np.arange(1,len(st)+1))
    ga['Share_of_target']=ga.M_GENE_ANNOTATION/M
    ga['Share_of_trait']=ga.M_GENE_ANNOTATION/H
    ga=ga.sort_values(['M_GENE_ANNOTATION','gene'],ascending=[False,True],kind='stable')
    ga.insert(0,'Rank',np.arange(1,len(ga)+1))
    sg['annotation']=annotation
    sg['Share_of_signal']=sg[M_TARGET]/sg.H_signal
    sg['Share_of_target']=sg[M_TARGET]/M
    sg['Share_of_trait']=sg[M_TARGET]/H
    # Exact all-positive SNP routes streamed from the original mapping graph.
    sg['_index']=np.arange(len(sg),dtype=np.int64)
    rec=np.zeros(len(sg)); p_rec=np.zeros(len(sg)); rec_target=np.zeros(len(sg))
    snp_order={v:i for i,v in enumerate(sorted(needed))}; snp_sum=np.zeros(len(needed))
    graph_cols=['SNP','LD_BLOCK','gene',P_GENE]
    lut=sg[SGKEY+['_index',P_ANN,'uniform_fallback']]
    counts=0; total=0.; first=True
    with gzip.open(out/'routing_paths.tsv.gz','wt',encoding='utf-8',newline='') as f:
        for c in read(files['snp_gene'],graph_cols,chunksize=chunksize):
            c=c[c.SNP.isin(needed)].copy()
            if c.empty: continue
            numeric(c,[P_GENE],[P_GENE]); unique(c,['SNP','gene'],'SNP gene chunk')
            np.add.at(snp_sum,c.SNP.map(snp_order).to_numpy(int),c[P_GENE].to_numpy(float))
            w=s.merge(c,on='SNP',validate='many_to_many')
            require(w.locus.eq(w.LD_BLOCK).all(),'SNP gene LD block mismatch')
            w=w.drop(columns='LD_BLOCK')
            w=w.merge(lut,on=SGKEY,how='left',validate='many_to_one')
            require(w['_index'].notna().all(),'SNP path missing from frozen signal_gene')
            idx=w['_index'].to_numpy(int)
            w['P_SNP_GENE_GIVEN_SIGNAL']=w[P_SNP]*w[P_GENE]
            w['M_SNP_GENE']=w.M_SIGNAL_SNP*w[P_GENE]
            w['M_SNP_GENE_TARGET']=w.M_SNP_GENE*w[P_ANN]
            np.add.at(p_rec,idx,w.P_SNP_GENE_GIVEN_SIGNAL.to_numpy(float))
            np.add.at(rec,idx,w.M_SNP_GENE.to_numpy(float))
            np.add.at(rec_target,idx,w.M_SNP_GENE_TARGET.to_numpy(float))
            w=w[w.M_SNP_GENE_TARGET>0].copy()
            if w.empty: continue
            w['annotation']=annotation
            w['P_PATH_GIVEN_SIGNAL']=w.P_SNP_GENE_GIVEN_SIGNAL*w[P_ANN]
            w['Share_of_target']=w.M_SNP_GENE_TARGET/M
            w['Share_of_trait']=w.M_SNP_GENE_TARGET/H
            cols=KEY+['SNP','CHR','BP','H_signal',P_SNP,'M_SIGNAL_SNP','gene',P_GENE,
                      'P_SNP_GENE_GIVEN_SIGNAL','M_SNP_GENE','annotation',P_ANN,
                      'uniform_fallback','P_PATH_GIVEN_SIGNAL','M_SNP_GENE_TARGET','Share_of_target','Share_of_trait']
            w[cols].to_csv(f,sep='\t',index=False,header=first)
            counts+=len(w); total+=float(w.M_SNP_GENE_TARGET.sum()); first=False
    require(counts>0,'No positive exact SNP path')
    agree(snp_sum,np.ones(len(snp_sum)),'SNP_gene_probability_per_SNP',audit)
    agree(p_rec,sg.P_GENE_GIVEN_SIGNAL,'SNP_path_probability_vs_signal_gene',audit)
    agree(rec,sg.M_SIGNAL_GENE,'SNP_path_mass_vs_signal_gene',audit)
    agree(rec_target,sg[M_TARGET],'SNP_path_target_vs_signal_gene_target',audit)
    agree(total,M,'SNP_path_target_total',audit)
    sg=sg.drop(columns='_index').merge(lead[KEY+['Lead_SNP','Lead_CHR','Lead_BP']],on=KEY,validate='many_to_one')
    sg=sg.sort_values([M_TARGET]+SGKEY,ascending=[False,True,True,True],kind='stable')
    # All target mass remains in the figure. Only node identities are grouped.
    top_s=st.loc[st.M_SIGNAL_TARGET>0].head(top_signals)
    top_g=ga.loc[ga.M_GENE_ANNOTATION>0].head(top_genes)
    s_keys=list(zip(top_s.locus,top_s.signal_id)); s_map={k:f'S{i+1}' for i,k in enumerate(s_keys)}
    g_keys=top_g.gene.tolist(); g_map={g:f'G{i+1}' for i,g in enumerate(g_keys)}
    ss=sg.loc[sg[M_TARGET]>0].copy()
    ss['Signal_node']=[s_map.get(k,'S_OTHER') for k in zip(ss.locus,ss.signal_id)]
    ss['Gene_node']=ss.gene.map(g_map).fillna('G_OTHER')
    a=ss.groupby(['Signal_node','Gene_node'],as_index=False)[M_TARGET].sum().rename(columns={M_TARGET:'Mass'})
    b=ss.groupby('Gene_node',as_index=False)[M_TARGET].sum().rename(columns={M_TARGET:'Mass'})
    a['Share_of_target']=a.Mass/M; b['Share_of_target']=b.Mass/M
    b['Target_node']='T1'
    middle=a.groupby('Gene_node').Mass.sum(); other=b.set_index('Gene_node').Mass
    agree(aligned(middle,other.index,'display middle'),other.values,'sankey_middle_gene_mass',audit)
    agree([a.Mass.sum(),b.Mass.sum()],[M,M],'sankey_each_layer_vs_target',audit)
    st['Sankey_node']=[s_map.get(k,'S_OTHER' if m>0 else '') for k,m in zip(zip(st.locus,st.signal_id),st.M_SIGNAL_TARGET)]
    ga['Sankey_node']=[g_map.get(g,'G_OTHER' if m>0 else '') for g,m in zip(ga.gene,ga.M_GENE_ANNOTATION)]
    label_map={s_map[(r.locus,r.signal_id)]:r.Signal_label for r in top_s.itertuples(index=False)}
    # If two lead SNP labels coincide, keep the distinct signal identifiers visible.
    for label in set(label_map.values()):
        duplicates=[k for k,v in label_map.items() if v==label]
        if len(duplicates)>1:
            for k in duplicates:
                lk, sid=s_keys[int(k[1:])-1]
                label_map[k]=f'{label} [{lk}/{sid}]'
    g_labels={v:k for k,v in g_map.items()}
    order_s=[s_map[(r.locus,r.signal_id)] for r in sorted(top_s.itertuples(index=False),key=lambda r:genomic_order(r.Lead_CHR,r.Lead_BP,r.locus,r.signal_id))]
    order_g=[g_map[g] for g in g_keys]
    if 'S_OTHER' in set(a.Signal_node):
        n=int(st.Sankey_node.eq('S_OTHER').sum()); label_map['S_OTHER']=f'Other signals ({n})'; order_s.append('S_OTHER')
    if 'G_OTHER' in set(a.Gene_node):
        n=int(ga.Sankey_node.eq('G_OTHER').sum()); g_labels['G_OTHER']=f'Other genes ({n})'; order_g.append('G_OTHER')
    st['annotation']=annotation
    write(st,out/'signal_target.tsv'); write(ga,out/'gene_target.tsv'); write(sg,out/'signal_gene_target.tsv.gz')
    edge1=a.rename(columns={'Signal_node':'Source','Gene_node':'Target'}).assign(Layer='Signal_to_gene')
    edge2=b.rename(columns={'Gene_node':'Source','Target_node':'Target'}).assign(Layer='Gene_to_target')
    edges=pd.concat([edge1,edge2],ignore_index=True)[['Layer','Source','Target','Mass','Share_of_target']]
    labels={**label_map,**g_labels,'T1':annotation}
    edges['Source_label']=edges.Source.map(labels); edges['Target_label']=edges.Target.map(labels)
    write(edges,out/'sankey_edges.tsv')
    nodes=[]
    for order,values,layer in [(order_s,a.groupby('Signal_node').Mass.sum(),'Signal'),(order_g,middle,'Gene'),(['T1'],pd.Series({'T1':M}),'Target')]:
        for node in order: nodes.append({'Layer':layer,'Node':node,'Label':labels[node],'Mass':float(values[node]),'Share_of_target':float(values[node])/M})
    write(pd.DataFrame(nodes),out/'sankey_nodes.tsv')
    draw(a,b,order_s,order_g,label_map,g_labels,annotation,cfg['trait'],cfg['backend'],M,out,dpi,font_family)
    write(pd.DataFrame(audit),out/'conservation.tsv')
    summary={'Trait':cfg['trait'],'Backend':cfg['backend'],'Annotation':annotation,
             'Total_trait_mass':H,'Target_mass':M,'Target_share_of_trait':M/H,
             'Observed_mass':observed,'Null_mean':result.get('null_mean',''),
             'O_E':result.get('O_E',''),'P':result.get('P_LCSR_empirical',''),
             'FDR':result.get('Q_LCSR_BH',''),'Positive_paths':counts,
             'Positive_signals':int((st.M_SIGNAL_TARGET>0).sum()),'Positive_genes':int((ga.M_GENE_ANNOTATION>0).sum()),
             'Named_signals':len(s_keys),'Named_genes':len(g_keys),
             'Named_signal_share_of_target':float(top_s.M_SIGNAL_TARGET.sum()/M),
             'Named_gene_share_of_target':float(top_g.M_GENE_ANNOTATION.sum()/M),
             'Displayed_mass':float(a.Mass.sum()),'Displayed_share_of_target':float(a.Mass.sum()/M),
             'Status':'PASS'}
    write(pd.DataFrame([summary]),out/'summary.tsv')
    manifest={'analysis':'target-flow','source_run':str(run),'annotation':annotation,'backend':cfg['backend'],
              'source_version':cfg.get('version'),'target_flow_version':'1.0.0','top_signals':top_signals,'top_genes':top_genes,
              'dpi':dpi,'font_family':font_family,'chunksize':chunksize,'signal_label':'maximum posterior SNP; not necessarily H anchor',
              'sankey':'three layers; target mass only; Other nodes retain all remaining positive mass',
              'routing_paths':'all strictly positive paths; no rank truncation; zero paths omitted',
              'inputs':{k:{'path':str(p),'sha256':sha(p)} for k,p in files.items()}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(pd.DataFrame([summary]).to_string(index=False),flush=True)


def draw(a,b,order_s,order_g,slab,glab,target,trait,backend,total,out,dpi,font_family):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    from matplotlib.path import Path as MP
    from matplotlib.patches import PathPatch, Rectangle
    require(font_family in {f.name for f in fm.fontManager.ttflist},
            f'Font {font_family!r} not installed. Install Arial or explicitly choose --font-family "DejaVu Sans".')
    s_tot=a.groupby('Signal_node').Mass.sum().to_dict(); g_tot=a.groupby('Gene_node').Mass.sum().to_dict()
    groups=[(order_s,s_tot),(order_g,g_tot),(['T1'],{'T1':total})]
    gaps=[min(.013,.17/max(1,len(o)-1)) if len(o)>1 else 0 for o,_ in groups]
    available=.835
    scale=min((available-(len(o)-1)*gap)/total for (o,_),gap in zip(groups,gaps))
    def layout(order,masses,gap):
        y=.09+(available-total*scale-(len(order)-1)*gap)/2; d={}
        for n in order:
            h=masses[n]*scale; d[n]=(y,y+h); y+=h+gap
        return d
    left,mid,right=[layout(o,m,gap) for (o,m),gap in zip(groups,gaps)]
    height=max(8.5,.38*len(order_s),.46*len(order_g)); width=height*583/488
    # Keep sufficient horizontal room for unusually long real variant/annotation labels.
    width=max(width, max(map(len,slab.values()),default=0)*.105+5.0, max(map(len,glab.values()),default=0)*.13+5.5, len(target)*.12+5.5)
    xL,xM,xR,bar=.016,.511,.948,.021
    colors={g:GENE_COLORS[i%len(GENE_COLORS)] for i,g in enumerate(order_g)}
    colors['G_OTHER']='#A8ADB3'
    target_color=('#C55A67' if 'excitatory' in target.lower() else '#4B7DA8' if 'inhibitory' in target.lower() else CELL_COLORS.get(target,'#7B8F9F'))
    def ribbon(ax,x0,t0,b0,x1,t1,b1,color,alpha):
        dx=(x1-x0)*.45
        pts=[(x0,t0),(x0+dx,t0),(x1-dx,t1),(x1,t1),(x1,b1),(x1-dx,b1),(x0+dx,b0),(x0,b0),(x0,t0)]
        codes=[MP.MOVETO,MP.CURVE4,MP.CURVE4,MP.CURVE4,MP.LINETO,MP.CURVE4,MP.CURVE4,MP.CURVE4,MP.CLOSEPOLY]
        ax.add_patch(PathPatch(MP(pts,codes),facecolor=color,edgecolor='none',alpha=alpha,zorder=2))
    def label_y(centers,step):
        y=np.asarray(centers,float).copy(); lo,hi=.09,.925
        step=min(step,(hi-lo)/max(len(y)-1,1)); y[0]=max(lo,y[0])
        for i in range(1,len(y)): y[i]=max(y[i],y[i-1]+step)
        if y[-1]>hi:
            y[-1]=hi
            for i in range(len(y)-2,-1,-1): y[i]=min(y[i],y[i+1]-step)
        return y
    with plt.rc_context({'font.family':font_family,'font.weight':'bold','svg.fonttype':'none','pdf.fonttype':42,'text.color':'black'}):
        fig,ax=plt.subplots(figsize=(width,height),facecolor='white')
        ax.set(xlim=(0,1),ylim=(1,0)); ax.axis('off')
        sr={v:i for i,v in enumerate(order_s)}; gr={v:i for i,v in enumerate(order_g)}
        q=a.assign(_g=a.Gene_node.map(gr),_s=a.Signal_node.map(sr)).sort_values(['_g','_s'])
        u,v=defaultdict(float),defaultdict(float)
        for r in q.itertuples(index=False):
            sk,g,m=r.Signal_node,r.Gene_node,r.Mass; t0=left[sk][0]+u[sk]*scale; t1=mid[g][0]+v[g]*scale
            ribbon(ax,xL+bar,t0,t0+m*scale,xM,t1,t1+m*scale,colors[g],.22); u[sk]+=m; v[g]+=m
        cursor=right['T1'][0]
        for g in order_g:
            t0,t1=mid[g]; w=g_tot[g]*scale
            ribbon(ax,xM+bar,t0,t1,xR,cursor,cursor+w,colors[g],.23); cursor+=w
        for order,coords,x,fill in [(order_s,left,xL,lambda n:'#415E71'),(order_g,mid,xM,lambda n:colors[n]),(['T1'],right,xR,lambda n:target_color)]:
            for n in order:
                t,d=coords[n]; ax.add_patch(Rectangle((x,t),bar,d-t,facecolor=fill(n),edgecolor='none',zorder=5))
        ax.text(xL,.064,'SIGNAL',ha='left',va='bottom',size=12.6,weight='bold')
        ax.text(xM,.064,'GENE',ha='left',va='bottom',size=12.6,weight='bold')
        ax.text(xR+bar,.064,'TARGET',ha='right',va='bottom',size=12.6,weight='bold')
        def labels(order,coords,names,x,size,italic=False):
            centers=[sum(coords[n])/2 for n in order]; ys=label_y(centers,max(.026,1.6*size/(72*height)))
            for n,c,y in zip(order,centers,ys):
                if abs(c-y)>.006: ax.plot([x+bar,x+bar+.008],[c,y],lw=.6,color='#88949E',zorder=7)
                ax.text(x+bar+.008,y,names[n],ha='left',va='center',size=size,weight='bold',style='italic' if italic and n!='G_OTHER' else 'normal',zorder=8)
        labels(order_s,left,slab,xL,12.0); labels(order_g,mid,glab,xM,13.0,True)
        # Label the single target at the far right with an unobstructed white backing.
        ax.text(xR-.008,sum(right['T1'])/2,target,ha='right',va='center',size=11.8,weight='bold',zorder=9,
                bbox={'facecolor':'white','edgecolor':'none','alpha':.88,'pad':1.8})
        ax.text(.5,.004,f'{trait} | LCSR-{backend} | target-conditioned mass',ha='center',va='top',size=12.5,weight='bold')
        ax.text(.5,.967,f'Target mass = {total:,.4g}  |  100% of target mass displayed',ha='center',va='top',size=10.5,weight='normal')
        fig.subplots_adjust(left=.008,right=.992,top=.99,bottom=.015)
        for ext in ('svg','pdf','png'):
            fig.savefig(out/f'sankey.{ext}',dpi=dpi,facecolor='white')
        plt.close(fig)


def add_parser(sub):
    q=sub.add_parser('target-flow',help='Target-specific evidence Sankey and exact SNP route tables')
    q.add_argument('--run',required=True,help='Completed LCSR run directory')
    q.add_argument('--annotation','--target',dest='annotation',required=True,help='Exact tissue or cell annotation label')
    q.add_argument('--out',required=True,help='New output directory')
    q.add_argument('--top-genes',type=int,default=10,help='Number of individually labeled genes; remainder grouped')
    q.add_argument('--top-signals',type=int,default=20,help='Number of individually labeled signals; remainder grouped')
    q.add_argument('--dpi',type=int,default=300)
    q.add_argument('--font-family',default='Arial')
    q.add_argument('--chunksize',type=int,default=100000,help='Input rows per streamed chunk')
    return q


def target_flow(args):
    run=Path(args.run).expanduser().resolve(); out=Path(args.out).expanduser().resolve()
    require(not out.exists(),f'Output must be new: {out}')
    from matplotlib import font_manager as fm
    require(args.font_family in {f.name for f in fm.fontManager.ttflist},
            f'Font {args.font_family!r} not installed. Install Arial or choose --font-family explicitly.')
    out.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.target_flow_',dir=out.parent))
    try:
        analyze(run,stage,args.annotation,args.top_genes,args.top_signals,args.dpi,args.font_family,args.chunksize)
        output_manifest(stage)
        require(not out.exists(),f'Output already exists: {out}')
        stage.rename(out)
    finally:
        if stage.exists(): shutil.rmtree(stage)
    print(f'TARGET_FLOW_GATE=PASS\nOUTPUT={out}',flush=True)
