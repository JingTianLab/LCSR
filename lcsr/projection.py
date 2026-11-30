"""Memory-bounded spatial adapter for the frozen gene2space equations.

HDF5 scores are gene-by-spot. The long-table interface is gene/spot/GSS.
Both use the original gene-wise normalization and annotation-size fallback.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from scipy.sparse import csr_matrix


def read(path, **kwargs):
    return pd.read_csv(path, sep='\t', keep_default_na=False, **kwargs)


def write(frame, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep='\t', index=False, compression='infer')


def strings(dataset):
    return np.asarray(dataset.asstr()[:], dtype=str)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_spots(path):
    s = read(path, dtype={'spot':str,'annotation':str})
    require({'spot','annotation','x','y'} <= set(s), 'Spot table requires spot, annotation, x, y.')
    require(len(s)>0 and s.spot.is_unique, 'Empty or duplicate spot identifiers.')
    require(s.spot.ne('').all() and s.annotation.ne('').all(), 'Empty spot or annotation.')
    for col in ('x','y'):
        s[col] = pd.to_numeric(s[col], errors='raise')
    require(np.isfinite(s[['x','y']]).all().all(), 'Nonfinite coordinates.')
    return s[['spot','annotation','x','y']].copy()


def spatial_profiles(kernel_path, backend, spots, genes, mass):
    """Return per-gene annotation probabilities, spot mass, and fallback flags.

    Only genes needed by the observed trait or null are read. HDF5 is streamed
    in bounded row batches; long TSV is read twice. No dense gene x spot copy.
    """
    genes = list(map(str, genes)); n = len(spots)
    ann = sorted(spots.annotation.unique())
    ac = pd.Categorical(spots.annotation, categories=ann).codes
    bg = np.bincount(ac, minlength=len(ann))/n
    gp = np.zeros((len(genes),len(ann)), dtype=np.float64)
    total = np.zeros(len(genes), dtype=np.float64)
    sm = np.zeros(n, dtype=np.float64)
    gi = {g:i for i,g in enumerate(genes)}
    si = {s:i for i,s in enumerate(spots.spot)}
    m = np.asarray(mass, dtype=float)
    require(len(m)==len(genes) and np.isfinite(m).all() and (m>=0).all(), 'Invalid gene mass.')
    p = Path(kernel_path)
    if p.suffix.lower() in {'.h5','.hdf5'}:
        with h5py.File(p,'r') as h:
            key = 'P_spot_given_gene' if backend=='SGK' else 'GSS'
            require({key,'genes','spots'} <= set(h), f'{backend} kernel requires {key}, genes, spots.')
            kg, ks = strings(h['genes']), strings(h['spots'])
            require(len(set(kg))==len(kg) and len(set(ks))==len(ks), 'Duplicate kernel IDs.')
            require(set(ks)==set(si), 'Kernel and spot identifiers must match exactly.')
            ds=h[key]; require(ds.shape==(len(kg),len(ks)), 'Kernel matrix must be gene-by-spot.')
            order=np.array([si[s] for s in ks]); member=csr_matrix((np.ones(n),(np.arange(n),ac[order])), shape=(n,len(ann)))
            use=np.array([i for i,g in enumerate(kg) if g in gi],dtype=int)
            block=max(1,min(64, 2_000_000//n))
            for start in range(0,len(use),block):
                ix=use[start:start+block]; gix=np.array([gi[kg[i]] for i in ix]); raw=np.asarray(ds[ix,:],dtype=np.float64)
                require(np.isfinite(raw).all() and (raw>=0).all(), 'Negative/nonfinite kernel score.')
                t=raw.sum(axis=1); total[gix]=t
                norm=np.divide(raw,t[:,None],out=np.zeros_like(raw),where=t[:,None]>0)
                gp[gix]=np.asarray(member.T @ norm.T).T
                sm[order]+=m[gix] @ norm
    else:
        def chunks():
            for c in read(p,usecols=['gene','spot','GSS'],dtype={'gene':str,'spot':str},chunksize=250_000):
                require(c.spot.isin(si).all(), 'Unknown spot in kernel long table.')
                c=c[c.gene.isin(gi)]
                raw=pd.to_numeric(c.GSS,errors='raise').to_numpy(float)
                require(np.isfinite(raw).all() and (raw>=0).all(),'Negative/nonfinite kernel score.')
                yield c.gene.map(gi).to_numpy(int), c.spot.map(si).to_numpy(int), raw
        for g,s,v in chunks():
            np.add.at(total,g,v); np.add.at(gp,(g,ac[s]),v)
        gp=np.divide(gp,total[:,None],out=np.zeros_like(gp),where=total[:,None]>0)
        for g,s,v in chunks():
            weights=np.divide(v,total[g],out=np.zeros_like(v),where=total[g]>0)
            np.add.at(sm,s,m[g]*weights)
    missing=total<=0
    gp[missing]=bg
    sm+=m[missing].sum()/n
    require(np.allclose(gp.sum(axis=1),1,atol=1e-8,rtol=0),'Gene allocation does not sum to 1.')
    require(np.isclose(sm.sum(),m.sum(),rtol=1e-9,atol=1e-8),'Spot mass does not conserve.')
    require(np.allclose(np.bincount(ac,weights=sm,minlength=len(ann)), m @ gp,rtol=1e-9,atol=1e-8),'Spot and annotation masses disagree.')
    return ann,gp,sm,missing


def project(kernel, backend, spots_path, graph, gene_mass, H, evidence, intermediate):
    spots=read_spots(spots_path)
    gm=read(gene_mass,dtype={'gene':str})
    require(gm.gene.is_unique,'Duplicate gene in gene mass.')
    genes=set(gm.gene)
    for c in read(graph,usecols=['gene'],dtype={'gene':str},chunksize=500_000): genes.update(c.gene)
    genes=sorted(genes); mass=gm.set_index('gene').TRAIT_GENE_MASS.reindex(genes,fill_value=0).to_numpy(float)
    require(H>0 and np.isclose(mass.sum(),H,rtol=1e-9,atol=1e-8),'Signal and gene mass disagree.')
    ann,gp,sm,missing=spatial_profiles(kernel,backend,spots,genes,mass)
    spots['M_SPOT']=sm; spots['P_SPOT']=sm/H; spots['ENRICHMENT_VS_UNIFORM']=len(spots)*sm/H
    write(spots,evidence/'spot_mass.tsv.gz')
    ga=pd.DataFrame({'gene':np.repeat(genes,len(ann)),'annotation':np.tile(ann,len(genes)), 'P_ANNOTATION_GIVEN_GENE':gp.ravel(),'uniform_fallback':np.repeat(missing,len(ann))})
    write(ga,intermediate/'gene_annotation_weights.tsv.gz')
    obs=ga.merge(gm,on='gene',validate='many_to_one'); obs['M_GENE_ANNOTATION']=obs.TRAIT_GENE_MASS*obs.P_ANNOTATION_GIVEN_GENE
    am=pd.Series(mass @ gp,index=ann)
    obs['Proportion']=np.divide(obs.M_GENE_ANNOTATION,obs.annotation.map(am),out=np.zeros(len(obs)),where=obs.annotation.map(am)>0)
    obs=obs.sort_values(['annotation','M_GENE_ANNOTATION','gene'],ascending=[True,False,True]); obs['Rank']=obs.groupby('annotation').cumcount()+1
    write(obs,evidence/'gene_annotation.tsv.gz')
    write(pd.DataFrame({'annotation':ann,'M_ANNOTATION':am.values,'MASS_FRACTION':am.values/H}),intermediate/'space_mass.tsv')
    gi={g:i for i,g in enumerate(genes)}; first=True
    out=intermediate/'snp_annotation.tsv.gz'
    # Preserve original chunked SNP->annotation aggregation semantics.
    for c in read(graph,usecols=['LD_BLOCK','SNP','gene','P_GENE_GIVEN_SNP'],dtype={'LD_BLOCK':str,'SNP':str,'gene':str},chunksize= max(1,min(250_000,2_000_000//len(ann)))):
        prob=c.P_GENE_GIVEN_SNP.to_numpy(float)
        require(np.isfinite(prob).all() and (prob>=0).all(),'Invalid SNP-to-gene weight.')
        v=gp[c.gene.map(gi).to_numpy(int)]*prob[:,None]
        w=pd.DataFrame(v,columns=ann); w['LD_BLOCK']=c.LD_BLOCK.to_numpy(); w['SNP']=c.SNP.to_numpy()
        w=w.groupby(['LD_BLOCK','SNP'],sort=True)[ann].sum().stack().rename('P_ANNOTATION_GIVEN_SNP').reset_index().rename(columns={'level_2':'annotation'})
        w.to_csv(out,sep='\t',index=False,compression='gzip',mode='w' if first else 'a',header=first); first=False
    require(not first,'Empty SNP-to-gene graph.')
    return {'spot_n':len(spots),'annotation_n':len(ann),'fallback_gene_n':int(missing.sum()),'fallback_mass':float(mass[missing].sum()),'gene_mass':float(mass.sum()),'spot_mass':float(sm.sum()),'annotation_mass':float(am.sum())}
