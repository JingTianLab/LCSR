"""Small synthetic fixture. No GWAS inference or SGK/GSS training is claimed."""
from pathlib import Path
import argparse
import subprocess
import sys
import h5py
import numpy as np
import pandas as pd
import yaml
from .projection import write,require


def fixture(root, backend='SGK'):
    root=Path(root); root.mkdir(parents=True,exist_ok=False); fm=root/'finemap'; fm.mkdir()
    rng=np.random.default_rng(20260928)
    # 60 blocks with varying gene architecture; two source blocks. Deliberately
    # hand-set signal weights are NOT results of SuSiE or real genetics.
    prepared=[]; tss=[]; abc=[]; genes=[]
    for b in range(60):
        base=1_000_000+1_500_000*b; locus=f'B{b+1:03d}'
        for j in range(3+b%3):
            snp=f'rsDemo{b+1:03d}_{j+1}'; bp=base+100+j*(900+b*4); z=8.0 if b in (0,1) and j==0 else .5
            prepared.append([snp,'1',bp,'A','C',z,100000,locus,'DIRECT'])
        for g in range(2+b%2):
            name=f'DEMO{b+1:03d}_{g+1}'; genes.append(name); tss.append([name,'1',base+g*15000]); abc.append([f'rsDemo{b+1:03d}_1',name,0.8 if g==0 else .2])
    write(pd.DataFrame(prepared,columns=['SNP','CHR','BP','A1','A2','Z','N','LD_BLOCK','ALIGN_STATUS']),fm/'prepared.tsv.gz')
    write(pd.DataFrame(tss,columns=['gene','chr','tss']),root/'gene_tss.tsv'); write(pd.DataFrame(abc,columns=['SNP','gene','ABC_CORE']),root/'abc.tsv')
    rows=[]; masses=[]
    for b in [1,2]:
        masses.append([f'B{b:03d}',f'S{b}',1,f'rsDemo{b:03d}_1',8.,64.,100000,True])
        for j,p in enumerate([.7,.2,.1]):rows.append([f'B{b:03d}',f'S{b}',f'rsDemo{b:03d}_{j+1}',p,True])
    write(pd.DataFrame(masses,columns=['locus','signal_id','susie_component','anchor_SNP','anchor_Z','H_signal','median_N','susie_converged']),fm/'signal_mass.tsv')
    write(pd.DataFrame(rows,columns=['locus','signal_id','SNP','P_SNP_GIVEN_SIGNAL','in_CS95']),fm/'signals.tsv.gz'); write(pd.DataFrame(columns=['LD_BLOCK','reason']),fm/'susie_failed.tsv')
    # Three oval regions in a synthetic section. No real atlas data.
    xy=np.array([(x,y) for y in np.linspace(-1,1,40) for x in np.linspace(-.7,.7,32) if (x/.7)**2+y*y<=1]); ann=np.where(xy[:,1]<-.28,'Region A',np.where(xy[:,1]>.28,'Region C','Region B'))
    spots=[f'demo_spot_{i:04d}' for i in range(len(xy))]; write(pd.DataFrame({'spot':spots,'annotation':ann,'x':xy[:,0],'y':xy[:,1]}),root/'spot_annotation.tsv')
    # One missing gene with positive source mass exercises uniform fallback;
    # a second zero profile exercises the same branch.
    kg=[g for g in genes if g!='DEMO001_2']; raw=[]
    for g in kg:
        b=int(g[4:7]); center=-.75 if b<=2 else [-.05,.6,.0][b%3]; score=.025+np.exp(-((xy[:,1]-center)**2+(xy[:,0]*.6)**2)/.12)+rng.random(len(xy))*.04
        if g=='DEMO002_3':score[:]=0
        raw.append(score)
    mat=np.array(raw,dtype=np.float64)
    if backend=='SGK': mat=np.divide(mat,mat.sum(axis=1)[:,None],out=np.zeros_like(mat),where=mat.sum(axis=1)[:,None]>0)
    k=root/'kernel.h5'; dt=h5py.string_dtype('utf-8')
    with h5py.File(k,'w') as h:
        h.attrs['example']='SYNTHETIC_PRECOMPUTED_WEIGHTS_NOT_SGK_OR_GSS_TRAINING'; h.create_dataset('genes',data=np.array(kg,dtype=object),dtype=dt); h.create_dataset('spots',data=np.array(spots,dtype=object),dtype=dt); h.create_dataset('P_spot_given_gene' if backend=='SGK' else 'GSS',data=mat,compression='gzip')
    (root/'reference.yaml').write_text(yaml.safe_dump({'genome_build':'SYNTHETIC','ancestry':'SYNTHETIC','gene_tss':'gene_tss.tsv','abc':'abc.tsv'})); (root/'README.txt').write_text('Synthetic section, gene annotations, and hand-specified fine-mapping output. Not human data, not evidence of biological association, and not an SGK/GSS training result.\n')
    return root


def demo(a):
    from .cli import main
    from .provenance import output_manifest
    out=Path(a.out).resolve(); require(not out.exists(),f'Demo output must not exist: {out}')
    out.mkdir(parents=True); root=fixture(out/'inputs',a.kernel)
    args=['from-finemap','--trait','Synthetic demonstration','--reference',str(root/'reference.yaml'),'--finemap',str(root/'finemap'),'--kernel',a.kernel,'--kernel-file',str(root/'kernel.h5'),'--spot-annotation',str(root/'spot_annotation.tsv'),'--out',str(out/'results'),'--threads','2','--point-size','12']
    if a.no_figures: args.append('--no-figures')
    code=main(args); require(code==0,'Synthetic example failed.')
    # Durable, explicit label in the output, not only in the CLI command.
    cfg=out/'results/run_config.yaml'; c=yaml.safe_load(cfg.read_text(encoding='utf-8')); c['synthetic_demo']=True; cfg.write_text(yaml.safe_dump(c,sort_keys=False),encoding='utf-8')
    output_manifest(out/'results')
    if not a.no_figures:
        code=main(['trace','--run',str(out/'results'),'--out',str(out/'trace'),'--annotation','Region A']); require(code==0,'Synthetic trace failed.')
    print('[LCSR] Synthetic demo complete (pre-fine-mapped, precomputed kernel).')
