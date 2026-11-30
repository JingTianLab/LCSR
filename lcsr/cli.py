"""Installable orchestration of the frozen LCSR algorithms."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import yaml
from . import __version__
from .projection import read,write,require,project,read_spots,strings
from .provenance import file_manifest, output_manifest, require_finemapping, runtime_versions, sha

CORE=Path(__file__).resolve().parent/'_core'
RESULT_COLUMNS=['annotation','observed_mass','null_mean','O_E','P_LCSR_empirical','Q_LCSR_BH','significant_FDR05']

SGK_OPTIONS = {'seed': 2024, 'min_gene_cells': 1, 'hvg_n': 3000, 'pca_n': 300,
               'scales': '21,51,101', 'expr_temperature': 0.10, 'scale_temperature': 0.05,
               'profile_power': 1.0, 'gene_block': 64, 'neighbor_chunk': 256, 'hash_input': False}
GSS_OPTIONS = {'pearson_residuals': False, 'no_expression_fraction': False,
               'write_feather': False, 'hash_input': False, 'keep_temp': False}


def spatial_options(a):
    if getattr(a, 'kernel_file', None):
        require(not a.spatial_options, '--spatial-options applies only to newly computed kernels.')
        return None
    options = (SGK_OPTIONS if a.kernel == 'SGK' else GSS_OPTIONS).copy()
    if a.spatial_options:
        defaults = options.copy()
        supplied = yaml.safe_load(validate_input(a.spatial_options).read_text(encoding='utf-8'))
        require(isinstance(supplied, dict), 'Spatial options must be a YAML mapping.')
        for name, value in supplied.items():
            require(name in defaults, f'Unknown {a.kernel} spatial option: {name}')
            allowed = (int, float) if type(defaults[name]) is float else (type(defaults[name]),)
            require(type(value) in allowed, f'Invalid value type for spatial option {name}.')
            options[name] = value
    return options


def ld_manifest(out, ld, name):
    directory = Path(ld)
    paths = [path for path in directory.iterdir()
             if path.is_file() and path.name.endswith(('.snps.tsv', '.ld.tsv.gz'))]
    destination = out / 'evidence' / name
    file_manifest(directory, paths, destination)
    return {'path': destination.relative_to(out).as_posix(), 'sha256': sha(destination)}

def pathstr(p): return str(Path(p).expanduser().resolve())

def call(out,stage,script,args,threads=1,r=False):
    cmd=[shutil.which('Rscript') or 'Rscript','--vanilla',str(CORE/script)] if r else [sys.executable,str(CORE/script)]
    cmd += list(map(str,args)); env=os.environ.copy()
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']: env[k]=str(threads)
    print(f'[LCSR] {stage}',flush=True)
    with (out/'logs'/f'{stage}.log').open('w') as f:
        f.write(json.dumps(cmd)+'\n'); f.flush(); res=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env)
    if res.returncode: raise RuntimeError(f'{stage} failed (exit {res.returncode}); see {out}/logs/{stage}.log')

def save_cfg(out,cfg): (out/'run_config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')

def validate_input(path,kind='file'):
    p=Path(path).expanduser().resolve(); require(p.is_file() if kind=='file' else p.is_dir(),f'Missing {kind}: {p}'); return p

def ref_config(path,full):
    p=validate_input(path); cfg=yaml.safe_load(p.read_text(encoding='utf-8')); require(isinstance(cfg,dict),'Reference must be a YAML mapping.')
    needed=['gene_tss','abc']+(['bim','blocks','ld_dir','n_ref','genome_build','ancestry'] if full else [])
    require(all(k in cfg and cfg[k] is not None for k in needed),f'Reference requires {needed}')
    for k in ['gene_tss','abc','bim','blocks','ld_dir']:
        if k in cfg and cfg[k] is not None: cfg[k]=str(validate_input(p.parent/str(cfg[k]),'dir' if k=='ld_dir' else 'file'))
    if full:
        n_ref = str(cfg['n_ref']).strip()
        require(n_ref.isascii() and n_ref.isdigit() and int(n_ref) > 1,
                'n_ref must be an integer greater than 1.')
        cfg['n_ref'] = int(n_ref)
    return cfg

def spatial_input(a,out,options):
    import h5py
    inter=out/'intermediate'; kernel=None
    if a.kernel_file:
        kernel=validate_input(a.kernel_file)
    if a.spatial:
        import anndata as ad
        sp=validate_input(a.spatial); data=ad.read_h5ad(sp,backed='r'); require(a.annotation and a.annotation in data.obs,'--annotation must name an H5AD obs column.')
        require(data.obs_names.is_unique and data.obs[a.annotation].notna().all(),'H5AD spot IDs must be unique; annotations cannot be missing.')
        require('spatial' in data.obsm,'H5AD requires obsm[spatial].'); xy=np.asarray(data.obsm['spatial']); require(xy.ndim==2 and xy.shape[1]>=2,'Invalid spatial coordinates.')
        spots=pd.DataFrame({'spot':data.obs_names.astype(str),'annotation':data.obs[a.annotation].astype(str).to_numpy(),'x':xy[:,0],'y':xy[:,1]}); data.file.close()
        if kernel is None:
            args=['--h5ad',sp,'--data-layer',a.data_layer,'--annotation',a.annotation,'--out-dir',inter,'--prefix','spatial']
            if a.homolog_file: args+=['--homolog-file',validate_input(a.homolog_file)]
            if a.kernel=='GSS': args+=['--device',a.device]
            defaults = SGK_OPTIONS if a.kernel == 'SGK' else GSS_OPTIONS
            for name, value in options.items():
                if value != defaults[name]:
                    args.append('--' + name.replace('_', '-'))
                    if not isinstance(value, bool):
                        args.append(value)
            call(out,'spatial_kernel',a.kernel.lower()+'.py',args,a.threads)
            kernel=inter/f'spatial.{a.kernel.lower()}.h5'
        if kernel.suffix.lower() in {'.h5','.hdf5'}:
            with h5py.File(kernel) as h: ids=strings(h['spots'])
            require(set(ids)<=set(spots.spot),'Kernel contains IDs not in H5AD.')
            original=len(spots); spots=spots.set_index('spot').loc[ids].reset_index(); print(f'[LCSR] Retained {len(spots)}/{original} observations in kernel.')
        write(spots,inter/'spot_annotation.tsv')
    else:
        require(kernel is not None and a.spot_annotation,'Provide --spatial H5AD or --kernel-file plus --spot-annotation.')
        spots=read_spots(validate_input(a.spot_annotation)); write(spots,inter/'spot_annotation.tsv')
    read_spots(inter/'spot_annotation.tsv')
    return kernel

def run(a):
    full=a.command=='run'; out=Path(a.out).expanduser().resolve()
    require(a.threads>0 and a.iterations>0 and a.match_k>0 and a.point_size>0 and a.dpi>0 and a.top_genes>0,'Positive numerical options required.')
    require(bool(a.spatial) != bool(a.spot_annotation),'Choose H5AD or a spot annotation table, not both.')
    require(a.spatial or a.kernel_file,'A spatial kernel input is required.')
    if a.spatial: require(importlib.util.find_spec('anndata') is not None,'Install spatial extras: pip install .[sgk] or .[gss].')
    if a.spatial and not a.kernel_file:
        require(importlib.util.find_spec('scanpy') is not None,'Install Scanpy spatial extras.')
        if a.kernel=='GSS': require(importlib.util.find_spec('torch_geometric') is not None,'Install GSS extras including torch-geometric.')
    ref=ref_config(a.reference,full)
    for candidate in [a.spatial,a.kernel_file,a.spot_annotation,a.homolog_file]:
        if candidate: validate_input(candidate)
    if full: validate_input(a.gwas)
    else: validate_input(a.finemap,'dir')
    options = spatial_options(a)
    versions = runtime_versions()
    if full:
        require_finemapping(versions)
        require(0 < a.gws_p < 1 and 0 < a.coverage < 1 and 0 <= a.min_abs_corr <= 1
                and a.susie_l > 0 and a.susie_max_iter > 0, 'Invalid fine-mapping options.')
    require(not out.exists() or (out.is_dir() and not any(out.iterdir())),f'Output must be new or empty: {out}')
    for p in ['logs','intermediate','evidence','figures']:(out/p).mkdir(parents=True,exist_ok=True)
    inter=out/'intermediate'; ev=out/'evidence'
    cfg = {
        'version': __version__, 'trait': a.trait, 'mode': 'raw_gwas' if full else 'existing_finemap',
        'backend': a.kernel, 'reference': ref, 'iterations': a.iterations, 'match_k': a.match_k,
        'seed': a.seed, 'threads': a.threads, 'data_layer': a.data_layer, 'annotation': a.annotation,
        'device': a.device, 'homolog_file': pathstr(a.homolog_file) if a.homolog_file else None,
        'input_spatial': pathstr(a.spatial) if a.spatial else None,
        'input_spot_annotation': pathstr(a.spot_annotation) if a.spot_annotation else None,
        'input_kernel': pathstr(a.kernel_file) if a.kernel_file else None,
        'spatial_kernel_origin': 'supplied' if a.kernel_file else 'computed_by_frozen_core',
        'status': 'RUNNING', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'core_sha256': {path.name: sha(path) for path in sorted(CORE.iterdir())
                        if path.suffix in {'.py', '.R'}},
        'parameters': {'distance_window_bp': 500000, 'distance_scale_bp': 100000,
                       'beta_distance': 0.388357, 'beta_ABC': 0.990961},
    }
    save_cfg(out,cfg)
    try:
        cfg['runtime_versions'] = versions
        cfg['spatial_parameters'] = options
        cfg['spatial_kernel_seed'] = (options['seed'] if a.kernel == 'SGK' else 2024) if options is not None else None
        cfg['command_options'] = {key: value for key, value in vars(a).items() if key != 'command'}
        cfg['fine_mapping_parameters'] = ({'gws_p': a.gws_p, 'susie_L': a.susie_l,
            'coverage': a.coverage, 'min_abs_corr': a.min_abs_corr, 'max_iter': a.susie_max_iter,
            'R_finite': ref['n_ref'], 'estimate_residual_variance': False} if full else None)
        for key in ('gws_p', 'susie_L', 'coverage'):
            cfg['parameters'][key] = cfg['fine_mapping_parameters'][key] if full else None
        cfg['input_sha256'] = {key: sha(value) for key, value in {
            'reference_config': a.reference, 'gene_tss': ref['gene_tss'], 'abc': ref['abc'],
            'bim': ref.get('bim'), 'blocks': ref.get('blocks'), 'spot_annotation': a.spot_annotation,
            'kernel': a.kernel_file, 'spatial': a.spatial, 'homolog_file': a.homolog_file,
            'spatial_options': a.spatial_options}.items() if value}
        if full:
            gw=validate_input(a.gwas); cfg['gwas']=str(gw); cfg['gwas_sha256']=sha(gw)
            call(out,'prepare','prepare.py',['--gwas',gw,'--bim',ref['bim'],'--blocks',ref['blocks'],'--out',inter/'prepared.tsv.gz'],a.threads)
            ld=ref['ld_dir']
            cfg['ld_reference_files'] = ld_manifest(out, ld, 'ld_reference_sha256.tsv')
            if a.build_ld:
                for extension in ('bed', 'fam'):
                    path = Path(ref['bim']).with_suffix('.' + extension)
                    if path.is_file():
                        cfg['input_sha256'][extension] = sha(path)
                call(out,'ld_reference','ld_reference_manager.py',['--prepared',inter/'prepared.tsv.gz','--bim',ref['bim'],'--old-ld-dir',ld,'--ld-dir-file',inter/'ld_dir.txt','--audit-file',inter/'ld_audit.tsv','--manifest-file',inter/'ld_manifest.json','--work-root',inter/'ld_manager','--n-ref',ref['n_ref'],'--gws-p',a.gws_p],a.threads)
                ld=(inter/'ld_dir.txt').read_text().strip()
                cfg['ld_files_used'] = ld_manifest(out, ld, 'ld_used_sha256.tsv')
            cfg['ld_dir_used']=ld
            call(out,'susie','susie.R',['--gwas',inter/'prepared.tsv.gz','--ld-dir',ld,'--n-ref',ref['n_ref'],'--out',inter,'--gws-p',a.gws_p,'--L',a.susie_l,'--coverage',a.coverage,'--min-abs-corr',a.min_abs_corr,'--max-iter',a.susie_max_iter],a.threads,r=True)
        else:
            fm=validate_input(a.finemap,'dir'); cfg['finemap']=str(fm); cfg['finemap_sha256']={}
            for name in ['prepared.tsv.gz','signals.tsv.gz','signal_mass.tsv','susie_failed.tsv']:
                f=validate_input(fm/name); cfg['finemap_sha256'][name]=sha(f); shutil.copy2(f,inter/name)
        call(out,'validate_finemap','validate_susie_outputs.py',['--dir',inter],a.threads)
        for name in ['signals.tsv.gz','signal_mass.tsv']:shutil.copy2(inter/name,ev/name)
        mass=read(inter/'signal_mass.tsv',dtype={'locus':str,'signal_id':str}); H=float(mass.H_signal.sum()); cfg['signal_n']=len(mass); cfg['total_signal_mass']=H
        if len(mass)==0:
            write(pd.DataFrame(columns=RESULT_COLUMNS),out/'lcsr.tsv'); cfg['status']='NO_SIGNAL'; save_cfg(out,cfg)
            from .visualization import report
            report(out,a.trait,cfg,[]); output_manifest(out); print('[LCSR] NO_SIGNAL'); return
        validate_signal_universe(inter)
        call(out,'snp2gene','snp2gene.py',['--snps',inter/'prepared.tsv.gz','--gene-tss',ref['gene_tss'],'--abc',ref['abc'],'--out',inter/'snp_gene.tsv.gz'],a.threads)
        call(out,'signal2gene','signal2gene.py',['--signals',inter/'signals.tsv.gz','--signal-mass',inter/'signal_mass.tsv','--snp-gene',inter/'snp_gene.tsv.gz','--signal-gene-out',ev/'signal_gene.tsv.gz','--gene-mass-out',ev/'gene_mass.tsv.gz'],a.threads)
        kernel=spatial_input(a,out,options); cfg['kernel_file']=str(kernel.relative_to(out)) if kernel.is_relative_to(out) else str(kernel)
        cfg['kernel_sha256']=sha(kernel) if not a.kernel_file else cfg['input_sha256']['kernel']
        cfg.update(project(kernel,a.kernel,inter/'spot_annotation.tsv',inter/'snp_gene.tsv.gz',ev/'gene_mass.tsv.gz',H,ev,inter))
        sig=read(inter/'signals.tsv.gz',dtype={'locus':str,'signal_id':str,'SNP':str}); sig=sig.merge(mass[['locus','signal_id','H_signal']],on=['locus','signal_id'],validate='many_to_one'); sig['M_SIGNAL_SNP']=sig.P_SNP_GIVEN_SIGNAL*sig.H_signal; write(sig,ev/'signal_snp.tsv.gz')
        sg=read(ev/'signal_gene.tsv.gz'); stages=['Signal','SNP','Gene','Observation','Annotation']; values=[H,float(sig.M_SIGNAL_SNP.sum()),float(sg.M_SIGNAL_GENE.sum()),cfg['spot_mass'],cfg['annotation_mass']]; errors=np.array(values)-H
        cfg['total_gene_mass'] = values[2]
        cfg['total_spatial_mass'] = values[3]
        cfg['conservation_max_absolute_error'] = float(np.abs(errors).max())
        cfg['conservation_max_relative_error'] = float(np.abs(errors).max() / H)
        require(np.allclose(values,H,rtol=1e-9,atol=1e-8),'Conservation audit failed.')
        write(pd.DataFrame({'stage':stages,'mass':values,'expected_mass':H,'absolute_error':np.abs(errors),'relative_error':np.abs(errors)/H,'status':'PASS'}),ev/'conservation.tsv')
        call(out,'matched_null','null.py',['--prepared',inter/'prepared.tsv.gz','--signal-mass',inter/'signal_mass.tsv','--snp-gene',inter/'snp_gene.tsv.gz','--snp-annotation',inter/'snp_annotation.tsv.gz','--iterations',a.iterations,'--match-k',a.match_k,'--seed',a.seed,'--matching-audit',ev/'matching_audit.tsv','--out',inter/'null.tsv.gz'],a.threads)
        call(out,'infer','infer.py',['--space',inter/'space_mass.tsv','--null',inter/'null.tsv.gz','--out',out/'lcsr.tsv'],a.threads)
        cfg['status']='COMPLETE'; save_cfg(out,cfg)
        from .visualization import render,report
        selected=[] if a.no_figures else render(out,a.trait,a.point_size,a.dpi,a.top_genes)
        cfg['candidate_gene_figures']=selected; save_cfg(out,cfg); report(out,a.trait,cfg,selected)
        output_manifest(out)
        print(f'[LCSR] COMPLETE: {out}/lcsr.tsv',flush=True)
    except BaseException as e:
        cfg['status']='FAILED'; cfg['error']=str(e); save_cfg(out,cfg); raise

def validate_signal_universe(inter):
    prepared=read(inter/'prepared.tsv.gz',dtype={'SNP':str,'LD_BLOCK':str})
    require(prepared.SNP.is_unique,'Prepared SNP identifiers must be unique.')
    s=read(inter/'signals.tsv.gz',dtype={'SNP':str,'locus':str,'signal_id':str})
    h=read(inter/'signal_mass.tsv',dtype={'locus':str,'signal_id':str,'anchor_SNP':str})
    by=prepared.set_index('SNP'); mapped=s.SNP.map(by.LD_BLOCK)
    require(mapped.notna().all() and (mapped==s.locus).all(),'Signals contain SNPs outside their prepared LD block.')
    anchor_block=h.anchor_SNP.map(by.LD_BLOCK)
    require(anchor_block.notna().all() and (anchor_block==h.locus).all(),'Anchor SNP outside its prepared LD block.')
    require(np.allclose(h.H_signal,np.square(h.anchor_Z),rtol=1e-8,atol=1e-8),'Signal mass does not equal anchor Z squared.')
    require(np.allclose(h.anchor_Z,h.anchor_SNP.map(by.Z),rtol=1e-8,atol=1e-8),'Anchor Z does not match prepared GWAS.')

def doctor(require_r=False):
    for name in ['numpy','pandas','scipy','h5py','matplotlib','yaml','plotly','anndata','scanpy','skmisc','torch','torch_geometric']:
        print(f'{name}: {"available" if importlib.util.find_spec(name) else "missing"}')
    print('Rscript:',shutil.which('Rscript') or 'missing'); print('PLINK:',shutil.which('plink') or 'missing')
    versions = runtime_versions()
    for name, value in versions.items():
        print(f'{name}: {value if value is not None else "missing"}')
    if require_r:
        require_finemapping(versions)
    return 0

def main(argv=None):
    p=argparse.ArgumentParser(prog='lcsr',description='Locus-to-cell Conservation-constrained Spatial Routing'); p.add_argument('--version',action='version',version=__version__); sub=p.add_subparsers(dest='command',required=True)
    for name in ['run','from-finemap']:
        q=sub.add_parser(name,help='Run from raw GWAS' if name=='run' else 'Run from existing SuSiE and prepared GWAS outputs')
        q.add_argument('--trait',required=True); q.add_argument('--reference',required=True); q.add_argument('--out',required=True)
        if name=='run':
            q.add_argument('--gwas',required=True)
            q.add_argument('--build-ld',action='store_true',help='Use frozen LD reference manager with the matching PLINK BED/BIM/FAM')
            q.add_argument('--gws-p', type=float, default=5e-8)
            q.add_argument('--susie-l', type=int, default=10)
            q.add_argument('--coverage', type=float, default=0.95)
            q.add_argument('--min-abs-corr', type=float, default=0.5)
            q.add_argument('--susie-max-iter', type=int, default=1000)
        else: q.add_argument('--finemap',required=True)
        q.add_argument('--spatial-options', help='YAML overrides for exposed SGK or GSS kernel settings')
        q.add_argument('--kernel',choices=['SGK','GSS'],default='SGK'); q.add_argument('--kernel-file'); q.add_argument('--spatial'); q.add_argument('--spot-annotation'); q.add_argument('--annotation'); q.add_argument('--data-layer',default='count'); q.add_argument('--homolog-file'); q.add_argument('--device',choices=['auto','cpu','cuda'],default='auto'); q.add_argument('--threads',type=int,default=8); q.add_argument('--iterations',type=int,default=20000); q.add_argument('--match-k',type=int,default=50); q.add_argument('--seed',type=int,default=20260928); q.add_argument('--point-size',type=float,default=2.); q.add_argument('--dpi',type=int,default=300); q.add_argument('--top-genes',type=int,default=10); q.add_argument('--no-figures',action='store_true')
    from .target_flow import add_parser as add_target_flow_parser
    add_target_flow_parser(sub)
    q=sub.add_parser('trace',help='Export filtered exact routing paths and Sankey'); q.add_argument('--run',required=True); q.add_argument('--out',required=True); q.add_argument('--annotation'); q.add_argument('--locus'); q.add_argument('--signal'); q.add_argument('--gene'); q.add_argument('--top-paths',type=int,default=30); q.add_argument('--spatial-map',action='store_true')
    q=sub.add_parser('demo',help='Execute synthetic, explicitly pre-fine-mapped example'); q.add_argument('--out',required=True); q.add_argument('--kernel',choices=['SGK','GSS'],default='SGK'); q.add_argument('--no-figures',action='store_true')
    q=sub.add_parser('stack',help='Visualize one ordered set of completed sections in 3D'); q.add_argument('--manifest',required=True); q.add_argument('--out',required=True); q.add_argument('--knn',type=int,default=128); q.add_argument('--threads',type=int,default=8); q.add_argument('--section-gap',type=float,default=.75)
    q=sub.add_parser('compare',help='Compare completed runs in an annotation-level heatmap'); q.add_argument('--manifest',required=True); q.add_argument('--out',required=True)
    q=sub.add_parser('kernel',help='Compute a reusable spatial kernel from one H5AD'); q.add_argument('--spatial',required=True); q.add_argument('--annotation',required=True); q.add_argument('--out',required=True); q.add_argument('--kernel',choices=['SGK','GSS'],default='SGK'); q.add_argument('--data-layer',default='count'); q.add_argument('--homolog-file'); q.add_argument('--device',choices=['auto','cpu','cuda'],default='auto'); q.add_argument('--threads',type=int,default=8); q.set_defaults(kernel_file=None,spot_annotation=None)
    q.add_argument('--spatial-options', help='YAML overrides for exposed SGK or GSS kernel settings')
    sub.add_parser('doctor',help='Report dependency availability').add_argument('--require-finemap', action='store_true', help='Fail if R or finite-reference susieR is unavailable')
    a=p.parse_args(argv)
    try:
        if a.command in ['run','from-finemap']: run(a)
        elif a.command=='doctor': return doctor(a.require_finemap)
        elif a.command=='target-flow':
            from .target_flow import target_flow
            target_flow(a)
        elif a.command=='trace':
            require(a.annotation or a.locus or a.signal or a.gene,'Trace requires at least one filter.'); require(a.top_paths>0,'top-paths must be positive.'); require(not(a.spatial_map and a.annotation),'--spatial-map cannot use --annotation.')
            from .trace import trace
            trace(a.run,a.out,a.annotation,a.locus,a.signal,a.gene,a.top_paths,a.spatial_map)
        elif a.command=='demo':
            from .demo import demo
            demo(a)
        elif a.command=='stack':
            from .stack import stack
            stack(a)
        elif a.command=='compare':
            from .compare import compare
            compare(a.manifest,a.out)
        elif a.command=='kernel':
            require(a.threads>0,'threads must be positive.')
            require(importlib.util.find_spec('anndata') and importlib.util.find_spec('scanpy'),'Install SGK/GSS spatial extras first.')
            if a.kernel=='GSS': require(importlib.util.find_spec('torch_geometric'),'Install GSS extras first.')
            options = spatial_options(a)
            out=Path(a.out).resolve(); out.mkdir(parents=True,exist_ok=False); (out/'logs').mkdir(); (out/'intermediate').mkdir()
            k=spatial_input(a,out,options); save_cfg(out,{'version':__version__,'status':'KERNEL_COMPLETE','backend':a.kernel,'kernel_file':str(k.relative_to(out)),'kernel_sha256':sha(k),'source_h5ad':pathstr(a.spatial),'source_sha256':sha(a.spatial),'data_layer':a.data_layer,'annotation':a.annotation,'homolog_file':pathstr(a.homolog_file) if a.homolog_file else None,'device':a.device,'spatial_kernel_seed':options.get('seed', 2024),'threads':a.threads,'runtime_versions':runtime_versions(),'spatial_parameters':options,'homolog_sha256':sha(a.homolog_file) if a.homolog_file else None,'spatial_options_sha256':sha(a.spatial_options) if a.spatial_options else None})
            output_manifest(out)
            print(f'[LCSR] Kernel: {k}; spot table: {out}/intermediate/spot_annotation.tsv')
        return 0
    except Exception as e:
        print(f'LCSR ERROR: {e}',file=sys.stderr); return 1
