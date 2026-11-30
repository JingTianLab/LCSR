"""End-to-end from a synthetic fine-mapping fixture; no R or atlas required."""
import hashlib
import h5py
import numpy as np
import pandas as pd
from lcsr.cli import main,CORE
from lcsr.demo import fixture
import subprocess,sys


def test_full_downstream_and_frozen_projection(tmp_path):
    r=fixture(tmp_path/'input'); out=tmp_path/'results'
    assert main(['from-finemap','--trait','Synthetic integration','--reference',str(r/'reference.yaml'),'--finemap',str(r/'finemap'),'--kernel-file',str(r/'kernel.h5'),'--spot-annotation',str(r/'spot_annotation.tsv'),'--out',str(out),'--threads','2','--no-figures'])==0
    ev=out/'evidence'; inter=out/'intermediate'; con=pd.read_csv(ev/'conservation.tsv',sep='\t'); np.testing.assert_allclose(con.mass,128,rtol=1e-10); assert con.status.eq('PASS').all()
    stats=pd.read_csv(out/'lcsr.tsv',sep='\t'); assert len(stats)==3; assert stats.iloc[0].annotation=='Region A'; assert stats.iloc[0].significant_FDR05
    spots=pd.read_csv(ev/'spot_mass.tsv.gz',sep='\t'); assert np.isclose(spots.P_SPOT.sum(),1.); np.testing.assert_allclose(spots.ENRICHMENT_VS_UNIFORM,len(spots)*spots.P_SPOT)
    with h5py.File(r/'kernel.h5') as h:
        g=h['genes'].asstr()[:]; s=h['spots'].asstr()[:]; a=h['P_spot_given_gene'][:]
    scores=tmp_path/'long.tsv.gz'; pd.DataFrame({'gene':np.repeat(g,len(s)),'spot':np.tile(s,len(g)),'GSS':a.ravel()}).to_csv(scores,sep='\t',index=False)
    space=tmp_path/'core_space.tsv'; snpann=tmp_path/'core_snpann.tsv.gz'
    subprocess.run([sys.executable,str(CORE/'gene2space.py'),'--gene-mass',str(ev/'gene_mass.tsv.gz'),'--snp-gene',str(inter/'snp_gene.tsv.gz'),'--gss',str(scores),'--spot-annotation',str(r/'spot_annotation.tsv'),'--space-out',str(space),'--snp-annotation-out',str(snpann)],check=True,capture_output=True)
    a=pd.read_csv(space,sep='\t').sort_values('annotation'); b=pd.read_csv(inter/'space_mass.tsv',sep='\t').sort_values('annotation'); np.testing.assert_allclose(a.M_ANNOTATION,b.M_ANNOTATION,rtol=1e-10,atol=1e-10)
    keys=['SNP','LD_BLOCK','annotation']; a=pd.read_csv(snpann,sep='\t').groupby(keys).P_ANNOTATION_GIVEN_SNP.sum().sort_index(); b=pd.read_csv(inter/'snp_annotation.tsv.gz',sep='\t').groupby(keys).P_ANNOTATION_GIVEN_SNP.sum().sort_index(); assert a.index.equals(b.index); np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)

    target = tmp_path / 'region-a'
    assert main(['target-flow', '--run', str(out), '--annotation', 'Region A',
                 '--out', str(target), '--font-family', 'DejaVu Sans',
                 '--top-signals', '1', '--top-genes', '1', '--dpi', '70']) == 0
    summary = pd.read_csv(target / 'summary.tsv', sep='\t').iloc[0]
    assert summary.Status == 'PASS'
    assert np.isclose(summary.Target_mass, stats.iloc[0].observed_mass)
    routes = pd.read_csv(target / 'routing_paths.tsv.gz', sep='\t')
    assert len(routes) == summary.Positive_paths
    assert np.isclose(routes.M_SNP_GENE_TARGET.sum(), summary.Target_mass)
    for suffix in ('svg', 'pdf', 'png'):
        assert (target / f'sankey.{suffix}').stat().st_size > 0
    for root in (out, target):
        hashes = pd.read_csv(root / 'output_sha256.tsv', sep='\t')
        for row in hashes.itertuples(index=False):
            data = (root / row.path).read_bytes()
            assert len(data) == row.bytes
            assert hashlib.sha256(data).hexdigest() == row.sha256


def test_strict_doctor_rejects_susie_without_finite_ld(monkeypatch, capsys):
    versions = {'python': '3.12', 'r': '4.4.1', 'susieR': '0.14.2',
                'R_finite': False, 'data.table': '1.18', 'R.utils': '2.13'}
    monkeypatch.setattr('lcsr.cli.runtime_versions', lambda: versions)
    assert main(['doctor', '--require-finemap']) == 1
    assert 'susieR 0.14.2 lacks susie_rss(R_finite=...)' in capsys.readouterr().err
