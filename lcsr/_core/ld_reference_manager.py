#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LCSR LD Reference Manager: prepared GWAS -> validated SuSiE LD directory.

Does not change frozen prepare.py/susie.R, original LD, or reference genotypes.
Rebuilds ONLY selected blocks with <2 overlapping variants (optionally low
coverage), using PLINK1 BED/BIM/FAM A1 dosages from the same reference cohort.
All links/caches/views live on a local symlink-capable filesystem.
"""
from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

_VERSION = 'lcsr_ld_manager_1.0'
_DECODE = np.array([2.0, np.nan, 1.0, 0.0], dtype=np.float64)
_SHIFTS = np.array([0, 2, 4, 6], dtype=np.uint8)


def log(*args):
    print(*args, flush=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def stable_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:20]


def atomic_text(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.' + path.name,
                                     delete=False, encoding='utf-8') as f:
        tmp = Path(f.name)
        f.write(data)
    os.replace(tmp, path)


def norm_chrom(c):
    return str(c).lower().removeprefix('chr').lstrip('0') or '0'


def load_prepared(path, gws_p):
    """Two streaming passes, so even multi-million SNP tables stay bounded."""
    required = {'SNP', 'CHR', 'BP', 'A1', 'A2', 'Z', 'N', 'LD_BLOCK'}
    threshold = NormalDist().inv_cdf(1.0 - gws_p / 2.0)
    selected = set()
    reader = lambda: pd.read_csv(path, sep='\t', compression='infer',
                                  usecols=list(required), chunksize=200000,
                                  dtype={'SNP': str, 'CHR': str, 'A1': str,
                                         'A2': str, 'LD_BLOCK': str})
    for chunk in reader():
        z = pd.to_numeric(chunk['Z'], errors='coerce')
        n = pd.to_numeric(chunk['N'], errors='coerce')
        eligible = z.abs().ge(threshold) & n.gt(0) & np.isfinite(z) & np.isfinite(n)
        selected.update(chunk.loc[eligible, 'LD_BLOCK'].dropna().astype(str))
    groups = {block: {} for block in sorted(selected)}
    if not groups:
        return groups, threshold
    for chunk in reader():
        x = chunk.loc[chunk['LD_BLOCK'].isin(selected)]
        for r in x.itertuples(index=False):
            block, sid = str(r.LD_BLOCK), str(r.SNP)
            rec = (norm_chrom(r.CHR), int(r.BP), str(r.A1).upper(),
                   str(r.A2).upper(), float(r.Z), float(r.N))
            if not math.isfinite(rec[4]) or not math.isfinite(rec[5]) or rec[5] <= 0:
                raise ValueError(f'Invalid prepared Z/N: {block}/{sid}')
            if sid in groups[block] and groups[block][sid] != rec:
                raise ValueError(f'Conflicting duplicate SNP: {block}/{sid}')
            groups[block][sid] = rec
    return groups, threshold


def read_ld_meta(path):
    if not path.is_file() or path.stat().st_size == 0:
        return None
    x = pd.read_csv(path, sep='\t', dtype=str)
    if x.empty or x.shape[1] < 1:
        return None
    ids = x['SNP'].tolist() if 'SNP' in x else x.iloc[:, 0].tolist()
    if any(not sid or sid == 'nan' for sid in ids) or len(set(ids)) != len(ids):
        raise RuntimeError(f'Malformed/duplicate SNP IDs in {path}')
    return ids


def ld_pair(directory, block):
    return (directory / (block + '.snps.tsv'), directory / (block + '.ld.tsv.gz'))


def candidate(directory, block, expected):
    meta, ld = ld_pair(directory, block)
    if not meta.is_file() or not ld.is_file() or ld.stat().st_size == 0:
        return None
    ids = read_ld_meta(meta)
    if ids is None:
        return None
    common = set(ids) & set(expected)
    gws = {s for s, r in expected.items() if abs(r[4]) >= candidate.gws_z}
    return {'dir': directory, 'meta': meta, 'ld': ld, 'n_ref_snps': len(ids),
            'n_common': len(common), 'coverage': len(common) / max(1, len(expected)),
            'gws_kept': len(common & gws), 'n_gws': len(gws), 'ids': ids}


def bim_selected(path, targets):
    found = {}
    n_var = 0
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            p = line.split()
            if len(p) != 6:
                raise RuntimeError(f'Bad BIM at row {n_var + 1}')
            if p[1] in targets:
                if p[1] in found:
                    raise RuntimeError(f'Duplicate BIM SNP {p[1]}')
                found[p[1]] = {'i': n_var, 'chr': norm_chrom(p[0]), 'bp': int(p[3]),
                               'a1': p[4].upper(), 'a2': p[5].upper()}
            n_var += 1
    missing = set(targets) - set(found)
    if missing:
        raise RuntimeError(f'{len(missing)} selected SNPs absent from BIM: {sorted(missing)[:8]}')
    return found, n_var


def check_plink(bim, nvar, expected_n):
    bed, fam = bim.with_suffix('.bed'), bim.with_suffix('.fam')
    if not bed.is_file() or not fam.is_file():
        raise RuntimeError('Original PLINK BED/FAM missing')
    n = sum(bool(s.strip()) for s in open(fam, encoding='utf-8'))
    if n != expected_n:
        raise RuntimeError(f'PLINK EUR sample count {n} != expected {expected_n}')
    with bed.open('rb') as fh:
        if fh.read(3) != b'\x6c\x1b\x01':
            raise RuntimeError('Expected SNP-major PLINK1 BED')
    bps = (n + 3) // 4
    if bed.stat().st_size != 3 + bps * nvar:
        raise RuntimeError('BED/BIM/FAM file size mismatch')
    return bed, bps, n


def genotype(fh, i, bps, n):
    fh.seek(3 + i * bps)
    raw = np.frombuffer(fh.read(bps), dtype=np.uint8)
    if len(raw) != bps:
        raise RuntimeError(f'BED truncated at variant index {i}')
    code = ((raw[:, None] >> _SHIFTS[None, :]) & 3).reshape(-1)[:n]
    return _DECODE[code].copy()


def normalized_dosage(fh, meta, bps, nref, max_missing):
    arr = genotype(fh, meta['i'], bps, nref)
    valid = np.isfinite(arr)
    if valid.sum() < 3:
        return None, 1.0, 'LT3_CALLS'
    miss = float(1 - valid.mean())
    if miss > max_missing:
        return None, miss, 'HIGH_MISSINGNESS'
    mu = arr[valid].mean()
    arr[~valid] = mu
    arr -= mu
    norm = np.linalg.norm(arr)
    if not np.isfinite(norm) or norm < 1e-10:
        return None, miss, 'MONOMORPHIC'
    return arr / norm, miss, 'PASS'


def control_check(old_ld, needed_blocks, bim, nref, tolerance):
    """Small old-vs-new signed correlation check on an unaffected reference block."""
    choice = None
    for meta in sorted(old_ld.glob('*.snps.tsv')):
        block = meta.name[:-len('.snps.tsv')]
        if block in needed_blocks or not ld_pair(old_ld, block)[1].is_file():
            continue
        ids = read_ld_meta(meta)
        if ids and len(ids) >= 12:
            choice = (block, ids[:min(24, len(ids))])
            break
    if choice is None:
        raise RuntimeError('No unaffected LD block available for orientation control')
    block, ids = choice
    found, nvar = bim_selected(bim, set(ids))
    bed, bps, n = check_plink(bim, nvar, nref)
    vec, pos = [], []
    with bed.open('rb') as fh:
        for j, sid in enumerate(ids):
            x, _, _ = normalized_dosage(fh, found[sid], bps, n, 0.10)
            if x is not None:
                vec.append(x)
                pos.append(j)
    if len(vec) < 8:
        raise RuntimeError('Too few usable variants for LD orientation control')
    target = np.stack(vec, axis=1).T @ np.stack(vec, axis=1)
    old = []
    with gzip.open(ld_pair(old_ld, block)[1], 'rt') as fh:
        for i, line in enumerate(fh):
            if i >= len(ids):
                break
            if i in pos:
                fields = line.split()
                if len(fields) < len(ids):
                    raise RuntimeError('Control LD matrix truncated')
                old.append([float(fields[j]) for j in pos])
    old = np.asarray(old)
    if old.shape != target.shape:
        raise RuntimeError(f'Bad control LD dimension: {old.shape} != {target.shape}')
    offdiag = ~np.eye(len(vec), dtype=bool)
    diffs = np.abs(old[offdiag] - target[offdiag])
    maxdiff = float(diffs.max())
    log('CONTROL_LD', block, 'n=', len(vec), 'max_abs_diff=', round(maxdiff, 6))
    if not np.isfinite(maxdiff) or maxdiff > tolerance:
        raise RuntimeError(f'Old/new signed LD mismatch max_abs_diff={maxdiff:.5g} > {tolerance}')
    return {'block': block, 'n_snps': len(vec), 'max_abs_diff': maxdiff, 'tolerance': tolerance}


def write_rescue(block, expected, found, bed, bps, nref, out, max_missing, gws_z):
    ids = sorted(expected, key=lambda sid: found[sid]['i'])
    vectors, good_ids, qc = [], [], []
    with bed.open('rb') as f:
        for sid in ids:
            ref, rec = found[sid], expected[sid]
            if (ref['chr'], ref['bp'], ref['a1'], ref['a2']) != rec[:4]:
                raise RuntimeError(f'{block}/{sid}: BIM vs prepare allele/coordinate mismatch')
            vec, missing, status = normalized_dosage(f, ref, bps, nref, max_missing)
            qc.append({'SNP': sid, 'GENOTYPE_QC': status,
                       'MISSING_FRACTION': round(missing, 8)})
            if vec is not None:
                vectors.append(vec)
                good_ids.append(sid)
    passed = set(good_ids)
    leads = {sid for sid, rec in expected.items() if abs(rec[4]) >= gws_z}
    if len(good_ids) < 2 or not leads.issubset(passed):
        raise RuntimeError(f'{block}: insufficient usable SNPs or dropped GWS anchors: {sorted(leads - passed)[:8]}')
    X = np.stack(vectors, axis=1)
    R = X.T @ X
    R = (R + R.T) / 2
    R = np.clip(R, -1, 1)
    np.fill_diagonal(R, 1.)
    if not np.all(np.isfinite(R)) or not np.allclose(R, R.T, atol=1e-9):
        raise RuntimeError(f'{block}: invalid reconstructed LD')
    mineig = float(np.linalg.eigvalsh(R)[0]) if len(good_ids) <= 1200 else None
    if mineig is not None and mineig < -1e-7:
        raise RuntimeError(f'{block}: non-PSD LD min eigenvalue={mineig}')
    out.mkdir(parents=True, exist_ok=False)
    meta, ld = ld_pair(out, block)
    with meta.open('w', newline='') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n')
        w.writerow(['SNP', 'CHR', 'BP', 'A1', 'A2'])
        for sid in good_ids:
            ref = found[sid]
            w.writerow([sid, ref['chr'], ref['bp'], ref['a1'], ref['a2']])
    with gzip.open(ld, 'wt', encoding='ascii', compresslevel=6) as f:
        np.savetxt(f, R, fmt='%.10g', delimiter='\t')
    with (out / 'genotype_qc.tsv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['SNP', 'GENOTYPE_QC', 'MISSING_FRACTION'], delimiter='\t')
        w.writeheader()
        w.writerows(qc)
    m = {'version': _VERSION, 'block': block, 'n_ref': nref,
         'requested_snp_count': len(ids), 'kept_snp_count': len(good_ids),
         'gws_count': len(leads), 'min_eigenvalue': mineig,
         'psd_by_gram_construction': True,
         'snps_sha256': sha(meta), 'matrix_sha256': sha(ld),
         'snp_ids_sha256': stable_hash(sorted(expected))}
    (out / 'manifest.json').write_text(json.dumps(m, indent=2, sort_keys=True))
    log('RESCUE_BLOCK_READY', block, 'n=', len(good_ids), 'dropped=', len(ids)-len(good_ids))
    return m


def verify_prebuilt(directory, block, records, gws_z, max_n=6000):
    candidate_info = candidate(directory, block, records)
    if candidate_info is None or candidate_info['n_common'] < 2:
        return None
    if candidate_info['n_gws'] != candidate_info['gws_kept']:
        return None
    # Prefer the prebuilt reference only if it covers all prepared SNPs.
    if candidate_info['n_common'] != len(records):
        return None
    meta, ld = ld_pair(directory, block)
    df = pd.read_csv(meta, sep='\t', dtype=str)
    if not {'SNP', 'CHR', 'BP', 'A1', 'A2'}.issubset(df):
        return None
    for r in df.itertuples(index=False):
        sid = str(r.SNP)
        if sid in records and (norm_chrom(r.CHR), int(r.BP), str(r.A1).upper(),
                               str(r.A2).upper()) != records[sid][:4]:
            raise RuntimeError(f'Prebuilt LD allele mismatch for {block}/{sid}')
    if len(df) > max_n:
        raise RuntimeError(f'{block}: prebuilt matrix exceeds max SNPs')
    with gzip.open(ld, 'rt') as f:
        arr = np.loadtxt(f, ndmin=2)
    if arr.shape != (len(df), len(df)) or not np.all(np.isfinite(arr)):
        raise RuntimeError(f'{block}: invalid prebuilt LD dimensions')
    if not np.allclose(arr, arr.T, atol=1e-8) or not np.allclose(np.diag(arr), 1, atol=1e-8):
        raise RuntimeError(f'{block}: invalid prebuilt LD symmetry/diagonal')
    log('REUSE_PREBUILT', block, 'n=', len(df))
    return candidate_info


def build(args):
    prepared = Path(args.prepared).resolve(strict=True)
    bim = Path(args.bim).resolve(strict=True)
    old_ld = Path(args.old_ld_dir).resolve(strict=True)
    work = Path(args.work_root).expanduser().absolute()
    if work == old_ld or old_ld in work.parents or work == old_ld.parent:
        raise RuntimeError('Work root must NOT be inside the original LD reference')
    work.mkdir(parents=True, exist_ok=True)
    # Probe local filesystem before starting a potentially large LD reconstruction.
    with tempfile.TemporaryDirectory(dir=work) as d:
        test = Path(d) / 'test_link'
        try:
            test.symlink_to(prepared)
            if not test.is_file():
                raise RuntimeError('New symlink target not readable')
        except OSError as exc:
            raise RuntimeError('Work filesystem does not support symlinks; choose --work-root on a filesystem with symlink support') from exc
    groups, gws_z = load_prepared(prepared, args.gws_p)
    candidate.gws_z = gws_z
    report, chosen, rebuild = [], {}, {}
    prebuilt = Path(args.prebuilt_dir).resolve(strict=True) if args.prebuilt_dir else None
    for block, records in groups.items():
        if not records:
            raise RuntimeError(f'GWS selected {block}, but no prepared SNP records found')
        old = candidate(old_ld, block, records)
        n_old = old['n_common'] if old else 0
        old_cov = old['coverage'] if old else 0.
        trigger = (n_old < 2 or old_cov < args.rescue_coverage_below
                   or (old is not None and old['gws_kept'] < old['n_gws']))
        if not trigger:
            source, path = 'OLD', old_ld
            n_covered = n_old
        else:
            prev = verify_prebuilt(prebuilt, block, records, gws_z) if prebuilt else None
            if prev:
                source, path, n_covered = 'PREBUILT', prebuilt, prev['n_common']
            else:
                source, path, n_covered = 'RESCUE', None, len(records)
                rebuild[block] = records
        chosen[block] = [source, path]
        report.append({'LD_BLOCK': block, 'PREPARED_SNPS': len(records),
                       'GWS_SNPS': sum(abs(x[4]) >= gws_z for x in records.values()),
                       'OLD_LD_SNPS': old['n_ref_snps'] if old else 0,
                       'OLD_GWS_KEPT': old['gws_kept'] if old else 0,
                       'OLD_COMMON': n_old, 'OLD_COVERAGE': round(old_cov, 6),
                       'SELECTED_SOURCE': source, 'SELECTED_COMMON': n_covered,
                       'WARNING_LOW_OLD_COVERAGE': int(old_cov < args.coverage_warn)})
        log('LD_COVERAGE', block, f'old={n_old}/{len(records)}',
            f'old_fraction={old_cov:.4g}', 'use=' + source)
    control = None
    if rebuild:
        if not args.skip_control:
            control = control_check(old_ld, set(rebuild), bim, args.n_ref, args.control_max_abs_diff)
        requested = {sid for records in rebuild.values() for sid in records}
        found, nvar = bim_selected(bim, requested)
        bed, bps, nref = check_plink(bim, nvar, args.n_ref)
        keyref = {'bim_size': bim.stat().st_size, 'bim_mtime_ns': bim.stat().st_mtime_ns,
                  'bed_size': bed.stat().st_size, 'bed_mtime_ns': bed.stat().st_mtime_ns,
                  'fam_size': bim.with_suffix('.fam').stat().st_size}
        for block, records in rebuild.items():
            if len(records) > args.max_rescue_snps:
                raise RuntimeError(f'{block} has {len(records)} SNPs, limit={args.max_rescue_snps}. No silent truncation.')
            key = stable_hash({'version': _VERSION, 'block': block, 'snps': sorted(records),
                               'alleles': [(s, records[s][:4]) for s in sorted(records)],
                               'reference': keyref, 'missing': args.max_missing, 'nref': args.n_ref})
            cache = work / 'cache' / (block + '_' + key)
            if cache.exists():
                mfile = cache / 'manifest.json'
                if not mfile.is_file():
                    raise RuntimeError(f'Incomplete LD cache exists: {cache}')
                data = json.loads(mfile.read_text())
                meta, ld = ld_pair(cache, block)
                if not meta.is_file() or not ld.is_file() or sha(meta) != data['snps_sha256'] or sha(ld) != data['matrix_sha256']:
                    raise RuntimeError(f'Corrupted cached LD: {cache}')
                log('RESCUE_CACHE_REUSED', block, cache)
            else:
                cache.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(prefix='.build_', dir=cache.parent) as td:
                    staging = Path(td) / 'block'
                    write_rescue(block, records, found, bed, bps, nref, staging,
                                 args.max_missing, gws_z)
                    os.replace(staging, cache)
            chosen[block] = ['RESCUE', cache]
    # If no rescued blocks, preserve the original LD directory verbatim.
    if all(value[0] == 'OLD' for value in chosen.values()):
        path = old_ld
    else:
        view_key = stable_hash({'version': _VERSION, 'prepared': str(prepared),
                                'sources': [(block, source, str(folder))
                                            for block, (source, folder) in sorted(chosen.items())]})
        view = work / 'views' / ('trait_' + view_key)
        if not view.is_dir():
            view.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='.view_', dir=view.parent) as tmp:
                building = Path(tmp) / 'dir'
                building.mkdir()
                for block, (_, folder) in chosen.items():
                    for src in ld_pair(folder, block):
                        if not src.is_file() or src.stat().st_size == 0:
                            raise RuntimeError(f'Missing selected LD resource: {src}')
                        (building / src.name).symlink_to(src.resolve())
                (building / 'view_manifest.json').write_text(
                    json.dumps({'version': _VERSION, 'prepared': str(prepared),
                                'selected_blocks': {b: {'source': s, 'directory': str(p)}
                                                    for b, (s, p) in chosen.items()}}, indent=2))
                os.replace(building, view)
        for block in groups:
            if not all(p.is_file() for p in ld_pair(view, block)):
                raise RuntimeError(f'LD view validation failed: {block}')
        path = view
    audit_path, manifest_path, path_file = [Path(x) for x in
                                             (args.audit_file, args.manifest_file, args.ld_dir_file)]
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=audit_path.parent, prefix='.ld_audit_', delete=False) as f:
        writer = csv.DictWriter(f, fieldnames=['LD_BLOCK','PREPARED_SNPS','GWS_SNPS',
            'OLD_LD_SNPS','OLD_GWS_KEPT','OLD_COMMON','OLD_COVERAGE','SELECTED_SOURCE','SELECTED_COMMON',
            'WARNING_LOW_OLD_COVERAGE'], delimiter='\t')
        writer.writeheader(); writer.writerows(report)
        tmp = f.name
    os.replace(tmp, audit_path)
    manifest = {'version': _VERSION, 'prepared': str(prepared), 'prepared_sha256': sha(prepared),
                'reference_bim': str(bim), 'original_ld_dir': str(old_ld),
                'selected_blocks': len(groups), 'blocks_rescued': sorted(rebuild),
                'gws_p': args.gws_p, 'gws_z': gws_z, 'n_ref': args.n_ref,
                'max_missing': args.max_missing, 'rescue_coverage_below': args.rescue_coverage_below,
                'chosen_ld_dir': str(path), 'old_ld_control': control,
                'modules_modified': False, 'reference_modified': False}
    atomic_text(manifest_path, json.dumps(manifest, indent=2, sort_keys=True))
    atomic_text(path_file, str(path) + '\n')
    log('LD_MANAGER_PASS', 'selected=', len(groups), 'rebuilt=', len(rebuild), 'LD_DIR=', path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared', required=True)
    p.add_argument('--bim', required=True)
    p.add_argument('--old-ld-dir', required=True)
    p.add_argument('--ld-dir-file', required=True)
    p.add_argument('--audit-file', required=True)
    p.add_argument('--manifest-file', required=True)
    p.add_argument('--work-root', default=str(Path.home() / 'LCSR_LD_manager'))
    p.add_argument('--prebuilt-dir', default=None,
                   help='Optional verified rescue LD directory (e.g. previous LD3 rescue)')
    p.add_argument('--n-ref', type=int, default=633)
    p.add_argument('--gws-p', type=float, default=5e-8)
    p.add_argument('--max-missing', type=float, default=0.10)
    p.add_argument('--coverage-warn', type=float, default=0.10)
    p.add_argument('--rescue-coverage-below', type=float, default=0.0,
                   help='Default: rescue only if common SNPs <2; optional proactive low-coverage rescue')
    p.add_argument('--max-rescue-snps', type=int, default=5000)
    p.add_argument('--control-max-abs-diff', type=float, default=0.10)
    p.add_argument('--skip-control', action='store_true', help='TESTING ONLY')
    args = p.parse_args()
    if not (0 < args.gws_p < 1 and 0 <= args.max_missing < 1 and
            0 <= args.rescue_coverage_below <= 1 and 0 < args.coverage_warn <= 1 and
            args.n_ref > 1 and args.max_rescue_snps >= 2):
        p.error('Invalid parameter')
    try:
        build(args)
    except Exception as e:
        log('LD_MANAGER_FAILED', repr(e))
        sys.exit(2)


if __name__ == '__main__':
    main()
