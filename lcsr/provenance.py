"""Runtime and file provenance for the installed workflow."""

import csv
import hashlib
import platform
import shutil
import subprocess
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with Path(path).expanduser().open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def runtime_versions():
    versions = {'python': platform.python_version(), 'r': None, 'susieR': None,
                'data.table': None, 'R.utils': None, 'R_finite': False}
    rscript = shutil.which('Rscript')
    if not rscript:
        return versions
    expression = (
        'cat("r=", as.character(getRversion()), "\\n", sep=""); '
        'for (p in c("susieR", "data.table", "R.utils")) { '
        'if (requireNamespace(p, quietly=TRUE)) '
        'cat(p, "=", as.character(packageVersion(p)), "\\n", sep="") }; '
        'cat("R_finite=", requireNamespace("susieR", quietly=TRUE) && '
        '"R_finite" %in% names(formals(susieR::susie_rss)), "\\n", sep="")'
    )
    try:
        probe = subprocess.run([rscript, '--vanilla', '-e', expression],
                               capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as error:
        versions['r_probe_error'] = str(error)
        return versions
    for line in probe.stdout.splitlines():
        key, separator, value = line.partition('=')
        if separator and key in versions:
            versions[key] = value == 'TRUE' if key == 'R_finite' else value
    if probe.returncode:
        versions['r_probe_error'] = probe.stderr.strip() or f'Rscript exit {probe.returncode}'
    return versions


def require_finemapping(versions):
    if versions.get('r_probe_error'):
        raise RuntimeError(f"R dependency check failed: {versions['r_probe_error']}")
    if not versions['r']:
        raise RuntimeError('Rscript must be on PATH for raw-GWAS fine-mapping.')
    missing = [package for package in ('susieR', 'data.table', 'R.utils') if not versions[package]]
    if missing:
        raise RuntimeError(f"Missing R packages: {', '.join(missing)}")
    if not versions['R_finite']:
        raise RuntimeError(f"susieR {versions['susieR']} lacks susie_rss(R_finite=...). "
                           'Install a build with finite-reference LD support.')


def file_manifest(root, paths, destination):
    with destination.open('w', encoding='utf-8', newline='') as handle:
        rows = csv.writer(handle, delimiter='\t', lineterminator='\n')
        rows.writerow(['path', 'bytes', 'sha256'])
        for path in sorted(paths):
            rows.writerow([path.relative_to(root).as_posix(), path.stat().st_size, sha(path)])


def output_manifest(out):
    destination = out / 'output_sha256.tsv'
    cache = out / 'intermediate' / 'ld_manager'
    files = [path for path in out.rglob('*') if path != destination and cache not in path.parents
             and path.is_file() and not path.is_symlink()]
    file_manifest(out, files, destination)
