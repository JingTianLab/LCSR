#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
REF="$ROOT/resources/reference/GRCh38_EUR"
KERNEL="${KERNEL:-SGK}"
case "$KERNEL" in SGK|GSS) ;; *) echo 'KERNEL must be SGK or GSS' >&2; exit 1;; esac
for f in "$REF/reference.yaml" "$HERE/data/IQ.tsv.gz" "$HERE/data/E16.5_E1S1.MOSTA.h5ad" "$REF/data/homology/mouse_human.tsv"; do
  [[ -s "$f" ]] || { echo "Missing input: $f" >&2; exit 2; }
done
extra=()
if [[ "${BUILD_LD:-0}" == 1 ]]; then extra+=(--build-ld); fi
if [[ "${USE_FROZEN_KERNEL:-0}" == 1 ]]; then
  file="$HERE/data/E16.5_E1S1.MOSTA.${KERNEL,,}.h5"
  [[ -s "$file" ]] || { echo "Missing frozen kernel: $file" >&2; exit 2; }
  extra+=(--kernel-file "$file")
fi
lcsr run --trait IQ --gwas "$HERE/data/IQ.tsv.gz" \
  --spatial "$HERE/data/E16.5_E1S1.MOSTA.h5ad" --annotation annotation --data-layer count \
  --homolog-file "$REF/data/homology/mouse_human.tsv" --reference "$REF/reference.yaml" \
  --kernel "$KERNEL" --threads "${THREADS:-16}" \
  --out "${OUT:-$ROOT/results/IQ_$KERNEL}" "${extra[@]}"
