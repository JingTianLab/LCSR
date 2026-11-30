# Troubleshooting

| Symptom | Check |
| --- | --- |
| R preflight fails | Make `Rscript` available on `PATH` and run `lcsr doctor --require-finemap`. Install missing R packages or a build exposing `R_finite`. |
| `prepare` drops variants | Confirm GRCh38, unique SNP IDs, signed Z for GWAS `A1`, and a headered block TSV. Check the prepare log for alignment and filtering totals. |
| `susie` or output validation fails | Review `logs/susie.log` and `intermediate/susie_failed.tsv` when available. Check the selected LD matrices, SNP order, allele coding, and reference and GWAS sample sizes. |
| LD rebuild cannot create symlinks | Keep the working output on a filesystem with symlink support, use authorized prebuilt matrices, or run the rescue step on Linux. |
| Kernel fails from H5AD | Confirm counts, coordinate shape, observation annotation and homolog mapping. Check `logs/spatial_kernel.log` for the backend-specific failure. |
| `target-flow` reports an unknown annotation or font | Copy the exact annotation string from `lcsr.tsv`. Use `--font-family 'DejaVu Sans'` when Arial is unavailable. |
| Output directory is already in use | Supply a new run directory. A previous failed run preserves its logs and inputs for diagnosis. |
| `NO_SIGNAL` | Check the selected-block and accepted-signal counts. The result records an empty statistics table and a no-signal report. |
