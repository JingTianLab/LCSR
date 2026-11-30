# Input and output contract

## Inputs

| Input | Format and required fields |
|---|---|
| Standardized GWAS | Headered TSV (gzip allowed), **exactly** `SNP A1 A2 Z N` in this order. A1 is the effect allele for signed Z, A2 is the other allele. Use BETA/SE only after confirming effect-allele orientation; no automatic genome-build or allele-frequency rescue is attempted. |
| Reference BIM | Six standard PLINK BIM columns; one unique SNP ID per row. A1/A2 define the LD orientation. |
| LD blocks | Headered TSV with `chr start end block_id` (BED 0-based half-open coordinates), unique non-overlapping block definitions. The original parser expects a header: do not pass a headerless four-column BED unchanged. |
| Per-block LD | `<block_id>.snps.tsv` with a `SNP` column and `<block_id>.ld.tsv.gz`, a headerless numeric square correlation matrix in exactly the metadata SNP order. Correlations must use BIM A1 dosage orientation. `n_ref` is the LD reference sample count; use ancestry- and assembly-matched resources. |
| Gene TSS | `gene chr tss` (1-based bp), matching GWAS genome build and human gene symbols. |
| ABC | `SNP gene ABC_CORE`; the frozen model uses the original ABC feature scale. Missing ABC edges have score 0; provide the actual compatible calibrated feature table, not an arbitrary raw enhancer score. |
| H5AD | Raw expression counts in `.layers['count']` by default (or `.X` when explicitly selected), unique `.obs_names`, gene names in `.var_names`, finite `.obsm['spatial']` with at least two coordinates, complete user-specified `.obs` annotation. H5AD-derived spot IDs are aligned to the resulting kernel. |
| Homologs | Headered two-column TSV, source-species gene name then human gene symbol, matching the core's naming conventions. For GSS, name the first column with the source species as expected by the original homolog parser. |
| Precomputed spatial kernel | Native gene-by-spot HDF5: `genes`, `spots`, and `P_spot_given_gene` (SGK) or `GSS` (GSS). Alternatively a headered TSV/TSV.GZ `gene spot GSS` with nonnegative finite scores (historical column name even for SGK). |
| Precomputed spot table | `spot annotation x y`, with unique IDs, complete labels, finite coordinates. Must match HDF5 spots exactly; long tables may omit zero-score spots/genes but cannot contain unknown IDs. |
| Existing fine mapping | Directory with `prepared.tsv.gz`, `signals.tsv.gz`, `signal_mass.tsv`, `susie_failed.tsv` exactly in the frozen LCSR schema. Failures must be empty; posterior weights normalize to 1, signals must match prepared LD blocks, and H must equal the anchor Z squared. |

The reference config has `gene_tss`, `abc`, `bim`, `blocks`, `ld_dir`, `n_ref`, `genome_build`, and `ancestry`. Paths are relative to the YAML location unless absolute. Only gene TSS and ABC are required for `from-finemap`. Verify the panel's assembly, ancestry, sample count and allele coding against its provenance. See the [resource guide](../resources/README.md) for source links and input checksum verification.

The software does not guess GWAS allele semantics, convert genome assemblies or silently replace absent LD blocks. The original core's allele alignment, nearest-TSS fallback, DA coefficients, SuSiE settings, matching and FDR remain unchanged. Informative spatial scores are normalized within each gene. Genes lacking a positive spatial profile are allocated uniformly over observations; their mass is not dropped.

## Build signed LD for a reference block

Use the same quality-controlled GRCh38 EUR PLINK panel and A1/A2 encoding for all blocks. Prefer unrelated founder samples. Filter monomorphic or unusable variants and validate matrix dimensions, symmetry, finite correlations, diagonal and SNP order before running LCSR. `n_ref` is the number of reference individuals contributing to LD. Record the panel release, filtering and sample selection. A match across genome assembly and identifiers is the user's responsibility.

For example, for a block called `B001` spanning the zero-based interval `1 1000000 2000000`, extract PLINK positions 1000001 through 2000000. Use the same block ID in `blocks.tsv` and both output filenames.

```bash
mkdir -p reference/ld_matrices work/ld
plink --bfile reference/EUR --chr 1 --from-bp 1000001 --to-bp 2000000 \
  --keep-allele-order --make-bed --out work/ld/B001
plink --bfile work/ld/B001 --keep-allele-order --r square gz --out work/ld/B001
mv work/ld/B001.ld.gz reference/ld_matrices/B001.ld.tsv.gz
awk 'BEGIN {OFS="\t"; print "SNP","CHR","BP","A1","A2"} \
  {print $2,$1,$4,$5,$6}' work/ld/B001.bim > reference/ld_matrices/B001.snps.tsv
```

Repeat for the blocks used by the analysis. The main `bim` path still points to `reference/EUR.bim`. Use `--build-ld` only with the corresponding `.bed` and `.fam` files when the existing LD set needs the LCSR rescue manager. [PLINK 1.9 LD reference](https://www.cog-genomics.org/plink/1.9/ld)

## Outputs

`lcsr.tsv` uses the frozen inference schema:

| Column | Meaning |
|---|---|
| annotation | Tissue/cell annotation |
| observed_mass | Total routed mass in the annotation |
| null_mean | Mean annotation mass across matched LD-block null replicates |
| O_E | observed_mass / null_mean; undefined if denominator is zero |
| P_LCSR_empirical | One-sided empirical P=(1+exceedances)/(R+1) |
| Q_LCSR_BH | Benjamini-Hochberg adjusted P within this run's annotation family |
| significant_FDR05 | Q<0.05 |

`evidence/spot_mass.tsv.gz`: `spot`, `annotation`, `x`, `y`, `M_SPOT`, `P_SPOT`, `ENRICHMENT_VS_UNIFORM`. For N observations and total H, `P_SPOT=M_SPOT/H` and RD=`N*P_SPOT`. `evidence/gene_annotation.tsv.gz` includes gene mass, conditional annotation weight, uniform-fallback flag, contributed mass, fraction of the annotation's total mass and rank. `signal_mass.tsv` and `signals.tsv.gz` retain original fine-mapping outputs; `signal_snp.tsv.gz` adds H and SNP mass; `signal_gene.tsv.gz` contains marginal signal-to-gene weights/mass; `gene_mass.tsv.gz` contains trait-wide gene mass. `conservation.tsv` gives total mass and absolute/relative error at each stage. `matching_audit.tsv` reports source-block donor-pool sizes and self-donor status. Logs and intermediate files are retained to allow exact path reconstruction.

Keep the original input artifacts when archiving or moving a run. Selected-evidence spatial maps use the kernel file recorded in `run_config.yaml`. Keep the original checksum manifest if you update an input path after moving a run.
