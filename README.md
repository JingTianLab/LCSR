# LCSR

**Locus-to-cell Conservation-constrained Spatial Routing** · Version **1.0.0**

LCSR traces genetic evidence from GWAS loci through fine-mapped signals, SNPs and genes to spatial transcriptomic observations. It reports evidence mass by tissue or cell type, uses an empirical matched LD-block null for annotation-level inference, and audits conservation across all routing stages.

[![Four-panel LCSR workflow linking GWAS signals to spatial annotations](docs/figures/lcsr-workflow.png)](docs/figures/lcsr-workflow.png)

*LCSR workflow overview. Panels a–d show LD-block fine-mapping, SNP-to-gene mapping, spatial routing with SGK or GSS, and matched LD-block inference.*

## Install

Use Python 3.10 or later. Linux is recommended for complete analyses and LD rebuilding. Run the commands from a checkout of this repository.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
lcsr --version
lcsr doctor
```

Install `.[sgk]` to compute SGK profiles from H5AD or `.[gss]` for GSS. GSS requires a compatible PyTorch and PyTorch Geometric installation. Full GWAS runs require `Rscript`, `data.table`, `R.utils` and a `susieR` build whose `susie_rss()` exposes `R_finite`, such as the upstream 2.0.0 series. Run `lcsr doctor --require-finemap` before a GWAS analysis. See [installation](docs/installation.md) for R commands and Windows activation.

## Try the synthetic workflow

```bash
lcsr demo --out results/demo
lcsr target-flow --run results/demo/results --annotation 'Region A' \
  --font-family 'DejaVu Sans' --out results/demo/target-region-a
```

Open `results/demo/results/report.html` and `results/demo/trace/sankey.html`. The fixture generates 60 synthetic blocks, two fixed signals and a small spatial section with precomputed weights. It exercises SNP-to-gene mapping, matched-null sampling, inference, conservation, plots and target-specific exports without real research data. Fine-mapping and expression-to-kernel training have their own dependencies and use separate inputs.

## Run a new GWAS

1. Match SNP IDs, genome assembly and allele coding to the reference panel. The GWAS TSV must have these five columns in this order.

   ```text
   SNP	A1	A2	Z	N
   ```

   The second column gives the effect allele. The Z-score is signed relative to that allele.
2. Prepare the GRCh38 EUR LD reference. Collect the BIM, LD-block TSV, per-block signed LD and SNP order files, gene TSS table and calibrated `ABC_CORE` table. Copy `config/reference.example.yaml` to `reference.yaml`, fill in paths and set `n_ref` to the actual panel size. See [input formats and LD preparation](docs/data.md).
3. Supply an H5AD with raw counts in the `count` layer, coordinates in `.obsm['spatial']` and tissue or cell labels in `.obs`. Add a homolog mapping when analyzing a nonhuman spatial dataset. A [real IQ example](examples/IQ/README.md) documents how to supply study-specific inputs locally.

```bash
python -m pip install '.[sgk]'
lcsr doctor --require-finemap
lcsr run --trait IQ --gwas IQ.tsv.gz --reference reference.yaml \
  --spatial embryo.h5ad --annotation tissue --data-layer count \
  --homolog-file mouse_human.tsv --kernel SGK --threads 16 --out results/IQ
```

Omit `--homolog-file` for spatial profiles already using human symbols. Use `--kernel GSS --device cpu` for a CPU GSS run after installing the GSS dependencies. Use `--kernel-file` and `--spot-annotation` together to run with precomputed profiles. Use `lcsr kernel` to compute profiles once and `lcsr from-finemap` to start from validated LCSR fine-mapping artifacts. See [parameter settings](docs/parameters.md) for defaults and overrides.

## Analysis and outputs

1. Harmonize GWAS alleles against the BIM and assign GRCh38 LD blocks.
2. Fine-map selected blocks with SuSiE-RSS using signed LD and `R_finite=n_ref`. Each accepted signal contributes the square of its anchor Z score as evidence mass.
3. Route SNP evidence to genes using distance and calibrated ABC evidence. Allocate each gene's mass to observations using normalized profiles, with uniform allocation for genes lacking positive profiles.
4. Compare annotation-level observed mass against the matched LD-block empirical null and apply Benjamini–Hochberg FDR correction across the run's annotations.

**SGK** builds multiscale spatial expression profiles through neighborhood smoothing. **GSS** uses gene-specificity scores from a spatial graph representation and local expression ranks, adapted from gsMap v1.73.7. Both supply profiles for the same mass routing and inference stages. The GSS source retains the upstream copyright and MIT terms. [gsMap v1.73.7 license](https://raw.githubusercontent.com/JianYang-Lab/gsMap/v1.73.7/LICENSE)

**Relative Evidence Density (RD)** for observation `i` is `N × M_i / H`, where `N` is the number of retained observations, `M_i` is their per-observation evidence mass and `H` is total signal mass. `RD = 1` is the uniform within-section baseline. Annotation `O_E` uses the matched-null mean instead. Annotation-level inference is reported in `lcsr.tsv`.

| Output | Contents |
| --- | --- |
| `lcsr.tsv` | Tissue or cell type, observed mass, null mean, O/E, empirical P and BH-adjusted Q |
| `evidence/` | Signal, SNP, gene, observation, annotation and LD matching tables |
| `evidence/conservation.tsv` | Observed and expected total mass and absolute/relative error at each routing stage |
| `figures/` and `report.html` | RD maps, annotation ranking and conservation figures in PNG, PDF and SVG, plus an HTML report |
| `run_config.yaml` and `output_sha256.tsv` | Effective settings, versions, input hashes and output checksums |
| `logs/` and `intermediate/` | Stage commands, diagnostic logs and intermediates used to reconstruct routes |

## Export paths to a tissue or cell type

```bash
lcsr target-flow --run results/IQ --annotation Brain \
  --font-family 'DejaVu Sans' --out results/IQ_Brain_flow
lcsr trace --run results/IQ --annotation Brain --out results/IQ_Brain_trace
```

Use a label present in `lcsr.tsv`. `target-flow` exports a Signal → Gene → Annotation Sankey in SVG, PDF and PNG. The figure groups remaining signals and genes under Other when they exceed the named-node limits. The complete `routing_paths.tsv.gz` retains every positive Signal–SNP–Gene–Annotation route and its original mass. The export includes signal, gene and edge TSVs, summary and conservation reports, and input and output checksums. `trace` provides an interactive HTML Sankey and also accepts locus, signal and gene filters. [Advanced commands](docs/advanced.md)

## Repository layout and support

- `lcsr/_core/` contains the scientific stages and R script. `lcsr/` contains CLI orchestration, projection, plotting, path tracing and reporting.
- `config/`, `examples/`, `resources/` and `tests/` contain config templates, example commands, source and checksum metadata and synthetic checks.
- `docs/` contains [installation](docs/installation.md), [input and output formats](docs/data.md), [parameters](docs/parameters.md), [advanced usage](docs/advanced.md), [troubleshooting](docs/troubleshooting.md) and [validation](docs/VALIDATION.md).

## Authors and citation

The LCSR software authors are Bo Yang, Sa Song, Wenrui He, Shuyu Esther Zhang, Meng Shi, Kun Tang, and Jing Tian. See [CITATION.cff](CITATION.cff) for author affiliations and software citation metadata. Record LCSR version 1.0.0 and the revision used.

External inputs are obtained separately from their providers under the providers' terms. See the [resource guide](resources/README.md) for provenance and checksum instructions.

LCSR's original software is available under the [MIT License](LICENSE).
