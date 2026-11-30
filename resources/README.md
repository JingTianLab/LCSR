# External resources

LCSR accepts user-supplied ancestry- and assembly-matched data. Each provider sets the access and redistribution terms for its inputs. Record upstream accession, build, release, subset and SHA256 together with the exact locally transformed inputs. Public source downloads and LCSR-prepared files can have different bytes and checksums.

| Resource | Where to obtain inputs |
| --- | --- |
| GWAS summary statistics | Locate your trait's study and access terms in the [GWAS Catalog](https://www.ebi.ac.uk/gwas/docs/downloads/summary-statistics/). For published intelligence GWAS resources, the [CNCR summary-statistics index](https://cncr.nl/research/summary_statistics/) includes the Savage et al. 2018 release. Check the exact IQ study and preprocessing against your study records before substituting an upstream file. |
| GRCh38 genotype panels and LD blocks | [IGSR data portal](https://www.internationalgenome.org/data/) hosts 1000 Genomes data. [pyrho](https://github.com/popgenmethods/pyrho) links to ancestry-specific GRCh38 recombination maps. They are upstream resources for preparing a panel and blocks. The exact LCSR study panel, 633 EUR samples and 1,335 prepared LD blocks, requires the study release or documented reconstruction. |
| TSS and homolog information | Pin a GRCh38 annotation release for the TSS table and an appropriate mouse–human orthology release for symbol mapping. [Ensembl downloads](https://www.ensembl.org/info/data/ftp/index.html) and [BioMart](https://www.ensembl.org/biomart/martview) provide source data. |
| ABC regulatory features | [ABC model resources](https://abc-enhancer-gene-prediction.readthedocs.io/) document the upstream predictor. Obtain a compatible calibrated `ABC_CORE` input. Record the underlying releases and transformation. |
| MOSTA spatial expression | The [MOSTA provider download page](https://db.cngb.org/stomics/mosta/download/) lists the mouse embryo section `E16.5_E1S1.MOSTA.h5ad`. The study-associated accession is [STDS0000058](https://db.cngb.org/stomics/datasets/STDS0000058/sample). |

The [GRCh38 EUR manifest](reference/GRCh38_EUR/README.md) and [IQ example](../examples/IQ/README.md) describe the expected study-aligned inputs and include checksums for the locally assembled files. Exact source metadata and redistribution terms for the derived reference bundle must be confirmed from the data custodians. Use the [input preparation guide](../docs/data.md) when preparing a different compatible reference.

From the repository root, verify any separately obtained exact files after placing them at the paths listed in the manifests:

```bash
sha256sum --check resources/reference/GRCh38_EUR/checksums.sha256
sha256sum --check examples/IQ/checksums.sha256
```
