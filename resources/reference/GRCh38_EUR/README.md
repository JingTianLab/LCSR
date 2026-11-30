# GRCh38 EUR reference resources

The local bundle is assembled from the study's recorded paths. Expected resources: a matched 633-sample PLINK trio, the frozen 1,335-row pyrho LD-block adapter, matching headerless signed LD matrices and SNP metadata, TSS table, and ABC_CORE table. Mouse analyses also need the mouse-to-human symbol map. The original raw BED (1,336 intervals) is not a substitute for the prepared adapter.

`manifest.tsv` records resource bytes, SHA256 and transformations for the study-aligned files. Verify allele orientation and source identity with the panel provider. Keep genotype samples and signed LD under the provider's terms.

Place authorized inputs under `data/` to use the bundled `reference.yaml`, which resolves paths relative to this directory. For another compatible panel, update the paths and sample count in a copy of the configuration. See the [external resource guide](../../README.md) for official source links.
