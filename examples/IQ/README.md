# IQ / E16.5 MOSTA example

The example expects local GRCh38 IQ summary statistics harmonized to the study's HM3 reference SNPs. It uses the MOSTA `E16.5_E1S1` section, with the `annotation` observation column and `count` expression layer. Consult the [resource guide](../../resources/README.md) for official sources, formats and checksum verification. `manifest.tsv` and `checksums.sha256` describe the local study-aligned inputs and optional comparison result. Place them at the listed paths after obtaining access.

```bash
lcsr doctor --require-finemap
bash examples/IQ/run.sh
```

The default command computes SGK profiles from H5AD. `KERNEL=GSS` selects GSS. `USE_FROZEN_KERNEL=1` selects the corresponding separately obtained precomputed kernel. `BUILD_LD=1` requests the LD rescue manager. This example defaults to 16 threads. Override with `THREADS` and set `OUT` for a new output directory.
