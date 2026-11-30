# Parameters and run records

Run `lcsr run --help`, `lcsr from-finemap --help` or `lcsr kernel --help` for CLI options. The reference YAML gives the genome build, ancestry, reference sample count and input paths. Include the panel release or identifier as metadata in the YAML when available. LCSR resolves paths relative to the YAML file.

| Stage | Setting | Default |
| --- | --- | --- |
| SuSiE-RSS | `--gws-p`, `--susie-l`, `--coverage`, `--min-abs-corr`, `--susie-max-iter` | `5e-8`, `10`, `0.95`, `0.5`, `1000` |
| LD | `--build-ld` | Use supplied matrices. `n_ref` must be the actual sample count. |
| Spatial input | `--kernel`, `--data-layer`, `--device` | `SGK`, `count`, `auto` |
| Matched null | `--iterations`, `--match-k`, `--seed` | `20000`, `50`, `20260928` |
| Execution | `--threads` | `8` |
| Figures | `--point-size`, `--dpi`, `--top-genes`, `--no-figures` | `2`, `300`, `10`, figures enabled |

`--spatial-options path/to/options.yaml` passes overrides to the existing spatial backend when training from H5AD. [The SGK template](../config/sgk.example.yaml) lists available options and defaults. The GSS options `pearson_residuals`, `no_expression_fraction`, `write_feather`, `hash_input` and `keep_temp` default to `false`. GSS training uses seed 2024 and the frozen gsMap settings in `lcsr/_core/gss.py`. Precomputed profile runs record the input hash and their selected backend. Record training parameters from the separate `lcsr kernel` run alongside the profile file.

The frozen SNP-to-gene model uses a ±500,000 bp TSS window, a 100,000 bp distance scale, and coefficients 0.388357 for distance and 0.990961 for `ABC_CORE`. Supply the TSS and calibrated feature files through the reference YAML. The core defines these fixed model constants. `from-finemap` records input artifact checksums. Keep the originating fine-mapping run metadata to identify the settings used to generate external artifacts.

`run_config.yaml` records versions, arguments, core and input checksums, run status and measured evidence masses. Each stage log records the executed command. Raw runs record the input signed-LD file manifest in `evidence/`, with the selected set recorded separately if an LD rescue view was built. `output_sha256.tsv` covers emitted files except itself, symlink aliases and the LD manager working cache. Preserve the cache and external inputs if you need to reproduce a rescue run. Failed runs preserve stage logs and a diagnostic `run_config.yaml` after output initialization.
