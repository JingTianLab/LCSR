# Software validation for LCSR 1.0.0

Validation used a fresh Python 3.12.14 environment on Windows. Tests and command-line checks generated all inputs locally from deterministic synthetic fixtures. The raw-path checks used R 4.4.1, data.table 1.18.2.1, R.utils 2.13.0 and susieR 2.0.0 with `R_finite` enabled.

| Check | Result |
| --- | --- |
| Build and install wheel, invoke `lcsr`, validate Python dependencies | Passed |
| Repository tests | Six passed, including original projection agreement, conservation, RD, target-specific export, checksum verification and strict finite-LD preflight |
| Raw GWAS path with supplied LD and precomputed kernel | Passed. Both selected blocks were fine-mapped with `R_finite=633` for the synthetic fixture. Total signal mass was 128 and the maximum absolute conservation error was `5.69e-14`. |
| SGK and CPU GSS kernel construction | Passed on a 330-observation synthetic H5AD |
| End to end from synthetic GWAS and H5AD | Passed for both SGK and CPU GSS. Each used 20,000 matched-null draws and retained all 330 observations. Maximum absolute mass conservation error was `2.85e-14` for either backend. |
| Target-specific figure and tables | Passed. Full positive path mass agreed with the selected annotation's mass, and the command generated SVG, PDF, PNG and TSV outputs. |
| Output manifests | Recomputed SHA256 and byte counts for 51 outputs in each complete H5AD workflow |
| IQ launcher and reference template | Bash syntax passed. The reference template resolved all required inputs in a matching synthetic directory. |

The tests above used synthetic prebuilt signed matrices. The optional `--build-ld` run reached the LD manager and stopped at its symlink preflight on this Windows workstation. The supplied-LD workflow completed. Atlas-scale performance and exact reproduction of study results require the original authorized data and are outside these software checks.

[`CORE_SHA256.tsv`](CORE_SHA256.tsv) records the hashes of the packaged core scripts. The supplied `susie.R` already required finite-reference LD and was kept as supplied. The LD manager's symlink error message was generalized for portable paths. Scientific formulas, defaults and computation were preserved.
