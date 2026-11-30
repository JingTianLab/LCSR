# Advanced commands

## Route tracing

`lcsr trace --run results/IQ --annotation Brain --out results/IQ_brain` selects all routes to Brain. `--locus`, `--signal` and `--gene` may be combined. Use IDs from `evidence/signals.tsv.gz`; signal IDs alone may match more than one locus. `--top-paths 30` limits the Sankey display, **not** the TSV. `routing_paths.tsv.gz` contains the conditional SNP/gene/annotation probabilities and `M_SIGNAL_SNP`, `M_SNP_GENE`, `M_SNP_GENE_ANNOTATION`, `Path_share_of_signal`, `Path_share_of_trait`. `trace_summary.tsv` reports complete selected mass and displayed mass. Top-route Sankey mass is not a claim that the shown subset accounts for all routes. `--spatial-map` works with locus, signal or gene filters without an annotation filter, and emits selected-evidence RD relative to the selected mass's uniform baseline. It uses the same gene profile and uniform fallback. No extra significance test is performed. Select a reasonably narrow set of signals/genes for very large graphs; route tables can be large.

## 3D ordered-section reconstruction

Supply a headered tab-separated manifest `sections.tsv`:

```text
section\tposition\trun_dir
S1\t1\tresults/section1
S2\t2\tresults/section2
S3\t3\tresults/section3
```

(The notation `\t` means a literal tab.) Each row is one distinct completed run with the same trait, backend and genetic signals/gene masses. Paths are relative to the manifest. Run one animal/atlas series at a time. Positions encode ordered section indices and gaps, not physical distances. `lcsr stack --manifest sections.tsv --out results/3d` uses the original KNN local relative enrichment implementation (default 128 neighbors, median distance bandwidth, relative section gap 0.75, 1/99% section-coordinate centering and 95% common scale). Each section's evidence is normalized separately. The static and interactive displays use a symmetric log2 local-RD color scale clipped at the 99th percentile of absolute scores for display only. The score table retains full values. The interactive HTML supports rotation, zoom, hover and annotation display. `stack_audit.json` reports cross-section neighbor coverage. This is a visualization, not anatomical registration, additional spot inference or a global mass partition. Fewer than three sections naturally triggers the original cross-section coverage warning.

## Multi-trait heatmap

Supply `traits.tsv` with `trait` and `run_dir` columns, unique trait labels, and the same backend for all runs. Use comparable annotation systems. `lcsr compare --manifest traits.tsv --out results/comparison` creates `associations.tsv` and `multi_trait_heatmap.{png,pdf,svg}`. Colors encode log2(O/E); black dots indicate Q<0.05 in the original run. Untested, zero/undefined O/E, and no-signal cells are gray. No cross-trait FDR correction or pooled inference is performed.
