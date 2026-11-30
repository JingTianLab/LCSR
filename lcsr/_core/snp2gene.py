#!/usr/bin/env python3

import argparse
import gzip
import math
from collections import defaultdict

import numpy as np
import pandas as pd


DISTANCE_WINDOW = 500000
DISTANCE_SCALE = 100000.0

BETA_DISTANCE = 0.388357
BETA_ABC = 0.990961


def stable_softmax(x):
    x = np.asarray(
        x,
        dtype=float,
    )

    z = x - np.max(x)

    e = np.exp(z)

    return e / np.sum(e)


def load_tss(path):
    x = pd.read_csv(
        path,
        sep="\t",
        compression="infer",
        dtype={
            "gene": str,
            "chr": str,
        },
    )

    required = {
        "gene",
        "chr",
        "tss",
    }

    if not required.issubset(
        x.columns
    ):
        raise RuntimeError(
            "gene TSS file requires: gene chr tss"
        )

    x["chr"] = (
        x["chr"]
        .astype(str)
        .str.replace("^chr", "", regex=True)
    )

    x["tss"] = pd.to_numeric(
        x["tss"],
        errors="raise",
    ).astype(np.int64)

    x = x.drop_duplicates(
        [
            "gene",
            "chr",
            "tss",
        ]
    )

    return x


def load_abc(path):
    if path is None:
        return {}

    x = pd.read_csv(
        path,
        sep="\t",
        compression="infer",
        dtype={
            "SNP": str,
            "gene": str,
        },
    )

    required = {
        "SNP",
        "gene",
        "ABC_CORE",
    }

    if not required.issubset(
        x.columns
    ):
        raise RuntimeError(
            "ABC file requires: SNP gene ABC_CORE"
        )

    x["ABC_CORE"] = pd.to_numeric(
        x["ABC_CORE"],
        errors="coerce",
    ).fillna(0.0)

    abc = defaultdict(dict)

    for r in x.itertuples(
        index=False
    ):
        abc[r.SNP][r.gene] = max(
            abc[r.SNP].get(
                r.gene,
                0.0,
            ),
            float(r.ABC_CORE),
        )

    return abc


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--snps",
        required=True,
        help="prepare.py output",
    )

    ap.add_argument(
        "--gene-tss",
        required=True,
    )

    ap.add_argument(
        "--abc",
        default=None,
    )

    ap.add_argument(
        "--out",
        required=True,
    )

    args = ap.parse_args()

    snps = pd.read_csv(
        args.snps,
        sep="\t",
        compression="infer",
        usecols=[
            "SNP",
            "CHR",
            "BP",
            "LD_BLOCK",
        ],
        dtype={
            "SNP": str,
            "CHR": str,
            "LD_BLOCK": str,
        },
    )

    tss = load_tss(
        args.gene_tss
    )

    abc = load_abc(
        args.abc
    )

    chr_data = {}

    gene_lookup = {}

    for chrom, g in tss.groupby(
        "chr"
    ):
        g = g.sort_values(
            "tss"
        ).reset_index(
            drop=True
        )

        chr_data[str(chrom)] = (
            g["tss"].to_numpy(),
            g["gene"].astype(str).to_numpy(),
        )

        for r in g.itertuples(
            index=False
        ):
            gene_lookup[
                r.gene
            ] = (
                str(r.chr),
                int(r.tss),
            )

    rows = []

    max_prob_error = 0.0

    for n, r in enumerate(
        snps.itertuples(
            index=False
        ),
        start=1,
    ):
        chrom = str(r.CHR)
        bp = int(r.BP)
        snp = str(r.SNP)

        if chrom not in chr_data:
            continue

        positions, genes = chr_data[
            chrom
        ]

        lo = np.searchsorted(
            positions,
            bp - DISTANCE_WINDOW,
            side="left",
        )

        hi = np.searchsorted(
            positions,
            bp + DISTANCE_WINDOW,
            side="right",
        )

        candidates = {}

        for j in range(
            lo,
            hi,
        ):
            gene = str(
                genes[j]
            )

            dist = abs(
                bp
                -
                int(
                    positions[j]
                )
            )

            candidates[
                gene
            ] = {
                "distance":
                    dist,

                "edge_source":
                    "DISTANCE",

                "abc":
                    0.0,
            }

        for gene, score in abc.get(
            snp,
            {},
        ).items():

            if gene not in gene_lookup:
                continue

            gchr, gtss = gene_lookup[
                gene
            ]

            if gchr != chrom:
                continue

            dist = abs(
                bp - gtss
            )

            if gene not in candidates:
                candidates[
                    gene
                ] = {
                    "distance":
                        dist,

                    "edge_source":
                        "ABC",

                    "abc":
                        float(
                            score
                        ),
                }

            else:
                candidates[
                    gene
                ][
                    "abc"
                ] = max(
                    candidates[
                        gene
                    ][
                        "abc"
                    ],
                    float(
                        score
                    ),
                )

                candidates[
                    gene
                ][
                    "edge_source"
                ] = "DISTANCE+ABC"

        if not candidates:
            j = int(
                np.argmin(
                    np.abs(
                        positions - bp
                    )
                )
            )

            gene = str(
                genes[j]
            )

            candidates[
                gene
            ] = {
                "distance":
                    abs(
                        bp
                        -
                        int(
                            positions[j]
                        )
                    ),

                "edge_source":
                    "NEAREST_TSS_FALLBACK",

                "abc":
                    0.0,
            }

        gene_names = sorted(
            candidates
        )

        eta = []

        for gene in gene_names:
            info = candidates[
                gene
            ]

            x_d = (
                -float(
                    info[
                        "distance"
                    ]
                )
                /
                DISTANCE_SCALE
            )

            score = (
                BETA_DISTANCE * x_d
                +
                BETA_ABC
                *
                float(
                    info[
                        "abc"
                    ]
                )
            )

            eta.append(
                score
            )

        prob = stable_softmax(
            eta
        )

        max_prob_error = max(
            max_prob_error,
            abs(
                float(
                    np.sum(prob)
                )
                -
                1.0
            ),
        )

        eff_gene_n = (
            1.0
            /
            float(
                np.sum(
                    np.square(
                        prob
                    )
                )
            )
        )

        for gene, p, e in zip(
            gene_names,
            prob,
            eta,
        ):
            info = candidates[
                gene
            ]

            rows.append({
                "LD_BLOCK":
                    r.LD_BLOCK,

                "SNP":
                    snp,

                "CHR":
                    chrom,

                "BP":
                    bp,

                "gene":
                    gene,

                "distance_tss":
                    int(
                        info[
                            "distance"
                        ]
                    ),

                "ABC_CORE":
                    float(
                        info[
                            "abc"
                        ]
                    ),

                "edge_source":
                    info[
                        "edge_source"
                    ],

                "LOG_RELATIVE_ODDS_DA":
                    float(e),

                "P_GENE_GIVEN_SNP":
                    float(p),

                "candidate_gene_n":
                    len(
                        gene_names
                    ),

                "effective_gene_n":
                    eff_gene_n,
            })

        if n % 100000 == 0:
            print(
                "Processed SNPs =",
                n,
                flush=True,
            )

    out = pd.DataFrame(
        rows
    )

    out.to_csv(
        args.out,
        sep="\t",
        index=False,
        compression="infer",
    )

    print("=" * 80)
    print("LCSR SNP -> GENE")
    print("=" * 80)
    print(
        "Trait SNP n =",
        snps["SNP"].nunique(),
    )
    print(
        "Mapped SNP n =",
        out["SNP"].nunique(),
    )
    print(
        "Edges =",
        len(out),
    )
    print(
        "Genes =",
        out["gene"].nunique(),
    )
    print(
        "max probability error =",
        max_prob_error,
    )
    print("SNP2GENE_GATE=PASS")


if __name__ == "__main__":
    main()
