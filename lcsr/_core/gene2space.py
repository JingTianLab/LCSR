#!/usr/bin/env python3

import argparse

import numpy as np
import pandas as pd


TOL = 1e-8


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--gene-mass",
        required=True,
    )

    ap.add_argument(
        "--snp-gene",
        required=True,
    )

    ap.add_argument(
        "--gss",
        required=True,
        help="long table: gene spot GSS",
    )

    ap.add_argument(
        "--spot-annotation",
        required=True,
        help="spot annotation",
    )

    ap.add_argument(
        "--space-out",
        required=True,
    )

    ap.add_argument(
        "--snp-annotation-out",
        required=True,
    )

    args = ap.parse_args()

    spot = pd.read_csv(
        args.spot_annotation,
        sep="\t",
        dtype={
            "spot": str,
            "annotation": str,
        },
    )

    required = {
        "spot",
        "annotation",
    }

    if not required.issubset(
        spot.columns
    ):
        raise RuntimeError(
            "spot annotation requires: "
            "spot annotation"
        )

    spot = spot.drop_duplicates(
        "spot"
    )

    spot_to_ann = dict(
        zip(
            spot[
                "spot"
            ],
            spot[
                "annotation"
            ],
        )
    )

    ann_counts = (
        spot[
            "annotation"
        ]
        .value_counts()
        .sort_index()
    )

    annotations = list(
        ann_counts.index
    )

    total_spots = int(
        ann_counts.sum()
    )

    background = (
        ann_counts
        /
        total_spots
    ).to_dict()

    # --------------------------------------------------------
    # GSS -> gene x annotation raw totals
    # --------------------------------------------------------

    gene_ann_raw = {}

    gene_total = {}

    for chunk in pd.read_csv(
        args.gss,
        sep="\t",
        compression="infer",
        chunksize=500000,
        dtype={
            "gene": str,
            "spot": str,
        },
    ):
        required_gss = {
            "gene",
            "spot",
            "GSS",
        }

        if not required_gss.issubset(
            chunk.columns
        ):
            raise RuntimeError(
                "GSS requires: gene spot GSS"
            )

        chunk["GSS"] = pd.to_numeric(
            chunk["GSS"],
            errors="coerce",
        ).fillna(0.0)

        chunk = chunk[
            chunk["GSS"] >= 0
        ]

        chunk[
            "annotation"
        ] = chunk[
            "spot"
        ].map(
            spot_to_ann
        )

        chunk = chunk[
            chunk[
                "annotation"
            ].notna()
        ]

        gtot = (
            chunk
            .groupby(
                "gene"
            )[
                "GSS"
            ]
            .sum()
        )

        for gene, value in gtot.items():
            gene_total[
                gene
            ] = (
                gene_total.get(
                    gene,
                    0.0,
                )
                +
                float(value)
            )

        ga = (
            chunk
            .groupby(
                [
                    "gene",
                    "annotation",
                ]
            )[
                "GSS"
            ]
            .sum()
        )

        for (
            gene,
            ann
        ), value in ga.items():

            key = (
                gene,
                ann,
            )

            gene_ann_raw[
                key
            ] = (
                gene_ann_raw.get(
                    key,
                    0.0,
                )
                +
                float(value)
            )

    all_genes = set(
        gene_total
    )

    gm = pd.read_csv(
        args.gene_mass,
        sep="\t",
        compression="infer",
        dtype={
            "gene": str,
        },
    )

    snp_gene_genes = set()

    for chunk in pd.read_csv(
        args.snp_gene,
        sep="\t",
        compression="infer",
        usecols=[
            "gene",
        ],
        dtype={
            "gene": str,
        },
        chunksize=500000,
    ):
        snp_gene_genes.update(
            chunk[
                "gene"
            ].tolist()
        )

    genes_needed = (
        set(
            gm[
                "gene"
            ]
        )
        |
        snp_gene_genes
    )

    # --------------------------------------------------------
    # Build P(annotation | gene)
    # --------------------------------------------------------

    ga_rows = []

    for gene in sorted(
        genes_needed
    ):
        total = gene_total.get(
            gene,
            0.0,
        )

        if total > 0:
            probs = {}

            for ann in annotations:
                probs[
                    ann
                ] = (
                    gene_ann_raw.get(
                        (
                            gene,
                            ann,
                        ),
                        0.0,
                    )
                    /
                    total
                )

        else:
            probs = {
                ann:
                    float(
                        background[
                            ann
                        ]
                    )
                for ann in annotations
            }

        s = sum(
            probs.values()
        )

        if abs(
            s - 1.0
        ) > TOL:
            raise RuntimeError(
                f"Gene spatial probability "
                f"failure: {gene}"
            )

        for ann in annotations:
            ga_rows.append({
                "gene":
                    gene,

                "annotation":
                    ann,

                "P_ANNOTATION_GIVEN_GENE":
                    probs[
                        ann
                    ],

                "ZERO_GSS":
                    int(
                        total <= 0
                    ),
            })

    ga = pd.DataFrame(
        ga_rows
    )

    # --------------------------------------------------------
    # Observed trait gene mass -> space
    # --------------------------------------------------------

    obs = gm.merge(
        ga,
        on="gene",
        how="left",
        validate="one_to_many",
    )

    obs[
        "M_ANNOTATION"
    ] = (
        obs[
            "TRAIT_GENE_MASS"
        ]
        *
        obs[
            "P_ANNOTATION_GIVEN_GENE"
        ]
    )

    space = (
        obs
        .groupby(
            "annotation",
            as_index=False,
        )[
            "M_ANNOTATION"
        ]
        .sum()
    )

    H = float(
        gm[
            "TRAIT_GENE_MASS"
        ].sum()
    )

    if H > 0:
        space[
            "MASS_FRACTION"
        ] = (
            space[
                "M_ANNOTATION"
            ]
            /
            H
        )
    else:
        space[
            "MASS_FRACTION"
        ] = 0.0

    space.to_csv(
        args.space_out,
        sep="\t",
        index=False,
    )

    # --------------------------------------------------------
    # SNP -> annotation profile
    #
    # Needed only for THIS trait's matched null.
    # --------------------------------------------------------

    first = True

    for chunk in pd.read_csv(
        args.snp_gene,
        sep="\t",
        compression="infer",
        chunksize=250000,
        dtype={
            "SNP": str,
            "gene": str,
        },
    ):
        x = chunk[
            [
                "SNP",
                "LD_BLOCK",
                "gene",
                "P_GENE_GIVEN_SNP",
            ]
        ].merge(
            ga[
                [
                    "gene",
                    "annotation",
                    "P_ANNOTATION_GIVEN_GENE",
                ]
            ],
            on="gene",
            how="left",
            validate="many_to_many",
        )

        x[
            "P_PATH"
        ] = (
            x[
                "P_GENE_GIVEN_SNP"
            ]
            *
            x[
                "P_ANNOTATION_GIVEN_GENE"
            ]
        )

        sa = (
            x
            .groupby(
                [
                    "LD_BLOCK",
                    "SNP",
                    "annotation",
                ],
                as_index=False,
            )[
                "P_PATH"
            ]
            .sum()
            .rename(
                columns={
                    "P_PATH":
                        "P_ANNOTATION_GIVEN_SNP"
                }
            )
        )

        sa.to_csv(
            args.snp_annotation_out,
            sep="\t",
            index=False,
            compression="gzip",
            mode="w" if first else "a",
            header=first,
        )

        first = False

    print("=" * 80)
    print("LCSR GENE -> SPACE")
    print("=" * 80)
    print(
        "Annotations =",
        len(
            annotations
        ),
    )
    print(
        "Total gene mass =",
        H,
    )
    print(
        "Total spatial mass =",
        float(
            space[
                "M_ANNOTATION"
            ].sum()
        ),
    )
    print("GENE2SPACE_GATE=PASS")


if __name__ == "__main__":
    main()
