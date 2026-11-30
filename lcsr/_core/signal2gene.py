#!/usr/bin/env python3

import argparse

import numpy as np
import pandas as pd


TOL = 1e-8


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--signals",
        required=True,
    )

    ap.add_argument(
        "--signal-mass",
        required=True,
    )

    ap.add_argument(
        "--snp-gene",
        required=True,
    )

    ap.add_argument(
        "--signal-gene-out",
        required=True,
    )

    ap.add_argument(
        "--gene-mass-out",
        required=True,
    )

    args = ap.parse_args()

    signals = pd.read_csv(
        args.signals,
        sep="\t",
        compression="infer",
        dtype={
            "locus": str,
            "signal_id": str,
            "SNP": str,
        },
    )

    mass = pd.read_csv(
        args.signal_mass,
        sep="\t",
        dtype={
            "locus": str,
            "signal_id": str,
        },
    )

    if len(signals) == 0:
        pd.DataFrame(
            columns=[
                "locus",
                "signal_id",
                "gene",
                "P_GENE_GIVEN_SIGNAL",
                "H_signal",
                "M_SIGNAL_GENE",
            ]
        ).to_csv(
            args.signal_gene_out,
            sep="\t",
            index=False,
            compression="infer",
        )

        pd.DataFrame(
            columns=[
                "gene",
                "TRAIT_GENE_MASS",
            ]
        ).to_csv(
            args.gene_mass_out,
            sep="\t",
            index=False,
            compression="infer",
        )

        print(
            "SIGNAL2GENE_GATE=PASS_NO_SIGNAL"
        )

        return

    signals[
        "P_SNP_GIVEN_SIGNAL"
    ] = pd.to_numeric(
        signals[
            "P_SNP_GIVEN_SIGNAL"
        ],
        errors="raise",
    )

    check = (
        signals
        .groupby(
            [
                "locus",
                "signal_id",
            ]
        )[
            "P_SNP_GIVEN_SIGNAL"
        ]
        .sum()
    )

    err = (
        check - 1.0
    ).abs()

    if (
        err.max()
        >
        TOL
    ):
        raise RuntimeError(
            "Signal alpha does not sum to 1."
        )

    required_snps = set(
        signals[
            "SNP"
        ]
    )

    graph_parts = []

    for chunk in pd.read_csv(
        args.snp_gene,
        sep="\t",
        compression="infer",
        chunksize=500000,
        dtype={
            "SNP": str,
            "gene": str,
        },
    ):
        z = chunk[
            chunk[
                "SNP"
            ].isin(
                required_snps
            )
        ].copy()

        if len(z):
            graph_parts.append(
                z[
                    [
                        "SNP",
                        "gene",
                        "P_GENE_GIVEN_SNP",
                    ]
                ]
            )

    if not graph_parts:
        raise RuntimeError(
            "No signal SNP exists in SNP->gene map."
        )

    graph = pd.concat(
        graph_parts,
        ignore_index=True,
    )

    missing = (
        required_snps
        -
        set(
            graph[
                "SNP"
            ]
        )
    )

    if missing:
        raise RuntimeError(
            f"{len(missing)} signal SNPs "
            "have no SNP->gene mapping."
        )

    x = signals.merge(
        graph,
        on="SNP",
        how="left",
        validate="many_to_many",
    )

    x[
        "P_PATH"
    ] = (
        x[
            "P_SNP_GIVEN_SIGNAL"
        ]
        *
        x[
            "P_GENE_GIVEN_SNP"
        ]
    )

    sg = (
        x
        .groupby(
            [
                "locus",
                "signal_id",
                "gene",
            ],
            as_index=False,
        )[
            "P_PATH"
        ]
        .sum()
        .rename(
            columns={
                "P_PATH":
                    "P_GENE_GIVEN_SIGNAL"
            }
        )
    )

    scheck = (
        sg
        .groupby(
            [
                "locus",
                "signal_id",
            ]
        )[
            "P_GENE_GIVEN_SIGNAL"
        ]
        .sum()
    )

    if (
        (
            scheck - 1.0
        )
        .abs()
        .max()
        >
        TOL
    ):
        raise RuntimeError(
            "Signal->gene probability "
            "does not conserve mass."
        )

    sg = sg.merge(
        mass[
            [
                "locus",
                "signal_id",
                "H_signal",
            ]
        ],
        on=[
            "locus",
            "signal_id",
        ],
        how="left",
        validate="many_to_one",
    )

    sg[
        "M_SIGNAL_GENE"
    ] = (
        sg[
            "H_signal"
        ]
        *
        sg[
            "P_GENE_GIVEN_SIGNAL"
        ]
    )

    sg.to_csv(
        args.signal_gene_out,
        sep="\t",
        index=False,
        compression="infer",
    )

    gm = (
        sg
        .groupby(
            "gene",
            as_index=False,
        )[
            "M_SIGNAL_GENE"
        ]
        .sum()
        .rename(
            columns={
                "M_SIGNAL_GENE":
                    "TRAIT_GENE_MASS"
            }
        )
    )

    gm.to_csv(
        args.gene_mass_out,
        sep="\t",
        index=False,
        compression="infer",
    )

    H = float(
        mass[
            "H_signal"
        ].sum()
    )

    G = float(
        gm[
            "TRAIT_GENE_MASS"
        ].sum()
    )

    if abs(
        H - G
    ) > 1e-6:
        raise RuntimeError(
            "Trait genetic mass not conserved."
        )

    print("=" * 80)
    print("LCSR SIGNAL -> GENE")
    print("=" * 80)
    print(
        "Signals =",
        len(mass),
    )
    print(
        "Genes =",
        len(gm),
    )
    print(
        "Total H =",
        H,
    )
    print(
        "Total gene mass =",
        G,
    )
    print(
        "Mass error =",
        abs(H - G),
    )
    print("SIGNAL2GENE_GATE=PASS")


if __name__ == "__main__":
    main()
