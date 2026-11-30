#!/usr/bin/env python3

import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd


def comp(a):
    table = str.maketrans(
        "ACGT",
        "TGCA",
    )
    return str(a).translate(table)


def load_bim(path):
    x = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=[
            "CHR",
            "SNP",
            "CM",
            "BP",
            "REF_A1",
            "REF_A2",
        ],
        dtype={
            "CHR": str,
            "SNP": str,
            "REF_A1": str,
            "REF_A2": str,
        },
    )

    x["CHR"] = (
        x["CHR"]
        .str.replace("^chr", "", regex=True)
    )

    x["REF_A1"] = x["REF_A1"].str.upper()
    x["REF_A2"] = x["REF_A2"].str.upper()

    if x["SNP"].duplicated().any():
        raise RuntimeError(
            "Reference BIM contains duplicate SNP IDs."
        )

    return x


def load_blocks(path):
    x = pd.read_csv(
        path,
        sep="\t",
        comment="#",
    )

    if x.shape[1] < 4:
        x = pd.read_csv(
            path,
            sep=r"\s+",
            comment="#",
            header=None,
        )

    if {
        "chr",
        "start",
        "end",
        "block_id",
    }.issubset(x.columns):

        out = x[
            [
                "chr",
                "start",
                "end",
                "block_id",
            ]
        ].copy()

    elif {
        "CHR",
        "START",
        "END",
        "BLOCK",
    }.issubset(x.columns):

        out = x[
            [
                "CHR",
                "START",
                "END",
                "BLOCK",
            ]
        ].copy()

        out.columns = [
            "chr",
            "start",
            "end",
            "block_id",
        ]

    else:
        out = x.iloc[:, :4].copy()
        out.columns = [
            "chr",
            "start",
            "end",
            "block_id",
        ]

    out["chr"] = (
        out["chr"]
        .astype(str)
        .str.replace("^chr", "", regex=True)
    )

    out["start"] = pd.to_numeric(
        out["start"],
        errors="raise",
    ).astype(np.int64)

    out["end"] = pd.to_numeric(
        out["end"],
        errors="raise",
    ).astype(np.int64)

    out["block_id"] = out["block_id"].astype(str)

    return out


def assign_blocks(df, blocks):
    output = []

    for chrom, g in df.groupby(
        "CHR",
        sort=False,
    ):
        b = blocks[
            blocks["chr"] == str(chrom)
        ].copy()

        if b.empty:
            continue

        b = b.sort_values("start")

        starts = b["start"].to_numpy()
        ends = b["end"].to_numpy()
        ids = b["block_id"].to_numpy()

        bp = g["BP"].to_numpy()

        idx = np.searchsorted(
            starts,
            bp - 1,
            side="right",
        ) - 1

        good = idx >= 0

        good_idx = np.where(good)[0]

        keep = np.zeros(
            len(g),
            dtype=bool,
        )

        block = np.empty(
            len(g),
            dtype=object,
        )

        for j in good_idx:
            k = idx[j]

            # BED = [start, end)
            # BIM BP = 1-based.
            if (
                bp[j] > starts[k]
                and
                bp[j] <= ends[k]
            ):
                keep[j] = True
                block[j] = ids[k]

        z = g.loc[
            keep
        ].copy()

        z["LD_BLOCK"] = block[
            keep
        ]

        output.append(z)

    if not output:
        raise RuntimeError(
            "No SNPs could be assigned to LD blocks."
        )

    return pd.concat(
        output,
        ignore_index=True,
    )


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--gwas",
        required=True,
    )

    ap.add_argument(
        "--bim",
        required=True,
    )

    ap.add_argument(
        "--blocks",
        required=True,
    )

    ap.add_argument(
        "--out",
        required=True,
    )

    args = ap.parse_args()

    gwas = pd.read_csv(
        args.gwas,
        sep="\t",
        compression="infer",
        dtype={
            "SNP": str,
            "A1": str,
            "A2": str,
        },
    )

    required = [
        "SNP",
        "A1",
        "A2",
        "Z",
        "N",
    ]

    if list(gwas.columns) != required:
        raise RuntimeError(
            "GWAS must contain exactly: "
            "SNP A1 A2 Z N"
        )

    gwas["A1"] = gwas["A1"].str.upper()
    gwas["A2"] = gwas["A2"].str.upper()

    gwas["Z"] = pd.to_numeric(
        gwas["Z"],
        errors="coerce",
    )

    gwas["N"] = pd.to_numeric(
        gwas["N"],
        errors="coerce",
    )

    gwas = gwas[
        np.isfinite(gwas["Z"])
        &
        np.isfinite(gwas["N"])
        &
        (gwas["N"] > 0)
    ].copy()

    gwas = gwas.drop_duplicates(
        "SNP",
        keep=False,
    )

    bim = load_bim(
        args.bim
    )

    x = gwas.merge(
        bim[
            [
                "CHR",
                "SNP",
                "BP",
                "REF_A1",
                "REF_A2",
            ]
        ],
        on="SNP",
        how="inner",
        validate="one_to_one",
    )

    z_aligned = []
    status = []

    for r in x.itertuples(
        index=False
    ):
        a1 = r.A1
        a2 = r.A2

        r1 = r.REF_A1
        r2 = r.REF_A2

        z = float(r.Z)

        pal = {
            a1,
            a2,
        } in [
            {"A", "T"},
            {"C", "G"},
        ]

        if (
            a1 == r1
            and
            a2 == r2
        ):
            z_aligned.append(z)
            status.append("DIRECT")

        elif (
            a1 == r2
            and
            a2 == r1
        ):
            z_aligned.append(-z)
            status.append("SWAP")

        elif not pal and (
            comp(a1) == r1
            and
            comp(a2) == r2
        ):
            z_aligned.append(z)
            status.append("STRAND")

        elif not pal and (
            comp(a1) == r2
            and
            comp(a2) == r1
        ):
            z_aligned.append(-z)
            status.append("STRAND_SWAP")

        else:
            z_aligned.append(np.nan)
            status.append("ALLELE_MISMATCH")

    x["Z_REF"] = z_aligned
    x["ALIGN_STATUS"] = status

    x = x[
        np.isfinite(
            x["Z_REF"]
        )
    ].copy()

    blocks = load_blocks(
        args.blocks
    )

    x = assign_blocks(
        x,
        blocks,
    )

    out = x[
        [
            "SNP",
            "CHR",
            "BP",
            "REF_A1",
            "REF_A2",
            "Z_REF",
            "N",
            "LD_BLOCK",
            "ALIGN_STATUS",
        ]
    ].copy()

    out = out.rename(
        columns={
            "REF_A1": "A1",
            "REF_A2": "A2",
            "Z_REF": "Z",
        }
    )

    out.to_csv(
        args.out,
        sep="\t",
        index=False,
        compression="infer",
    )

    print("=" * 80)
    print("LCSR PREPARE")
    print("=" * 80)
    print("Input GWAS rows =", len(gwas))
    print("Reference-aligned rows =", len(x))
    print(
        "LD blocks =",
        out["LD_BLOCK"].nunique(),
    )
    print(
        "max |Z| =",
        float(
            out["Z"].abs().max()
        ),
    )
    print("OUTPUT =", args.out)
    print("PREPARE_GATE=PASS")


if __name__ == "__main__":
    main()
