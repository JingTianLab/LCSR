#!/usr/bin/env python3

import argparse

import numpy as np
import pandas as pd


def bh(p):
    p = np.asarray(
        p,
        dtype=float,
    )

    n = len(p)

    order = np.argsort(
        p,
        kind="stable",
    )

    ranked = p[
        order
    ]

    q = (
        ranked
        *
        n
        /
        np.arange(
            1,
            n + 1,
        )
    )

    q = np.minimum.accumulate(
        q[::-1]
    )[::-1]

    q = np.minimum(
        q,
        1.0,
    )

    out = np.empty(
        n,
        dtype=float,
    )

    out[
        order
    ] = q

    return out


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--space",
        required=True,
    )

    ap.add_argument(
        "--null",
        required=True,
    )

    ap.add_argument(
        "--out",
        required=True,
    )

    args = ap.parse_args()

    obs = pd.read_csv(
        args.space,
        sep="\t",
    )

    if len(obs) == 0:
        obs.to_csv(
            args.out,
            sep="\t",
            index=False,
        )

        print(
            "INFER_GATE=PASS_NO_SIGNAL"
        )

        return

    null = pd.read_csv(
        args.null,
        sep="\t",
        compression="infer",
    )

    if (
        "iteration"
        in
        null.columns
    ):
        null = null.drop(
            columns=[
                "iteration"
            ]
        )

    rows = []

    R = len(
        null
    )

    for r in obs.itertuples(
        index=False
    ):
        ann = str(
            r.annotation
        )

        value = float(
            r.M_ANNOTATION
        )

        if ann not in null.columns:
            raise RuntimeError(
                f"Annotation missing from null: {ann}"
            )

        nv = null[
            ann
        ].to_numpy(
            dtype=float
        )

        exceed = int(
            np.sum(
                nv >= value
            )
        )

        p = (
            exceed + 1
        ) / (
            R + 1
        )

        expected = float(
            np.mean(
                nv
            )
        )

        oe = (
            value / expected
            if expected > 0
            else np.nan
        )

        rows.append({
            "annotation":
                ann,

            "observed_mass":
                value,

            "null_mean":
                expected,

            "O_E":
                oe,

            "P_LCSR_empirical":
                p,
        })

    out = pd.DataFrame(
        rows
    )

    out[
        "Q_LCSR_BH"
    ] = bh(
        out[
            "P_LCSR_empirical"
        ].to_numpy()
    )

    out[
        "significant_FDR05"
    ] = (
        out[
            "Q_LCSR_BH"
        ]
        <
        0.05
    )

    out = out.sort_values(
        [
            "P_LCSR_empirical",
            "annotation",
        ]
    )

    out.to_csv(
        args.out,
        sep="\t",
        index=False,
    )

    print("=" * 80)
    print("LCSR INFERENCE")
    print("=" * 80)
    print(
        "Annotations =",
        len(out),
    )
    print(
        "Null iterations =",
        R,
    )
    print(
        "Significant FDR<0.05 =",
        int(
            out[
                "significant_FDR05"
            ].sum()
        ),
    )
    print("INFER_GATE=PASS")


if __name__ == "__main__":
    main()
