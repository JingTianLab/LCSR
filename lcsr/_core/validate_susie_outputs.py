#!/usr/bin/env python3

import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd


TOL = 1e-8


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--dir",
        required=True,
    )

    args = ap.parse_args()

    root = Path(
        args.dir
    )

    failed_file = (
        root
        /
        "susie_failed.tsv"
    )

    mass_file = (
        root
        /
        "signal_mass.tsv"
    )

    signal_file = (
        root
        /
        "signals.tsv.gz"
    )


    print("=" * 80)
    print("FORMAL SUSIE OUTPUT VALIDATION")
    print("=" * 80)

    print(
        "DIR =",
        root,
    )


    for f in [
        failed_file,
        mass_file,
        signal_file,
    ]:

        if not f.exists():
            raise RuntimeError(
                f"Missing SuSiE output: {f}"
            )

        if f.stat().st_size <= 0:
            raise RuntimeError(
                f"Empty SuSiE output: {f}"
            )


    # --------------------------------------------------------
    # 1. Selected-block failures
    # --------------------------------------------------------

    failed = pd.read_csv(
        failed_file,
        sep="\t",
        dtype=str,
    )


    required_failed = {
        "LD_BLOCK",
        "reason",
    }


    if not required_failed.issubset(
        failed.columns
    ):
        raise RuntimeError(
            "Malformed susie_failed.tsv: "
            f"{list(failed.columns)}"
        )


    if len(
        failed
    ) != 0:

        print()
        print(
            failed.to_string(
                index=False
            )
        )

        raise RuntimeError(
            f"SuSiE selected-block failure n="
            f"{len(failed)}"
        )


    # --------------------------------------------------------
    # 2. signal_mass.tsv
    # --------------------------------------------------------

    mass = pd.read_csv(
        mass_file,
        sep="\t",
        dtype={
            "locus": str,
            "signal_id": str,
        },
    )


    required_mass = {
        "locus",
        "signal_id",
        "susie_component",
        "anchor_SNP",
        "anchor_Z",
        "H_signal",
        "median_N",
        "susie_converged",
    }


    if not required_mass.issubset(
        mass.columns
    ):
        raise RuntimeError(
            "Malformed signal_mass.tsv: "
            f"{list(mass.columns)}"
        )


    if len(
        mass
    ):

        if mass.duplicated(
            [
                "locus",
                "signal_id",
            ]
        ).any():

            raise RuntimeError(
                "Duplicate signal key in "
                "signal_mass.tsv."
            )


        h = pd.to_numeric(
            mass[
                "H_signal"
            ],
            errors="raise",
        ).to_numpy(
            dtype=float
        )


        if (
            not np.all(
                np.isfinite(
                    h
                )
            )
            or
            np.any(
                h <= 0
            )
        ):

            raise RuntimeError(
                "Invalid H_signal."
            )


        conv = (
            mass[
                "susie_converged"
            ]
            .astype(str)
            .str.upper()
        )


        bad_conv = ~conv.isin(
            [
                "TRUE",
                "T",
                "1",
            ]
        )


        if bad_conv.any():

            bad = mass.loc[
                bad_conv,
                [
                    "locus",
                    "signal_id",
                    "susie_converged",
                ],
            ]

            print(
                bad.to_string(
                    index=False
                )
            )

            raise RuntimeError(
                "One or more accepted signals "
                "did not converge."
            )


    # --------------------------------------------------------
    # 3. Full gzip stream validation
    #
    # Reading to EOF is intentional. A truncated gzip can have
    # a valid header and several readable rows but lacks the
    # end-of-stream marker.
    # --------------------------------------------------------

    byte_n = 0

    with gzip.open(
        signal_file,
        "rb",
    ) as fh:

        while True:

            buf = fh.read(
                1024 * 1024
            )

            if not buf:
                break

            byte_n += len(
                buf
            )


    # --------------------------------------------------------
    # 4. Parse full signal table
    # --------------------------------------------------------

    signals = pd.read_csv(
        signal_file,
        sep="\t",
        compression="gzip",
        dtype={
            "locus": str,
            "signal_id": str,
            "SNP": str,
        },
    )


    required_signal = {
        "locus",
        "signal_id",
        "SNP",
        "P_SNP_GIVEN_SIGNAL",
        "in_CS95",
    }


    if not required_signal.issubset(
        signals.columns
    ):

        raise RuntimeError(
            "Malformed signals.tsv.gz: "
            f"{list(signals.columns)}"
        )


    # --------------------------------------------------------
    # 5. Zero-signal case
    # --------------------------------------------------------

    if len(
        mass
    ) == 0:

        if len(
            signals
        ) != 0:

            raise RuntimeError(
                "signal_mass has zero signals "
                "but signals.tsv.gz is not empty."
            )


        print(
            "SUSIE_FAILED_BLOCK_N=0"
        )

        print(
            "INDEPENDENT_SIGNAL_N=0"
        )

        print(
            "SIGNAL_ROW_N=0"
        )

        print(
            "SIGNALS_GZIP_UNCOMPRESSED_BYTE_N=",
            byte_n,
            sep="",
        )

        print(
            "SIGNALS_GZIP_GATE=PASS"
        )

        print(
            "FORMAL_SUSIE_GATE=PASS_NO_SIGNAL"
        )

        return


    # --------------------------------------------------------
    # 6. Positive-signal conservation
    # --------------------------------------------------------

    if len(
        signals
    ) == 0:

        raise RuntimeError(
            "signal_mass contains signals "
            "but signals.tsv.gz is empty."
        )


    p = pd.to_numeric(
        signals[
            "P_SNP_GIVEN_SIGNAL"
        ],
        errors="raise",
    )


    if (
        not np.all(
            np.isfinite(
                p.to_numpy(
                    dtype=float
                )
            )
        )
        or
        (
            p
            <
            0
        ).any()
    ):

        raise RuntimeError(
            "Invalid P_SNP_GIVEN_SIGNAL."
        )


    signals[
        "P_SNP_GIVEN_SIGNAL"
    ] = p


    sums = (
        signals
        .groupby(
            [
                "locus",
                "signal_id",
            ],
            sort=False,
        )[
            "P_SNP_GIVEN_SIGNAL"
        ]
        .sum()
    )


    max_error = float(
        (
            sums
            -
            1.0
        )
        .abs()
        .max()
    )


    if max_error > TOL:

        raise RuntimeError(
            "Signal posterior mass does not "
            f"sum to 1; max error={max_error}"
        )


    mass_keys = set(
        zip(
            mass[
                "locus"
            ],
            mass[
                "signal_id"
            ],
        )
    )


    signal_keys = set(
        zip(
            signals[
                "locus"
            ],
            signals[
                "signal_id"
            ],
        )
    )


    if mass_keys != signal_keys:

        missing_signal = sorted(
            mass_keys
            -
            signal_keys
        )

        missing_mass = sorted(
            signal_keys
            -
            mass_keys
        )


        raise RuntimeError(
            "signal_mass/signals key mismatch; "
            f"missing_signal={missing_signal[:10]} "
            f"missing_mass={missing_mass[:10]}"
        )


    if signals.duplicated(
        [
            "locus",
            "signal_id",
            "SNP",
        ]
    ).any():

        raise RuntimeError(
            "Duplicate SNP within signal."
        )


    print(
        "SUSIE_FAILED_BLOCK_N=0"
    )

    print(
        "INDEPENDENT_SIGNAL_N=",
        len(
            mass
        ),
        sep="",
    )

    print(
        "SIGNAL_ROW_N=",
        len(
            signals
        ),
        sep="",
    )

    print(
        "MAX_SIGNAL_POSTERIOR_MASS_ERROR=",
        max_error,
        sep="",
    )

    print(
        "SIGNALS_GZIP_UNCOMPRESSED_BYTE_N=",
        byte_n,
        sep="",
    )

    print(
        "SIGNALS_GZIP_GATE=PASS"
    )

    print(
        "SIGNAL_MASS_CONSERVATION_GATE=PASS"
    )

    print(
        "FORMAL_SUSIE_GATE=PASS"
    )


if __name__ == "__main__":
    main()
