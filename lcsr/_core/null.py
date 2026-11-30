#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
null.py

LCSR matched-locus empirical null.

Frozen F02 semantics
--------------------
1. Match LD blocks by:
       log1p(n_snps)
       log1p(span_bp)
       log1p(mean_candidate_gene_n)
       log1p(mean_effective_gene_n)

2. Robust median/MAD scaling.

3. For each source LD block:
       donor pool K = 50

   Eligible donor requirement:
       donor n_snps >= number of signals in source block

   IMPORTANT:
       Other trait-associated blocks are NOT globally excluded.
       This matches the frozen RC03F02 inference engine.

4. In every null replicate:
       choose one matched donor block per source block;
       draw K_signal distinct pseudo-causal SNPs from that donor;
       preserve the source signal H values.

5. R = 20,000 by default.

6. RNG seed is supplied by the caller. For the frozen
   IQ/MCHC/Height benchmark the effective seeds are:

       IQ     20260928
       MCHC   21260931
       Height 22260934

7. Output is annotation-level null genetic mass.

The optional frozen F01 block architecture / block-SNP index
should be supplied for exact E1/E2 ablation experiments.

For future trait-specific analyses, if these optional files are
not supplied, block architecture is reconstructed from that
trait's own prepared SNP universe and SNP->gene graph.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.spatial.distance import cdist


METHOD_VERSION = "LCSR_NULL_F02_EXACT_v1.0.0"

PROFILE_TOL = 5e-5


# ============================================================
# HELPERS
# ============================================================

def robust_standardize(X):

    X = np.asarray(
        X,
        dtype=np.float64,
    )

    center = np.median(
        X,
        axis=0,
    )

    mad = np.median(
        np.abs(
            X
            -
            center[None, :]
        ),
        axis=0,
    )

    scale = (
        1.4826
        *
        mad
    )

    sd = np.std(
        X,
        axis=0,
        ddof=1,
    )

    bad = (
        scale
        <
        1e-12
    )

    scale[
        bad
    ] = sd[
        bad
    ]

    if np.any(
        scale
        <
        1e-12
    ):
        raise RuntimeError(
            "A matching feature has zero scale."
        )

    Z = (
        X
        -
        center[None, :]
    ) / scale[None, :]

    return (
        Z,
        center,
        scale,
    )


def load_signal_mass(path):

    x = pd.read_csv(
        path,
        sep="\t",
        usecols=[
            "locus",
            "signal_id",
            "H_signal",
        ],
        dtype={
            "locus":
                str,

            "signal_id":
                str,
        },
    )

    H = pd.to_numeric(
        x[
            "H_signal"
        ],
        errors="raise",
    ).to_numpy(
        dtype=np.float64
    )

    if (
        not np.all(
            np.isfinite(H)
        )
        or
        np.any(
            H <= 0
        )
    ):
        raise RuntimeError(
            "Invalid H_signal."
        )

    key = (
        x[
            "locus"
        ].astype(str)
        +
        "||"
        +
        x[
            "signal_id"
        ].astype(str)
    )

    if key.duplicated().any():

        raise RuntimeError(
            "Duplicate signal key."
        )

    mass_by_key = dict(
        zip(
            key.tolist(),
            H.tolist(),
        )
    )

    signal_keys = sorted(
        mass_by_key
    )

    H_sorted = np.asarray(
        [
            mass_by_key[
                k
            ]
            for k in signal_keys
        ],
        dtype=np.float64,
    )

    locus_sorted = [
        k.split(
            "||",
            1,
        )[0]
        for k in signal_keys
    ]

    return {
        "signal_keys":
            signal_keys,

        "locus":
            locus_sorted,

        "H":
            H_sorted,
    }


def load_snp_annotation_matrix(
    path,
    prepared,
):

    print()
    print("=" * 80)
    print("LOAD SNP -> ANNOTATION MATRIX")
    print("=" * 80)

    annotation_set = set()

    for chunk in pd.read_csv(
        path,
        sep="\t",
        compression="infer",
        usecols=[
            "annotation",
        ],
        dtype={
            "annotation":
                str,
        },
        chunksize=1000000,
    ):

        annotation_set.update(
            chunk[
                "annotation"
            ].astype(str)
        )

    annotations = sorted(
        annotation_set
    )

    if not annotations:

        raise RuntimeError(
            "No annotations found."
        )

    snps = (
        prepared[
            "SNP"
        ]
        .astype(str)
        .tolist()
    )

    if len(
        snps
    ) != len(
        set(
            snps
        )
    ):
        raise RuntimeError(
            "Duplicate SNP in prepared universe."
        )

    snp_to_idx = {
        snp: i
        for i, snp
        in enumerate(
            snps
        )
    }

    ann_to_idx = {
        ann: i
        for i, ann
        in enumerate(
            annotations
        )
    }

    profile = np.zeros(
        (
            len(
                snps
            ),
            len(
                annotations
            ),
        ),
        dtype=np.float32,
    )

    row_n = 0

    for chunk_i, chunk in enumerate(
        pd.read_csv(
            path,
            sep="\t",
            compression="infer",
            usecols=[
                "SNP",
                "annotation",
                "P_ANNOTATION_GIVEN_SNP",
            ],
            dtype={
                "SNP":
                    str,

                "annotation":
                    str,
            },
            chunksize=1000000,
        ),
        start=1,
    ):

        ii = (
            chunk[
                "SNP"
            ]
            .map(
                snp_to_idx
            )
        )

        jj = (
            chunk[
                "annotation"
            ]
            .map(
                ann_to_idx
            )
        )

        if ii.isna().any():

            bad = (
                chunk.loc[
                    ii.isna(),
                    "SNP",
                ]
                .head(20)
                .tolist()
            )

            raise RuntimeError(
                "SNP annotation contains SNP "
                "outside prepared universe: "
                +
                repr(
                    bad
                )
            )

        if jj.isna().any():

            raise RuntimeError(
                "Annotation index mapping failure."
            )

        value = pd.to_numeric(
            chunk[
                "P_ANNOTATION_GIVEN_SNP"
            ],
            errors="raise",
        ).to_numpy(
            dtype=np.float64
        )

        if (
            not np.all(
                np.isfinite(
                    value
                )
            )
            or
            np.any(
                value < 0
            )
        ):
            raise RuntimeError(
                "Invalid SNP annotation probability."
            )

        # IMPORTANT:
        # gene2space writes edge chunks independently.
        # If one SNP crosses a chunk boundary, an SNP-annotation
        # pair may occur more than once.
        #
        # Use additive accumulation rather than overwrite.
        np.add.at(
            profile,
            (
                ii.to_numpy(
                    dtype=np.int64
                ),
                jj.to_numpy(
                    dtype=np.int64
                ),
            ),
            value.astype(
                np.float32
            ),
        )

        row_n += len(
            chunk
        )

        print(
            f"SNP annotation chunk={chunk_i} "
            f"rows={row_n:,}",
            flush=True,
        )

    row_sum = np.sum(
        profile,
        axis=1,
        dtype=np.float64,
    )

    zero_n = int(
        np.count_nonzero(
            row_sum <= 0
        )
    )

    max_error = float(
        np.max(
            np.abs(
                row_sum
                -
                1.0
            )
        )
    )

    print(
        "SNP_N =",
        len(
            snps
        ),
    )

    print(
        "ANNOTATION_N =",
        len(
            annotations
        ),
    )

    print(
        "ZERO_PROFILE_SNP_N =",
        zero_n,
    )

    print(
        "MAX_SNP_PROFILE_MASS_ERROR =",
        max_error,
    )

    if zero_n:
        raise RuntimeError(
            f"{zero_n} SNPs have zero annotation profile."
        )

    if max_error > PROFILE_TOL:

        raise RuntimeError(
            "SNP annotation probability "
            f"mass failure: {max_error}"
        )

    print(
        "SNP_ANNOTATION_GATE=PASS"
    )

    return (
        annotations,
        profile,
    )


def load_frozen_block_resources(
    prepared,
    architecture_file,
    index_file,
):

    print()
    print("=" * 80)
    print("LOAD FROZEN F01 BLOCK ARCHITECTURE")
    print("=" * 80)

    z = np.load(
        index_file,
        allow_pickle=False,
    )

    block_ids = [
        str(x)
        for x in z[
            "block_ids"
        ].tolist()
    ]

    offsets = (
        z[
            "offsets"
        ]
        .astype(
            np.int64
        )
    )

    flat_snp_index = (
        z[
            "flat_snp_index"
        ]
        .astype(
            np.int32
        )
    )

    n_snp = len(
        prepared
    )

    if len(
        offsets
    ) != (
        len(
            block_ids
        )
        +
        1
    ):
        raise RuntimeError(
            "Invalid frozen block offsets."
        )

    if len(
        flat_snp_index
    ) != n_snp:

        raise RuntimeError(
            "Frozen block SNP count != prepared SNP count."
        )

    if (
        np.min(
            flat_snp_index
        )
        <
        0
        or
        np.max(
            flat_snp_index
        )
        >=
        n_snp
    ):
        raise RuntimeError(
            "Frozen SNP index out of range."
        )

    architecture = pd.read_csv(
        architecture_file,
        sep="\t",
        dtype={
            "block_id":
                str,
        },
    )

    required = {
        "block_id",
        "n_snps",
        "span_bp",
        "mean_candidate_gene_n",
        "mean_effective_gene_n",
    }

    if not required.issubset(
        architecture.columns
    ):
        raise RuntimeError(
            "Frozen block architecture "
            "missing required columns."
        )

    architecture = (
        architecture
        .set_index(
            "block_id"
        )
        .loc[
            block_ids
        ]
        .reset_index()
    )

    observed_size = (
        offsets[
            1:
        ]
        -
        offsets[
            :-1
        ]
    )

    expected_size = pd.to_numeric(
        architecture[
            "n_snps"
        ],
        errors="raise",
    ).to_numpy(
        dtype=np.int64
    )

    if not np.array_equal(
        observed_size,
        expected_size,
    ):

        raise RuntimeError(
            "Frozen block size mismatch."
        )

    prepared_block = (
        prepared[
            "LD_BLOCK"
        ]
        .astype(str)
        .to_numpy()
    )

    block_bad_n = 0

    for i, block_id in enumerate(
        block_ids
    ):

        idx = flat_snp_index[
            offsets[
                i
            ]:
            offsets[
                i + 1
            ]
        ]

        block_bad_n += int(
            np.count_nonzero(
                prepared_block[
                    idx
                ]
                !=
                block_id
            )
        )

    if block_bad_n:

        raise RuntimeError(
            "Prepared SNP order does not match "
            "frozen F01 SNP/block index."
        )

    print(
        "BLOCK_N =",
        len(
            block_ids
        ),
    )

    print(
        "SNP_N =",
        len(
            flat_snp_index
        ),
    )

    print(
        "BLOCK_ASSIGNMENT_BAD_N =",
        block_bad_n,
    )

    print(
        "FROZEN_BLOCK_GATE=PASS"
    )

    return (
        block_ids,
        offsets,
        flat_snp_index,
        architecture,
    )


def build_trait_specific_block_resources(
    prepared,
    snp_gene_file,
):

    print()
    print("=" * 80)
    print("BUILD TRAIT-SPECIFIC BLOCK ARCHITECTURE")
    print("=" * 80)

    stats = (
        pd.read_csv(
            snp_gene_file,
            sep="\t",
            compression="infer",
            usecols=[
                "SNP",
                "candidate_gene_n",
                "effective_gene_n",
            ],
            dtype={
                "SNP":
                    str,
            },
        )

        .drop_duplicates(
            "SNP"
        )
    )

    x = prepared.merge(
        stats,
        on="SNP",
        how="inner",
        validate="one_to_one",
    )

    if len(
        x
    ) != len(
        prepared
    ):
        raise RuntimeError(
            "Trait SNP->gene graph does not cover "
            "the full prepared SNP universe."
        )

    architecture = (
        x

        .groupby(
            "LD_BLOCK",
            sort=True,
        )

        .agg(
            n_snps=(
                "SNP",
                "nunique",
            ),

            min_bp=(
                "BP",
                "min",
            ),

            max_bp=(
                "BP",
                "max",
            ),

            mean_candidate_gene_n=(
                "candidate_gene_n",
                "mean",
            ),

            mean_effective_gene_n=(
                "effective_gene_n",
                "mean",
            ),
        )

        .reset_index()
    )

    architecture[
        "span_bp"
    ] = (
        architecture[
            "max_bp"
        ]
        -
        architecture[
            "min_bp"
        ]
        +
        1
    )

    block_ids = (
        architecture[
            "LD_BLOCK"
        ]
        .astype(str)
        .tolist()
    )

    architecture = architecture.rename(
        columns={
            "LD_BLOCK":
                "block_id"
        }
    )

    prepared_index = (
        prepared

        .reset_index()

        .rename(
            columns={
                "index":
                    "SNP_INDEX"
            }
        )
    )

    parts = []

    offsets = [
        0
    ]

    for block_id in block_ids:

        idx = (
            prepared_index.loc[
                prepared_index[
                    "LD_BLOCK"
                ].astype(str)
                ==
                block_id,
                "SNP_INDEX",
            ]
            .to_numpy(
                dtype=np.int32
            )
        )

        parts.append(
            idx
        )

        offsets.append(
            offsets[
                -1
            ]
            +
            len(
                idx
            )
        )

    flat_snp_index = np.concatenate(
        parts
    )

    offsets = np.asarray(
        offsets,
        dtype=np.int64,
    )

    print(
        "BLOCK_N =",
        len(
            block_ids
        ),
    )

    print(
        "SNP_N =",
        len(
            flat_snp_index
        ),
    )

    print(
        "TRAIT_BLOCK_GATE=PASS"
    )

    return (
        block_ids,
        offsets,
        flat_snp_index,
        architecture,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--prepared",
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
        "--snp-annotation",
        required=True,
    )

    ap.add_argument(
        "--out",
        required=True,
    )

    ap.add_argument(
        "--iterations",
        type=int,
        default=20000,
    )

    ap.add_argument(
        "--match-k",
        type=int,
        default=50,
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=20260928,
    )

    ap.add_argument(
        "--batch-size",
        type=int,
        default=500,
    )

    ap.add_argument(
        "--block-architecture",
        default=None,
    )

    ap.add_argument(
        "--block-snp-index",
        default=None,
    )

    ap.add_argument(
        "--matching-audit",
        default=None,
    )

    args = ap.parse_args()

    print("=" * 80)
    print("LCSR MATCHED NULL")
    print("=" * 80)

    print(
        "METHOD_VERSION =",
        METHOD_VERSION,
    )

    print(
        "K =",
        args.match_k,
    )

    print(
        "R =",
        args.iterations,
    )

    print(
        "SEED =",
        args.seed,
    )

    prepared = pd.read_csv(
        args.prepared,
        sep="\t",
        compression="infer",
        dtype={
            "SNP":
                str,

            "LD_BLOCK":
                str,
        },
    )

    required_prepared = {
        "SNP",
        "BP",
        "LD_BLOCK",
    }

    if not required_prepared.issubset(
        prepared.columns
    ):

        raise RuntimeError(
            "prepared requires SNP BP LD_BLOCK."
        )

    if prepared["SNP"].duplicated().any():

        raise RuntimeError(
            "Duplicate prepared SNP."
        )

    signal = load_signal_mass(
        args.signal_mass
    )

    if len(
        signal[
            "H"
        ]
    ) == 0:

        pd.DataFrame().to_csv(
            args.out,
            sep="\t",
            index=False,
            compression="infer",
        )

        print(
            "NULL_GATE=PASS_NO_SIGNAL"
        )

        return

    annotations, snp_profile = (
        load_snp_annotation_matrix(
            args.snp_annotation,
            prepared,
        )
    )

    frozen_mode = (
        args.block_architecture
        is not None
        and
        args.block_snp_index
        is not None
    )

    if (
        args.block_architecture
        is None
    ) != (
        args.block_snp_index
        is None
    ):

        raise RuntimeError(
            "--block-architecture and "
            "--block-snp-index must be supplied together."
        )

    if frozen_mode:

        (
            block_ids,
            offsets,
            flat_snp_index,
            architecture,
        ) = load_frozen_block_resources(
            prepared,
            args.block_architecture,
            args.block_snp_index,
        )

        block_mode = "FROZEN_F01"

    else:

        (
            block_ids,
            offsets,
            flat_snp_index,
            architecture,
        ) = build_trait_specific_block_resources(
            prepared,
            args.snp_gene,
        )

        block_mode = "TRAIT_SPECIFIC"

    block_to_ord = {
        block_id: i
        for i, block_id
        in enumerate(
            block_ids
        )
    }

    # --------------------------------------------------------
    # Matching feature matrix
    # --------------------------------------------------------

    X = np.column_stack([

        np.log1p(
            pd.to_numeric(
                architecture[
                    "n_snps"
                ],
                errors="raise",
            ).to_numpy(
                dtype=np.float64
            )
        ),

        np.log1p(
            pd.to_numeric(
                architecture[
                    "span_bp"
                ],
                errors="raise",
            ).to_numpy(
                dtype=np.float64
            )
        ),

        np.log1p(
            pd.to_numeric(
                architecture[
                    "mean_candidate_gene_n"
                ],
                errors="raise",
            ).to_numpy(
                dtype=np.float64
            )
        ),

        np.log1p(
            pd.to_numeric(
                architecture[
                    "mean_effective_gene_n"
                ],
                errors="raise",
            ).to_numpy(
                dtype=np.float64
            )
        ),
    ])

    Z, center, scale = robust_standardize(
        X
    )

    distances = cdist(
        Z,
        Z,
        metric="euclidean",
    )

    np.fill_diagonal(
        distances,
        np.inf,
    )

    donor_order = np.argsort(
        distances,
        axis=1,
    )

    block_n_snps = pd.to_numeric(
        architecture[
            "n_snps"
        ],
        errors="raise",
    ).to_numpy(
        dtype=np.int64
    )

    # --------------------------------------------------------
    # Signals in frozen sorted-key order
    # --------------------------------------------------------

    H = signal[
        "H"
    ]

    signal_locus = signal[
        "locus"
    ]

    signal_block = np.empty(
        len(
            H
        ),
        dtype=np.int32,
    )

    for i, locus in enumerate(
        signal_locus
    ):

        if locus not in block_to_ord:

            raise RuntimeError(
                f"Signal block absent: {locus}"
            )

        signal_block[
            i
        ] = block_to_ord[
            locus
        ]

    signals_by_block = {}

    for signal_i, block_i in enumerate(
        signal_block
    ):

        signals_by_block.setdefault(
            int(
                block_i
            ),
            [],
        ).append(
            signal_i
        )

    source_blocks = sorted(
        signals_by_block
    )

    # --------------------------------------------------------
    # Exact frozen F02 donor pools
    #
    # DO NOT globally exclude all associated blocks.
    # The source block itself is pushed to the end by
    # the infinite diagonal distance.
    # --------------------------------------------------------

    donor_pool = {}

    matching_rows = []

    self_donor_total = 0

    for source in source_blocks:

        K_signal = len(
            signals_by_block[
                source
            ]
        )

        eligible = []

        for donor in donor_order[
            source,
            :
        ]:

            donor = int(
                donor
            )

            if (
                block_n_snps[
                    donor
                ]
                <
                K_signal
            ):
                continue

            eligible.append(
                donor
            )

            if len(
                eligible
            ) >= args.match_k:
                break

        if len(
            eligible
        ) < args.match_k:

            raise RuntimeError(
                f"{block_ids[source]}: only "
                f"{len(eligible)} donors."
            )

        pool = np.asarray(
            eligible,
            dtype=np.int32,
        )

        donor_pool[
            source
        ] = pool

        donor_dist = distances[
            source,
            pool,
        ]

        self_included = int(
            source
            in
            set(
                pool.tolist()
            )
        )

        self_donor_total += (
            self_included
        )

        matching_rows.append({

            "source_block":
                block_ids[
                    source
                ],

            "signal_n":
                K_signal,

            "H_block":
                float(
                    np.sum(
                        H[
                            signals_by_block[
                                source
                            ]
                        ],
                        dtype=np.float64,
                    )
                ),

            "donor_pool_n":
                len(
                    pool
                ),

            "self_donor_included":
                self_included,

            "nearest_distance":
                float(
                    np.min(
                        donor_dist
                    )
                ),

            "median_donor_distance":
                float(
                    np.median(
                        donor_dist
                    )
                ),

            "max_donor_distance":
                float(
                    np.max(
                        donor_dist
                    )
                ),
        })

    matching = pd.DataFrame(
        matching_rows
    )

    if args.matching_audit:

        matching.to_csv(
            args.matching_audit,
            sep="\t",
            index=False,
        )

    print()
    print("=" * 80)
    print("MATCHED DONOR QC")
    print("=" * 80)

    print(
        "BLOCK_MODE =",
        block_mode,
    )

    print(
        "SOURCE_BLOCK_N =",
        len(
            source_blocks
        ),
    )

    print(
        "DONOR_POOL_K =",
        args.match_k,
    )

    print(
        "SELF_DONOR_POOL_N =",
        self_donor_total,
    )

    if self_donor_total:

        print(
            "WARNING: source block appears in "
            "one or more donor pools."
        )

    print(
        "DONOR_POOL_GATE=PASS"
    )

    # --------------------------------------------------------
    # Frozen F02 pseudo-causal SNP bootstrap
    # --------------------------------------------------------

    rng = np.random.default_rng(
        args.seed
    )

    null_all = np.empty(
        (
            args.iterations,
            len(
                annotations
            ),
        ),
        dtype=np.float32,
    )

    cursor = 0

    while cursor < args.iterations:

        batch = min(
            args.batch_size,
            args.iterations
            -
            cursor,
        )

        print(
            f"Null iterations = "
            f"{cursor:,}-{cursor + batch:,} "
            f"/ {args.iterations:,}",
            flush=True,
        )

        acc = np.zeros(
            (
                batch,
                len(
                    annotations
                ),
            ),
            dtype=np.float64,
        )

        for source in source_blocks:

            sig_indices = (
                signals_by_block[
                    source
                ]
            )

            K_signal = len(
                sig_indices
            )

            pool = donor_pool[
                source
            ]

            donors = pool[
                rng.integers(
                    0,
                    len(
                        pool
                    ),
                    size=batch,
                )
            ]

            starts = offsets[
                donors
            ]

            sizes = (
                offsets[
                    donors
                    +
                    1
                ]
                -
                starts
            )

            if np.any(
                sizes
                <
                K_signal
            ):

                raise RuntimeError(
                    "Donor block lacks enough SNPs."
                )

            chosen_local = []

            for j, sig_idx in enumerate(
                sig_indices
            ):

                local = np.floor(
                    rng.random(
                        batch
                    )
                    *
                    sizes
                ).astype(
                    np.int64
                )

                if j > 0:

                    collision = np.zeros(
                        batch,
                        dtype=bool,
                    )

                    for previous in chosen_local:

                        collision |= (
                            local
                            ==
                            previous
                        )

                    while np.any(
                        collision
                    ):

                        local[
                            collision
                        ] = np.floor(

                            rng.random(
                                np.count_nonzero(
                                    collision
                                )
                            )

                            *

                            sizes[
                                collision
                            ]

                        ).astype(
                            np.int64
                        )

                        collision = np.zeros(
                            batch,
                            dtype=bool,
                        )

                        for previous in chosen_local:

                            collision |= (
                                local
                                ==
                                previous
                            )

                chosen_local.append(
                    local.copy()
                )

                flat_position = (
                    starts
                    +
                    local
                )

                pseudo_snp_idx = (
                    flat_snp_index[
                        flat_position
                    ]
                )

                acc += (
                    H[
                        sig_idx
                    ]
                    *
                    snp_profile[
                        pseudo_snp_idx,
                        :
                    ].astype(
                        np.float64,
                        copy=False,
                    )
                )

        null_all[
            cursor:
            cursor
            +
            batch,
            :
        ] = acc.astype(
            np.float32
        )

        cursor += batch

    out = pd.DataFrame(
        null_all,
        columns=annotations,
    )

    out.insert(
        0,
        "iteration",
        np.arange(
            1,
            args.iterations
            +
            1,
        ),
    )

    out.to_csv(
        args.out,
        sep="\t",
        index=False,
        compression="infer",
    )

    print()
    print("=" * 80)
    print("LCSR MATCHED NULL COMPLETE")
    print("=" * 80)

    print(
        "Method =",
        METHOD_VERSION,
    )

    print(
        "Source blocks =",
        len(
            source_blocks
        ),
    )

    print(
        "Signals =",
        len(
            H
        ),
    )

    print(
        "K =",
        args.match_k,
    )

    print(
        "Iterations =",
        args.iterations,
    )

    print(
        "Seed =",
        args.seed,
    )

    print(
        "Annotations =",
        len(
            annotations
        ),
    )

    print(
        "NULL_GATE=PASS"
    )


if __name__ == "__main__":
    main()
