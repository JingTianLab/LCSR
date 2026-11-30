#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LCSR sgk.py
===========

Deterministic Soft Multi-scale Spatial Gene Kernel (SGK) for LCSR.

Purpose
-------
Construct a mass-conserving gene -> spatial probability kernel:

    P(spot | gene)

and, when an annotation column is supplied:

    P(annotation | gene) = sum_{spot in annotation} P(spot | gene)

The SGK core is annotation-free. Cell/tissue annotations are used only after
P(spot|gene) has been constructed, for aggregation and downstream reporting.

Design
------
1. Raw count ST data -> Seurat-v3 HVGs -> normalize_total -> log1p.
2. Stable PCA representation of spots (no GAT/neural-network training).
3. Exact spatial kNN candidate graph.
4. Soft expression-aware spatial affinity at several neighborhood scales.
5. For each gene and scale, leave-self-out local smoothing.
6. Gene-specific scale weights from local predictive correlation.
7. Positive local enrichment over the gene's global mean.
8. Reliability shrinkage toward a uniform spatial background.
9. Exact row-wise mass normalization so each gene satisfies:

       sum_s P(s | g) = 1.

This is an LCSR-native experimental backend. It is NOT gsMap GSS and should be
benchmarked against the frozen source-faithful GSS implementation before being
used as the primary manuscript backend.
"""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scipy
import scipy.sparse as sp

from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm


# =============================================================================
# VERSION
# =============================================================================

METHOD_VERSION = "LCSR_SGK_v0.1.1-dev-ann64"

SEED = 2024

GENE_NAME_COL = "HUMAN_GENE_SYM"

DEFAULT_HVG_N = 3000
DEFAULT_PCA_N = 300

DEFAULT_SCALES = (
    21,
    51,
    101,
)

DEFAULT_EXPR_TEMPERATURE = 0.10
DEFAULT_SCALE_TEMPERATURE = 0.05

DEFAULT_PROFILE_POWER = 1.0

DEFAULT_GENE_BLOCK = 64
DEFAULT_NEIGHBOR_CHUNK = 256

DEFAULT_MIN_GENE_CELLS = 1


# =============================================================================
# UTILITIES
# =============================================================================

def log(msg=""):

    print(
        msg,
        flush=True,
    )


def safe_version(
    package_name,
):

    try:

        return importlib.metadata.version(
            package_name
        )

    except Exception:

        return "UNKNOWN"


def sha256_file(
    path,
    chunk_size=16 * 1024 * 1024,
):

    h = hashlib.sha256()

    with open(
        path,
        "rb",
    ) as f:

        while True:

            buf = f.read(
                chunk_size
            )

            if not buf:
                break

            h.update(
                buf
            )

    return h.hexdigest()


def set_seed(
    seed,
):

    random.seed(
        seed
    )

    np.random.seed(
        seed
    )


def parse_scales(
    text,
):

    vals = []

    for token in str(
        text
    ).split(","):

        token = token.strip()

        if not token:
            continue

        vals.append(
            int(
                token
            )
        )

    vals = sorted(
        set(
            vals
        )
    )

    if not vals:

        raise ValueError(
            "At least one SGK scale is required"
        )

    if vals[0] < 1:

        raise ValueError(
            "All SGK scales must be >= 1"
        )

    return tuple(
        vals
    )


def ensure_csr_float32(
    x,
):

    if sp.issparse(
        x
    ):

        x = x.tocsr()

        if (
            x.dtype
            !=
            np.float32
        ):

            x = x.astype(
                np.float32
            )

        return x

    return sp.csr_matrix(

        np.asarray(
            x,
            dtype=np.float32,
        )
    )


def decode_strings(
    values,
):

    return np.asarray([

        x.decode(
            "utf-8"
        )

        if isinstance(
            x,
            (
                bytes,
                np.bytes_,
            ),
        )

        else

        str(
            x
        )

        for x in values
    ])


def non_mito_mask(
    genes,
):

    genes = np.asarray(
        genes,
        dtype=str,
    )

    upper = np.char.upper(
        genes
    )

    return ~np.char.startswith(
        upper,
        "MT-",
    )


# =============================================================================
# INPUT PREPROCESSING
# =============================================================================

def load_and_preprocess(

    h5ad_file,

    data_layer,

    min_gene_cells,

    hvg_n,

    pca_n,

    seed,
):

    log(
        "=" * 80
    )

    log(
        "LOAD AND PREPROCESS ST"
    )

    log(
        "=" * 80
    )

    adata = sc.read_h5ad(
        h5ad_file
    )

    if (
        "spatial"
        not in
        adata.obsm
    ):

        raise RuntimeError(
            'adata.obsm["spatial"] is required'
        )

    adata.var_names_make_unique()

    # -------------------------------------------------------------------------
    # Select expression layer
    # -------------------------------------------------------------------------

    if data_layer == "X":

        adata.X = (
            adata.X.copy()
        )

    elif (
        data_layer
        in
        adata.layers
    ):

        adata.X = (
            adata.layers[
                data_layer
            ].copy()
        )

    else:

        raise ValueError(

            f"Invalid --data-layer "
            f"{data_layer!r}; "
            f"available layers: "
            f"{list(adata.layers.keys())}"
        )

    # -------------------------------------------------------------------------
    # Gene filtering
    # -------------------------------------------------------------------------

    sc.pp.filter_genes(

        adata,

        min_cells=
            min_gene_cells,
    )

    log(
        f"spots after filtering = "
        f"{adata.n_obs:,}"
    )

    log(
        f"genes after filtering = "
        f"{adata.n_vars:,}"
    )

    # -------------------------------------------------------------------------
    # HVG
    #
    # This intentionally follows the stable preprocessing already validated
    # during the gsMap positive-control work.
    # -------------------------------------------------------------------------

    sc.pp.highly_variable_genes(

        adata,

        flavor=
            "seurat_v3",

        n_top_genes=
            min(
                hvg_n,
                adata.n_vars,
            ),
    )

    hv_n = int(

        np.sum(

            np.asarray(

                adata.var[
                    "highly_variable"
                ],

                dtype=bool,
            )
        )
    )

    log(
        f"HVGs selected = "
        f"{hv_n:,}"
    )

    # -------------------------------------------------------------------------
    # Normalization
    # -------------------------------------------------------------------------

    sc.pp.normalize_total(

        adata,

        target_sum=1e4,
    )

    sc.pp.log1p(
        adata
    )

    # -------------------------------------------------------------------------
    # PCA
    # -------------------------------------------------------------------------

    hvg = np.asarray(

        adata.var[
            "highly_variable"
        ],

        dtype=bool,
    )

    x_hvg = (

        adata[
            :,
            hvg
        ]

        .X

        .copy()
    )

    x_hvg = sc.pp.scale(

        x_hvg,

        max_value=10,
    )

    n_components = min(

        pca_n,

        x_hvg.shape[1],

        x_hvg.shape[0]
        -
        1,
    )

    if n_components < 2:

        raise RuntimeError(
            "Too few dimensions for PCA"
        )

    log(
        f"Calculating PCA = "
        f"{n_components} components"
    )

    pca = PCA(

        n_components=
            n_components,

        svd_solver=
            "auto",

        random_state=
            seed,
    )

    latent_pca = (

        pca

        .fit_transform(
            x_hvg
        )

        .astype(
            np.float32,
            copy=False,
        )
    )

    # -------------------------------------------------------------------------
    # Unit normalized PCA for cosine affinity
    # -------------------------------------------------------------------------

    pca_norm = np.linalg.norm(

        latent_pca,

        axis=1,

        keepdims=True,
    )

    pca_norm[
        pca_norm
        ==
        0
    ] = 1.0

    latent_pca_unit = (

        latent_pca

        /

        pca_norm
    )

    adata.X = (
        ensure_csr_float32(
            adata.X
        )
    )

    return (

        adata,

        latent_pca,

        latent_pca_unit,
    )


# =============================================================================
# HOMOLOG CONVERSION
# =============================================================================

def apply_homolog_conversion(

    adata,

    homolog_file,
):

    if homolog_file is None:

        adata.var_names = (

            adata.var_names.astype(
                str
            )
        )

        return (

            adata,

            "HUMAN_OR_UNSPECIFIED",
        )

    homologs = pd.read_csv(

        homolog_file,

        sep="\t",
    )

    if homologs.shape[1] != 2:

        raise ValueError(
            "Homolog file must contain "
            "exactly two columns"
        )

    source_col = str(
        homologs.columns[0]
    )

    target_col = str(
        homologs.columns[1]
    )

    homologs = (
        homologs
        .iloc[
            :,
            :2
        ]
        .copy()
    )

    homologs.columns = [

        source_col,

        GENE_NAME_COL,
    ]

    homologs[
        source_col
    ] = (

        homologs[
            source_col
        ]

        .astype(
            str
        )
    )

    homologs[
        GENE_NAME_COL
    ] = (

        homologs[
            GENE_NAME_COL
        ]

        .astype(
            str
        )
    )

    homologs = (

        homologs

        .dropna()

        .drop_duplicates(

            subset=[
                source_col
            ],

            keep="first",
        )
    )

    mapping = dict(

        zip(

            homologs[
                source_col
            ],

            homologs[
                GENE_NAME_COL
            ],
        )
    )

    original = np.asarray(

        adata.var_names.astype(
            str
        )
    )

    keep = np.asarray([

        g in mapping

        for g in original
    ])

    adata = (

        adata[
            :,
            keep
        ]

        .copy()
    )

    mapped = np.asarray([

        mapping[
            g
        ]

        for g in
        adata.var_names.astype(
            str
        )
    ])

    adata.var[
        source_col
    ] = np.asarray(

        adata.var_names.astype(
            str
        )
    )

    adata.var_names = pd.Index(

        mapped.astype(
            str
        ),

        name=
            GENE_NAME_COL,
    )

    # Keep first human symbol when several source genes map to one symbol.
    unique = (

        ~adata.var_names
        .duplicated(
            keep="first"
        )
    )

    adata = (

        adata[
            :,
            unique
        ]

        .copy()
    )

    log(
        f"Homolog conversion: "
        f"{source_col} -> {target_col}"
    )

    log(
        "genes after homolog conversion = "
        f"{adata.n_vars:,}"
    )

    return (

        adata,

        source_col,
    )


# =============================================================================
# DETERMINISTIC SPATIAL NEIGHBORS
# =============================================================================

def build_spatial_neighbors(

    coords,

    max_k,
):

    n = (
        coords.shape[0]
    )

    if n <= max_k:

        max_k = (
            n
            -
            1
        )

    if max_k < 1:

        raise RuntimeError(
            "At least 2 spots are required"
        )

    log(
        "=" * 80
    )

    log(
        "BUILD DETERMINISTIC SPATIAL KNN"
    )

    log(
        "=" * 80
    )

    log(
        f"max neighbors = "
        f"{max_k}"
    )

    # One additional neighbour is queried so self can be removed explicitly.
    query_k = min(

        n,

        max_k
        +
        1,
    )

    nn = NearestNeighbors(

        n_neighbors=
            query_k,

        algorithm=
            "kd_tree",

        metric=
            "euclidean",

        n_jobs=
            1,
    )

    nn.fit(
        coords
    )

    distances, indices = (

        nn.kneighbors(

            coords,

            return_distance=True,
        )
    )

    out_idx = np.empty(

        (
            n,
            max_k,
        ),

        dtype=np.int32,
    )

    out_dist = np.empty(

        (
            n,
            max_k,
        ),

        dtype=np.float32,
    )

    for i in tqdm(

        range(
            n
        ),

        desc=
            "Canonicalizing spatial neighbors",
    ):

        idx = (
            indices[
                i
            ]
        )

        dist = (
            distances[
                i
            ]
        )

        keep = (

            idx
            !=
            i
        )

        idx = (
            idx[
                keep
            ]
        )

        dist = (
            dist[
                keep
            ]
        )

        # Deterministic tie breaking:
        # distance first, spot index second.
        order = np.lexsort(

            (
                idx,
                dist,
            )
        )

        idx = (
            idx[
                order
            ]
        )

        dist = (
            dist[
                order
            ]
        )

        if (
            idx.size
            <
            max_k
        ):

            # Rare coordinate-tie corner case.
            d = np.sqrt(

                np.sum(

                    (
                        coords
                        -
                        coords[
                            i
                        ]
                    )
                    **
                    2,

                    axis=1,
                )
            )

            candidates = np.arange(

                n,

                dtype=np.int64,
            )

            mask = (

                candidates
                !=
                i
            )

            candidates = (
                candidates[
                    mask
                ]
            )

            d = (
                d[
                    mask
                ]
            )

            order = np.lexsort(

                (
                    candidates,
                    d,
                )
            )[
                :max_k
            ]

            idx = (
                candidates[
                    order
                ]
            )

            dist = (
                d[
                    order
                ]
            )

        else:

            idx = (
                idx[
                    :max_k
                ]
            )

            dist = (
                dist[
                    :max_k
                ]
            )

        out_idx[
            i
        ] = (

            idx.astype(
                np.int32,
                copy=False,
            )
        )

        out_dist[
            i
        ] = (

            dist.astype(
                np.float32,
                copy=False,
            )
        )

    return (

        out_idx,

        out_dist,
    )


# =============================================================================
# PCA SIMILARITY ON SPATIAL CANDIDATES
# =============================================================================

def cosine_to_neighbor_matrix(

    pca_unit,

    neighbor_idx,

    chunk_size,
):

    n, k = (
        neighbor_idx.shape
    )

    result = np.empty(

        (
            n,
            k,
        ),

        dtype=np.float32,
    )

    for start in tqdm(

        range(
            0,
            n,
            chunk_size,
        ),

        desc=
            "PCA cosine on spatial candidates",
    ):

        end = min(

            start
            +
            chunk_size,

            n,
        )

        focal = (
            pca_unit[
                start:end
            ]
        )

        idx = (
            neighbor_idx[
                start:end
            ]
        )

        neigh = (
            pca_unit[
                idx
            ]
        )

        result[
            start:end
        ] = (

            np.einsum(

                "bd,bkd->bk",

                focal,

                neigh,

                optimize=True,
            )

            .astype(
                np.float32,
                copy=False,
            )
        )

    np.clip(

        result,

        -1.0,

        1.0,

        out=
            result,
    )

    return result


# =============================================================================
# SOFT MULTI-SCALE SPATIAL GRAPH
# =============================================================================

def build_scale_graphs(

    neighbor_idx,

    neighbor_dist,

    candidate_cosine,

    scales,

    expr_temperature,
):

    n = (
        neighbor_idx.shape[0]
    )

    graphs = []

    log(
        "=" * 80
    )

    log(
        "BUILD SOFT MULTI-SCALE AFFINITY"
    )

    log(
        "=" * 80
    )

    for k in scales:

        if (
            k
            >
            neighbor_idx.shape[1]
        ):

            raise ValueError(

                f"Scale {k} exceeds "
                f"available neighbor count "
                f"{neighbor_idx.shape[1]}"
            )

        idx = (
            neighbor_idx[
                :,
                :k
            ]
        )

        dist = (

            neighbor_dist[
                :,
                :k
            ]

            .astype(
                np.float32,
                copy=False,
            )
        )

        cos = (

            candidate_cosine[
                :,
                :k
            ]

            .astype(
                np.float32,
                copy=False,
            )
        )

        # ---------------------------------------------------------------------
        # Adaptive spatial kernel
        #
        # Each spot uses the kth-neighbour distance as its local bandwidth.
        # ---------------------------------------------------------------------

        bandwidth = (

            dist[
                :,
                -1
            ]

            .astype(
                np.float32,
                copy=True,
            )
        )

        positive = (

            bandwidth
            >
            0
        )

        if np.any(
            positive
        ):

            fallback = float(

                np.median(

                    bandwidth[
                        positive
                    ]
                )
            )

        else:

            fallback = 1.0

        bandwidth[
            ~positive
        ] = fallback

        bandwidth = np.maximum(

            bandwidth,

            np.float32(
                1e-12
            ),
        )

        spatial_w = (

            np.exp(

                -0.5

                *

                (
                    dist
                    /
                    bandwidth[
                        :,
                        None
                    ]
                )
                **
                2
            )

            .astype(
                np.float32,
                copy=False,
            )
        )

        # ---------------------------------------------------------------------
        # Expression affinity
        #
        # cosine = 1 -> weight 1
        # lower similarity -> smooth exponential decay
        # ---------------------------------------------------------------------

        expression_w = (

            np.exp(

                (
                    cos
                    -
                    1.0
                )

                /

                expr_temperature
            )

            .astype(
                np.float32,
                copy=False,
            )
        )

        weights = (

            spatial_w

            *

            expression_w
        )

        row_sum = (

            np.sum(

                weights,

                axis=1,

                dtype=np.float64,
            )

            .astype(
                np.float32
            )
        )

        bad = (

            (~np.isfinite(
                row_sum
            ))

            |

            (
                row_sum
                <=
                0
            )
        )

        if np.any(
            bad
        ):

            weights[
                bad
            ] = 1.0

            row_sum[
                bad
            ] = float(
                k
            )

        weights /= (

            row_sum[
                :,
                None
            ]
        )

        indptr = np.arange(

            0,

            (
                n
                +
                1
            )
            *
            k,

            k,

            dtype=np.int64,
        )

        graph = sp.csr_matrix(

            (

                weights.reshape(
                    -1
                ),

                idx.reshape(
                    -1
                ).astype(
                    np.int32,
                    copy=False,
                ),

                indptr,
            ),

            shape=(
                n,
                n,
            ),

            dtype=np.float32,
        )

        graphs.append(
            graph
        )

        log(
            f"scale={k}: "
            f"nnz={graph.nnz:,}"
        )

    return graphs


# =============================================================================
# GENE-SPECIFIC STATISTICS
# =============================================================================

def column_pearson(
    x,
    y,
):

    """
    Pearson correlation between corresponding columns.

    x: spots x genes
    y: spots x genes
    """

    n = (
        x.shape[0]
    )

    sx = np.sum(

        x,

        axis=0,

        dtype=np.float64,
    )

    sy = np.sum(

        y,

        axis=0,

        dtype=np.float64,
    )

    sxx = np.sum(

        x
        *
        x,

        axis=0,

        dtype=np.float64,
    )

    syy = np.sum(

        y
        *
        y,

        axis=0,

        dtype=np.float64,
    )

    sxy = np.sum(

        x
        *
        y,

        axis=0,

        dtype=np.float64,
    )

    cov = (

        sxy

        -

        (
            sx
            *
            sy
            /
            n
        )
    )

    vx = np.maximum(

        sxx

        -

        (
            sx
            *
            sx
            /
            n
        ),

        0.0,
    )

    vy = np.maximum(

        syy

        -

        (
            sy
            *
            sy
            /
            n
        ),

        0.0,
    )

    denom = np.sqrt(

        vx
        *
        vy
    )

    r = np.zeros(

        x.shape[1],

        dtype=np.float64,
    )

    valid = (

        denom
        >
        0
    )

    r[
        valid
    ] = (

        cov[
            valid
        ]

        /

        denom[
            valid
        ]
    )

    r = np.clip(

        r,

        -1.0,

        1.0,
    )

    r[
        ~np.isfinite(
            r
        )
    ] = 0.0

    return (

        r.astype(
            np.float32
        )
    )


def softmax_scales(

    coherence,

    temperature,
):

    z = (

        coherence.astype(
            np.float64
        )

        /

        float(
            temperature
        )
    )

    z -= np.max(

        z,

        axis=1,

        keepdims=True,
    )

    e = np.exp(
        z
    )

    denom = np.sum(

        e,

        axis=1,

        keepdims=True,
    )

    denom[
        denom
        ==
        0
    ] = 1.0

    return (

        (
            e
            /
            denom
        )

        .astype(
            np.float32
        )
    )


# =============================================================================
# ANNOTATION AGGREGATION
#
# Annotation is NEVER used to construct SGK.
# =============================================================================

def make_annotation_membership(

    annotation_values,
):

    if annotation_values is None:

        return (
            None,
            None,
        )

    clean = np.asarray([

        "__MISSING__"

        if pd.isna(
            x
        )

        else

        str(
            x
        )

        for x
        in annotation_values

    ], dtype=object)

    # Preserve first-occurrence order.
    names = (

        pd.unique(
            clean
        )

        .astype(
            str
        )
    )

    code_map = {

        name:
            i

        for i, name
        in enumerate(
            names
        )
    }

    codes = np.asarray([

        code_map[
            str(
                x
            )
        ]

        for x in clean

    ], dtype=np.int32)

    membership = sp.csr_matrix(

        (

            np.ones(

                len(
                    codes
                ),

                dtype=np.float32,
            ),

            (

                np.arange(

                    len(
                        codes
                    ),

                    dtype=np.int64,
                ),

                codes,
            ),
        ),

        shape=(

            len(
                codes
            ),

            len(
                names
            ),
        ),

        dtype=np.float32,
    )

    return (

        names,

        membership,
    )


# =============================================================================
# HDF5 OUTPUT
# =============================================================================

def create_output_h5(

    path,

    genes,

    spots,

    annotations,

    annotation_names,

    scales,

    pca_n,

    params_json,
):

    string_dtype = (
        h5py.string_dtype(
            encoding="utf-8"
        )
    )

    h5 = h5py.File(

        path,

        "w",
    )

    h5.attrs[
        "method_version"
    ] = METHOD_VERSION

    h5.attrs[
        "kernel_definition"
    ] = "P_spot_given_gene"

    h5.attrs[
        "mass_conserving"
    ] = True

    h5.attrs[
        "annotation_free_core"
    ] = True

    h5.attrs[
        "parameters_json"
    ] = params_json

    h5.attrs[
        "pca_n"
    ] = int(
        pca_n
    )

    h5.create_dataset(

        "genes",

        data=np.asarray(

            genes,

            dtype=object,
        ),

        dtype=
            string_dtype,
    )

    h5.create_dataset(

        "spots",

        data=np.asarray(

            spots,

            dtype=object,
        ),

        dtype=
            string_dtype,
    )

    h5.create_dataset(

        "scales",

        data=np.asarray(

            scales,

            dtype=np.int32,
        ),
    )

    if annotations is not None:

        h5.create_dataset(

            "annotation",

            data=np.asarray(

                annotations,

                dtype=object,
            ),

            dtype=
                string_dtype,
        )

    if annotation_names is not None:

        h5.create_dataset(

            "annotation_names",

            data=np.asarray(

                annotation_names,

                dtype=object,
            ),

            dtype=
                string_dtype,
        )

    n_genes = (
        len(
            genes
        )
    )

    n_spots = (
        len(
            spots
        )
    )

    n_scales = (
        len(
            scales
        )
    )

    # -------------------------------------------------------------------------
    # Main SGK matrix
    #
    # gene x spot
    # -------------------------------------------------------------------------

    h5.create_dataset(

        "P_spot_given_gene",

        shape=(

            n_genes,

            n_spots,
        ),

        dtype=np.float32,

        chunks=(

            min(
                32,
                n_genes,
            ),

            min(
                2048,
                n_spots,
            ),
        ),

        compression=
            "gzip",

        compression_opts=
            1,

        shuffle=True,
    )

    h5.create_dataset(

        "reliability",

        shape=(
            n_genes,
        ),

        dtype=np.float32,
    )

    h5.create_dataset(

        "observed_fraction",

        shape=(
            n_genes,
        ),

        dtype=np.float32,
    )

    h5.create_dataset(

        "global_mean_expression",

        shape=(
            n_genes,
        ),

        dtype=np.float32,
    )

    h5.create_dataset(

        "scale_coherence",

        shape=(

            n_genes,

            n_scales,
        ),

        dtype=np.float32,
    )

    h5.create_dataset(

        "scale_weights",

        shape=(

            n_genes,

            n_scales,
        ),

        dtype=np.float32,
    )

    if annotation_names is not None:

        h5.create_dataset(

            "P_annotation_given_gene",

            shape=(

                n_genes,

                len(
                    annotation_names
                ),
            ),

            dtype=np.float32,

            chunks=(

                min(
                    256,
                    n_genes,
                ),

                max(

                    1,

                    min(

                        256,

                        len(
                            annotation_names
                        ),
                    ),
                ),
            ),

            compression=
                "gzip",

            compression_opts=
                1,

            shuffle=True,
        )

    return h5


# =============================================================================
# SGK COMPUTATION
# =============================================================================

def compute_sgk(

    adata,

    graphs,

    scales,

    annotation_membership,

    output_h5,

    gene_block,

    scale_temperature,

    profile_power,
):

    x_sparse = (

        ensure_csr_float32(
            adata.X
        )
    )

    n_spots, n_genes = (
        x_sparse.shape
    )

    max_mass_error = 0.0

    min_probability = (
        math.inf
    )

    max_probability = 0.0

    zero_informative_genes = 0

    uniform = np.float32(

        1.0
        /
        n_spots
    )

    # Annotation aggregation is a derived output from the
    # mass-conserving P(spot|gene) kernel. Accumulate annotation
    # mass in float64 to avoid ~1e-4 cumulative float32 error
    # across tens of thousands of spatial spots.
    if annotation_membership is not None:

        annotation_membership64 = (
            annotation_membership.astype(
                np.float64
            )
        )

    else:

        annotation_membership64 = None

    log(
        "=" * 80
    )

    log(
        "COMPUTE SGK P(spot|gene)"
    )

    log(
        "=" * 80
    )

    for start in tqdm(

        range(

            0,

            n_genes,

            gene_block,
        ),

        desc=
            "SGK gene blocks",
    ):

        end = min(

            start
            +
            gene_block,

            n_genes,
        )

        b = (
            end
            -
            start
        )

        # ---------------------------------------------------------------------
        # Expression block:
        #
        # spots x genes
        # ---------------------------------------------------------------------

        x = (

            x_sparse[
                :,
                start:end
            ]

            .toarray()

            .astype(
                np.float32,
                copy=False,
            )
        )

        global_mean = (

            np.mean(

                x,

                axis=0,

                dtype=np.float64,
            )

            .astype(
                np.float32
            )
        )

        observed_fraction = (

            np.mean(

                x
                >
                0,

                axis=0,

                dtype=np.float64,
            )

            .astype(
                np.float32
            )
        )

        # ---------------------------------------------------------------------
        # Local smoothing at each scale
        # ---------------------------------------------------------------------

        smooth_list = []

        coherence = np.empty(

            (
                b,
                len(
                    graphs
                ),
            ),

            dtype=np.float32,
        )

        for m, graph in enumerate(
            graphs
        ):

            h = (

                graph.dot(
                    x
                )

                .astype(
                    np.float32,
                    copy=False,
                )
            )

            smooth_list.append(
                h
            )

            # Leave-self-out local predictive correlation.
            coherence[
                :,
                m
            ] = column_pearson(

                x,

                h,
            )

        # ---------------------------------------------------------------------
        # Gene-specific scale weights
        # ---------------------------------------------------------------------

        scale_weights = (
            softmax_scales(

                coherence,

                scale_temperature,
            )
        )

        combined = np.zeros_like(

            x,

            dtype=np.float32,
        )

        for m, h in enumerate(
            smooth_list
        ):

            combined += (

                h

                *

                scale_weights[
                    :,
                    m
                ][
                    None,
                    :
                ]
            )

        # ---------------------------------------------------------------------
        # Reliability
        #
        # rho_g = weighted positive leave-self-out local correlation.
        #
        # rho=0 -> uniform spatial prior.
        # rho=1 -> fully informative spatial profile.
        # ---------------------------------------------------------------------

        coherence_positive = np.clip(

            coherence,

            0.0,

            1.0,
        )

        reliability = (

            np.sum(

                scale_weights

                *

                coherence_positive,

                axis=1,

                dtype=np.float64,
            )

            .astype(
                np.float32
            )
        )

        reliability = np.clip(

            reliability,

            0.0,

            1.0,
        )

        # ---------------------------------------------------------------------
        # Positive spatial enrichment
        #
        # H_gs / global_mean_g - 1
        #
        # Only regions above the global expectation contribute to the
        # informative component.
        # ---------------------------------------------------------------------

        denom = np.maximum(

            global_mean,

            np.float32(
                1e-8
            ),
        )

        enrichment = (

            combined

            /

            denom[
                None,
                :
            ]

            -

            1.0
        )

        np.maximum(

            enrichment,

            0.0,

            out=
                enrichment,
        )

        if (
            profile_power
            !=
            1.0
        ):

            enrichment = (

                np.power(

                    enrichment,

                    np.float32(
                        profile_power
                    ),
                )

                .astype(
                    np.float32,
                    copy=False,
                )
            )

        enrichment_sum = np.sum(

            enrichment,

            axis=0,

            dtype=np.float64,
        )

        informative = (

            enrichment_sum
            >
            0
        )

        q = np.empty_like(

            enrichment,

            dtype=np.float32,
        )

        # ---------------------------------------------------------------------
        # Informative component q(s|g)
        # ---------------------------------------------------------------------

        if np.any(
            informative
        ):

            q[
                :,
                informative
            ] = (

                enrichment[
                    :,
                    informative
                ]

                /

                enrichment_sum[
                    informative
                ][
                    None,
                    :
                ]
            ).astype(
                np.float32,
                copy=False,
            )

        # ---------------------------------------------------------------------
        # No informative spatial profile -> uniform background
        # ---------------------------------------------------------------------

        if np.any(
            ~informative
        ):

            q[
                :,
                ~informative
            ] = uniform

            reliability[
                ~informative
            ] = 0.0

            zero_informative_genes += int(

                np.sum(
                    ~informative
                )
            )

        # ---------------------------------------------------------------------
        # Reliability shrinkage
        #
        # P(s|g) =
        #   rho_g * q(s|g)
        #   +
        #   (1-rho_g) * 1/N
        # ---------------------------------------------------------------------

        p = (

            q

            *

            reliability[
                None,
                :
            ]

            +

            uniform

            *

            (
                1.0

                -

                reliability[
                    None,
                    :
                ]
            )
        ).astype(
            np.float32,
            copy=False,
        )

        # ---------------------------------------------------------------------
        # Exact final mass normalization
        # ---------------------------------------------------------------------

        mass = np.sum(

            p,

            axis=0,

            dtype=np.float64,
        )

        p /= (

            mass[
                None,
                :
            ]

            .astype(
                np.float32
            )
        )

        mass_after = np.sum(

            p,

            axis=0,

            dtype=np.float64,
        )

        block_mass_error = float(

            np.max(

                np.abs(

                    mass_after
                    -
                    1.0
                )
            )
        )

        max_mass_error = max(

            max_mass_error,

            block_mass_error,
        )

        min_probability = min(

            min_probability,

            float(
                np.min(
                    p
                )
            ),
        )

        max_probability = max(

            max_probability,

            float(
                np.max(
                    p
                )
            ),
        )

        # ---------------------------------------------------------------------
        # Write gene x spot
        # ---------------------------------------------------------------------

        output_h5[
            "P_spot_given_gene"
        ][
            start:end,
            :
        ] = (
            p.T
        )

        output_h5[
            "reliability"
        ][
            start:end
        ] = reliability

        output_h5[
            "observed_fraction"
        ][
            start:end
        ] = observed_fraction

        output_h5[
            "global_mean_expression"
        ][
            start:end
        ] = global_mean

        output_h5[
            "scale_coherence"
        ][
            start:end,
            :
        ] = coherence

        output_h5[
            "scale_weights"
        ][
            start:end,
            :
        ] = scale_weights

        # ---------------------------------------------------------------------
        # Optional annotation aggregation
        #
        # This occurs AFTER P(spot|gene) has been fixed.
        # ---------------------------------------------------------------------

        if (
            annotation_membership64
            is not None
        ):

            # -------------------------------------------------------------
            # Float64 accumulation is intentional here.
            #
            # P(spot|gene) remains the authoritative SGK kernel. The
            # annotation kernel is a deterministic aggregation:
            #
            #   P(a|g) = sum_{s in a} P(s|g)
            #
            # Accumulating in float32 over many spots can introduce
            # ~1e-4 mass error, so aggregation is performed in float64
            # and only the final 25-dimensional vector is stored as
            # float32.
            # -------------------------------------------------------------

            annotation_mass = (

                annotation_membership64
                .T

                .dot(
                    p.astype(
                        np.float64,
                        copy=False,
                    )
                )

                .T
            )

            annotation_mass_sum = np.sum(

                annotation_mass,

                axis=1,

                keepdims=True,

                dtype=np.float64,
            )

            annotation_mass /= (
                annotation_mass_sum
            )

            output_h5[
                "P_annotation_given_gene"
            ][
                start:end,
                :
            ] = (

                annotation_mass.astype(
                    np.float32,
                    copy=False,
                )
            )

        del (
            x,
            smooth_list,
            combined,
            enrichment,
            q,
            p,
        )

        gc.collect()

    output_h5.flush()

    return {

        "max_mass_error":
            max_mass_error,

        "min_probability":
            min_probability,

        "max_probability":
            max_probability,

        "zero_informative_genes":
            zero_informative_genes,
    }


# =============================================================================
# GENE METRICS
# =============================================================================

def write_gene_metrics(

    h5_path,

    out_path,
):

    with h5py.File(

        h5_path,

        "r",

    ) as h5:

        genes = decode_strings(

            h5[
                "genes"
            ][:]
        )

        scales = np.asarray(

            h5[
                "scales"
            ][:],

            dtype=int,
        )

        reliability = np.asarray(

            h5[
                "reliability"
            ][:],

            dtype=np.float32,
        )

        observed_fraction = np.asarray(

            h5[
                "observed_fraction"
            ][:],

            dtype=np.float32,
        )

        global_mean = np.asarray(

            h5[
                "global_mean_expression"
            ][:],

            dtype=np.float32,
        )

        coherence = np.asarray(

            h5[
                "scale_coherence"
            ][:],

            dtype=np.float32,
        )

        weights = np.asarray(

            h5[
                "scale_weights"
            ][:],

            dtype=np.float32,
        )

    df = pd.DataFrame({

        "gene":
            genes,

        "reliability":
            reliability,

        "observed_fraction":
            observed_fraction,

        "global_mean_expression":
            global_mean,
    })

    for j, k in enumerate(
        scales
    ):

        df[
            f"coherence_k{k}"
        ] = (
            coherence[
                :,
                j
            ]
        )

        df[
            f"weight_k{k}"
        ] = (
            weights[
                :,
                j
            ]
        )

    df.to_csv(

        out_path,

        sep="\t",

        index=False,
    )


# =============================================================================
# ANNOTATION TABLE
# =============================================================================

def write_annotation_table(

    h5_path,

    out_path,
):

    with h5py.File(

        h5_path,

        "r",

    ) as h5:

        if (
            "P_annotation_given_gene"
            not in
            h5
        ):

            return

        genes = decode_strings(

            h5[
                "genes"
            ][:]
        )

        annotations = decode_strings(

            h5[
                "annotation_names"
            ][:]
        )

        matrix = np.asarray(

            h5[
                "P_annotation_given_gene"
            ][:],

            dtype=np.float32,
        )

    df = pd.DataFrame(

        matrix,

        columns=
            annotations,
    )

    df.insert(

        0,

        "gene",

        genes,
    )

    df.to_csv(

        out_path,

        sep="\t",

        index=False,

        compression=
            "gzip",
    )


# =============================================================================
# MANIFEST
# =============================================================================

def write_manifest(

    path,

    args,

    scales,

    pca_n_actual,

    n_spots,

    n_genes,

    annotation_n,

    source_species,

    sgk_file,

    pca_file,

    qc,

    input_hash,
):

    rows = [

        (
            "method_version",
            METHOD_VERSION,
        ),

        (
            "backend",
            "deterministic_soft_multiscale_spatial_gene_kernel",
        ),

        (
            "kernel",
            "P_spot_given_gene",
        ),

        (
            "annotation_free_core",
            True,
        ),

        (
            "mass_conserving",
            True,
        ),

        (
            "input_h5ad",
            args.h5ad,
        ),

        (
            "input_h5ad_sha256",
            input_hash,
        ),

        (
            "data_layer",
            args.data_layer,
        ),

        (
            "annotation_column",

            args.annotation

            if args.annotation

            else "NONE",
        ),

        (
            "homolog_file",

            args.homolog_file

            if args.homolog_file

            else "NONE",
        ),

        (
            "source_species_column",
            source_species,
        ),

        (
            "seed",
            args.seed,
        ),

        (
            "min_gene_cells",
            args.min_gene_cells,
        ),

        (
            "HVG_n",
            args.hvg_n,
        ),

        (
            "PCA_n",
            pca_n_actual,
        ),

        (
            "spatial_scales",
            ",".join(
                map(
                    str,
                    scales,
                )
            ),
        ),

        (
            "expression_affinity_temperature",
            args.expr_temperature,
        ),

        (
            "scale_softmax_temperature",
            args.scale_temperature,
        ),

        (
            "profile_power",
            args.profile_power,
        ),

        (
            "reliability",
            "weighted_positive_leave_self_out_local_Pearson",
        ),

        (
            "background",
            "uniform_over_spots",
        ),

        (
            "gene_block",
            args.gene_block,
        ),

        (
            "neighbor_chunk",
            args.neighbor_chunk,
        ),

        (
            "spot_n",
            n_spots,
        ),

        (
            "gene_n",
            n_genes,
        ),

        (
            "annotation_n",
            annotation_n,
        ),

        (
            "max_mass_error",
            qc[
                "max_mass_error"
            ],
        ),

        (
            "min_probability",
            qc[
                "min_probability"
            ],
        ),

        (
            "max_probability",
            qc[
                "max_probability"
            ],
        ),

        (
            "zero_informative_genes",
            qc[
                "zero_informative_genes"
            ],
        ),

        (
            "sgk_file",
            str(
                sgk_file
            ),
        ),

        (
            "sgk_file_sha256",
            sha256_file(
                sgk_file
            ),
        ),

        (
            "pca_file",
            str(
                pca_file
            ),
        ),

        (
            "python_version",
            platform.python_version(),
        ),

        (
            "numpy_version",
            np.__version__,
        ),

        (
            "scipy_version",
            scipy.__version__,
        ),

        (
            "scanpy_version",
            safe_version(
                "scanpy"
            ),
        ),

        (
            "sklearn_version",
            safe_version(
                "scikit-learn"
            ),
        ),

        (
            "h5py_version",
            safe_version(
                "h5py"
            ),
        ),
    ]

    pd.DataFrame(

        rows,

        columns=[
            "key",
            "value",
        ],

    ).to_csv(

        path,

        sep="\t",

        index=False,
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    parser = argparse.ArgumentParser(

        description=(

            "LCSR deterministic soft "
            "multi-scale Spatial Gene Kernel"
        )
    )

    parser.add_argument(

        "--h5ad",

        required=True,
    )

    parser.add_argument(

        "--data-layer",

        default="count",
    )

    parser.add_argument(

        "--annotation",

        default=None,
    )

    parser.add_argument(

        "--homolog-file",

        default=None,
    )

    parser.add_argument(

        "--out-dir",

        required=True,
    )

    parser.add_argument(

        "--prefix",

        required=True,
    )

    parser.add_argument(

        "--seed",

        type=int,

        default=
            SEED,
    )

    parser.add_argument(

        "--min-gene-cells",

        type=int,

        default=
            DEFAULT_MIN_GENE_CELLS,
    )

    parser.add_argument(

        "--hvg-n",

        type=int,

        default=
            DEFAULT_HVG_N,
    )

    parser.add_argument(

        "--pca-n",

        type=int,

        default=
            DEFAULT_PCA_N,
    )

    parser.add_argument(

        "--scales",

        default=",".join(

            map(
                str,
                DEFAULT_SCALES,
            )
        ),

        help=(

            "Comma-separated spatial "
            "kNN scales, e.g. 21,51,101"
        ),
    )

    parser.add_argument(

        "--expr-temperature",

        type=float,

        default=
            DEFAULT_EXPR_TEMPERATURE,
    )

    parser.add_argument(

        "--scale-temperature",

        type=float,

        default=
            DEFAULT_SCALE_TEMPERATURE,
    )

    parser.add_argument(

        "--profile-power",

        type=float,

        default=
            DEFAULT_PROFILE_POWER,
    )

    parser.add_argument(

        "--gene-block",

        type=int,

        default=
            DEFAULT_GENE_BLOCK,
    )

    parser.add_argument(

        "--neighbor-chunk",

        type=int,

        default=
            DEFAULT_NEIGHBOR_CHUNK,
    )

    parser.add_argument(

        "--hash-input",

        action=
            "store_true",
    )

    args = (
        parser.parse_args()
    )

    # -------------------------------------------------------------------------
    # Parameter validation
    # -------------------------------------------------------------------------

    if (
        args.expr_temperature
        <=
        0
    ):

        raise ValueError(
            "--expr-temperature must be > 0"
        )

    if (
        args.scale_temperature
        <=
        0
    ):

        raise ValueError(
            "--scale-temperature must be > 0"
        )

    if (
        args.profile_power
        <=
        0
    ):

        raise ValueError(
            "--profile-power must be > 0"
        )

    if (
        args.gene_block
        <
        1
    ):

        raise ValueError(
            "--gene-block must be >= 1"
        )

    scales = parse_scales(
        args.scales
    )

    set_seed(
        args.seed
    )

    # -------------------------------------------------------------------------
    # Output paths
    # -------------------------------------------------------------------------

    out_dir = Path(
        args.out_dir
    )

    out_dir.mkdir(

        parents=True,

        exist_ok=True,
    )

    prefix = (
        args.prefix
    )

    sgk_file = (

        out_dir

        /

        f"{prefix}.sgk.h5"
    )

    pca_file = (

        out_dir

        /

        f"{prefix}.pca.npy"
    )

    gene_file = (

        out_dir

        /

        f"{prefix}.genes.tsv"
    )

    spot_file = (

        out_dir

        /

        f"{prefix}.spots.tsv"
    )

    metrics_file = (

        out_dir

        /

        f"{prefix}.gene_metrics.tsv"
    )

    annotation_file = (

        out_dir

        /

        f"{prefix}.annotation_kernel.tsv.gz"
    )

    manifest_file = (

        out_dir

        /

        f"{prefix}.manifest.tsv"
    )

    qc_file = (

        out_dir

        /

        f"{prefix}.mass_qc.tsv"
    )

    # -------------------------------------------------------------------------
    # Header
    # -------------------------------------------------------------------------

    log(
        "=" * 80
    )

    log(
        "LCSR SGK"
    )

    log(
        "Deterministic Soft Multi-scale "
        "Spatial Gene Kernel"
    )

    log(
        "=" * 80
    )

    log(
        f"METHOD_VERSION = "
        f"{METHOD_VERSION}"
    )

    log(
        f"scales = "
        f"{scales}"
    )

    log(
        "neural-network dependency = NO"
    )

    log(
        "annotation used in kernel "
        "construction = NO"
    )

    start_time = (
        time.time()
    )

    # -------------------------------------------------------------------------
    # Preprocessing / PCA
    # -------------------------------------------------------------------------

    (
        adata,
        latent_pca,
        latent_pca_unit,
    ) = load_and_preprocess(

        args.h5ad,

        args.data_layer,

        args.min_gene_cells,

        args.hvg_n,

        args.pca_n,

        args.seed,
    )

    coords = np.asarray(

        adata.obsm[
            "spatial"
        ],

        dtype=np.float64,
    )

    spots_before = np.asarray(

        adata.obs_names.astype(
            str
        )
    )

    # -------------------------------------------------------------------------
    # Capture annotation.
    #
    # IMPORTANT:
    # It will NOT enter the SGK graph or probability model.
    # -------------------------------------------------------------------------

    if (
        args.annotation
        is not None
    ):

        if (
            args.annotation
            not in
            adata.obs.columns
        ):

            raise RuntimeError(

                f"Annotation column "
                f"{args.annotation!r} "
                f"not found in adata.obs"
            )

        annotations = np.asarray([

            "__MISSING__"

            if pd.isna(
                x
            )

            else

            str(
                x
            )

            for x in
            adata.obs[
                args.annotation
            ].values

        ], dtype=object)

    else:

        annotations = None

    # -------------------------------------------------------------------------
    # Spatial/PCA kernel construction
    #
    # Built BEFORE homolog conversion because homolog mapping is gene-only.
    # -------------------------------------------------------------------------

    max_k = max(
        scales
    )

    (
        neighbor_idx,
        neighbor_dist,
    ) = build_spatial_neighbors(

        coords,

        max_k,
    )

    candidate_cosine = (
        cosine_to_neighbor_matrix(

            latent_pca_unit,

            neighbor_idx,

            args.neighbor_chunk,
        )
    )

    graphs = build_scale_graphs(

        neighbor_idx,

        neighbor_dist,

        candidate_cosine,

        scales,

        args.expr_temperature,
    )

    del (
        neighbor_idx,
        neighbor_dist,
        candidate_cosine,
        latent_pca_unit,
    )

    gc.collect()

    # -------------------------------------------------------------------------
    # Homolog conversion
    # -------------------------------------------------------------------------

    (
        adata,
        source_species,
    ) = apply_homolog_conversion(

        adata,

        args.homolog_file,
    )

    # -------------------------------------------------------------------------
    # Remove mitochondrial genes
    # -------------------------------------------------------------------------

    mito_keep = (
        non_mito_mask(

            adata.var_names.astype(
                str
            )
        )
    )

    adata = (

        adata[
            :,
            mito_keep
        ]

        .copy()
    )

    adata.X = (
        ensure_csr_float32(
            adata.X
        )
    )

    genes = np.asarray(

        adata.var_names.astype(
            str
        )
    )

    spots = np.asarray(

        adata.obs_names.astype(
            str
        )
    )

    if not np.array_equal(

        spots,

        spots_before,
    ):

        raise RuntimeError(
            "Spot order changed during "
            "gene-only processing"
        )

    log(
        f"final spots = "
        f"{len(spots):,}"
    )

    log(
        f"final genes = "
        f"{len(genes):,}"
    )

    # -------------------------------------------------------------------------
    # Save stable PCA
    # -------------------------------------------------------------------------

    np.save(

        pca_file,

        latent_pca,

        allow_pickle=False,
    )

    # -------------------------------------------------------------------------
    # Annotation membership for post-kernel aggregation
    # -------------------------------------------------------------------------

    (
        annotation_names,
        annotation_membership,
    ) = make_annotation_membership(
        annotations
    )

    params_dict = {

        "method_version":
            METHOD_VERSION,

        "seed":
            args.seed,

        "hvg_n":
            args.hvg_n,

        "pca_n":
            int(
                latent_pca.shape[1]
            ),

        "scales":
            list(
                scales
            ),

        "expr_temperature":
            args.expr_temperature,

        "scale_temperature":
            args.scale_temperature,

        "profile_power":
            args.profile_power,

        "reliability":
            "weighted_positive_leave_self_out_local_Pearson",

        "background":
            "uniform_over_spots",
    }

    # -------------------------------------------------------------------------
    # Compute SGK
    # -------------------------------------------------------------------------

    with create_output_h5(

        sgk_file,

        genes,

        spots,

        annotations,

        annotation_names,

        scales,

        latent_pca.shape[1],

        json.dumps(

            params_dict,

            sort_keys=True,
        ),

    ) as h5:

        qc = compute_sgk(

            adata,

            graphs,

            scales,

            annotation_membership,

            h5,

            args.gene_block,

            args.scale_temperature,

            args.profile_power,
        )

    # -------------------------------------------------------------------------
    # Simple index files
    # -------------------------------------------------------------------------

    pd.DataFrame({

        "gene":
            genes,

    }).to_csv(

        gene_file,

        sep="\t",

        index=False,
    )

    spot_df = pd.DataFrame({

        "spot":
            spots,
    })

    if annotations is not None:

        spot_df[
            "annotation"
        ] = annotations

    spot_df.to_csv(

        spot_file,

        sep="\t",

        index=False,
    )

    # -------------------------------------------------------------------------
    # Metrics / annotation kernel
    # -------------------------------------------------------------------------

    write_gene_metrics(

        sgk_file,

        metrics_file,
    )

    if annotation_names is not None:

        write_annotation_table(

            sgk_file,

            annotation_file,
        )

    # -------------------------------------------------------------------------
    # Mass QC
    # -------------------------------------------------------------------------

    pd.DataFrame([

        qc

    ]).to_csv(

        qc_file,

        sep="\t",

        index=False,
    )

    # -------------------------------------------------------------------------
    # Manifest
    # -------------------------------------------------------------------------

    input_hash = (

        sha256_file(
            args.h5ad
        )

        if args.hash_input

        else

        "NOT_CALCULATED"
    )

    write_manifest(

        manifest_file,

        args,

        scales,

        latent_pca.shape[1],

        len(
            spots
        ),

        len(
            genes
        ),

        0

        if annotation_names is None

        else

        len(
            annotation_names
        ),

        source_species,

        sgk_file,

        pca_file,

        qc,

        input_hash,
    )

    elapsed = (

        time.time()
        -
        start_time

    ) / 60.0

    # -------------------------------------------------------------------------
    # Final
    # -------------------------------------------------------------------------

    log()

    log(
        "=" * 80
    )

    log(
        "SGK COMPLETE"
    )

    log(
        "=" * 80
    )

    log(
        f"P(spot|gene) = "
        f"{sgk_file}"
    )

    if annotation_names is not None:

        log(
            f"P(annotation|gene) = "
            f"{annotation_file}"
        )

    log(
        f"gene metrics = "
        f"{metrics_file}"
    )

    log(
        f"manifest = "
        f"{manifest_file}"
    )

    log(
        f"mass QC = "
        f"{qc_file}"
    )

    log(
        f"elapsed_minutes = "
        f"{elapsed:.2f}"
    )

    log(
        f"max_mass_error = "
        f"{qc['max_mass_error']:.8g}"
    )

    log(
        "zero_informative_genes = "
        f"{qc['zero_informative_genes']}"
    )

    log(
        "SGK_COMPUTE_GATE=PASS"
    )


if __name__ == "__main__":

    main()
