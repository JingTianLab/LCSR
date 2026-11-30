#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LCSR gss.py
===========

Standalone Gene Spatial Specificity (GSS) computation for LCSR.

The numerical core is adapted from gsMap v1.73.7 source code:
  - find_latent_representation.py
  - GNN/adjacency_matrix.py
  - GNN/model.py
  - GNN/train.py
  - latent_to_gene.py

Upstream project:
  JianYang-Lab/gsMap
  https://github.com/JianYang-Lab/gsMap
  tag: v1.73.7

MIT License
Copyright (c) 2025 JianYang-Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

LCSR adaptations are limited to the standalone CLI, I/O, memory-mapped storage,
provenance manifest, and optional reference validation. The script does NOT
import or require the gsMap package at runtime.
"""

import argparse
import gc
import hashlib
import math
import platform
import random
import shutil
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scipy
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from scipy.stats import gmean, rankdata
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder
from torch_geometric.nn import GATConv
from tqdm import tqdm, trange


# =============================================================================
# VERSION / PROVENANCE
# =============================================================================

METHOD_VERSION = "LCSR_GSS_gsMap_v1.73.7_port_v1.0.0"

UPSTREAM_NAME = "gsMap"
UPSTREAM_VERSION = "v1.73.7"
UPSTREAM_REPO = "JianYang-Lab/gsMap"
UPSTREAM_LICENSE = "MIT"

SEED = 2024

GENE_NAME_COL = "HUMAN_GENE_SYM"


# =============================================================================
# FROZEN GSMAP v1.73.7 PARAMETERS
# =============================================================================

EPOCHS = 300

FEAT_HIDDEN1 = 256
FEAT_HIDDEN2 = 128
FEAT_CELL = 3000

GAT_HIDDEN1 = 64
GAT_HIDDEN2 = 30

P_DROP = 0.1

GAT_LR = 0.001
GCN_DECAY = 0.01

N_NEIGHBORS = 11

LABEL_W = 1.0
REC_W = 1.0

INPUT_PCA = True
N_COMPS = 300

WEIGHTED_ADJ = False

NHEADS = 3

VAR = False

CONVERGENCE_THRESHOLD = 1e-4

NUM_NEIGHBOUR = 21
NUM_NEIGHBOUR_SPATIAL = 101

RANK_DTYPE = np.float16
GSS_DTYPE = np.float16


# =============================================================================
# UTILITIES
# =============================================================================

def log(msg=""):
    print(
        msg,
        flush=True,
    )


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
    seed_value=SEED,
):

    torch.manual_seed(
        seed_value
    )

    np.random.seed(
        seed_value
    )

    random.seed(
        seed_value
    )

    if torch.cuda.is_available():

        torch.cuda.manual_seed(
            seed_value
        )

        torch.cuda.manual_seed_all(
            seed_value
        )


def resolve_device(
    name,
):

    if name == "auto":

        return torch.device(
            "cuda"
            if torch.cuda.is_available()
            else
            "cpu"
        )

    if (
        name == "cuda"
        and
        not torch.cuda.is_available()
    ):

        raise RuntimeError(
            "--device cuda requested but CUDA is unavailable"
        )

    return torch.device(
        name
    )


def build_params(
    args,
):

    return SimpleNamespace(

        data_layer=
            args.data_layer,

        annotation=
            args.annotation,

        epochs=
            EPOCHS,

        feat_hidden1=
            FEAT_HIDDEN1,

        feat_hidden2=
            FEAT_HIDDEN2,

        feat_cell=
            FEAT_CELL,

        gat_hidden1=
            GAT_HIDDEN1,

        gat_hidden2=
            GAT_HIDDEN2,

        p_drop=
            P_DROP,

        gat_lr=
            GAT_LR,

        gcn_decay=
            GCN_DECAY,

        n_neighbors=
            N_NEIGHBORS,

        label_w=
            LABEL_W,

        rec_w=
            REC_W,

        input_pca=
            INPUT_PCA,

        n_comps=
            N_COMPS,

        weighted_adj=
            WEIGHTED_ADJ,

        nheads=
            NHEADS,

        var=
            VAR,

        convergence_threshold=
            CONVERGENCE_THRESHOLD,

        hierarchically=
            False,

        pearson_residuals=
            args.pearson_residuals,

        num_neighbour=
            NUM_NEIGHBOUR,

        num_neighbour_spatial=
            NUM_NEIGHBOUR_SPATIAL,

        no_expression_fraction=
            args.no_expression_fraction,

        device=
            resolve_device(
                args.device
            ),
    )


# =============================================================================
# find_latent_representation.py
# =============================================================================

def preprocess_data(
    adata,
    params,
):

    adata.var_names_make_unique()

    if (
        params.data_layer
        in
        adata.layers.keys()
    ):

        log(
            f"Using data layer: "
            f"{params.data_layer}"
        )

        adata.X = (
            adata.layers[
                params.data_layer
            ].copy()
        )

    elif params.data_layer == "X":

        log(
            "Using data layer: X"
        )

        if (
            adata.X.dtype == "float32"
            or
            adata.X.dtype == "float64"
        ):

            log(
                "WARNING: X is floating-point; "
                "raw count data are recommended"
            )

    else:

        raise ValueError(
            f"Invalid data layer: "
            f"{params.data_layer}; "
            f"available layers="
            f"{list(adata.layers.keys())}"
        )

    if (
        params.data_layer
        in
        [
            "count",
            "counts",
            "X",
        ]
    ):

        log(
            "Selecting Seurat-v3 HVGs..."
        )

        sc.pp.highly_variable_genes(

            adata,

            flavor="seurat_v3",

            n_top_genes=
                params.feat_cell,
        )

        if params.pearson_residuals:

            sc.experimental.pp.normalize_pearson_residuals(

                adata,

                inplace=False,
            )

            pearson_residuals = (
                sc.experimental.pp
                .normalize_pearson_residuals(

                    adata,

                    inplace=False,

                    clip=10,
                )
            )

            adata.layers[
                "pearson_residuals"
            ] = (
                pearson_residuals[
                    "X"
                ]
            )

        sc.pp.normalize_total(

            adata,

            target_sum=1e4,
        )

        sc.pp.log1p(
            adata
        )

    elif (
        params.data_layer
        in
        adata.layers.keys()
    ):

        sc.pp.highly_variable_genes(

            adata,

            flavor="seurat",

            n_top_genes=
                params.feat_cell,
        )

    return adata


# =============================================================================
# GNN/adjacency_matrix.py
# =============================================================================

def cal_spatial_net(
    adata,
    n_neighbors=5,
    verbose=True,
):

    if verbose:

        log(
            "------Calculating spatial graph..."
        )

    coor = pd.DataFrame(

        adata.obsm[
            "spatial"
        ],

        index=
            adata.obs.index,
    )

    nbrs = NearestNeighbors(

        n_neighbors=
            n_neighbors

    ).fit(
        coor
    )

    distances, indices = (
        nbrs.kneighbors(
            coor
        )
    )

    n_cells, n_neighbors_actual = (
        indices.shape
    )

    cell_indices = np.arange(
        n_cells
    )

    cell1 = np.repeat(

        cell_indices,

        n_neighbors_actual,
    )

    cell2 = (
        indices.flatten()
    )

    distance = (
        distances.flatten()
    )

    knn_df = pd.DataFrame({

        "Cell1":
            cell1,

        "Cell2":
            cell2,

        "Distance":
            distance,
    })

    knn_df = (

        knn_df[
            knn_df[
                "Distance"
            ]
            >
            0
        ]

        .copy()
    )

    cell_id_map = dict(

        zip(

            cell_indices,

            coor.index,

            strict=False,
        )
    )

    knn_df[
        "Cell1"
    ] = (
        knn_df[
            "Cell1"
        ]
        .map(
            cell_id_map
        )
    )

    knn_df[
        "Cell2"
    ] = (
        knn_df[
            "Cell2"
        ]
        .map(
            cell_id_map
        )
    )

    return knn_df


def sparse_mx_to_torch_sparse_tensor(
    sparse_mx,
):

    sparse_mx = (

        sparse_mx

        .tocoo()

        .astype(
            np.float32
        )
    )

    indices = torch.from_numpy(

        np.vstack(
            (
                sparse_mx.row,
                sparse_mx.col,
            )
        )

        .astype(
            np.int64
        )
    )

    values = torch.from_numpy(
        sparse_mx.data
    )

    shape = torch.Size(
        sparse_mx.shape
    )

    return torch.sparse_coo_tensor(

        indices,

        values,

        shape,
    )


def preprocess_graph(
    adj,
):

    # Exact gsMap v1.73.7 adjacency orientation.

    adj = sp.coo_matrix(
        adj
    )

    adj_ = (

        adj

        +

        sp.eye(
            adj.shape[0]
        )
    )

    rowsum = (

        np.array(
            adj_.sum(1)
        )

        .flatten()
    )

    degree_mat_inv_sqrt = (

        sp.diags(

            np.power(

                rowsum,

                -0.5,
            )
        )
    )

    adj_normalized = (

        adj_

        .dot(
            degree_mat_inv_sqrt
        )

        .transpose()

        .dot(
            degree_mat_inv_sqrt
        )

        .tocoo()
    )

    return sparse_mx_to_torch_sparse_tensor(
        adj_normalized
    )


def construct_adjacency_matrix(
    adata,
    params,
    verbose=True,
):

    spatial_net = (
        cal_spatial_net(

            adata,

            n_neighbors=
                params.n_neighbors,

            verbose=
                verbose,
        )
    )

    if verbose:

        num_edges = (
            spatial_net.shape[0]
        )

        num_cells = (
            adata.n_obs
        )

        log(
            f"The graph contains "
            f"{num_edges:,} edges, "
            f"{num_cells:,} cells"
        )

        log(
            f"{num_edges / num_cells:.2f} "
            f"neighbors per cell on average"
        )

    cell_ids = {

        cell:
            idx

        for idx, cell
        in enumerate(
            adata.obs.index
        )
    }

    spatial_net[
        "Cell1"
    ] = (

        spatial_net[
            "Cell1"
        ]

        .map(
            cell_ids
        )
    )

    spatial_net[
        "Cell2"
    ] = (

        spatial_net[
            "Cell2"
        ]

        .map(
            cell_ids
        )
    )

    if params.weighted_adj:

        distance_normalized = (

            spatial_net[
                "Distance"
            ]

            /

            (
                spatial_net[
                    "Distance"
                ].max()

                +

                1
            )
        )

        weights = np.exp(

            -0.5

            *

            distance_normalized**2
        )

        adj_org = sp.coo_matrix(

            (

                weights,

                (
                    spatial_net[
                        "Cell1"
                    ],

                    spatial_net[
                        "Cell2"
                    ],
                ),
            ),

            shape=(
                adata.n_obs,
                adata.n_obs,
            ),
        )

    else:

        adj_org = sp.coo_matrix(

            (

                np.ones(
                    spatial_net.shape[0]
                ),

                (
                    spatial_net[
                        "Cell1"
                    ],

                    spatial_net[
                        "Cell2"
                    ],
                ),
            ),

            shape=(
                adata.n_obs,
                adata.n_obs,
            ),
        )

    adj_norm = preprocess_graph(
        adj_org
    )

    norm_value = (

        adj_org.shape[0] ** 2

        /

        (
            (
                adj_org.shape[0] ** 2
                -
                adj_org.sum()
            )

            *

            2
        )
    )

    return {

        "adj_org":
            adj_org,

        "adj_norm":
            adj_norm,

        "norm_value":
            norm_value,
    }


# =============================================================================
# GNN/model.py
# =============================================================================

def full_block(
    in_features,
    out_features,
    p_drop,
):

    return nn.Sequential(

        nn.Linear(

            in_features,

            out_features,
        ),

        nn.BatchNorm1d(
            out_features
        ),

        nn.ELU(),

        nn.Dropout(
            p=p_drop
        ),
    )


class GATModel(
    nn.Module
):

    def __init__(
        self,
        input_dim,
        params,
        num_classes=1,
    ):

        super().__init__()

        self.var = (
            params.var
        )

        self.num_classes = (
            num_classes
        )

        self.params = (
            params
        )

        self.encoder = nn.Sequential(

            full_block(

                input_dim,

                params.feat_hidden1,

                params.p_drop,
            ),

            full_block(

                params.feat_hidden1,

                params.feat_hidden2,

                params.p_drop,
            ),
        )

        self.gat1 = GATConv(

            in_channels=
                params.feat_hidden2,

            out_channels=
                params.gat_hidden1,

            heads=
                params.nheads,

            dropout=
                params.p_drop,
        )

        self.gat2 = GATConv(

            in_channels=(
                params.gat_hidden1
                *
                params.nheads
            ),

            out_channels=
                params.gat_hidden2,

            heads=1,

            concat=False,

            dropout=
                params.p_drop,
        )

        if self.var:

            self.gat3 = GATConv(

                in_channels=(
                    params.gat_hidden1
                    *
                    params.nheads
                ),

                out_channels=
                    params.gat_hidden2,

                heads=1,

                concat=False,

                dropout=
                    params.p_drop,
            )

        self.decoder = nn.Sequential(

            full_block(

                params.gat_hidden2,

                params.feat_hidden2,

                params.p_drop,
            ),

            full_block(

                params.feat_hidden2,

                params.feat_hidden1,

                params.p_drop,
            ),

            nn.Linear(

                params.feat_hidden1,

                input_dim,
            ),
        )

        self.cluster = nn.Sequential(

            full_block(

                params.gat_hidden2,

                params.feat_hidden2,

                params.p_drop,
            ),

            nn.Linear(

                params.feat_hidden2,

                self.num_classes,
            ),
        )


    def encode(
        self,
        x,
        edge_index,
    ):

        x = self.encoder(
            x
        )

        x = self.gat1(

            x,

            edge_index,
        )

        x = F.relu(
            x
        )

        x = F.dropout(

            x,

            p=
                self.params.p_drop,

            training=
                self.training,
        )

        mu = self.gat2(

            x,

            edge_index,
        )

        if self.var:

            logvar = self.gat3(

                x,

                edge_index,
            )

            return (
                mu,
                logvar,
            )

        return (
            mu,
            None,
        )


    def reparameterize(
        self,
        mu,
        logvar,
    ):

        if (
            self.training
            and
            logvar is not None
        ):

            std = torch.exp(

                0.5
                *
                logvar
            )

            eps = torch.randn_like(
                std
            )

            return (
                eps
                *
                std
                +
                mu
            )

        return mu


    def forward(
        self,
        x,
        edge_index,
    ):

        mu, logvar = self.encode(

            x,

            edge_index,
        )

        z = self.reparameterize(

            mu,

            logvar,
        )

        x_reconstructed = (
            self.decoder(
                z
            )
        )

        pred_label = (
            self.cluster(
                z
            )
        )

        return (

            pred_label,

            x_reconstructed,

            z,

            mu,

            logvar,
        )


# =============================================================================
# GNN/train.py
# =============================================================================

def reconstruction_loss(
    decoded,
    x,
):

    return F.mse_loss(

        decoded,

        x,
    )


def label_loss(
    pred_label,
    true_label,
):

    return F.cross_entropy(

        pred_label,

        true_label.long(),
    )


class ModelTrainer:

    def __init__(
        self,
        node_x,
        graph_dict,
        params,
        label=None,
    ):

        self.device = (
            params.device
        )

        self.params = (
            params
        )

        self.epochs = (
            params.epochs
        )

        self.node_x = (

            torch.FloatTensor(
                node_x
            )

            .to(
                self.device
            )
        )

        self.adj_norm = (

            graph_dict[
                "adj_norm"
            ]

            .to(
                self.device
            )

            .coalesce()
        )

        self.label = (
            label
        )

        self.num_classes = 1

        if self.label is not None:

            self.label = (

                torch.tensor(
                    self.label
                )

                .to(
                    self.device
                )
            )

            self.num_classes = len(

                torch.unique(
                    self.label
                )
            )

        self.model = (

            GATModel(

                self.params.feat_cell,

                self.params,

                self.num_classes,

            )

            .to(
                self.device
            )
        )

        self.optimizer = (
            torch.optim.Adam(

                self.model.parameters(),

                lr=
                    self.params.gat_lr,

                weight_decay=
                    self.params.gcn_decay,
            )
        )


    def run_train(
        self,
    ):

        self.model.train()

        prev_loss = float(
            "inf"
        )

        pbar = tqdm(

            range(
                self.epochs
            ),

            desc=
                "GAT-AE model train:",

            total=
                self.epochs,
        )

        for epoch in range(
            self.epochs
        ):

            start_time = time.time()

            self.optimizer.zero_grad()

            (
                pred_label,
                de_feat,
                latent_z,
                mu,
                logvar,
            ) = self.model(

                self.node_x,

                self.adj_norm,
            )

            loss_rec = (
                reconstruction_loss(

                    de_feat,

                    self.node_x,
                )
            )

            if self.label is not None:

                loss_pre = (
                    label_loss(

                        pred_label,

                        self.label,
                    )
                )

                loss = (

                    self.params.rec_w

                    *

                    loss_rec

                    +

                    self.params.label_w

                    *

                    loss_pre
                )

            else:

                loss = (
                    loss_rec
                )

            loss.backward()

            self.optimizer.step()

            batch_time = (
                time.time()
                -
                start_time
            )

            left_time = (

                batch_time

                *

                (
                    self.epochs
                    -
                    epoch
                    -
                    1
                )

                /

                60
            )

            pbar.set_postfix({

                "Left time":
                    f"{left_time:.2f} mins",

                "Loss":
                    f"{loss.item():.4f}",
            })

            pbar.update(
                1
            )

            if (

                abs(
                    loss.item()
                    -
                    prev_loss
                )

                <=

                self.params
                .convergence_threshold

                and

                epoch
                >=
                200
            ):

                pbar.close()

                log(
                    "Convergence reached at "
                    f"epoch {epoch + 1}"
                )

                break

            prev_loss = (
                loss.item()
            )

        else:

            pbar.close()

            log(
                "Max epochs reached"
            )


    def get_latent(
        self,
    ):

        self.model.eval()

        with torch.no_grad():

            (
                _,
                _,
                latent_z,
                _,
                _,
            ) = self.model(

                self.node_x,

                self.adj_norm,
            )

        return (

            latent_z

            .cpu()

            .numpy()
        )


# =============================================================================
# LATENT REPRESENTATION
# =============================================================================

class LatentRepresentationFinder:

    def __init__(
        self,
        adata,
        params,
    ):

        self.params = (
            params
        )

        if (
            "pearson_residuals"
            in
            adata.layers
        ):

            self.expression_array = (

                adata[
                    :,
                    adata.var.highly_variable
                ]

                .layers[
                    "pearson_residuals"
                ]

                .copy()
            )

        else:

            self.expression_array = (

                adata[
                    :,
                    adata.var.highly_variable
                ]

                .X

                .copy()
            )

            self.expression_array = (

                sc.pp.scale(

                    self.expression_array,

                    max_value=10,
                )
            )

        self.graph_dict = (
            construct_adjacency_matrix(

                adata,

                self.params,
            )
        )

        self.latent_pca = None


    def compute_pca(
        self,
    ):

        self.latent_pca = (

            PCA(

                n_components=
                    self.params.n_comps

            )

            .fit_transform(
                self.expression_array
            )
        )

        return (
            self.latent_pca
        )


    def run_gnn_vae(
        self,
        label,
    ):

        if self.params.input_pca:

            node_x = (
                self.compute_pca()
            )

        else:

            node_x = (
                self.expression_array
            )

        self.params.n_nodes = (
            node_x.shape[0]
        )

        self.params.feat_cell = (
            node_x.shape[1]
        )

        gvae = ModelTrainer(

            node_x,

            self.graph_dict,

            self.params,

            label,
        )

        gvae.run_train()

        del self.graph_dict

        return (
            gvae.get_latent()
        )


def run_find_latent_representation(
    input_h5ad,
    params,
):

    set_seed(
        SEED
    )

    log(
        f"Loading ST data: "
        f"{input_h5ad}"
    )

    adata = sc.read_h5ad(
        input_h5ad
    )

    if (
        "spatial"
        not in
        adata.obsm
    ):

        raise RuntimeError(
            'adata.obsm["spatial"] is required'
        )

    sc.pp.filter_genes(

        adata,

        min_cells=1,
    )

    log(
        f"The ST data contains "
        f"{adata.shape[0]:,} cells, "
        f"{adata.shape[1]:,} genes"
    )

    if params.annotation is not None:

        if (
            params.annotation
            not in
            adata.obs.columns
        ):

            raise RuntimeError(
                f"Annotation column "
                f"'{params.annotation}' "
                f"not found"
            )

        adata = adata[

            ~adata.obs[
                params.annotation
            ]
            .isnull()
        ]

        num = (

            adata.obs[
                params.annotation
            ]

            .value_counts()
        )

        valid_annotations = (

            num[
                num >= 30
            ]

            .index

            .to_list()
        )

        adata = adata[

            adata.obs[
                params.annotation
            ]

            .isin(
                valid_annotations
            )
        ]

        le = LabelEncoder()

        label = (
            le.fit_transform(

                adata.obs[
                    params.annotation
                ]
            )
        )

        log(
            "Annotation groups retained = "
            f"{len(valid_annotations):,}"
        )

    else:

        label = None

    log(
        "Spatial spots retained = "
        f"{adata.n_obs:,}"
    )

    adata = preprocess_data(

        adata,

        params,
    )

    latent_rep = (
        LatentRepresentationFinder(

            adata,

            params,
        )
    )

    latent_gvae = (
        latent_rep.run_gnn_vae(
            label
        )
    )

    latent_pca = (
        latent_rep.latent_pca
    )

    adata.obsm[
        "latent_GVAE"
    ] = (
        latent_gvae
    )

    adata.obsm[
        "latent_PCA"
    ] = (
        latent_pca
    )

    return (
        adata,
        latent_gvae,
        latent_pca,
    )


# =============================================================================
# HOMOLOG TRANSFORMATION
# =============================================================================

def infer_species_from_homolog_file(
    homolog_file,
):

    if homolog_file is None:

        return None

    with open(
        homolog_file,
        "r",
        encoding="utf-8",
    ) as f:

        first_line = (
            f.readline()
            .strip()
        )

    fields = (
        first_line.split()
    )

    if len(fields) != 2:

        raise ValueError(
            "Invalid homolog file format: "
            "expected exactly two columns "
            "in header"
        )

    return fields[0]


def transform_homologs(
    adata,
    homolog_file,
    species,
):

    if (
        homolog_file is None
        or
        species is None
    ):

        return adata

    species_col_name = (
        f"{species}_homolog"
    )

    if (
        species_col_name
        in
        adata.var.columns
    ):

        log(
            f"{species_col_name} "
            "already exists; skipping "
            "homolog transformation"
        )

        return adata

    log(
        f"Transforming "
        f"{species} -> HUMAN_GENE_SYM"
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

    homologs.columns = [

        species,

        GENE_NAME_COL,
    ]

    homologs.set_index(

        species,

        inplace=True,
    )

    adata = adata[

        :,

        adata.var_names.isin(
            homologs.index
        )
    ]

    log(
        f"{adata.shape[1]:,} genes "
        "retained after homolog "
        "transformation"
    )

    if adata.shape[1] < 100:

        raise ValueError(
            "Too few genes retained "
            "in ST data (<100)"
        )

    gene_mapping = pd.Series(

        homologs.loc[
            adata.var_names,
            GENE_NAME_COL,
        ].values,

        index=
            adata.var_names,
    )

    adata.var[
        species_col_name
    ] = (
        adata.var_names.values
    )

    adata.var_names = (
        gene_mapping.values
    )

    adata.var.index.name = (
        GENE_NAME_COL
    )

    adata = adata[

        :,

        ~adata.var_names.duplicated()
    ]

    log(
        f"{adata.shape[1]:,} genes "
        "retained after removing "
        "duplicates"
    )

    return adata


# =============================================================================
# latent_to_gene.py
# =============================================================================

def find_neighbors(
    coor,
    num_neighbour,
):

    nbrs = NearestNeighbors(

        n_neighbors=
            num_neighbour

    ).fit(
        coor
    )

    distances, indices = (
        nbrs.kneighbors(

            coor,

            return_distance=True,
        )
    )

    cell_indices = np.arange(
        coor.shape[0]
    )

    cell1 = np.repeat(

        cell_indices,

        indices.shape[1],
    )

    cell2 = (
        indices.flatten()
    )

    distance = (
        distances.flatten()
    )

    return pd.DataFrame({

        "Cell1":
            cell1,

        "Cell2":
            cell2,

        "Distance":
            distance,
    })


def build_spatial_net(
    adata,
    annotation,
    num_neighbour,
):

    log(
        "------Building spatial graph "
        "based on spatial coordinates..."
    )

    coor = (
        adata.obsm[
            "spatial"
        ]
    )

    if annotation is not None:

        spatial_net_list = []

        for ct in (

            adata.obs[
                annotation
            ]

            .dropna()

            .unique()
        ):

            idx = np.where(

                adata.obs[
                    annotation
                ]

                ==

                ct
            )[0]

            coor_temp = (

                coor[
                    idx,
                    :
                ]
            )

            spatial_net_temp = (
                find_neighbors(

                    coor_temp,

                    min(

                        num_neighbour,

                        coor_temp.shape[0],
                    ),
                )
            )

            spatial_net_temp[
                "Cell1"
            ] = (

                idx[
                    spatial_net_temp[
                        "Cell1"
                    ].values
                ]
            )

            spatial_net_temp[
                "Cell2"
            ] = (

                idx[
                    spatial_net_temp[
                        "Cell2"
                    ].values
                ]
            )

            spatial_net_list.append(
                spatial_net_temp
            )

            log(
                f"{ct}: "
                f"{coor_temp.shape[0]:,} cells"
            )

        if pd.isnull(

            adata.obs[
                annotation
            ]

        ).any():

            idx_nan = np.where(

                pd.isnull(

                    adata.obs[
                        annotation
                    ]
                )

            )[0]

            spatial_net_temp = (
                find_neighbors(

                    coor,

                    num_neighbour,
                )
            )

            spatial_net_temp = (
                spatial_net_temp[

                    spatial_net_temp[
                        "Cell1"
                    ]

                    .isin(
                        idx_nan
                    )
                ]
            )

            spatial_net_list.append(
                spatial_net_temp
            )

        spatial_net = pd.concat(

            spatial_net_list,

            axis=0,
        )

    else:

        spatial_net = (
            find_neighbors(

                coor,

                num_neighbour,
            )
        )

    return (

        spatial_net

        .groupby(
            "Cell1"
        )[
            "Cell2"
        ]

        .apply(
            np.array
        )

        .to_dict()
    )


def find_neighbors_regional(

    cell_pos,

    spatial_net_dict,

    coor_latent,

    config,

    cell_annotations,
):

    num_neighbour = (
        config.num_neighbour
    )

    annotations = (
        config.annotation
    )

    cell_use_pos = (
        spatial_net_dict.get(

            cell_pos,

            [],
        )
    )

    if len(cell_use_pos) == 0:

        return []

    cell_latent = (

        coor_latent[
            cell_pos,
            :
        ]

        .reshape(
            1,
            -1,
        )
    )

    neighbors_latent = (

        coor_latent[
            cell_use_pos,
            :
        ]
    )

    similarity = (

        cosine_similarity(

            cell_latent,

            neighbors_latent,
        )

        .reshape(
            -1
        )
    )

    if annotations is not None:

        cell_annotation = (

            cell_annotations[
                cell_pos
            ]
        )

        neighbor_annotations = (

            cell_annotations[
                cell_use_pos
            ]
        )

        mask = (

            neighbor_annotations

            ==

            cell_annotation
        )

        if not np.any(
            mask
        ):

            return []

        similarity = (
            similarity[
                mask
            ]
        )

        cell_use_pos = (
            cell_use_pos[
                mask
            ]
        )

    if len(similarity) == 0:

        return []

    indices = np.argsort(
        -similarity
    )

    top_indices = (

        indices[
            :num_neighbour
        ]
    )

    return (

        cell_use_pos[
            top_indices
        ]
    )


def compute_regional_mkscore(

    cell_pos,

    spatial_net_dict,

    coor_latent,

    config,

    cell_annotations,

    ranks,

    frac_whole,

    adata_X_bool,

    pearson_residuals,
):

    cell_select_pos = (
        find_neighbors_regional(

            cell_pos,

            spatial_net_dict,

            coor_latent,

            config,

            cell_annotations,
        )
    )

    if len(cell_select_pos) == 0:

        return np.zeros(

            ranks.shape[1],

            dtype=np.float16,
        )

    ranks_tg = (

        ranks[
            cell_select_pos,
            :
        ]
    )

    gene_ranks_region = (
        gmean(

            ranks_tg,

            axis=0,
        )
    )

    gene_ranks_region[
        gene_ranks_region
        <=
        1
    ] = 0

    if not config.no_expression_fraction:

        frac_focal = (

            adata_X_bool[

                cell_select_pos,

                :
            ]

            .sum(
                axis=0
            )

            .A1

            /

            len(
                cell_select_pos
            )
        )

        frac_region = (

            frac_focal

            /

            frac_whole
        )

        frac_region[
            frac_region
            <=
            1
        ] = 0

        frac_region[
            frac_region
            >
            1
        ] = 1

        gene_ranks_region = (

            gene_ranks_region

            *

            frac_region
        )

    if pearson_residuals:

        mkscore = (
            gene_ranks_region
        )

    else:

        mkscore = (

            np.exp(
                gene_ranks_region
            )

            -

            1
        )

    return (

        mkscore.astype(

            np.float16,

            copy=False,
        )
    )


# =============================================================================
# MEMORY-MAPPED RANK MATRIX
#
# Same arithmetic as gsMap v1.73.7.
# Storage is changed from RAM ndarray to float16 memmap only.
# =============================================================================

def prepare_rank_memmap(
    adata,
    temp_dir,
):

    if not scipy.sparse.issparse(
        adata.X
    ):

        adata_X = (
            scipy.sparse.csr_matrix(
                adata.X
            )
        )

    elif isinstance(

        adata.X,

        scipy.sparse.csr_matrix,
    ):

        adata_X = (
            adata.X
        )

    else:

        adata_X = (
            adata.X.tocsr()
        )

    n_cells = (
        adata.n_obs
    )

    n_genes = (
        adata.n_vars
    )

    pearson_residuals = (

        "pearson_residuals"

        in

        adata.layers
    )

    rank_path = (

        Path(
            temp_dir
        )

        /

        "ranks.float16.mmap"
    )

    ranks = np.memmap(

        rank_path,

        dtype=np.float16,

        mode="w+",

        shape=(
            n_cells,
            n_genes,
        ),
    )

    if pearson_residuals:

        log(
            "Using pearson residuals "
            "for ranking"
        )

        data = (
            adata.layers[
                "pearson_residuals"
            ]
        )

        for i in tqdm(

            range(
                n_cells
            ),

            desc=
                "Computing ranks per cell",
        ):

            ranks[
                i,
                :
            ] = rankdata(

                data[
                    i,
                    :
                ],

                method="average",
            )

    else:

        for i in tqdm(

            range(
                n_cells
            ),

            desc=
                "Computing ranks per cell",
        ):

            data = (

                adata_X[
                    i,
                    :
                ]

                .toarray()

                .flatten()
            )

            ranks[
                i,
                :
            ] = rankdata(

                data,

                method="average",
            )

    ranks.flush()

    log(
        "Computing global geometric "
        "mean ranks..."
    )

    gM = np.empty(

        n_genes,

        dtype=np.float16,
    )

    # Chunk only over genes.
    # Each gene is still reduced across every cell exactly
    # as in scipy.stats.gmean(ranks, axis=0).

    gene_chunk = 128

    for start in tqdm(

        range(
            0,
            n_genes,
            gene_chunk,
        ),

        desc=
            "Global gmean",
    ):

        end = min(

            start
            +
            gene_chunk,

            n_genes,
        )

        gM[
            start:end
        ] = (

            gmean(

                ranks[
                    :,
                    start:end
                ],

                axis=0,
            )

            .astype(
                np.float16
            )
        )

    adata_X_bool = (
        adata_X.astype(
            bool
        )
    )

    frac_whole = (

        np.asarray(

            adata_X_bool.sum(
                axis=0
            )
        )

        .flatten()

        /

        n_cells
    )

    frac_whole += (
        1e-12
    )

    log(
        "Normalizing ranks by global "
        "geometric mean..."
    )

    cell_chunk = 256

    for start in tqdm(

        range(
            0,
            n_cells,
            cell_chunk,
        ),

        desc=
            "Normalize ranks",
    ):

        end = min(

            start
            +
            cell_chunk,

            n_cells,
        )

        ranks[
            start:end,
            :
        ] /= (

            gM[
                None,
                :
            ]
        )

    ranks.flush()

    return (

        ranks,

        rank_path,

        adata_X,

        adata_X_bool,

        frac_whole,

        pearson_residuals,
    )


# =============================================================================
# GSS CALCULATION
# =============================================================================

def calculate_gss(
    adata,
    config,
    temp_dir,
):

    if config.annotation is not None:

        cell_annotations = (

            adata.obs[
                config.annotation
            ]

            .values
        )

    else:

        cell_annotations = None

    spatial_net_dict = (
        build_spatial_net(

            adata,

            config.annotation,

            config.num_neighbour_spatial,
        )
    )

    coor_latent = (

        adata.obsm[
            "latent_GVAE"
        ]

        .astype(
            np.float32
        )
    )

    (
        ranks,
        rank_path,
        adata_X,
        adata_X_bool,
        frac_whole,
        pearson_residuals,
    ) = prepare_rank_memmap(

        adata,

        temp_dir,
    )

    n_cells = (
        adata.n_obs
    )

    n_genes = (
        adata.n_vars
    )

    score_path = (

        Path(
            temp_dir
        )

        /

        "marker_score.float16.mmap"
    )

    score = np.memmap(

        score_path,

        dtype=np.float16,

        mode="w+",

        shape=(
            n_cells,
            n_genes,
        ),
    )

    log(
        "------Computing marker scores..."
    )

    for cell_pos in trange(

        n_cells,

        desc=
            "Calculating marker scores",
    ):

        score[
            cell_pos,
            :
        ] = compute_regional_mkscore(

            cell_pos,

            spatial_net_dict,

            coor_latent,

            config,

            cell_annotations,

            ranks,

            frac_whole,

            adata_X_bool,

            pearson_residuals,
        )

    score.flush()

    return (

        score,

        score_path,

        ranks,

        rank_path,
    )


# =============================================================================
# LCSR OUTPUT
# =============================================================================

def non_mitochondrial_mask(
    genes,
):

    genes = np.asarray(

        genes,

        dtype=str,
    )

    return ~(

        np.char.startswith(
            genes,
            "MT-",
        )

        |

        np.char.startswith(
            genes,
            "mt-",
        )
    )


def write_gss_h5(

    output_file,

    score,

    genes,

    spots,

    annotations,
):

    genes = np.asarray(

        genes,

        dtype=str,
    )

    spots = np.asarray(

        spots,

        dtype=str,
    )

    mask = (
        non_mitochondrial_mask(
            genes
        )
    )

    retained_genes = (
        genes[
            mask
        ]
    )

    retained_idx = (
        np.flatnonzero(
            mask
        )
    )

    log(
        "Removed mitochondrial genes. "
        f"Remaining genes: "
        f"{len(retained_genes):,}"
    )

    string_type = (
        h5py.string_dtype(
            encoding="utf-8"
        )
    )

    with h5py.File(

        output_file,

        "w",

    ) as h5:

        h5.attrs[
            "method_version"
        ] = METHOD_VERSION

        h5.attrs[
            "upstream"
        ] = (
            f"{UPSTREAM_REPO}@"
            f"{UPSTREAM_VERSION}"
        )

        h5.attrs[
            "matrix_orientation"
        ] = (
            "gene_by_spot"
        )

        h5.attrs[
            "normalization"
        ] = (
            "RAW_GSS_NO_GENEWISE_NORMALIZATION"
        )

        ds = h5.create_dataset(

            "GSS",

            shape=(

                len(
                    retained_genes
                ),

                len(
                    spots
                ),
            ),

            dtype=np.float16,

            chunks=(

                min(
                    256,
                    len(
                        retained_genes
                    ),
                ),

                min(
                    512,
                    len(
                        spots
                    ),
                ),
            ),

            compression="gzip",

            compression_opts=1,

            shuffle=True,
        )

        spot_chunk = 512

        for start in tqdm(

            range(
                0,
                len(
                    spots
                ),
                spot_chunk,
            ),

            desc=
                "Writing GSS HDF5",
        ):

            end = min(

                start
                +
                spot_chunk,

                len(
                    spots
                ),
            )

            block = np.asarray(

                score[
                    start:end,
                    :
                ][
                    :,
                    retained_idx
                ],

                dtype=np.float16,
            )

            ds[
                :,
                start:end
            ] = (
                block.T
            )

        h5.create_dataset(

            "genes",

            data=
                retained_genes.astype(
                    object
                ),

            dtype=
                string_type,
        )

        h5.create_dataset(

            "spots",

            data=
                spots.astype(
                    object
                ),

            dtype=
                string_type,
        )

        if annotations is not None:

            h5.create_dataset(

                "annotation",

                data=np.asarray(

                    annotations,

                    dtype=object,
                ),

                dtype=
                    string_type,
            )

    return (
        retained_genes,
        retained_idx,
    )


def write_feather_compatibility(

    output_file,

    score,

    retained_genes,

    retained_idx,

    spots,
):

    log(
        "Writing gsMap-compatible Feather; "
        "this is memory intensive"
    )

    matrix = (

        np.asarray(

            score[
                :,
                retained_idx
            ],

            dtype=np.float16,

        )

        .T
    )

    df = pd.DataFrame(

        matrix,

        columns=np.asarray(
            spots,
            dtype=str,
        ),
    )

    df.insert(

        0,

        GENE_NAME_COL,

        retained_genes,
    )

    df.to_feather(
        output_file
    )

    del (
        matrix,
        df,
    )

    gc.collect()


def decode_h5_strings(
    values,
):

    return np.asarray([

        x.decode()

        if isinstance(
            x,
            bytes,
        )

        else

        str(
            x
        )

        for x
        in values
    ])


# =============================================================================
# REGRESSION VALIDATION
# =============================================================================

def validate_against_reference(

    gss_h5,

    reference_feather,

    output_file,
):

    import pyarrow.feather as feather

    log(
        "=" * 80
    )

    log(
        "VALIDATE AGAINST REFERENCE GSS"
    )

    log(
        "=" * 80
    )

    gene_table = (
        feather.read_table(

            reference_feather,

            columns=[
                GENE_NAME_COL
            ],

            memory_map=True,
        )
    )

    ref_genes = np.asarray(

        gene_table[
            GENE_NAME_COL
        ].to_pylist(),

        dtype=str,
    )

    del gene_table

    schema = (
        feather.read_table(

            reference_feather,

            columns=None,

            memory_map=True,

        )

        .schema

        .names
    )

    ref_spots = np.asarray(

        schema[
            1:
        ],

        dtype=str,
    )

    with h5py.File(

        gss_h5,

        "r",

    ) as h5:

        genes = (
            decode_h5_strings(

                h5[
                    "genes"
                ][:]
            )
        )

        spots = (
            decode_h5_strings(

                h5[
                    "spots"
                ][:]
            )
        )

        gene_identical = (
            np.array_equal(

                genes,

                ref_genes,
            )
        )

        spot_identical = (
            np.array_equal(

                spots,

                ref_spots,
            )
        )

        if not gene_identical:

            raise RuntimeError(
                "Reference gene order mismatch"
            )

        if not spot_identical:

            raise RuntimeError(
                "Reference spot order mismatch"
            )

        max_abs = 0.0

        sum_abs = 0.0

        n_value = 0

        sx = 0.0
        sy = 0.0

        sxx = 0.0
        syy = 0.0
        sxy = 0.0

        chunk = 100

        for start in tqdm(

            range(
                0,
                len(
                    spots
                ),
                chunk,
            ),

            desc=
                "GSS regression test",
        ):

            end = min(

                start
                +
                chunk,

                len(
                    spots
                ),
            )

            cols = (

                spots[
                    start:end
                ]

                .tolist()
            )

            ref = (

                feather.read_table(

                    reference_feather,

                    columns=
                        cols,

                    memory_map=True,

                )

                .to_pandas()

                .to_numpy(

                    dtype=
                        np.float32,

                    copy=False,
                )
            )

            ours = np.asarray(

                h5[
                    "GSS"
                ][
                    :,
                    start:end
                ],

                dtype=np.float32,
            )

            delta = (
                ours
                -
                ref
            )

            max_abs = max(

                max_abs,

                float(

                    np.max(

                        np.abs(
                            delta
                        )
                    )
                ),
            )

            sum_abs += float(

                np.sum(

                    np.abs(
                        delta
                    ),

                    dtype=np.float64,
                )
            )

            n_value += int(
                delta.size
            )

            x = (

                ours
                .reshape(
                    -1
                )
                .astype(
                    np.float64
                )
            )

            y = (

                ref
                .reshape(
                    -1
                )
                .astype(
                    np.float64
                )
            )

            sx += float(
                np.sum(
                    x
                )
            )

            sy += float(
                np.sum(
                    y
                )
            )

            sxx += float(
                np.dot(
                    x,
                    x,
                )
            )

            syy += float(
                np.dot(
                    y,
                    y,
                )
            )

            sxy += float(
                np.dot(
                    x,
                    y,
                )
            )

        mean_abs = (

            sum_abs

            /

            n_value
        )

        numerator = (

            sxy

            -

            sx
            *
            sy
            /
            n_value
        )

        denominator = math.sqrt(

            max(

                sxx

                -

                sx
                *
                sx
                /
                n_value,

                0.0,
            )

            *

            max(

                syy

                -

                sy
                *
                sy
                /
                n_value,

                0.0,
            )
        )

        correlation = (

            numerator

            /

            denominator

            if denominator > 0

            else np.nan
        )

    validation = pd.DataFrame([

        {

            "gene_order_identical":
                gene_identical,

            "spot_order_identical":
                spot_identical,

            "value_n":
                n_value,

            "max_abs_difference":
                max_abs,

            "mean_abs_difference":
                mean_abs,

            "pearson_r":
                correlation,
        }
    ])

    validation.to_csv(

        output_file,

        sep="\t",

        index=False,
    )

    log(
        validation.to_string(
            index=False
        )
    )

    return validation


# =============================================================================
# MANIFEST
# =============================================================================

def write_manifest(

    path,

    args,

    params,

    genes,

    spots,

    latent_file,

    gss_file,

    input_hash,
):

    values = [

        (
            "method_version",
            METHOD_VERSION,
        ),

        (
            "implementation",
            "source_faithful_gsMap_v1.73.7_standalone_port",
        ),

        (
            "upstream_name",
            UPSTREAM_NAME,
        ),

        (
            "upstream_version",
            UPSTREAM_VERSION,
        ),

        (
            "upstream_repo",
            UPSTREAM_REPO,
        ),

        (
            "upstream_license",
            UPSTREAM_LICENSE,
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
            "annotation_column",
            args.annotation
            if args.annotation
            else
            "NONE",
        ),

        (
            "data_layer",
            args.data_layer,
        ),

        (
            "homolog_file",
            args.homolog_file
            if args.homolog_file
            else
            "NONE",
        ),

        (
            "species",

            infer_species_from_homolog_file(
                args.homolog_file
            )

            if args.homolog_file

            else "HUMAN",
        ),

        (
            "seed",
            SEED,
        ),

        (
            "epochs",
            EPOCHS,
        ),

        (
            "feat_hidden1",
            FEAT_HIDDEN1,
        ),

        (
            "feat_hidden2",
            FEAT_HIDDEN2,
        ),

        (
            "HVG_n",
            FEAT_CELL,
        ),

        (
            "gat_hidden1",
            GAT_HIDDEN1,
        ),

        (
            "gat_hidden2",
            GAT_HIDDEN2,
        ),

        (
            "dropout",
            P_DROP,
        ),

        (
            "learning_rate",
            GAT_LR,
        ),

        (
            "weight_decay",
            GCN_DECAY,
        ),

        (
            "GNN_spatial_neighbors",
            N_NEIGHBORS,
        ),

        (
            "label_weight",
            LABEL_W,
        ),

        (
            "reconstruction_weight",
            REC_W,
        ),

        (
            "PCA_n",
            N_COMPS,
        ),

        (
            "weighted_adj",
            WEIGHTED_ADJ,
        ),

        (
            "gat_heads",
            NHEADS,
        ),

        (
            "variational",
            VAR,
        ),

        (
            "convergence_threshold",
            CONVERGENCE_THRESHOLD,
        ),

        (
            "GSS_spatial_candidate_neighbors",
            NUM_NEIGHBOUR_SPATIAL,
        ),

        (
            "GSS_latent_neighbors",
            NUM_NEIGHBOUR,
        ),

        (
            "use_expression_fraction",
            not args.no_expression_fraction,
        ),

        (
            "pearson_residuals",
            args.pearson_residuals,
        ),

        (
            "device",
            str(
                params.device
            ),
        ),

        (
            "gene_n",
            len(
                genes
            ),
        ),

        (
            "spot_n",
            len(
                spots
            ),
        ),

        (
            "latent_file",
            str(
                latent_file
            ),
        ),

        (
            "GSS_file",
            str(
                gss_file
            ),
        ),

        (
            "GSS_file_sha256",

            sha256_file(
                gss_file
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
            "torch_version",
            torch.__version__,
        ),
    ]

    with open(

        path,

        "w",

        encoding="utf-8",

    ) as f:

        f.write(
            "key\tvalue\n"
        )

        for key, value in values:

            f.write(
                f"{key}\t{value}\n"
            )


# =============================================================================
# MAIN
# =============================================================================

def main():

    parser = argparse.ArgumentParser(

        description=(

            "Standalone LCSR GSS module "
            "adapted from gsMap v1.73.7 source"
        )
    )

    parser.add_argument(

        "--h5ad",

        required=True,
    )

    parser.add_argument(

        "--annotation",

        default=None,
    )

    parser.add_argument(

        "--data-layer",

        default="count",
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

        "--device",

        default="auto",

        choices=[
            "auto",
            "cpu",
            "cuda",
        ],
    )

    parser.add_argument(

        "--pearson-residuals",

        action="store_true",
    )

    parser.add_argument(

        "--no-expression-fraction",

        action="store_true",
    )

    parser.add_argument(

        "--validate-against",

        default=None,
    )

    parser.add_argument(

        "--write-feather",

        action="store_true",
    )

    parser.add_argument(

        "--hash-input",

        action="store_true",
    )

    parser.add_argument(

        "--keep-temp",

        action="store_true",
    )

    args = parser.parse_args()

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

    latent_file = (

        out_dir

        /

        f"{prefix}.latent.npy"
    )

    pca_file = (

        out_dir

        /

        f"{prefix}.latent_PCA.npy"
    )

    gss_file = (

        out_dir

        /

        f"{prefix}.gss.h5"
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

    manifest_file = (

        out_dir

        /

        f"{prefix}.manifest.tsv"
    )

    validation_file = (

        out_dir

        /

        f"{prefix}.validation.tsv"
    )

    feather_file = (

        out_dir

        /

        f"{prefix}_gene_marker_score.feather"
    )

    log(
        "=" * 80
    )

    log(
        "LCSR GSS -- SOURCE-FAITHFUL "
        "GSMAP v1.73.7 PORT"
    )

    log(
        "=" * 80
    )

    log(
        f"METHOD_VERSION="
        f"{METHOD_VERSION}"
    )

    log(
        "runtime gsMap dependency = NO"
    )

    params = (
        build_params(
            args
        )
    )

    (
        adata,
        latent_gvae,
        latent_pca,
    ) = run_find_latent_representation(

        args.h5ad,

        params,
    )

    np.save(

        latent_file,

        latent_gvae,

        allow_pickle=False,
    )

    np.save(

        pca_file,

        latent_pca,

        allow_pickle=False,
    )

    species = (
        infer_species_from_homolog_file(

            args.homolog_file
        )
    )

    adata = transform_homologs(

        adata,

        args.homolog_file,

        species,
    )

    # Official latent_to_gene removes null annotation
    # again before GSS calculation.

    if args.annotation is not None:

        adata = adata[

            ~pd.isnull(

                adata.obs[
                    args.annotation
                ]
            ),

            :
        ]

    temp_dir = Path(

        tempfile.mkdtemp(

            prefix=(
                f".{prefix}.gss_tmp."
            ),

            dir=
                out_dir,
        )
    )

    try:

        (
            score,
            score_path,
            ranks,
            rank_path,
        ) = calculate_gss(

            adata,

            params,

            temp_dir,
        )

        genes_all = np.asarray(

            adata.var_names.astype(
                str
            )
        )

        spots = np.asarray(

            adata.obs_names.astype(
                str
            )
        )

        if args.annotation is None:

            annotations = None

        else:

            annotations = np.asarray(

                adata.obs[
                    args.annotation
                ].astype(
                    str
                ),

                dtype=object,
            )

        (
            retained_genes,
            retained_idx,
        ) = write_gss_h5(

            gss_file,

            score,

            genes_all,

            spots,

            annotations,
        )

        np.savetxt(

            gene_file,

            retained_genes,

            fmt="%s",

            header=
                GENE_NAME_COL,

            comments="",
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

        if args.write_feather:

            write_feather_compatibility(

                feather_file,

                score,

                retained_genes,

                retained_idx,

                spots,
            )

    finally:

        if not args.keep_temp:

            shutil.rmtree(

                temp_dir,

                ignore_errors=True,
            )

    if args.hash_input:

        input_hash = (
            sha256_file(
                args.h5ad
            )
        )

    else:

        input_hash = (
            "NOT_CALCULATED"
        )

    write_manifest(

        manifest_file,

        args,

        params,

        retained_genes,

        spots,

        latent_file,

        gss_file,

        input_hash,
    )

    if args.validate_against is not None:

        validate_against_reference(

            gss_file,

            args.validate_against,

            validation_file,
        )

    log()

    log(
        "=" * 80
    )

    log(
        "GSS COMPLETE"
    )

    log(
        "=" * 80
    )

    log(
        f"spots = "
        f"{len(spots):,}"
    )

    log(
        f"genes = "
        f"{len(retained_genes):,}"
    )

    log(
        f"latent = "
        f"{latent_file}"
    )

    log(
        f"GSS = "
        f"{gss_file}"
    )

    log(
        f"manifest = "
        f"{manifest_file}"
    )

    if args.validate_against is not None:

        log(
            f"validation = "
            f"{validation_file}"
        )

    log(
        "GSS_COMPUTE_GATE=PASS"
    )


if __name__ == "__main__":

    main()
