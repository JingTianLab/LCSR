#!/usr/bin/env python3
"""Whole-brain local relative enrichment at cell-level observation resolution.

Each plotted point remains one H5AD observation (a cell_id aggregate in this
project).  Existing within-section Relative evidence density is pooled over a
3D k-nearest-neighbour field with an explicit uniform-within-section baseline:

    WB_RD_i = sum_j K_ij * (RD_j / N_slice(j))
              ---------------------------------
              sum_j K_ij * (1 / N_slice(j))

The neighbourhood crosses serial sections.  Voxel/knn smoothing is used only
to estimate WB_RD at every original observation; observations are never
replaced by voxel or annotation centroids.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import time

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, cKDTree


VERSION = "LCSR_WHOLEBRAIN_SPOTLEVEL_LOCAL_OE_v1.2.0_MOUSE1_MOUSE2"
DEFAULT_ROOT = Path(os.environ.get("LCSR_ROOT", "."))
DEFAULT_RUN = "MouseBrainAtlas_AllSlices_SGK_CelltypeRegion_v2"
SLICE_RE = re.compile(r"^T(\d+)$", re.I)


def fail(message: str):
    raise RuntimeError(message)


def slice_number(value: str):
    m = SLICE_RE.fullmatch(str(value))
    if not m:
        fail(f"INVALID_SLICE_ID: {value}")
    return int(m.group(1))


def parse_args():
    ap = argparse.ArgumentParser(
        description="Trait-general whole-brain spot-level local relative enrichment"
    )
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--run-name", default=DEFAULT_RUN)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--trait", required=True)
    ap.add_argument("--mice", nargs="+", default=["mouse1", "mouse2"])
    ap.add_argument("--knn", type=int, default=128)
    ap.add_argument("--knn-workers", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=20000)
    ap.add_argument("--bandwidth-quantile", type=float, default=0.50)
    ap.add_argument("--kernel-section-gap", type=float, default=0.75)
    ap.add_argument("--section-length", type=float, default=1.35)
    ap.add_argument("--spatial-clip", type=float, default=0.55)
    ap.add_argument("--alignment-low-q", type=float, default=0.01)
    ap.add_argument("--alignment-high-q", type=float, default=0.99)
    ap.add_argument("--common-scale-q", type=float, default=0.95)
    ap.add_argument("--color-gamma", type=float, default=0.50)
    ap.add_argument("--color-low-side-q", type=float, default=0.01)
    ap.add_argument("--color-high-side-q", type=float, default=0.99)
    ap.add_argument("--point-size", type=float, default=0.30)
    ap.add_argument("--blue-alpha", type=float, default=0.85)
    ap.add_argument("--center-alpha", type=float, default=0.045)
    ap.add_argument("--red-alpha", type=float, default=0.96)
    ap.add_argument("--density-layers", type=int, default=10)
    ap.add_argument("--outline-color", default="#93A4B0")
    ap.add_argument("--outline-alpha", type=float, default=0.38)
    ap.add_argument("--outline-width", type=float, default=0.28)
    ap.add_argument("--elev", type=float, default=15.0)
    ap.add_argument("--azim", type=float, default=-68.0)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument(
        "--vector-raster-dpi", type=int, default=120,
        help=(
            "DPI used only for rasterized spot clouds embedded in PDF/SVG. "
            "Axes, labels, colorbar, and section outlines remain vector."
        ),
    )
    ap.add_argument(
        "--skip-svg", action="store_true",
        help="Do not write SVG (PNG and PDF are still written).",
    )
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    # This renderer is the canonical producer of both whole-brain risk maps.
    # Even if an older wrapper explicitly passes only --mice mouse1, append
    # mouse2 so the required pair of outputs is always generated.  Preserve
    # caller order and remove duplicates.
    requested_mice = [str(x).strip().lower() for x in args.mice if str(x).strip()]
    required_mice = ["mouse1", "mouse2"]
    normalized_mice = []
    for mouse in requested_mice + required_mice:
        if mouse not in normalized_mice:
            normalized_mice.append(mouse)
    invalid_mice = [m for m in normalized_mice if m not in required_mice]
    if invalid_mice:
        ap.error("--mice supports only mouse1 and mouse2; invalid=" + ",".join(invalid_mice))
    args.mice = normalized_mice

    if args.knn < 8 or args.batch_size < 1 or args.knn_workers == 0:
        ap.error("invalid KNN/batch/worker setting")
    if not 0 < args.bandwidth_quantile <= 1:
        ap.error("--bandwidth-quantile must be in (0,1]")
    if args.kernel_section_gap <= 0 or args.section_length <= 0:
        ap.error("section scales must be > 0")
    if not 0 <= args.alignment_low_q < args.alignment_high_q <= 1:
        ap.error("invalid alignment quantiles")
    if not 0 < args.common_scale_q <= 1 or args.spatial_clip <= 0:
        ap.error("invalid alignment scale")
    if not 0 < args.color_gamma <= 1:
        ap.error("--color-gamma must be in (0,1]")
    if not 0 <= args.color_low_side_q < 1:
        ap.error("--color-low-side-q must be in [0,1)")
    if not 0 < args.color_high_side_q <= 1:
        ap.error("--color-high-side-q must be in (0,1]")
    if args.point_size <= 0 or args.density_layers < 2:
        ap.error("invalid point/layer setting")
    for key in ("blue_alpha", "center_alpha", "red_alpha", "outline_alpha"):
        if not 0 <= getattr(args, key) <= 1:
            ap.error("--" + key.replace("_", "-") + " must be in [0,1]")
    if args.outline_width <= 0 or args.dpi < 72 or args.vector_raster_dpi < 72:
        ap.error("invalid outline width or dpi")
    return args


def discover(result_root: Path, trait: str, mice: list[str]):
    rows = []
    for mouse in mice:
        hroot = result_root / "01_h5ad" / mouse
        if not hroot.is_dir():
            fail(f"H5AD_MOUSE_DIRECTORY_NOT_FOUND: {hroot}")
        for h5ad in sorted(hroot.glob("T*/*_annotated_only.h5ad")):
            sid = h5ad.parent.name
            snum = slice_number(sid)
            base = result_root / "03_LCSR_SGK" / trait / mouse / sid
            mass = base / "cell_subclass" / "spot_mass.tsv.gz"
            if not mass.is_file():
                mass = base / "brain_region" / "spot_mass.tsv.gz"
            if not mass.is_file():
                continue
            rows.append(
                dict(
                    mouse_id=mouse,
                    slice_id=sid,
                    slice_number=snum,
                    h5ad=h5ad,
                    spot_mass=mass,
                )
            )
    if not rows:
        fail("NO_COMPLETED_SPOT_MASS_JOBS_FOUND")
    rows.sort(key=lambda x: (x["mouse_id"], x["slice_number"]))
    return rows


def read_slice(row):
    try:
        import anndata as ad
    except ImportError as exc:
        fail(f"ANNDATA_IMPORT_FAILED: {exc}")

    obj = ad.read_h5ad(row["h5ad"], backed="r")
    try:
        ids = pd.Index(obj.obs_names.astype(str), name="spot")
        if ids.has_duplicates:
            fail(f"DUPLICATE_H5AD_OBSERVATIONS: {row['h5ad']}")
        if "spatial" not in obj.obsm:
            fail(f"H5AD_SPATIAL_MISSING: {row['h5ad']}")
        xy = np.asarray(obj.obsm["spatial"], dtype=np.float64)
        if xy.shape != (len(ids), 2) or not np.isfinite(xy).all():
            fail(f"INVALID_H5AD_SPATIAL: {row['h5ad']} shape={xy.shape}")
        obs = obj.obs
        subclass = (
            obs["cell_subclass"].astype(str).to_numpy()
            if "cell_subclass" in obs
            else np.full(len(ids), "Unannotated", dtype=object)
        )
        region = (
            obs["brain_region"].astype(str).to_numpy()
            if "brain_region" in obs
            else np.full(len(ids), "Unannotated", dtype=object)
        )
        original_id = (
            obs["cell_id_original"].astype(str).to_numpy()
            if "cell_id_original" in obs
            else ids.to_numpy()
        )
    finally:
        try:
            obj.file.close()
        except Exception:
            pass

    mass = pd.read_csv(row["spot_mass"], sep="\t", dtype={"spot": str})
    required = {"spot", "M_SPOT", "P_SPOT", "ENRICHMENT_VS_UNIFORM"}
    if not required.issubset(mass.columns):
        fail(f"SPOT_MASS_SCHEMA_INVALID: {row['spot_mass']} {mass.columns.tolist()}")
    if mass.spot.duplicated().any():
        fail(f"DUPLICATE_SPOT_MASS_IDS: {row['spot_mass']}")
    mass = mass.set_index("spot").reindex(ids)
    if mass[list(required - {"spot"})].isna().any().any():
        fail(f"SPOT_MASS_AXIS_MISMATCH: {row['spot_mass']}")
    mspot = pd.to_numeric(mass.M_SPOT, errors="raise").to_numpy(np.float64)
    pspot = pd.to_numeric(mass.P_SPOT, errors="raise").to_numpy(np.float64)
    rd = pd.to_numeric(
        mass.ENRICHMENT_VS_UNIFORM, errors="raise"
    ).to_numpy(np.float64)
    if not np.isfinite(mspot).all() or not np.isfinite(pspot).all() or not np.isfinite(rd).all():
        fail(f"NONFINITE_SPOT_MASS: {row['spot_mass']}")
    if (mspot < 0).any() or (pspot < 0).any() or (rd < 0).any():
        fail(f"NEGATIVE_SPOT_MASS: {row['spot_mass']}")
    max_rd_error = float(np.max(np.abs(rd - pspot * len(ids))))
    if max_rd_error > 1e-6:
        fail(
            f"RELATIVE_DENSITY_IDENTITY_FAILED: {row['spot_mass']} "
            f"max_error={max_rd_error}"
        )

    qx = np.quantile(xy[:, 0], [ARGS.alignment_low_q, ARGS.alignment_high_q])
    qy = np.quantile(xy[:, 1], [ARGS.alignment_low_q, ARGS.alignment_high_q])
    center = np.array([(qx[0] + qx[1]) / 2, (qy[0] + qy[1]) / 2])
    span = float(max(qx[1] - qx[0], qy[1] - qy[0]))
    if not np.isfinite(span) or span <= 0:
        fail(f"INVALID_SLICE_SPAN: {row['h5ad']}")
    return dict(
        **row,
        spot=ids.to_numpy(),
        cell_id_original=original_id,
        cell_subclass=subclass,
        brain_region=region,
        xy_raw=xy,
        center=center,
        span=span,
        M_SPOT=mspot,
        P_SPOT=pspot,
        RD_within_slice=rd,
        density_identity_max_error=max_rd_error,
    )


def estimate_xy_nearest_neighbor(slices, workers):
    values = []
    for item in slices:
        pts = item["xy_kernel"]
        if len(pts) < 2:
            continue
        sample_n = min(2000, len(pts))
        sample_ix = np.linspace(0, len(pts) - 1, sample_n).astype(np.int64)
        tree = cKDTree(pts)
        k = min(5, len(pts))
        dist, _ = tree.query(pts[sample_ix], k=k, workers=workers)
        if dist.ndim == 1:
            continue
        for row in dist:
            positive = row[row > 1e-12]
            if len(positive):
                values.append(float(positive.min()))
    if not values:
        fail("CANNOT_ESTIMATE_XY_NEAREST_NEIGHBOR_DISTANCE")
    return float(np.median(values))


def make_outline(points, clip):
    p = np.asarray(points, dtype=np.float64)
    inside = np.max(np.abs(p), axis=1) < clip * 0.999
    p = p[inside]
    if len(p) < 3:
        return None
    try:
        hull = ConvexHull(p)
    except Exception:
        return None
    outline = p[hull.vertices]
    return np.vstack([outline, outline[:1]])


def load_and_align_mouse(rows, mouse):
    selected = [r for r in rows if r["mouse_id"] == mouse]
    if not selected:
        fail(f"NO_ROWS_FOR_MOUSE: {mouse}")
    print(f"[LOAD] {mouse} slices={len(selected)}", flush=True)
    slices = []
    for index, row in enumerate(selected, 1):
        item = read_slice(row)
        slices.append(item)
        print(
            f"[LOAD] {mouse} {index}/{len(selected)} {row['slice_id']} "
            f"observations={len(item['spot']):,}",
            flush=True,
        )

    scale = float(np.quantile([x["span"] for x in slices], ARGS.common_scale_q))
    if not np.isfinite(scale) or scale <= 0:
        fail(f"INVALID_COMMON_SCALE: {mouse}")
    numbers = np.array([x["slice_number"] for x in slices], dtype=np.float64)
    number_min, number_max = float(numbers.min()), float(numbers.max())
    number_range = max(number_max - number_min, 1.0)
    for rank, item in enumerate(slices):
        aligned = (item["xy_raw"] - item["center"]) / scale
        item["xy_kernel"] = aligned
        item["xy_aligned"] = np.clip(
            aligned, -ARGS.spatial_clip, ARGS.spatial_clip
        )
        item["slice_rank"] = rank
        item["section_display"] = (
            (item["slice_number"] - number_min) / number_range - 0.5
        ) * ARGS.section_length
        item["outline"] = make_outline(aligned, ARGS.spatial_clip)

    median_nn = estimate_xy_nearest_neighbor(slices, ARGS.knn_workers)
    for item in slices:
        item["section_kernel"] = (
            item["slice_number"] - number_min
        ) * median_nn * ARGS.kernel_section_gap

    frames = []
    for item in slices:
        n = len(item["spot"])
        frame = pd.DataFrame(
            {
                "spot": item["spot"],
                "mouse_id": mouse,
                "slice_id": item["slice_id"],
                "slice_number": item["slice_number"],
                "slice_rank": item["slice_rank"],
                "cell_id_original": item["cell_id_original"],
                "cell_subclass": item["cell_subclass"],
                "brain_region": item["brain_region"],
                "M_SPOT": item["M_SPOT"],
                "P_SPOT": item["P_SPOT"],
                "RD_within_slice": item["RD_within_slice"],
                "section_axis": np.full(n, item["section_display"]),
                "spatial_x": item["xy_aligned"][:, 0],
                "spatial_y": item["xy_aligned"][:, 1],
                "kernel_section": np.full(n, item["section_kernel"]),
                "kernel_spatial_x": item["xy_kernel"][:, 0],
                "kernel_spatial_y": item["xy_kernel"][:, 1],
                "slice_observation_n": np.full(n, n, dtype=np.int64),
            }
        )
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    return data, slices, scale, median_nn


def compute_wholebrain_local_score(data: pd.DataFrame):
    coords = data[
        ["kernel_section", "kernel_spatial_x", "kernel_spatial_y"]
    ].to_numpy(np.float64)
    rd = data.RD_within_slice.to_numpy(np.float64)
    slice_n = data.slice_observation_n.to_numpy(np.float64)
    baseline = 1.0 / slice_n
    observed = baseline * rd
    tree = cKDTree(coords)
    k = min(ARGS.knn, len(data))
    if k < 8:
        fail("TOO_FEW_OBSERVATIONS_FOR_WHOLEBRAIN_KNN")

    score = np.empty(len(data), dtype=np.float64)
    radius = np.empty(len(data), dtype=np.float64)
    effective_n = np.empty(len(data), dtype=np.float64)
    start_time = time.time()
    for start in range(0, len(data), ARGS.batch_size):
        end = min(start + ARGS.batch_size, len(data))
        dist, ix = tree.query(coords[start:end], k=k, workers=ARGS.knn_workers)
        if dist.ndim == 1:
            dist = dist[:, None]
            ix = ix[:, None]
        nonself = dist[:, 1:] if dist.shape[1] > 1 else dist
        bandwidth = np.quantile(nonself, ARGS.bandwidth_quantile, axis=1)
        positive = nonself[nonself > 1e-12]
        floor = float(np.median(positive)) if len(positive) else 1e-6
        bandwidth = np.maximum(bandwidth, max(floor * 0.10, 1e-12))
        weight = np.exp(-0.5 * np.square(dist / bandwidth[:, None]))
        numerator = np.sum(weight * observed[ix], axis=1)
        denominator = np.sum(weight * baseline[ix], axis=1)
        if (denominator <= 0).any() or not np.isfinite(denominator).all():
            fail("INVALID_LOCAL_EXPECTED_MASS")
        score[start:end] = numerator / denominator
        radius[start:end] = dist[:, -1]
        effective_n[start:end] = np.square(weight.sum(axis=1)) / np.square(weight).sum(axis=1)
        print(
            f"[WHOLEBRAIN KNN] {end:,}/{len(data):,} "
            f"elapsed_min={(time.time()-start_time)/60:.2f}",
            flush=True,
        )

    if not np.isfinite(score).all() or (score < 0).any():
        fail("INVALID_WHOLEBRAIN_LOCAL_RELATIVE_ENRICHMENT")
    data["WB_local_RD"] = score
    data["WB_knn_radius"] = radius
    data["WB_effective_neighbor_n"] = effective_n

    sample_n = min(2000, len(data))
    sample_ix = np.linspace(0, len(data) - 1, sample_n).astype(np.int64)
    _, neighbor_ix = tree.query(coords[sample_ix], k=k, workers=ARGS.knn_workers)
    neighbor_slices = data.slice_rank.to_numpy(np.int64)[neighbor_ix]
    unique_sections = np.array([len(np.unique(x)) for x in neighbor_slices])
    cross_audit = dict(
        sampled_neighborhood_n=sample_n,
        unique_sections_min=int(unique_sections.min()),
        unique_sections_median=float(np.median(unique_sections)),
        unique_sections_p95=float(np.quantile(unique_sections, 0.95)),
        fraction_with_at_least_3_sections=float(np.mean(unique_sections >= 3)),
    )
    print("[CROSS_SECTION_AUDIT] " + json.dumps(cross_audit), flush=True)
    if cross_audit["unique_sections_median"] < 3:
        print(
            "WARNING: median KNN spans fewer than 3 sections; rerun with a smaller "
            "--kernel-section-gap such as 0.40",
            flush=True,
        )
    return cross_audit


def reference_cmap():
    stops = [
        (0.00, "#313695"), (0.10, "#4575B4"), (0.20, "#74ADD1"),
        (0.30, "#ABD9E9"), (0.40, "#E0F3F8"), (0.50, "#FFFFBF"),
        (0.60, "#FEE090"), (0.70, "#FDAE61"), (0.80, "#F46D43"),
        (0.90, "#D73027"), (1.00, "#A50026"),
    ]
    return mcolors.LinearSegmentedColormap.from_list(
        "reference_RdYlBu_r", stops, N=256
    )


def centered_power_norm(lo, hi, gamma):
    if not lo < 1 < hi:
        return mcolors.Normalize(vmin=lo, vmax=hi, clip=True)
    if gamma == 1:
        return mcolors.TwoSlopeNorm(vmin=lo, vcenter=1.0, vmax=hi)

    def forward(values):
        x = np.asarray(values, dtype=np.float64)
        out = np.empty_like(x)
        below = x <= 1
        dl = np.clip((1 - x[below]) / (1 - lo), 0, 1)
        dh = np.clip((x[~below] - 1) / (hi - 1), 0, 1)
        out[below] = 0.5 * (1 - np.power(dl, gamma))
        out[~below] = 0.5 + 0.5 * np.power(dh, gamma)
        return out

    def inverse(values):
        y = np.asarray(values, dtype=np.float64)
        out = np.empty_like(y)
        below = y <= 0.5
        dl = np.power(np.clip(1 - 2 * y[below], 0, 1), 1 / gamma)
        dh = np.power(np.clip(2 * y[~below] - 1, 0, 1), 1 / gamma)
        out[below] = 1 - (1 - lo) * dl
        out[~below] = 1 + (hi - 1) * dh
        return out

    return mcolors.FuncNorm((forward, inverse), vmin=lo, vmax=hi, clip=True)


def point_alpha(normalized):
    x = np.asarray(normalized, dtype=np.float64)
    xp = np.array([0.00, 0.20, 0.40, 0.50, 0.60, 0.80, 1.00])
    fp = np.array([
        ARGS.blue_alpha,
        max(ARGS.center_alpha, ARGS.blue_alpha * 0.75),
        max(ARGS.center_alpha, ARGS.blue_alpha * 0.45),
        ARGS.center_alpha,
        max(ARGS.center_alpha, ARGS.red_alpha * 0.30),
        max(ARGS.center_alpha, ARGS.red_alpha * 0.72),
        ARGS.red_alpha,
    ])
    return np.interp(np.clip(x, 0, 1), xp, fp)


def global_color_limits(mouse_data):
    values = np.concatenate(
        [x["data"].WB_local_RD.to_numpy(np.float64) for x in mouse_data.values()]
    )
    below = values[values < 1]
    above = values[values > 1]
    if not len(below) or not len(above):
        fail("WHOLEBRAIN_SCORE_DOES_NOT_STRADDLE_ONE")
    lo = float(np.quantile(below, ARGS.color_low_side_q))
    hi = float(np.quantile(above, ARGS.color_high_side_q))
    if not lo < 1 < hi:
        fail(f"INVALID_GLOBAL_COLOR_LIMITS: {lo} {hi}")
    return lo, hi


def style_3d_axis(ax):
    ax.set_facecolor("black")
    ax.grid(True)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0, 0, 0, 0))
        axis._axinfo["grid"]["color"] = (0.72, 0.76, 0.80, 0.38)
        axis._axinfo["grid"]["linewidth"] = 0.55
        axis.label.set_color("white")
        axis.set_tick_params(colors="white", labelsize=9)
    ax.set_xlabel("Ordered section axis", color="white", labelpad=14)
    ax.set_ylabel("Spatial X", color="white", labelpad=13)
    ax.set_zlabel("Spatial Y", color="white", labelpad=10)
    ax.view_init(elev=ARGS.elev, azim=ARGS.azim)
    ax.set_box_aspect((1.55, 1.0, 1.0))
    ax.computed_zorder = False


def plot_mouse(mouse, data, slices, outdir, lo, hi):
    cmap = reference_cmap()
    norm = centered_power_norm(lo, hi, ARGS.color_gamma)
    score = data.WB_local_RD.to_numpy(np.float64)
    section = data.section_axis.to_numpy(np.float64)
    sx = data.spatial_x.to_numpy(np.float64)
    sy = data.spatial_y.to_numpy(np.float64)

    fig = plt.figure(figsize=(20, 14), facecolor="black")
    ax = fig.add_axes([0.055, 0.10, 0.77, 0.80], projection="3d")
    style_3d_axis(ax)

    outline_n = 0
    for item in slices:
        outline = item["outline"]
        if outline is None:
            continue
        ax.plot(
            np.full(len(outline), item["section_display"]),
            outline[:, 0], outline[:, 1],
            color=ARGS.outline_color,
            alpha=ARGS.outline_alpha,
            linewidth=ARGS.outline_width,
            zorder=18,
            solid_capstyle="round",
            solid_joinstyle="round",
        )
        outline_n += 1

    priority = np.abs(score - 1)
    edges = np.quantile(priority, np.linspace(0, 1, ARGS.density_layers + 1))
    handle = None
    layer_counts = []
    for layer in range(ARGS.density_layers):
        if layer == 0:
            mask = (priority >= edges[layer]) & (priority <= edges[layer + 1])
        else:
            mask = (priority > edges[layer]) & (priority <= edges[layer + 1])
        if not mask.any():
            continue
        handle = ax.scatter(
            section[mask], sx[mask], sy[mask],
            c=score[mask], cmap=cmap, norm=norm,
            s=ARGS.point_size, edgecolors="none", linewidths=0,
            depthshade=False, rasterized=True, zorder=20 + layer,
        )
        scaled = np.asarray(norm(score[mask]), dtype=np.float64)
        rgba = np.asarray(cmap(scaled), dtype=np.float64)
        rgba[:, 3] = point_alpha(scaled)
        handle.set_facecolors(rgba)
        handle.set_edgecolors("none")
        handle.set_array(None)
        layer_counts.append(int(mask.sum()))
    if handle is None:
        fail(f"NO_POINTS_PLOTTED: {mouse}")

    margin = 0.03
    ax.set_xlim(section.min() - margin, section.max() + margin)
    ax.set_ylim(-ARGS.spatial_clip, ARGS.spatial_clip)
    ax.set_zlim(-ARGS.spatial_clip, ARGS.spatial_clip)
    ax.set_title(
        f"{ARGS.trait} whole-brain local relative enrichment at observation level — {mouse}",
        color="white", fontsize=22, pad=28,
    )

    cax = fig.add_axes([0.86, 0.24, 0.020, 0.52])
    scalar = cm.ScalarMappable(norm=norm, cmap=cmap)
    scalar.set_array([])
    cb = fig.colorbar(scalar, cax=cax)
    cb.set_label(
        f"Whole-brain local relative enrichment\n(centered power colors, gamma={ARGS.color_gamma:g})",
        color="white", fontsize=13, labelpad=16,
    )
    cb.ax.tick_params(colors="white", labelsize=11)
    cb.outline.set_edgecolor("white")
    cb.outline.set_linewidth(0.7)

    footer = (
        "One point = one cell-level observation; color = 3D pooled local O/E; "
        f"KNN={ARGS.knn}; center=1; points are not voxel centroids"
    )
    fig.text(0.015, 0.025, footer, color="#D7DEE5", fontsize=11)
    prefix = outdir / f"{ARGS.trait}_wholebrain_spotlevel_local_enrichment_{mouse}"
    fig.savefig(prefix.with_suffix(".png"), dpi=ARGS.dpi, facecolor="black")
    # The spot cloud is rasterized, while labels, axes, colorbar, and section
    # outlines remain vector.  A separate, lower DPI prevents ten density
    # layers from becoming ten full-canvas 300-DPI images inside PDF/SVG.
    fig.savefig(
        prefix.with_suffix(".pdf"),
        dpi=ARGS.vector_raster_dpi,
        facecolor="black",
    )
    if not ARGS.skip_svg:
        fig.savefig(
            prefix.with_suffix(".svg"),
            dpi=ARGS.vector_raster_dpi,
            facecolor="black",
        )
    plt.close(fig)
    print(
        f"[PLOT PASS] {mouse} points={len(data):,} outlines={outline_n} "
        f"layers={layer_counts} prefix={prefix}",
        flush=True,
    )


def atomic_write_tsv_gz(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    df.to_csv(partial, sep="\t", index=False, compression="gzip")
    partial.replace(path)


def main():
    global ARGS
    ARGS = parse_args()
    result_root = ARGS.root.resolve() / "LCSR_results" / ARGS.run_name
    if not result_root.is_dir():
        fail(f"RESULT_ROOT_NOT_FOUND: {result_root}")
    outdir = (
        ARGS.output_dir.resolve() if ARGS.output_dir is not None else
        result_root / f"05_{ARGS.trait.upper()}_whole_brain_visualization" /
        "07_wholebrain_spotlevel_local_enrichment_v1"
    )
    cache_dir = outdir / "00_cache"
    outdir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows = discover(result_root, ARGS.trait, ARGS.mice)
    print(f"VERSION={VERSION}", flush=True)
    print(f"RESULT_ROOT={result_root}", flush=True)
    print(f"OUTPUT_DIR={outdir}", flush=True)
    print(f"DISCOVERED_SLICES={len(rows)}", flush=True)

    mouse_data = {}
    audits = []
    for mouse in ARGS.mice:
        cache = cache_dir / f"{ARGS.trait}_{mouse}_wholebrain_spot_scores.tsv.gz"
        meta_path = cache_dir / f"{ARGS.trait}_{mouse}_cache_meta.json"
        if cache.is_file() and meta_path.is_file() and not ARGS.force:
            meta = json.loads(meta_path.read_text())
            required_meta = dict(
                version=VERSION,
                knn=ARGS.knn,
                bandwidth_quantile=ARGS.bandwidth_quantile,
                kernel_section_gap=ARGS.kernel_section_gap,
                section_length=ARGS.section_length,
                spatial_clip=ARGS.spatial_clip,
                alignment_low_q=ARGS.alignment_low_q,
                alignment_high_q=ARGS.alignment_high_q,
                common_scale_q=ARGS.common_scale_q,
            )
            if all(meta.get(k) == v for k, v in required_meta.items()):
                data = pd.read_csv(
                    cache,
                    sep="\t",
                    dtype={
                        "spot": str,
                        "mouse_id": str,
                        "slice_id": str,
                        "cell_id_original": str,
                        "cell_subclass": str,
                        "brain_region": str,
                    },
                )
                slices = []
                for sid, group in data.groupby("slice_id", sort=False):
                    pts = group[["spatial_x", "spatial_y"]].to_numpy(float)
                    slices.append(
                        dict(
                            slice_id=sid,
                            slice_number=int(group.slice_number.iloc[0]),
                            section_display=float(group.section_axis.iloc[0]),
                            outline=make_outline(pts, ARGS.spatial_clip),
                        )
                    )
                mouse_data[mouse] = dict(data=data, slices=slices, meta=meta)
                print(f"[CACHE] {mouse} rows={len(data):,} {cache}", flush=True)
                audits.append(meta)
                continue

        data, slices, scale, median_nn = load_and_align_mouse(rows, mouse)
        cross = compute_wholebrain_local_score(data)
        score = data.WB_local_RD.to_numpy(float)
        within = data.RD_within_slice.to_numpy(float)
        quantiles = np.quantile(score, [0, .01, .05, .25, .5, .75, .95, .99, 1])
        meta = dict(
            version=VERSION,
            trait=ARGS.trait,
            mouse_id=mouse,
            slice_n=int(data.slice_id.nunique()),
            observation_n=int(len(data)),
            knn=ARGS.knn,
            bandwidth_quantile=ARGS.bandwidth_quantile,
            kernel_section_gap=ARGS.kernel_section_gap,
            section_length=ARGS.section_length,
            spatial_clip=ARGS.spatial_clip,
            alignment_low_q=ARGS.alignment_low_q,
            alignment_high_q=ARGS.alignment_high_q,
            common_scale_q=ARGS.common_scale_q,
            common_alignment_scale=scale,
            median_aligned_xy_nearest_neighbor=median_nn,
            within_slice_RD_mean=float(np.mean(within)),
            WB_local_RD_mean=float(np.mean(score)),
            WB_local_RD_fraction_below1=float(np.mean(score < 1)),
            WB_local_RD_fraction_above1=float(np.mean(score > 1)),
            WB_local_RD_quantiles=[float(x) for x in quantiles],
            **cross,
        )
        atomic_write_tsv_gz(data, cache)
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        mouse_data[mouse] = dict(data=data, slices=slices, meta=meta)
        audits.append(meta)
        print(f"[CACHE WRITE] {mouse} {cache}", flush=True)

    lo, hi = global_color_limits(mouse_data)
    print(f"[GLOBAL COLOR] lo={lo:.8g} center=1 hi={hi:.8g}", flush=True)
    for mouse, item in mouse_data.items():
        plot_mouse(mouse, item["data"], item["slices"], outdir, lo, hi)

    pd.DataFrame(audits).to_csv(
        outdir / f"{ARGS.trait}_wholebrain_spotlevel_audit.tsv",
        sep="\t", index=False,
    )
    manifest = dict(
        version=VERSION,
        method=(
            "Observation-level 3D local O/E from KNN-pooled spot mass divided "
            "by KNN-pooled uniform-within-section expected mass"
        ),
        interpretation=(
            "Whole-brain pooled relative enrichment under equal per-section "
            "trait mass; not absolute cross-section risk allocation"
        ),
        color_limits=dict(lo=lo, center=1.0, hi=hi, gamma=ARGS.color_gamma),
        parameters=vars(ARGS),
        outputs=[str(p) for p in sorted(outdir.glob("*"))],
    )
    (outdir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=str) + "\n"
    )
    print("WHOLEBRAIN_SPOTLEVEL_RENDER=PASS", flush=True)


ARGS = None
if __name__ == "__main__":
    main()
