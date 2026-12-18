"""matplotlib helpers for V-plots, per-anchor heatmaps, cut footprints, loci, and QC."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from pyvplot.locus import LocusVPlot
    from pyvplot.matrices import CutSiteFootprint, SignalMatrix
    from pyvplot.qc import PhasogramResult
    from pyvplot.store import FragmentStore
    from pyvplot.vplot import VPlot, VPlotCollection


def _require_matplotlib() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Matplotlib plotting requires `matplotlib`. Install it with `pip install pyvplot[plot]`."
        ) from exc
    return plt


def _vplot_scale_kind(vp: VPlot) -> str:
    """Return ``'ratio'``, ``'diverging'``, or ``'sequential'`` for colour scaling."""
    if vp.normalization == "diff:ratio":
        return "ratio"
    if vp.is_diff or vp.normalization.startswith("log2_oe") or vp.normalization == "row_zscore":
        return "diverging"
    return "sequential"


def _auto_vplot_limits(
    counts: np.ndarray,
    scale_kind: str | bool,
    vmin: float | None,
    vmax: float | None,
    quantile_clip: float = 0.995,
) -> tuple[float, float]:
    # Accept bool for internal/legacy callers (True -> 'diverging', False -> 'sequential')
    if isinstance(scale_kind, bool):
        kind = "diverging" if scale_kind else "sequential"
    else:
        kind = scale_kind

    if vmin is not None and vmax is not None and float(vmin) >= float(vmax):
        raise ValueError(f"vmin ({vmin}) must be strictly less than vmax ({vmax}).")

    finite = counts[np.isfinite(counts)]
    if len(finite) == 0:
        if kind == "diverging":
            default_lo, default_hi = -1.0, 1.0
        elif kind == "ratio":
            default_lo, default_hi = 0.0, 2.0
        else:
            default_lo, default_hi = 0.0, 1.0
        lo = default_lo if vmin is None else float(vmin)
        hi = default_hi if vmax is None else float(vmax)
        if hi <= lo:
            if vmax is None:
                hi = lo + 1.0
            else:
                lo = hi - 1.0
        return lo, hi

    if kind == "diverging":
        bound = float(np.quantile(np.abs(finite), quantile_clip))
        if bound == 0.0:
            bound = float(np.max(np.abs(finite))) or 1.0
        lo = -bound if vmin is None else float(vmin)
        hi = bound if vmax is None else float(vmax)
        if hi <= lo:
            if vmax is None:
                hi = max(float(np.max(finite)), lo + 1.0)
            else:
                lo = min(float(np.min(finite)), hi - 1.0)
        return lo, hi

    if kind == "ratio":
        q_lo = max(0.0, 1.0 - float(quantile_clip))
        auto_lo = float(np.quantile(finite, q_lo))
        auto_hi = float(np.quantile(finite, quantile_clip))
        if auto_hi <= auto_lo:
            auto_lo = float(np.min(finite))
            auto_hi = float(np.max(finite))
        if auto_hi <= auto_lo:
            auto_lo = max(0.0, min(auto_lo, 1.0) - 0.5)
            auto_hi = max(auto_hi, 1.0) + 0.5
        lo = auto_lo if vmin is None else float(vmin)
        hi = auto_hi if vmax is None else float(vmax)
        if hi <= lo:
            if vmax is None:
                hi = max(float(np.max(finite)), lo + 1.0)
            else:
                lo = min(float(np.min(finite)), hi - 1.0)
        return lo, hi

    lo = float(np.min(finite)) if vmin is None else float(vmin)
    hi = float(np.quantile(finite, quantile_clip)) if vmax is None else float(vmax)
    if vmax is None:
        if hi <= lo:
            hi = float(np.max(finite))
        if hi <= lo:
            hi = lo + 1.0
    elif vmin is None and lo >= hi:
        lo = min(float(np.min(finite)), hi - 1.0)
    return lo, hi


def _vplot_norm_and_kwargs(scale_kind: str, lo: float, hi: float) -> dict[str, Any]:
    if scale_kind == "ratio" and lo < 1.0 < hi:
        from matplotlib.colors import TwoSlopeNorm

        return {"norm": TwoSlopeNorm(vmin=lo, vcenter=1.0, vmax=hi)}
    return {"vmin": lo, "vmax": hi}


def plot_vplot_matplotlib(
    vp: VPlot,
    ax: Any = None,
    cmap: str | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    quantile_clip: float = 0.995,
    title: str | None = None,
    xlabel: str = "Distance from anchor center (bp)",
    ylabel: str = "Fragment length (bp)",
    cbar_label: str | None = None,
    colorbar: bool = True,
    center_line: bool = True,
    marginals: bool = False,
    figsize: tuple[float, float] = (6.0, 4.5),
) -> tuple[Any, Any]:
    """Render a [`VPlot`][pyvplot.VPlot] (or differential V-plot) using ``matplotlib``.

    When ``marginals=True``, draws the 1D positional marginal above the heatmap
    and the 1D length marginal to the right, returning
    ``(fig, (ax, ax_top, ax_right))``. Otherwise returns ``(fig, ax)``.
    """
    plt = _require_matplotlib()
    if marginals and ax is not None:
        raise ValueError("marginals=True creates a multi-axis layout and cannot be combined with ax=.")

    scale_kind = _vplot_scale_kind(vp)
    is_div_cmap = scale_kind in {"diverging", "ratio"}
    use_cmap = cmap if cmap is not None else ("RdBu_r" if is_div_cmap else "magma")
    lo, hi = _auto_vplot_limits(vp.counts, scale_kind, vmin, vmax, quantile_clip=quantile_clip)
    norm_kwargs = _vplot_norm_and_kwargs(scale_kind, lo, hi)
    line_color = "black" if is_div_cmap else "white"

    extent = [
        float(vp.pos_edges[0]),
        float(vp.pos_edges[-1]),
        float(vp.len_edges[0]),
        float(vp.len_edges[-1]),
    ]

    if marginals:
        fig = plt.figure(figsize=figsize)
        if colorbar:
            gs = fig.add_gridspec(
                2, 3, height_ratios=[1, 4], width_ratios=[4, 1, 0.22], hspace=0.06, wspace=0.06
            )
            cax = fig.add_subplot(gs[1, 2])
        else:
            gs = fig.add_gridspec(2, 2, height_ratios=[1, 4], width_ratios=[4, 1], hspace=0.06, wspace=0.06)
            cax = None
        ax_top = fig.add_subplot(gs[0, 0])
        ax_main = fig.add_subplot(gs[1, 0], sharex=ax_top)
        ax_right = fig.add_subplot(gs[1, 1], sharey=ax_main)
    else:
        if ax is None:
            fig, ax_main = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure
            ax_main = ax
        ax_top = None
        ax_right = None
        cax = None

    im = ax_main.imshow(
        vp.counts,
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap=use_cmap,
        interpolation="nearest",
        **norm_kwargs,
    )
    if center_line:
        ax_main.axvline(0.0, color=line_color, linestyle="--", linewidth=0.8, alpha=0.6)

    ax_main.set_xlabel(xlabel)
    ax_main.set_ylabel(ylabel)

    if marginals and ax_top is not None and ax_right is not None:
        agg = "sum" if vp.normalization == "raw" else "mean"
        pos_df = vp.marginal_position(agg=agg)
        len_df = vp.marginal_length(agg=agg)

        ax_top.plot(pos_df["pos"], pos_df["value"], color="#2c3e50", linewidth=1.2)
        if center_line:
            ax_top.axvline(0.0, color="#666666", linestyle="--", linewidth=0.8, alpha=0.6)
        if scale_kind == "diverging":
            ax_top.axhline(0.0, color="#999999", linestyle=":", linewidth=0.7)
        elif scale_kind == "ratio":
            ax_top.axhline(1.0, color="#999999", linestyle=":", linewidth=0.7)
        ax_top.tick_params(labelbottom=False)
        ax_top.spines[["top", "right"]].set_visible(False)
        ax_top.set_ylabel("Sum" if agg == "sum" else "Mean", fontsize=8)
        if title is not None:
            ax_top.set_title(title)

        ax_right.plot(len_df["value"], len_df["length"], color="#2c3e50", linewidth=1.2)
        if scale_kind == "diverging":
            ax_right.axvline(0.0, color="#999999", linestyle=":", linewidth=0.7)
        elif scale_kind == "ratio":
            ax_right.axvline(1.0, color="#999999", linestyle=":", linewidth=0.7)
        ax_right.tick_params(labelleft=False)
        ax_right.spines[["top", "right"]].set_visible(False)
        ax_right.set_xlabel("Sum" if agg == "sum" else "Mean", fontsize=8)

        if colorbar and cax is not None:
            label = cbar_label if cbar_label is not None else vp.normalization
            fig.colorbar(im, cax=cax, label=label)
        return fig, (ax_main, ax_top, ax_right)

    if title is not None:
        ax_main.set_title(title)
    if colorbar:
        label = cbar_label if cbar_label is not None else vp.normalization
        fig.colorbar(im, ax=ax_main, label=label)

    return fig, ax_main


def plot_vplot_collection_matplotlib(
    collection: VPlotCollection,
    rows: str | None = None,
    cols: str | None = None,
    ncols: int | None = None,
    cmap: str | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    quantile_clip: float = 0.995,
    sharex: bool = True,
    sharey: bool = True,
    xlabel: str = "Distance from anchor center (bp)",
    ylabel: str = "Fragment length (bp)",
    cbar_label: str | None = None,
    colorbar: bool = True,
    center_line: bool = True,
    figsize: tuple[float, float] | None = None,
) -> tuple[Any, np.ndarray]:
    """Render a [`VPlotCollection`][pyvplot.VPlotCollection] as a shared-scale ``matplotlib`` grid.

    Parameters
    ----------
    collection:
        Non-empty [`VPlotCollection`][pyvplot.VPlotCollection].
    rows, cols:
        Optional metadata column names to arrange panels as a 2D grid
        (e.g., ``rows="tf", cols="condition"``). When omitted, panels are wrapped
        left-to-right across ``ncols`` columns.
    ncols:
        Number of columns for wrapped layout (ignored when ``rows`` or ``cols``
        is given; defaults to ``min(len(collection), 4)``).
    cmap, vmin, vmax, quantile_clip:
        Shared colour map and limits across all panels.
    sharex, sharey:
        Share position/length axes across grid panels.
    xlabel, ylabel, cbar_label:
        Axis and shared colorbar labels.
    colorbar:
        Attach a single shared colorbar to the grid.
    center_line:
        Draw a dashed vertical line at position ``0``.
    figsize:
        Figure size in inches; scales with grid dimensions by default.

    Returns
    -------
    (fig, axes)
        ``axes`` is a 2D ``numpy.ndarray`` of ``matplotlib`` Axes with shape
        ``(nrows, ncols)``.
    """
    plt = _require_matplotlib()
    items = collection.items
    if not items:
        raise ValueError("Cannot plot an empty VPlotCollection.")

    kinds = {_vplot_scale_kind(vp) for vp, _ in items}
    if kinds == {"ratio"}:
        scale_kind = "ratio"
    elif kinds == {"diverging"}:
        scale_kind = "diverging"
    else:
        scale_kind = "sequential"

    is_div_cmap = scale_kind in {"diverging", "ratio"}
    use_cmap = cmap if cmap is not None else ("RdBu_r" if is_div_cmap else "magma")
    all_vals = np.concatenate([vp.counts.ravel() for vp, _ in items])
    lo, hi = _auto_vplot_limits(all_vals, scale_kind, vmin, vmax, quantile_clip=quantile_clip)
    norm_kwargs = _vplot_norm_and_kwargs(scale_kind, lo, hi)
    line_color = "black" if is_div_cmap else "white"

    # Build grid placement: (r_idx, c_idx) -> (vp, panel_title, row_label)
    placements: dict[tuple[int, int], tuple[VPlot, str | None]] = {}
    row_labels: list[str] | None = None
    col_labels: list[str] | None = None

    if rows is not None or cols is not None:
        if rows is not None:
            for _, meta in items:
                if rows not in meta:
                    raise ValueError(f"Metadata key rows={rows!r} is missing from at least one VPlot in collection.")
            row_vals = list(dict.fromkeys(meta[rows] for _, meta in items))
            row_labels = [str(v) for v in row_vals]
        else:
            row_vals = [None]
        if cols is not None:
            for _, meta in items:
                if cols not in meta:
                    raise ValueError(f"Metadata key cols={cols!r} is missing from at least one VPlot in collection.")
            col_vals = list(dict.fromkeys(meta[cols] for _, meta in items))
            col_labels = [str(v) for v in col_vals]
        else:
            col_vals = [None]

        nrows_g = len(row_vals)
        ncols_g = len(col_vals)
        row_index = {v: i for i, v in enumerate(row_vals)}
        col_index = {v: j for j, v in enumerate(col_vals)}
        for vp, meta in items:
            ri = row_index[meta[rows]] if rows is not None else 0
            ci = col_index[meta[cols]] if cols is not None else 0
            if (ri, ci) in placements:
                raise ValueError(
                    f"Duplicate VPlot for grid cell ({rows}={meta.get(rows)!r}, {cols}={meta.get(cols)!r})."
                )
            extra = [f"{k}={v}" for k, v in meta.items() if k not in {rows, cols}]
            placements[(ri, ci)] = (vp, ", ".join(extra) if extra else None)
    else:
        n = len(items)
        ncols_g = min(n, 4) if ncols is None else int(ncols)
        if ncols_g <= 0:
            raise ValueError("`ncols` must be a positive integer.")
        nrows_g = math.ceil(n / ncols_g)
        for idx, (vp, meta) in enumerate(items):
            ri, ci = divmod(idx, ncols_g)
            panel_title = ", ".join(f"{k}={v}" for k, v in meta.items()) if meta else f"#{idx + 1}"
            placements[(ri, ci)] = (vp, panel_title)

    if figsize is None:
        figsize = (3.6 * ncols_g + (0.8 if colorbar else 0.0), 3.1 * nrows_g)

    fig, axes = plt.subplots(
        nrows_g,
        ncols_g,
        figsize=figsize,
        sharex=sharex,
        sharey=sharey,
        squeeze=False,
        layout="constrained",
    )

    last_im = None
    for ri in range(nrows_g):
        for ci in range(ncols_g):
            ax = axes[ri, ci]
            entry = placements.get((ri, ci))
            if entry is None:
                ax.set_visible(False)
                continue
            vp, panel_title = entry
            extent = [
                float(vp.pos_edges[0]),
                float(vp.pos_edges[-1]),
                float(vp.len_edges[0]),
                float(vp.len_edges[-1]),
            ]
            last_im = ax.imshow(
                vp.counts,
                origin="lower",
                aspect="auto",
                extent=extent,
                cmap=use_cmap,
                interpolation="nearest",
                **norm_kwargs,
            )
            if center_line:
                ax.axvline(0.0, color=line_color, linestyle="--", linewidth=0.8, alpha=0.6)

            if col_labels is not None and ri == 0:
                hdr = col_labels[ci]
                ax.set_title(f"{hdr} ({panel_title})" if panel_title else hdr)
            elif panel_title is not None:
                ax.set_title(panel_title)

            if not sharex or ri == nrows_g - 1 or (ri + 1, ci) not in placements:
                ax.set_xlabel(xlabel)
            if ci == 0:
                if row_labels is not None:
                    ax.set_ylabel(f"{row_labels[ri]}\n{ylabel}")
                else:
                    ax.set_ylabel(ylabel)
            elif not sharey:
                ax.set_ylabel(ylabel)

    if colorbar and last_im is not None:
        norms = {vp.normalization for vp, _ in items}
        default_cbar = next(iter(norms)) if len(norms) == 1 else "Signal"
        fig.colorbar(
            last_im,
            ax=axes.ravel().tolist(),
            label=cbar_label if cbar_label is not None else default_cbar,
            shrink=0.85,
        )

    return fig, axes


def plot_insert_size_matplotlib(
    store: FragmentStore,
    ax: Any = None,
    min_len: int | None = None,
    max_len: int | None = None,
    log_y: bool = False,
    show_bands: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] = (7.0, 4.0),
) -> tuple[Any, Any]:
    """Plot fragment insert-size distribution with optional assay size-band shading."""
    plt = _require_matplotlib()
    df = store.insert_size_distribution(min_len=min_len, max_len=max_len, normalize=True)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    if len(df) > 0:
        x_vals = df["length"].to_numpy(dtype=np.float64)
        y_vals = df["fraction"].to_numpy(dtype=np.float64)
        if log_y:
            pos = y_vals > 0.0
            if np.any(pos):
                y_pos = y_vals[pos]
                baseline = max(float(np.min(y_pos)) * 0.5, 1e-12)
                ax.plot(x_vals[pos], y_pos, color="#1f4e79", linewidth=1.4)
                ax.fill_between(x_vals[pos], baseline, y_pos, color="#1f4e79", alpha=0.18)
        else:
            ax.plot(x_vals, y_vals, color="#1f4e79", linewidth=1.4)
            ax.fill_between(x_vals, 0.0, y_vals, color="#1f4e79", alpha=0.18)

    if show_bands and store.assay.size_bins:
        palette = ["#2b8cbe", "#fdae6b", "#74c476", "#9e9ac8"]
        for i, (band_name, (lo, hi)) in enumerate(store.assay.size_bins.items()):
            color = palette[i % len(palette)]
            ax.axvspan(lo, hi, color=color, alpha=0.15, label=f"{band_name} ({lo}-{hi} bp)")
        ax.legend(frameon=False, fontsize=8)

    if log_y:
        ax.set_yscale("log")
    ax.set_xlabel("Fragment length (bp)")
    ax.set_ylabel("Fraction of fragments")
    ax.set_title(title if title is not None else f"Insert-size distribution ({store.assay.name})")
    return fig, ax


def plot_phasogram_matplotlib(
    result: PhasogramResult,
    ax: Any = None,
    show_raw: bool = True,
    show_peaks: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] = (7.0, 4.0),
) -> tuple[Any, Any]:
    """Plot a nucleosome phasogram and detected NRL peaks with ``matplotlib``."""
    plt = _require_matplotlib()
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    if show_raw:
        ax.plot(result.lags, result.counts, color="#cccccc", linewidth=0.7, label="Raw")
    ax.plot(result.lags, result.smoothed, color="#2c3e50", linewidth=1.6, label="Smoothed")

    if show_peaks and len(result.peak_positions) > 0:
        for idx, pk in enumerate(result.peak_positions):
            ax.axvline(
                float(pk),
                color="#d95f02",
                linestyle="--",
                linewidth=1.0,
                alpha=0.8,
                label="Detected peaks" if idx == 0 else None,
            )

    default_title = (
        f"Nucleosome Phasogram (NRL = {result.nrl:.1f} bp)"
        if result.nrl is not None
        else "Nucleosome Phasogram"
    )
    ax.set_title(title if title is not None else default_title)
    ax.set_xlabel("Pair distance lag (bp)")
    ax.set_ylabel("Pair count")
    ax.legend(frameon=False, fontsize=8)
    return fig, ax


def plot_cut_footprint_matplotlib(
    footprint: CutSiteFootprint,
    ax: Any = None,
    title: str | None = None,
    figsize: tuple[float, float] = (7.0, 3.8),
) -> tuple[Any, Any]:
    """Plot 1-bp cleavage cut-site footprint (split by end, or combined) with ``matplotlib``."""
    plt = _require_matplotlib()
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    if footprint.proximal is not None and footprint.distal is not None:
        ax.plot(footprint.pos, footprint.proximal, color="#1b7837", linewidth=1.2, label="Proximal cuts")
        ax.plot(footprint.pos, footprint.distal, color="#762a83", linewidth=1.2, label="Distal cuts")
        ax.legend(frameon=False, fontsize=8)
    elif footprint.plus is not None and footprint.minus is not None:
        ax.plot(footprint.pos, footprint.plus, color="#d73027", linewidth=1.2, label="+ strand cuts")
        ax.plot(footprint.pos, footprint.minus, color="#4575b4", linewidth=1.2, label="- strand cuts")
        ax.legend(frameon=False, fontsize=8)
    else:
        ax.plot(footprint.pos, footprint.combined, color="#2c3e50", linewidth=1.3, label="All cuts")

    ax.axvline(0.0, color="#666666", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("Distance from anchor center (bp)")
    ax.set_ylabel(f"Cut signal ({footprint.agg})")
    ax.set_title(title if title is not None else "Cleavage Cut-Site Footprint")
    return fig, ax


def _row_order(values: np.ndarray, order: Any) -> np.ndarray:
    n = values.shape[0]
    if order is None:
        return np.arange(n)
    if isinstance(order, str):
        if order not in {"mean", "max"}:
            raise ValueError(f"Unknown order {order!r}; expected 'mean', 'max', None, or row positions.")
        if n == 0:
            return np.empty(0, dtype=np.int64)
        key = values.mean(axis=1) if order == "mean" else values.max(axis=1)
        return np.argsort(-key, kind="stable")
    idx = np.asarray(order)
    if idx.dtype == bool or idx.ndim != 1:
        raise ValueError("`order` must be 'mean', 'max', None, or a 1D array of row positions.")
    return idx.astype(np.int64)


def _heatmap_limits(
    values: np.ndarray,
    vmin: float | None,
    vmax: float | None,
    quantile_clip: float,
) -> tuple[float, float, bool]:
    if vmin is not None and vmax is not None and float(vmin) >= float(vmax):
        raise ValueError(f"vmin ({vmin}) must be strictly less than vmax ({vmax}).")
    finite = values[np.isfinite(values)]
    diverging = finite.size > 0 and float(finite.min()) < 0.0
    if diverging:
        lim = float(np.quantile(np.abs(finite), quantile_clip)) if finite.size else 1.0
        lim = lim if lim > 0 else 1.0
        lo = -lim if vmin is None else float(vmin)
        hi = lim if vmax is None else float(vmax)
        if hi <= lo:
            if vmax is None:
                hi = max(float(finite.max()), lo + 1.0)
            else:
                lo = min(float(finite.min()), hi - 1.0)
        return lo, hi, True
    hi_auto = float(np.quantile(finite, quantile_clip)) if finite.size else 1.0
    if hi_auto <= 0.0:
        hi_auto = float(finite.max()) if finite.size and finite.max() > 0 else 1.0
    lo = 0.0 if vmin is None else float(vmin)
    hi = hi_auto if vmax is None else float(vmax)
    if hi <= lo:
        if vmax is None:
            hi = max(float(finite.max()) if finite.size else lo + 1.0, lo + 1.0)
        else:
            lo = min(float(finite.min()) if finite.size else hi - 1.0, hi - 1.0)
    return lo, hi, False


def plot_signal_matrix_matplotlib(
    mat: SignalMatrix,
    order: str | Any | None = "mean",
    cmap: str | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    quantile_clip: float = 0.99,
    profile: bool = True,
    ci: float | None = 0.95,
    title: str | None = None,
    xlabel: str = "Distance from anchor center (bp)",
    cbar_label: str | None = None,
    figsize: tuple[float, float] = (4.0, 6.0),
    fig: Any = None,
) -> tuple[Any, tuple[Any, Any]]:
    """Plot a [`SignalMatrix`][pyvplot.SignalMatrix] as a heatmap, with its mean profile on top.

    Parameters
    ----------
    mat:
        Matrix to plot; one heatmap row per anchor.
    order:
        Row order, top to bottom: ``"mean"`` (default, highest row mean first),
        ``"max"``, ``None`` (input order), or an array of row positions, e.g.
        ``np.argsort(-scores["protection_score"].to_numpy())``. Positions may
        select a subset of rows.
    cmap:
        Colour map. Defaults to ``"magma"``, or ``"RdBu_r"`` centred on 0 when
        the matrix has negative values (z-scores, log ratios).
    vmin, vmax:
        Colour limits. By default ``0`` to the ``quantile_clip`` quantile, so a
        few very deep anchors do not wash out the rest.
    quantile_clip:
        Quantile used for the default upper limit.
    profile:
        Draw the mean profile (over the plotted rows) above the heatmap. Rows of
        anchors on chromosomes absent from the store (``mat.on_store``) are
        drawn but left out of the mean, as in
        [`mean_profile`][pyvplot.SignalMatrix.mean_profile].
    ci:
        Confidence level of the shaded band around the profile; ``None`` for no band.
    title, xlabel, cbar_label:
        Labels; ``cbar_label`` defaults to the matrix's normalisation.
    figsize:
        Figure size in inches (ignored when ``fig`` is provided).
    fig:
        Optional existing ``matplotlib`` ``Figure`` or ``SubFigure`` to draw
        into (useful for multi-panel layouts).

    Returns
    -------
    (fig, (ax_profile, ax_heatmap))
        ``ax_profile`` is ``None`` when ``profile=False``.
    """
    plt = _require_matplotlib()
    if ci is not None and not (0.0 < float(ci) < 1.0):
        raise ValueError(f"`ci` must lie strictly in (0, 1) or be None, got {ci!r}.")

    rows = _row_order(mat.values, order)
    vals = mat.values[rows]
    lo, hi, diverging = _heatmap_limits(vals, vmin, vmax, quantile_clip)
    use_cmap = cmap if cmap is not None else ("RdBu_r" if diverging else "magma")

    target_fig = plt.figure(figsize=figsize) if fig is None else fig
    if profile:
        gs = target_fig.add_gridspec(2, 2, height_ratios=[1, 4], width_ratios=[1, 0.05], hspace=0.05, wspace=0.05)
        ax_prof = target_fig.add_subplot(gs[0, 0])
        ax_heat = target_fig.add_subplot(gs[1, 0], sharex=ax_prof)
        cax = target_fig.add_subplot(gs[1, 1])
    else:
        gs = target_fig.add_gridspec(1, 2, width_ratios=[1, 0.05], wspace=0.05)
        ax_prof = None
        ax_heat = target_fig.add_subplot(gs[0, 0])
        cax = target_fig.add_subplot(gs[0, 1])

    n = vals.shape[0]
    if n > 0:
        mappable = ax_heat.imshow(
            vals,
            aspect="auto",
            cmap=use_cmap,
            vmin=lo,
            vmax=hi,
            extent=[-mat.upstream, mat.downstream, n, 0],
        )
    else:
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize

        ax_heat.set_xlim(-mat.upstream, mat.downstream)
        ax_heat.set_ylim(1, 0)
        ax_heat.text(
            0.5,
            0.5,
            "No anchors",
            transform=ax_heat.transAxes,
            ha="center",
            va="center",
            color="#666666",
            fontsize=9,
        )
        mappable = ScalarMappable(norm=Normalize(vmin=lo, vmax=hi), cmap=use_cmap)

    ax_heat.axvline(0.0, color="white" if not diverging else "black", linestyle="--", linewidth=0.8, alpha=0.6)
    ax_heat.set_xlabel(xlabel)
    ax_heat.set_ylabel(f"{n:,} anchors")
    ax_heat.set_yticks([])
    target_fig.colorbar(mappable, cax=cax, label=cbar_label if cbar_label is not None else mat.normalization)

    if ax_prof is not None:
        x = mat.bin_centers
        pvals = vals if mat.on_store is None else vals[mat.on_store[rows]]
        n_prof = int(pvals.shape[0])
        mean = pvals.mean(axis=0) if n_prof else np.zeros(mat.n_bins)
        ax_prof.plot(x, mean, color="#2c3e50", linewidth=1.2)
        if ci is not None and n_prof > 1:
            z = float(NormalDist().inv_cdf(0.5 + 0.5 * float(ci)))
            sem = pvals.std(axis=0, ddof=1) / np.sqrt(n_prof)
            ax_prof.fill_between(x, mean - z * sem, mean + z * sem, color="#2c3e50", alpha=0.2, linewidth=0)
        ax_prof.axvline(0.0, color="#666666", linestyle="--", linewidth=0.8, alpha=0.6)
        ax_prof.set_ylabel("Mean")
        ax_prof.tick_params(labelbottom=False)
        ax_prof.spines[["top", "right"]].set_visible(False)

    top = ax_prof if ax_prof is not None else ax_heat
    lr = "all lengths" if mat.len_range is None else f"{mat.len_range[0]}-{mat.len_range[1]} bp"
    top.set_title(title if title is not None else f"{mat.feature}, {lr}")
    return target_fig, (ax_prof, ax_heat)


_LOCUS_COLORS = {
    "midpoint": "#2c3e50",
    "proximal": "#1b7837",
    "distal": "#762a83",
    "left": "#d73027",
    "right": "#4575b4",
    "upstream": "#d73027",
    "downstream": "#4575b4",
}
_LOCUS_OVERLAP_COLORS = {"full": "#b2182b", "partial": "#ef8a62", "none": "#999999"}


def _locus_palette(color_by: str | None, palette: dict[str, Any] | None) -> dict[str, Any]:
    """Default colours for ``color_by``, with ``palette`` merged over them (unknown levels raise)."""
    if color_by is None:
        if palette is not None:
            raise ValueError("palette= needs color_by='end' or 'motif_overlap'; with color_by=None there are no levels.")
        return dict(_LOCUS_COLORS)
    defaults = _LOCUS_COLORS if color_by == "end" else _LOCUS_OVERLAP_COLORS
    merged = dict(defaults)
    if palette is not None:
        unknown = set(palette) - set(defaults)
        if unknown:
            raise ValueError(
                f"palette has levels {sorted(unknown)} that color_by={color_by!r} does not use; "
                f"valid levels: {list(defaults)}."
            )
        merged.update(palette)
    return merged


def _locus_labels(lv: LocusVPlot) -> tuple[str, str]:
    if lv.coords == "genomic":
        return f"{lv.chrom} position (bp)", "Fragment length (bp)"
    ref = "motif" if lv.motif is not None else "window centre"
    return f"Distance from {ref} centre (bp)", "Fragment length (bp)"


def plot_locus_matplotlib(
    lv: LocusVPlot,
    ax: Any = None,
    color_by: str | None = "end",
    size: float = 8.0,
    alpha: float = 0.6,
    title: str | None = None,
    motif_color: str = "#f2c14e",
    figsize: tuple[float, float] = (8.0, 4.0),
    palette: dict[str, Any] | None = None,
) -> tuple[Any, Any]:
    """Scatter of a [`LocusVPlot`][pyvplot.LocusVPlot] with ``matplotlib``; the motif is shaded.

    ``color_by`` is ``"end"`` (proximal/distal, left/right or midpoint), ``"motif_overlap"``
    or ``None`` for a single colour. ``palette`` maps levels to colours and is merged over
    the defaults, so ``{"proximal": "#e66101"}`` changes one level only. Levels for
    ``"end"``: ``midpoint``, ``proximal``, ``distal``, ``left``, ``right``, ``upstream``,
    ``downstream``; for
    ``"motif_overlap"``: ``full``, ``partial``, ``none``. Returns ``(fig, ax)``.
    """
    plt = _require_matplotlib()
    if color_by not in {"end", "motif_overlap", None}:
        raise ValueError(f"color_by must be 'end', 'motif_overlap' or None, got {color_by!r}.")
    colors = _locus_palette(color_by, palette)
    if color_by == "motif_overlap" and lv.motif is None:
        raise ValueError("color_by='motif_overlap' needs a motif; pass motif=... to locus_vplot.")
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    span = lv.motif_span
    if span is not None:
        ax.axvspan(span[0], span[1], color=motif_color, alpha=0.35, linewidth=0, label="motif", zorder=0)

    pts = lv.points
    if color_by is None or len(pts) == 0:
        ax.scatter(pts["x"], pts["frag_len"], s=size, alpha=alpha, color=_LOCUS_COLORS["midpoint"], linewidths=0)
    else:
        for level in pts[color_by].cat.categories:
            sub = pts[pts[color_by] == level]
            if len(sub):
                ax.scatter(sub["x"], sub["frag_len"], s=size, alpha=alpha, color=colors[level], linewidths=0, label=str(level))

    ax.set_xlim(*lv.xlim)
    xlabel, ylabel = _locus_labels(lv)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title if title is not None else f"{lv.chrom}:{lv.start}-{lv.end} ({lv.feature})")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=8, markerscale=2)
    return fig, ax
