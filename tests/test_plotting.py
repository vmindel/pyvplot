"""Smoke and rendering tests for matplotlib plotting helpers."""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import TwoSlopeNorm

from pyvplot.matrices import SignalMatrix
from pyvplot.plotting import (
    plot_cut_footprint_matplotlib,
    plot_insert_size_matplotlib,
    plot_phasogram_matplotlib,
    plot_vplot_collection_matplotlib,
    plot_vplot_matplotlib,
)
from pyvplot.store import FragmentStore
from pyvplot.vplot import VPlotCollection, vplot


def _make_plot_fixtures() -> tuple[FragmentStore, pd.DataFrame]:
    rng = np.random.default_rng(99)
    centers = np.array([1000, 3000, 5000])
    anchors = pd.DataFrame({"chrom": ["chr1"] * 3, "center": centers, "strand": ["+", "-", "+"]})
    starts: list[int] = []
    ends: list[int] = []
    for c in centers:
        for _ in range(40):
            fl = int(rng.integers(40, 180))
            mid = int(c + rng.normal(0, 40))
            starts.append(mid - fl // 2)
            ends.append(mid - fl // 2 + fl)
    store = FragmentStore(
        {"chr1": np.asarray(starts, dtype=np.int32)},
        {"chr1": np.asarray(ends, dtype=np.int32)},
        assay="chec",
    )
    return store, anchors


def test_matplotlib_renderers():
    store, anchors = _make_plot_fixtures()
    vp = vplot(store, anchors, flank=100, min_len=30, max_len=190, pos_bin=5, len_bin=5)
    vp_diff = vp.diff(vp, mode="log2fc", smooth_sigma=(1.0, 1.0))

    fig1, _ = plot_vplot_matplotlib(vp.normalize("cpm_per_anchor"), title="WT V-plot")
    fig2, _ = plot_vplot_matplotlib(vp_diff, title="Diff V-plot")
    fig3, _ = plot_insert_size_matplotlib(store, log_y=False)
    fig4, _ = plot_insert_size_matplotlib(store, log_y=True)
    ph = store.phasogram(max_lag=400)
    fig5, _ = plot_phasogram_matplotlib(ph)
    fp = store.cut_site_footprint(anchors, flank=50, bin_size=1)
    fig6, _ = plot_cut_footprint_matplotlib(fp)

    for fig in (fig1, fig2, fig3, fig4, fig5, fig6):
        fig.canvas.draw()
        plt.close(fig)


def test_vplot_diverging_ratio_and_marginals():
    store, anchors = _make_plot_fixtures()
    vp = vplot(store, anchors, flank=100, min_len=30, max_len=190, pos_bin=10, len_bin=10)

    # Signed normalisations auto-select diverging RdBu_r centred on 0
    for vp_signed in (
        vp.normalize("log2_oe", expected_from="genome", pseudocount=0.1),
        vp.normalize("row_zscore"),
    ):
        fig, ax = vp_signed.plot()
        im = ax.get_images()[0]
        assert im.get_cmap().name == "RdBu_r"
        lo, hi = im.get_clim()
        assert lo == pytest.approx(-hi)
        fig.canvas.draw()
        plt.close(fig)

    # Ratio diff centres around 1.0 using TwoSlopeNorm when values span both sides of 1.0
    vp2 = vplot(
        store.filter(min_len=30, max_len=100),
        anchors,
        flank=100,
        min_len=30,
        max_len=190,
        pos_bin=10,
        len_bin=10,
    )
    vp_rat = vp2.diff(vp, mode="ratio", pseudocount=0.5)
    fig, ax = vp_rat.plot()
    im = ax.get_images()[0]
    assert im.get_cmap().name == "RdBu_r"
    assert isinstance(im.norm, TwoSlopeNorm)
    assert im.norm.vcenter == 1.0
    fig.canvas.draw()
    plt.close(fig)

    # Marginals layout
    fig, (ax_main, ax_top, ax_right) = vp.normalize("cpm_per_anchor").plot(marginals=True, title="With marginals")
    assert ax_top.get_title() == "With marginals"
    assert len(ax_top.lines) >= 1 and len(ax_right.lines) >= 1
    assert ax_main.get_images()
    fig.canvas.draw()
    plt.close(fig)

    with pytest.raises(ValueError, match="marginals=True"):
        _, ax_existing = plt.subplots()
        try:
            vp.plot(ax=ax_existing, marginals=True)
        finally:
            plt.close("all")


def test_vplot_collection_matplotlib_grid():
    store, anchors = _make_plot_fixtures()
    vp = vplot(store, anchors, flank=80, min_len=40, max_len=160, pos_bin=10, len_bin=10)
    vp_norm = vp.normalize("cpm_per_anchor")

    coll = (
        VPlotCollection()
        .add(vp_norm, tf="TF1", condition="WT")
        .add(vp_norm, tf="TF1", condition="Mut")
        .add(vp_norm, tf="TF2", condition="WT")
        .add(vp_norm, tf="TF2", condition="Mut")
    )
    fig, axes = coll.plot(rows="tf", cols="condition")
    assert axes.shape == (2, 2)
    assert axes[0, 0].get_title() == "WT"
    assert axes[0, 1].get_title() == "Mut"
    assert "TF1" in axes[0, 0].get_ylabel()
    assert "TF2" in axes[1, 0].get_ylabel()
    fig.canvas.draw()
    plt.close(fig)

    # Wrapped layout with ncols=3 hides the 2 unused panels
    fig2, axes2 = plot_vplot_collection_matplotlib(coll, ncols=3)
    assert axes2.shape == (2, 3)
    assert not axes2[1, 1].get_visible() and not axes2[1, 2].get_visible()
    fig2.canvas.draw()
    plt.close(fig2)

    with pytest.raises(ValueError, match="empty VPlotCollection"):
        VPlotCollection().plot()
    with pytest.raises(ValueError, match="missing"):
        coll.plot(rows="nonexistent")


def test_insert_size_log_y_handles_zeros_cleanly():
    store = FragmentStore(
        starts={"chr1": np.array([100, 200], dtype=np.int32)},
        ends={"chr1": np.array([150, 350], dtype=np.int32)},
        assay="chec",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig, _ = plot_insert_size_matplotlib(store, min_len=20, max_len=200, log_y=True)
        fig.canvas.draw()
        plt.close(fig)


def test_signal_matrix_heatmaps_and_edge_cases():
    import pyvplot as vp

    store, anchors = vp.datasets.simulate_chec(n_sites=20, seed=0)
    mat = store.to_matrix(anchors, flank=200, bin_size=10, feature="midpoint", len_range="tf")

    fig, (ax_prof, ax_heat) = mat.plot()
    img = ax_heat.get_images()[0].get_array()
    np.testing.assert_allclose(np.asarray(img).mean(axis=1), np.sort(mat.values.mean(axis=1))[::-1])
    assert ax_prof is not None and ax_heat.get_xlim() == (-200.0, 200.0)
    plt.close(fig)

    order = np.arange(mat.n_anchors)[::-1][:5]
    fig, (ax_prof, ax_heat) = mat.plot(order=order, profile=False)
    assert ax_prof is None
    np.testing.assert_array_equal(np.asarray(ax_heat.get_images()[0].get_array()), mat.values[order])
    plt.close(fig)

    fig, (_, ax_heat) = mat.normalize("row_zscore").plot(ci=0.80)
    assert ax_heat.get_images()[0].get_cmap().name == "RdBu_r"
    lo, hi = ax_heat.get_images()[0].get_clim()
    assert lo == -hi
    plt.close(fig)

    # Empty 0-row SignalMatrix plots without crashing
    empty = SignalMatrix(values=np.empty((0, 10)), region_index=np.array([]), upstream=50, downstream=50, bin_size=10)
    fig_e, (ax_p, ax_h) = empty.plot()
    assert ax_p is not None and ax_h.get_ylabel() == "0 anchors"
    fig_e.canvas.draw()
    plt.close(fig_e)

    # SubFigure support via fig=
    outer = plt.figure(figsize=(8, 5))
    subfigs = outer.subfigures(1, 2)
    ret_fig, _ = mat.plot(fig=subfigs[0])
    assert ret_fig is subfigs[0]
    outer.canvas.draw()
    plt.close(outer)

    with pytest.raises(ValueError, match="order"):
        mat.plot(order="median")
    with pytest.raises(ValueError, match="ci"):
        mat.plot(ci=1.2)


def test_proximity_footprint_and_filtered_vplot_render():
    import pyvplot as vp

    store, anchors = vp.datasets.simulate_chec(n_sites=20, seed=0)
    motifs = anchors.assign(start=anchors["center"] - 5, end=anchors["center"] + 5)
    fp = store.cut_site_footprint(motifs, flank=60, len_range="tf", split_by="proximity", motif_overlap="any")

    fig, ax = fp.plot()
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Proximal cuts", "Distal cuts"]
    fig.canvas.draw()
    plt.close(fig)

    v = store.vplot(motifs, flank=150, pos_bin=5, len_bin=5, feature="cuts_proximal", motif_overlap="any")
    fig, _ = v.normalize("cpm_per_anchor").plot()
    fig.canvas.draw()
    plt.close(fig)


def test_matrix_heatmap_profile_skips_rows_absent_from_the_store():
    vals = np.array([[2.0, 4.0, 6.0], [4.0, 8.0, 2.0], [0.0, 0.0, 0.0]])
    mat = SignalMatrix(
        values=vals,
        region_index=np.arange(3),
        upstream=3,
        downstream=0,
        bin_size=1,
        on_store=np.array([True, True, False]),
    )
    fig, (ax_prof, _) = mat.plot(order="mean")
    np.testing.assert_allclose(ax_prof.lines[0].get_ydata(), mat.mean_profile()["mean"])
    np.testing.assert_allclose(ax_prof.lines[0].get_ydata(), [3.0, 6.0, 4.0])
    plt.close(fig)
