"""Smoke and rendering tests for matplotlib and plotnine plotting helpers."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotnine as p9
import pytest

from pyvplot.plotting import (
    plot_cut_footprint_matplotlib,
    plot_cut_footprint_plotnine,
    plot_insert_size_matplotlib,
    plot_insert_size_plotnine,
    plot_phasogram_matplotlib,
    plot_phasogram_plotnine,
    plot_vplot_collection_plotnine,
    plot_vplot_matplotlib,
    plot_vplot_plotnine,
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


def test_plotnine_renderers():
    store, anchors = _make_plot_fixtures()
    vp = vplot(store, anchors, flank=80, min_len=40, max_len=160, pos_bin=10, len_bin=10)
    vp_norm = vp.normalize("cpm_per_anchor")
    vp_diff = vp.diff(vp, mode="log2fc")

    p1 = plot_vplot_plotnine(vp_norm, cmap="magma")
    p2 = plot_vplot_plotnine(vp_diff)
    coll = VPlotCollection().add(vp_norm, tf="TF1", condition="WT").add(vp_norm, tf="TF1", condition="Mut")
    p3 = plot_vplot_collection_plotnine(coll, facet="tf ~ condition")
    p4 = plot_insert_size_plotnine(store, log_y=True)
    p5 = plot_phasogram_plotnine(store.phasogram(max_lag=300))
    p6 = plot_cut_footprint_plotnine(store.cut_site_footprint(anchors, flank=40, bin_size=2))

    for p in (p1, p2, p3, p4, p5, p6):
        assert isinstance(p, p9.ggplot)
        fig = p.draw()
        plt.close(fig)


def test_signal_matrix_heatmaps():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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

    fig, (_, ax_heat) = mat.normalize("row_zscore").plot()
    assert ax_heat.get_images()[0].get_cmap().name == "RdBu_r"
    lo, hi = ax_heat.get_images()[0].get_clim()
    assert lo == -hi
    plt.close(fig)

    p = mat.plot_plotnine()
    p.draw()
    plt.close("all")

    with pytest.raises(ValueError, match="order"):
        mat.plot(order="median")


def test_proximity_footprint_and_filtered_vplot_render():
    import pyvplot as vp

    store, anchors = vp.datasets.simulate_chec(n_sites=20, seed=0)
    motifs = anchors.assign(start=anchors["center"] - 5, end=anchors["center"] + 5)
    fp = store.cut_site_footprint(motifs, flank=60, len_range="tf", split_by="proximity", motif_overlap="any")

    fig, ax = fp.plot()
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Proximal cuts", "Distal cuts"]
    fig.canvas.draw()
    plt.close(fig)

    p = fp.plot_plotnine()
    assert p.mapping["color"] == "end"
    plt.close(p.draw())

    v = store.vplot(motifs, flank=150, pos_bin=5, len_bin=5, feature="cuts_proximal", motif_overlap="any")
    fig, _ = v.normalize("cpm_per_anchor").plot()
    fig.canvas.draw()
    plt.close(fig)


def test_matrix_heatmap_profile_skips_rows_absent_from_the_store():
    from pyvplot.matrices import SignalMatrix

    vals = np.array([[2.0, 4.0, 6.0], [4.0, 8.0, 2.0], [0.0, 0.0, 0.0]])
    mat = SignalMatrix(values=vals, region_index=np.arange(3), upstream=3, downstream=0, bin_size=1,
                       on_store=np.array([True, True, False]))
    fig, (ax_prof, _) = mat.plot(order="mean")
    np.testing.assert_allclose(ax_prof.lines[0].get_ydata(), mat.mean_profile()["mean"])
    np.testing.assert_allclose(ax_prof.lines[0].get_ydata(), [3.0, 6.0, 4.0])
    plt.close(fig)
