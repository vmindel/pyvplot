"""Tests for VPlot, normalizations, smoothing, differential V-plots, and VPlotCollection."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from pyvplot.store import FragmentStore
from pyvplot.vplot import VPlot, VPlotCollection, vplot


def _make_tf_and_nucleosome_store(
    n_anchors: int = 20,
    tf_strength: int = 30,
    nuc_strength: int = 80,
    seed: int = 123,
) -> tuple[FragmentStore, pd.DataFrame]:
    """Generate synthetic TF-bound fragments (~60 bp at center) + abundant flanking nucleosomes (~150 bp)."""
    rng = np.random.default_rng(seed)
    centers = np.arange(5_000, 5_000 + n_anchors * 2_000, 2_000)
    anchors = pd.DataFrame(
        {
            "chrom": ["chr1"] * n_anchors,
            "center": centers,
            "strand": rng.choice(["+", "-"], size=n_anchors),
        }
    )

    starts: list[int] = []
    ends: list[int] = []
    for c in centers:
        # Short TF footprints centered near anchor (length ~50-70 bp)
        for _ in range(tf_strength):
            fl = int(rng.integers(50, 70))
            mid = int(c + rng.normal(0, 5))
            s = mid - fl // 2
            starts.append(s)
            ends.append(s + fl)
        # Background uniform 60 bp fragments across flanks
        for _ in range(10):
            fl = int(rng.integers(50, 70))
            mid = int(c + rng.integers(-290, 290))
            s = mid - fl // 2
            starts.append(s)
            ends.append(s + fl)
        # Abundant nucleosomes (145-160 bp) uniformly across window + phased at +/-130 bp
        for _ in range(nuc_strength):
            fl = int(rng.integers(145, 160))
            mid = int(c + rng.integers(-290, 290))
            s = mid - fl // 2
            starts.append(s)
            ends.append(s + fl)

    store = FragmentStore(
        starts={"chr1": np.asarray(starts, dtype=np.int32)},
        ends={"chr1": np.asarray(ends, dtype=np.int32)},
        assay="chec",
    )
    return store, anchors


def test_vplot_basic_and_normalizations():
    store, anchors = _make_tf_and_nucleosome_store(tf_strength=30, nuc_strength=100)
    vp = vplot(store, anchors, flank=300, min_len=20, max_len=220, pos_bin=5, len_bin=5)

    assert vp.shape == (40, 120)
    assert len(vp.pos_centers) == 120
    assert len(vp.len_centers) == 40
    assert vp.normalization == "raw"
    assert vp.is_diff is False

    # Check TF enrichment at center (pos near 0, len near 60)
    vp_cpm = vp.normalize("cpm_per_anchor")
    assert vp_cpm.normalization == "cpm_per_anchor"
    expected_scale = (store.n_fragments / 1e6) * len(anchors)
    np.testing.assert_allclose(vp_cpm.counts, vp.counts / expected_scale)

    vp_density = vp.normalize("density")
    assert pytest.approx(float(np.sum(vp_density.counts)), rel=1e-9) == 1.0

    # Expected/background normalization should elevate the 60 bp TF center well above 1.0
    # even though 150 bp nucleosomes are more abundant overall!
    vp_exp_flank = vp.normalize("expected", expected_from="flank")
    vp_exp_genome = vp.normalize("expected", expected_from="genome")
    tf_row = int(np.argmin(np.abs(vp.len_centers - 60)))
    nuc_row = int(np.argmin(np.abs(vp.len_centers - 152)))
    center_col = int(np.argmin(np.abs(vp.pos_centers - 0)))

    assert vp_exp_flank.counts[tf_row, center_col] > 3.0
    assert vp_exp_flank.counts[tf_row, center_col] > vp_exp_flank.counts[nuc_row, center_col]
    assert vp_exp_genome.counts[tf_row, center_col] > 3.0

    # log2_oe and row_zscore
    vp_oe = vp.normalize("log2_oe", expected_from="flank", pseudocount=0.1)
    assert vp_oe.counts[tf_row, center_col] > 1.5
    vp_z = vp.normalize("row_zscore")
    assert vp_z.counts[tf_row, center_col] > 2.0


def test_vplot_smoothing_and_differential():
    wt_store, anchors = _make_tf_and_nucleosome_store(tf_strength=40, nuc_strength=60, seed=10)
    # Mutant loses TF binding (tf_strength=0) while keeping nucleosomes
    mut_store, _ = _make_tf_and_nucleosome_store(tf_strength=0, nuc_strength=60, seed=11)

    vp_wt = vplot(wt_store, anchors, flank=200, min_len=20, max_len=200, pos_bin=4, len_bin=4)
    vp_mut = vplot(mut_store, anchors, flank=200, min_len=20, max_len=200, pos_bin=4, len_bin=4)

    # Smoothing preserves total mass approximately and reduces variance
    vp_sm = vp_wt.smooth(sigma=(1.5, 1.5))
    assert vp_sm.shape == vp_wt.shape
    assert np.var(vp_sm.counts) < np.var(vp_wt.counts)

    # Differential V-plot should show strong negative log2FC at the 60 bp TF center
    vp_diff = vp_mut.diff(vp_wt, mode="log2fc", pseudocount=0.5, smooth_sigma=(1.5, 1.5))
    assert vp_diff.is_diff is True
    assert vp_diff.normalization == "diff:log2fc"

    tf_row = int(np.argmin(np.abs(vp_diff.len_centers - 60)))
    center_col = int(np.argmin(np.abs(vp_diff.pos_centers - 0)))
    assert vp_diff.counts[tf_row, center_col] < -1.0

    # Other diff modes
    vp_sub = vp_mut.diff(vp_wt, mode="subtract")
    assert vp_sub.counts[tf_row, center_col] < 0.0
    vp_rat = vp_mut.diff(vp_wt, mode="ratio", pseudocount=0.5)
    assert vp_rat.counts[tf_row, center_col] < 1.0
    vp_z = vp_mut.diff(vp_wt, mode="zscore")
    assert abs(float(np.mean(vp_z.counts))) < 1e-6


def test_vplot_marginals_tidy_and_collection():
    store, anchors = _make_tf_and_nucleosome_store(n_anchors=10, tf_strength=20, nuc_strength=20)
    vp1 = store.vplot(anchors, flank=100, min_len=20, max_len=200, pos_bin=10, len_bin=10)
    vp2 = vp1.normalize("cpm_per_anchor")

    m_pos = vp1.marginal_position(len_range=(40, 80))
    assert list(m_pos.columns) == ["pos", "value"]
    assert len(m_pos) == 20
    # Peak of 40-80 bp marginal should be near 0
    peak_pos = float(m_pos.loc[m_pos["value"].idxmax(), "pos"])
    assert abs(peak_pos) <= 20.0

    m_len = vp1.marginal_length(pos_range=(-20, 20))
    assert list(m_len.columns) == ["length", "value"]
    assert len(m_len) == 18

    coll = VPlotCollection()
    coll.add(vp2, tf="CTCF", condition="WT")
    coll.add(vp2, tf="CTCF", condition="Mut")
    df = coll.to_dataframe()
    assert len(df) == 2 * vp2.counts.size
    assert {"pos", "length", "value", "tf", "condition"}.issubset(df.columns)


@pytest.mark.parametrize("sigma", [np.int64(2), np.float32(1.5), (np.int64(1), np.float64(2.0))])
def test_smooth_accepts_numpy_scalars(sigma):
    v = VPlot(
        counts=np.random.default_rng(0).random((6, 8)),
        pos_edges=np.arange(9.0),
        len_edges=np.arange(7.0),
        n_anchors=1,
        n_fragments=1,
    )
    assert v.smooth(sigma=sigma).shape == (6, 8)


def _raw_vplot(scale: float = 1.0, n_fragments: int = 2_000_000) -> VPlot:
    counts = np.arange(1.0, 49.0).reshape(6, 8) * scale
    return VPlot(
        counts=counts, pos_edges=np.arange(9.0), len_edges=np.arange(7.0),
        n_anchors=4, n_fragments=n_fragments,
    )


@pytest.mark.parametrize("method", ["cpm_per_anchor", "cpm_total", "per_anchor", "density"])
def test_normalizing_a_normalized_vplot_raises(method: str):
    normalized = _raw_vplot().normalize(method)
    with pytest.raises(ValueError, match="already normalised"):
        normalized.normalize("cpm_per_anchor")
    # smoothing keeps the unit, and a raw smoothed V-plot can still be normalised
    assert _raw_vplot().smooth(1.0).normalize(method).normalization == method


def test_diff_rejects_mixed_units_but_accepts_matching_ones():
    raw = _raw_vplot()
    cpm = _raw_vplot().normalize("cpm_per_anchor")
    with pytest.raises(ValueError, match="different units"):
        raw.diff(cpm)
    with pytest.raises(ValueError, match="different units"):
        cpm.diff(raw)
    with pytest.raises(ValueError, match="different units"):
        cpm.diff(_raw_vplot().normalize("per_anchor"))
    assert cpm.diff(_raw_vplot(2.0).normalize("cpm_per_anchor")).is_diff
    assert raw.diff(_raw_vplot(2.0)).is_diff  # two raw V-plots are normalised to CPM per anchor first


def test_cpm_is_a_deprecated_alias_of_cpm_per_anchor():
    raw = _raw_vplot()
    with pytest.warns(FutureWarning, match="cpm_per_anchor"):
        alias = raw.normalize("cpm")
    new = raw.normalize("cpm_per_anchor")
    assert alias.normalization == new.normalization == "cpm_per_anchor"
    np.testing.assert_array_equal(alias.counts, new.counts)
    np.testing.assert_allclose(new.counts, raw.counts / (raw.n_fragments / 1e6) / raw.n_anchors)
    # cpm_total is library-size CPM: no anchor term
    np.testing.assert_allclose(raw.normalize("cpm_total").counts, raw.counts / (raw.n_fragments / 1e6))
    # the defaults no longer go through the alias
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert raw.normalize().normalization == "cpm_per_anchor"
        raw.diff(_raw_vplot(2.0))


def test_n_anchors_excludes_anchors_on_chromosomes_missing_from_the_store():
    store, anchors = _make_tf_and_nucleosome_store(n_anchors=10)
    kw = dict(flank=300, min_len=20, max_len=220, pos_bin=5, len_bin=5)
    v = vplot(store, anchors, **kw)
    with pytest.warns(UserWarning, match="leave them out of n_anchors"):
        v_extra = vplot(store, pd.concat([anchors, anchors.assign(chrom="chr2")]), **kw)
    assert v.n_anchors == v_extra.n_anchors == 10
    assert v_extra.metadata["n_anchors_input"] == 20
    np.testing.assert_array_equal(v_extra.counts, v.counts)
    for method in ("cpm_per_anchor", "per_anchor"):
        np.testing.assert_allclose(v_extra.normalize(method).counts, v.normalize(method).counts)
    # every anchor missing: an empty V-plot with n_anchors 0, normalisable without dividing by 0
    with pytest.warns(UserWarning, match="No anchor matched"):
        v_none = vplot(store, anchors.assign(chrom="2"), **kw)
    assert v_none.n_anchors == 0
    assert np.all(v_none.normalize("cpm_per_anchor").counts == 0.0)


def test_diff_warns_on_double_smoothing():
    a = _raw_vplot(1.0).smooth(1.0)
    b = _raw_vplot(2.0).smooth(1.0)
    with pytest.warns(UserWarning, match="already smoothed"):
        a.diff(b, smooth_sigma=(1.0, 1.0))
    with pytest.warns(UserWarning, match="already smoothed"):
        d_after = a.diff(b, smooth_sigma=(1.0, 1.0), smooth_before=False)
    assert "smooth_sigma" in d_after.metadata


def test_marginal_inclusive_bounds_signed_diff_and_reserved_extra_cols():
    # Length 120 must be included in marginal_position(len_range='tf') at len_bin=1
    store = FragmentStore(
        starts={"chr1": np.array([940], dtype=np.int32)},
        ends={"chr1": np.array([1060], dtype=np.int32)},  # exact length 120, midpoint 1000
        assay="chec",
    )
    anchors = pd.DataFrame({"chrom": ["chr1"], "center": [1000]})
    vp = store.vplot(anchors, flank=50, min_len=20, max_len=150, pos_bin=5, len_bin=1)
    assert vp.marginal_position(len_range="tf")["value"].sum() == 1.0
    assert vp.marginal_position(len_range=(120, 120))["value"].sum() == 1.0
    assert vp.marginal_length(pos_range=(0, 0))["value"].sum() == 1.0

    # Signed normalizations cannot be diffed with log2fc or ratio
    vp_z = _raw_vplot().normalize("row_zscore")
    with pytest.raises(ValueError, match="counts \\+ pseudocount > 0"):
        vp_z.diff(vp_z, mode="log2fc", pseudocount=0.0)
    with pytest.raises(ValueError, match="counts \\+ pseudocount > 0"):
        vp_z.diff(vp_z, mode="ratio", pseudocount=0.0)

    # Reserved extra_cols guard
    with pytest.raises(ValueError, match="reserved"):
        vp.to_dataframe(pos="bad")
