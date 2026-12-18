"""Tests for k-mer cleavage bias estimation, matrix correction, and control normalization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pyvplot.bias import KmerBiasTable, normalize_by_control, reverse_complement
from pyvplot.matrices import SignalMatrix
from pyvplot.store import FragmentStore


def test_reverse_complement_and_table_loading(tmp_path: Path):
    assert reverse_complement("ACGTNNac") == "gtNNACGT"

    tsv = tmp_path / "bias.tsv"
    tsv.write_text("kmer\tscore\nAAAA\t2.0\nTTTT\t0.5\nACGT\t1.0\n", encoding="utf-8")
    tbl = KmerBiasTable.from_table(tsv, normalize=False)
    assert tbl.k == 4
    assert tbl["AAAA"] == 2.0
    assert tbl["TTTT"] == 0.5
    assert tbl["ACGT"] == 1.0


def test_empirical_kmer_bias_estimation_from_cuts():
    """Plant a strong 4-mer cleavage preference at 'GATC' and verify KmerBiasTable.from_cuts recovers it."""
    rng = np.random.default_rng(42)
    bases = np.array(list("ACGT"))
    seq = "".join(rng.choice(bases, size=20_000))

    # Find every occurrence of 'GATC' and place heavy cleavage cuts at its center (offset 2)
    starts: list[int] = []
    ends: list[int] = []
    for i in range(50, len(seq) - 200):
        if seq[i : i + 4] == "GATC":
            cut_pos = i + 2
            for _ in range(15):
                starts.append(cut_pos)
                ends.append(cut_pos + 80)

    # Also add uniform background cuts
    bg_starts = rng.integers(50, len(seq) - 200, size=1000)
    starts.extend(bg_starts.tolist())
    ends.extend((bg_starts + 80).tolist())

    store = FragmentStore(
        starts={"chr1": np.asarray(starts, dtype=np.int32)},
        ends={"chr1": np.asarray(ends, dtype=np.int32)},
        assay="chec",
    )

    bias = KmerBiasTable.from_cuts(store, {"chr1": seq}, k=4, cut_offset=2, pseudocount=1.0)
    # 'GATC' (palindromic!) must have the highest cleavage bias weight of all 256 4-mers
    gatc_score = bias["GATC"]
    assert gatc_score == float(np.max(bias.weights))
    assert gatc_score > 3.0


def test_bias_correction_removes_sequence_artifact():
    # Construct a 4-mer bias table where 'GATC' has 4x higher cleavage propensity
    bias = KmerBiasTable.from_dict({"GATC": 4.0}, cut_offset=2, normalize=False)

    # Sequence of length 20 with 'GATC' at positions 8..12 (cut_offset=2 -> base 10 has bias 4.0)
    seq = "AAAAAAAA" + "GATC" + "AAAAAAAA"
    exp = bias.score_sequence(seq)
    assert exp[10] == 4.0
    assert exp[5] == 1.0

    # Observed signal is purely proportional to bias (no true TF signal: 4.0 at base 10, 1.0 elsewhere)
    mat = SignalMatrix(
        values=exp[None, :].copy(),
        region_index=np.array(["a0"]),
        upstream=10,
        downstream=10,
        bin_size=1,
        feature="cuts_plus",
    )

    corrected = bias.correct_matrix(mat, [seq], preserve_scale=True)
    # After bias correction, all 20 positions should be flat (uniform)!
    assert np.std(corrected.values[0]) < 1e-4
    # Total signal sum preserved
    assert pytest.approx(float(np.sum(corrected.values)), rel=1e-6) == float(np.sum(mat.values))


def test_normalize_by_control_matrix_and_array():
    m_sig = SignalMatrix(
        values=np.array([[10.0, 20.0], [5.0, 5.0]]),
        region_index=np.array([0, 1]),
        upstream=10,
        downstream=10,
        bin_size=10,
    )
    m_ctrl = SignalMatrix(
        values=np.array([[5.0, 5.0], [5.0, 5.0]]),
        region_index=np.array([0, 1]),
        upstream=10,
        downstream=10,
        bin_size=10,
    )

    res_log2 = normalize_by_control(m_sig, m_ctrl, mode="log2fc", pseudocount=0.0)
    assert isinstance(res_log2, SignalMatrix)
    np.testing.assert_allclose(res_log2.values, [[1.0, 2.0], [0.0, 0.0]])

    arr_sub = normalize_by_control(m_sig.values, m_ctrl.values, mode="subtract")
    np.testing.assert_allclose(arr_sub, [[5.0, 15.0], [0.0, 0.0]])


def _random_genome(n: int = 300_000, seed: int = 0) -> str:
    return "".join(np.random.default_rng(seed).choice(list("ACGT"), n))


def _boundaries_with_dinucleotide(seq: str, dinuc: str) -> np.ndarray:
    """Boundaries b (between base b-1 and b) whose flanking bases read ``dinuc`` on the forward strand."""
    return np.array([b for b in range(1, len(seq)) if seq[b - 1 : b + 1] == dinuc])


def test_from_cuts_learns_right_end_preference_in_reverse_frame():
    """A cutter that only cuts at AC (reading 5'->3') cuts forward GT on the opposite strand.

    Left ends at forward-AC boundaries and right ends at forward-GT boundaries must both
    teach the table that AC is preferred.
    """
    rng = np.random.default_rng(1)
    seq = _random_genome()
    lens = lambda n: rng.integers(40, 120, n)  # noqa: E731

    left = np.sort(_boundaries_with_dinucleotide(seq, "AC")[:15_000])
    left_store = FragmentStore.from_arrays({"c": left}, {"c": left + lens(len(left))})
    right = np.sort(_boundaries_with_dinucleotide(seq, "GT")[:15_000])
    right_store = FragmentStore.from_arrays({"c": right - lens(len(right))}, {"c": right})

    for store in (left_store, right_store):
        table = KmerBiasTable.from_cuts(store, {"c": seq}, k=2, cut_offset=1)
        assert table["AC"] == float(np.max(table.weights))
        assert table["AC"] > 5.0


def test_from_cuts_stranded_minus_reads_use_their_own_base():
    """Stranded 5' ends: a minus read whose 5' base sits right after an RC-frame AC cut."""
    seq = _random_genome(seed=3)
    # Forward-strand AC boundary b: the cut is before base b. Minus-strand AC means forward
    # GT at (b-1, b); the minus read's 5' base is b-1.
    pos = np.sort(_boundaries_with_dinucleotide(seq, "GT")[:15_000] - 1)
    store = FragmentStore.from_arrays(
        {"c": pos}, {"c": pos + 1}, assay="chip_exo", strands={"c": np.full(len(pos), -1)}
    )
    table = KmerBiasTable.from_cuts(store, {"c": seq}, k=2, cut_offset=1)
    assert table["AC"] == float(np.max(table.weights))


def _oriented_scores(table: KmerBiasTable, seq: str, frame: str) -> np.ndarray:
    return table.expected_matrix([seq], frame=frame)[0]


@pytest.mark.parametrize("feature,frame", [("cuts_plus", "forward"), ("cuts_minus", "reverse"), ("cuts", "both")])
def test_correct_matrix_flattens_its_own_expectation_per_feature(feature: str, frame: str):
    rng = np.random.default_rng(4)
    seq = "".join(rng.choice(list("ACGT"), 60))
    table = KmerBiasTable.from_dict(
        {a + b: float(1 + 3 * (a + b == "AC") + 2 * (a + b == "GT")) for a in "ACGT" for b in "ACGT"},
        cut_offset=1,
    )
    exp = _oriented_scores(table, seq, frame)
    assert exp.std() > 0.1
    mat = SignalMatrix(
        values=exp[None, :].copy(), region_index=np.array(["a"]), upstream=30, downstream=30,
        bin_size=1, feature=feature,
    )
    out = table.correct_matrix(mat, [seq])
    assert np.std(out.values[0]) < 1e-4


def test_reverse_frame_matches_cuts_of_the_opposite_strand():
    """Bin i of a right-end profile scores the reverse-strand k-mer across boundary i."""
    table = KmerBiasTable.from_dict({"AC": 5.0}, cut_offset=1, normalize=False)
    seq = "TTTTGTTTT"  # forward 'GT' spans boundary 5 (bases 4,5); RC reading gives 'AC'
    exp = table.score_sequence_reverse(seq)
    assert exp[5] == 5.0
    assert np.count_nonzero(exp != 1.0) == 1
    # a '-' anchor sees the same sequence reverse-complemented
    assert table.score_sequence_reverse(reverse_complement(seq), strand="-")[5] == 5.0


def test_correct_matrix_rejects_non_cut_features():
    table = KmerBiasTable.from_dict({"AC": 2.0}, cut_offset=1)
    mat = SignalMatrix(
        values=np.ones((1, 10)), region_index=np.array(["a"]), upstream=5, downstream=5,
        bin_size=1, feature="midpoint",
    )
    with pytest.raises(ValueError, match="cut-site"):
        table.correct_matrix(mat, ["A" * 10])


def _depth_scaled_vplots():
    from pyvplot.vplot import VPlot

    rng = np.random.default_rng(0)
    base = rng.poisson(40, (6, 8)).astype(float)
    kw = dict(pos_edges=np.arange(9.0), len_edges=np.arange(7.0), n_anchors=1_000)
    sig = base.copy()
    sig[:, :4] *= 4  # a true 4x gain in the left half
    # 50M-fragment libraries, so one raw count is ~2e-5 CPM per anchor
    return (
        VPlot(counts=sig, n_fragments=50_000_000, **kw),
        VPlot(counts=base, n_fragments=50_000_000, **kw),
    )


def test_normalize_by_control_default_pseudocount_is_scale_aware():
    sig, ctrl = _depth_scaled_vplots()
    raw = normalize_by_control(sig, ctrl, mode="log2fc")
    cpm = normalize_by_control(sig.normalize("cpm_per_anchor"), ctrl.normalize("cpm_per_anchor"), mode="log2fc")
    # Same biology whatever the units: the default must not depend on them
    np.testing.assert_allclose(cpm.counts, raw.counts, atol=0.05)
    assert 1.5 < np.median(raw.counts[:, :4]) < 2.5
    # An explicit raw-count pseudocount swamps CPM-scaled values; that is what the default avoids
    swamped = normalize_by_control(sig.normalize("cpm_per_anchor"), ctrl.normalize("cpm_per_anchor"), mode="log2fc", pseudocount=1.0)
    assert np.abs(swamped.counts).max() < 0.01


def test_normalize_by_control_rejects_mixed_units():
    sig, ctrl = _depth_scaled_vplots()
    with pytest.raises(ValueError, match="different units"):
        normalize_by_control(sig.normalize("cpm_per_anchor"), ctrl)
    m = SignalMatrix(values=np.ones((1, 4)), region_index=np.array([0]), upstream=2, downstream=2,
                     bin_size=1, n_fragments=1_000_000)
    with pytest.raises(ValueError, match="different units"):
        normalize_by_control(m.normalize("cpm"), m)
    # matrices: default pseudocount is half a raw count in the matrix's units
    cpm = m.normalize("cpm")
    out = normalize_by_control(cpm, cpm, mode="ratio")
    np.testing.assert_allclose(out.values, 1.0)


def test_kmer_counting_is_independent_of_chunk_size():
    from pyvplot.bias import _count_kmers

    rng = np.random.default_rng(5)
    seq = "".join(rng.choice(list("ACGTN"), 20_000, p=[0.24, 0.24, 0.24, 0.24, 0.04]))
    k_starts = rng.integers(-10, 20_010, 5_000)
    ref_bg, ref_obs = _count_kmers(seq, 3, k_starts, chunk=10**9)
    for chunk in (1, 7, 999, 8_192):
        bg, obs = _count_kmers(seq, 3, k_starts, chunk=chunk)
        np.testing.assert_array_equal(bg, ref_bg)
        np.testing.assert_array_equal(obs, ref_obs)
    # k-mers touching N are skipped, and out-of-range starts are ignored
    assert ref_bg.sum() < len(seq) - 2
    assert ref_obs.sum() <= ((k_starts >= 0) & (k_starts < len(seq) - 2)).sum()


def test_extract_anchor_sequences_and_correct_footprint():
    import pandas as pd

    import pyvplot as vp

    rng = np.random.default_rng(19)
    genome = {"chr1": "".join(rng.choice(list("ACGT"), 2_000))}
    anchors = pd.DataFrame(
        {"chrom": ["chr1", "chr1"], "center": [500, 1200], "strand": ["+", "-"]},
        index=["site_plus", "site_minus"],
    )
    bias = KmerBiasTable.from_dict({"GATC": 4.0, "ACGT": 2.5}, cut_offset=2)

    seqs = vp.extract_anchor_sequences(anchors, genome, flank=30, k=bias.k, cut_offset=bias.cut_offset)
    assert len(seqs) == 2 and all(len(s) == 60 + bias.k - 1 for s in seqs)
    # '+' anchor matches direct slice [500 - 30 - 2 : 500 + 30 + 1]
    assert seqs[0] == genome["chr1"][500 - 32 : 500 + 31]
    # '-' anchor matches reverse complement of [1200 - 30 - 1 : 1200 + 30 + 2]
    assert seqs[1] == reverse_complement(genome["chr1"][1200 - 31 : 1200 + 32])

    # Build a synthetic store and verify correct_matrix(..., anchors=anchors) matches explicit sequences
    starts = rng.integers(400, 1300, size=300, dtype=np.int32)
    store = FragmentStore({"chr1": starts}, {"chr1": starts + rng.integers(30, 100, size=300, dtype=np.int32)}, assay="chec")
    mat = store.to_matrix(anchors, flank=30, bin_size=1, feature="cuts")
    c_explicit = bias.correct_matrix(mat, seqs)
    c_auto = bias.correct_matrix(mat, genome, anchors=anchors)
    np.testing.assert_allclose(c_auto.values, c_explicit.values)

    # Verify correct_footprint works on strand-split and unsplit CutSiteFootprints
    fp = store.cut_site_footprint(anchors, flank=30, bin_size=1)
    fp_cor = bias.correct_footprint(fp, genome, anchors=anchors)
    assert fp_cor.plus is not None and fp_cor.minus is not None
    np.testing.assert_allclose(fp_cor.plus + fp_cor.minus, fp_cor.combined)
    assert fp_cor.matrix_plus is not None and fp_cor.matrix_plus.normalization.endswith("+kmer_bias")

    fp_unsplit = store.cut_site_footprint(anchors, flank=30, bin_size=1, split_strands=False)
    fp_unsplit_cor = bias.correct_footprint(fp_unsplit, seqs)
    assert fp_unsplit_cor.plus is None
    np.testing.assert_allclose(fp_unsplit_cor.combined, fp_unsplit_cor.matrix_combined.values.mean(axis=0))


@pytest.mark.parametrize("orient", [True, False])
@pytest.mark.parametrize(("up", "dn"), [(60, 60), (40, 80)])
@pytest.mark.parametrize("k", [5, 6])
@pytest.mark.parametrize("width", [20, 19])  # integer and half-integer anchor centre
@pytest.mark.parametrize("strand", ["+", "-"])
def test_extract_anchor_sequences_aligns_kmers_with_matrix_bins(width, strand, k, up, dn, orient):
    # Each cut's expectation must be the weight the table gives that cut's own k-mer.
    import pandas as pd

    import pyvplot as vp

    rng = np.random.default_rng(3)
    g = "".join(rng.choice(list("ACGT"), 3000))
    off = k // 2
    tab = KmerBiasTable(k=k, weights=rng.uniform(0.2, 5.0, 4**k), cut_offset=off)
    anchors = pd.DataFrame({"chrom": ["chr1"], "start": [1490], "end": [1490 + width], "strand": [strand]})
    seqs = vp.extract_anchor_sequences(anchors, {"chr1": g}, upstream=up, downstream=dn, k=k, orient=orient)
    strands = None if orient else [strand]
    checked = 0
    for s, e in [(1471, 1530), (1452, 1499), (1503, 1541), (1460, 1525)]:
        store = FragmentStore({"chr1": np.array([s])}, {"chr1": np.array([e])}, assay="chec")
        for feat in ("cuts_plus", "cuts_minus"):
            m = vp.to_matrix(store, anchors, upstream=up, downstream=dn, bin_size=1, feature=feat)
            hit = np.flatnonzero(m.values[0])
            if len(hit) != 1:
                continue
            cor = tab.correct_matrix(m, seqs, strands=strands, pseudocount=0, preserve_scale=False)
            left = (feat == "cuts_plus") == (strand == "+")
            kmer = g[s - off : s - off + k] if left else reverse_complement(g[e - k + off : e + off])
            assert 1.0 / cor.values[0, hit[0]] == pytest.approx(tab.score_sequence(kmer)[off])
            if orient:
                via_genome = tab.correct_matrix(m, {"chr1": g}, anchors=anchors, pseudocount=0, preserve_scale=False)
                np.testing.assert_allclose(via_genome.values, cor.values)
            checked += 1
    assert checked >= 6


def test_correct_matrix_rejects_anchors_that_do_not_match_rows():
    import pandas as pd

    g = {"chr1": "ACGT" * 500}
    anchors = pd.DataFrame({"chrom": ["chr1", "chr1"], "center": [500, 1200], "strand": ["+", "-"]}, index=["a", "b"])
    store = FragmentStore({"chr1": np.array([480, 1190])}, {"chr1": np.array([540, 1260])}, assay="chec")
    mat = store.to_matrix(anchors, flank=30, bin_size=1, feature="cuts")
    tab = KmerBiasTable.from_dict({"GATC": 4.0}, cut_offset=2)
    with pytest.raises(ValueError, match="same order"):
        tab.correct_matrix(mat, g, anchors=anchors.iloc[::-1])
    with pytest.raises(ValueError, match="same order"):
        tab.correct_footprint(store.cut_site_footprint(anchors, flank=30), g, anchors=anchors.iloc[:1])


@pytest.mark.parametrize("orient", [True, False])
@pytest.mark.parametrize("k", [5, 6])
@pytest.mark.parametrize("width", [20, 19])
@pytest.mark.parametrize("strand", ["+", "-"])
def test_extract_anchor_sequences_aligns_kmers_for_stranded_chip_exo(width, strand, k, orient):
    import pandas as pd

    import pyvplot as vp

    rng = np.random.default_rng(23)
    g = "".join(rng.choice(list("ACGT"), 3000))
    off = k // 2
    tab = KmerBiasTable(k=k, weights=rng.uniform(0.2, 5.0, 4**k), cut_offset=off)
    up, dn = 20, 30
    anchors = pd.DataFrame({"chrom": ["chr1"], "start": [1490], "end": [1490 + width], "strand": [strand]})
    seqs = vp.extract_anchor_sequences(
        anchors, {"chr1": g}, upstream=up, downstream=dn, k=k, orient=orient
    )
    strands = None if orient else [strand]
    for feat, p in [(f, q) for f in ("cuts_plus", "cuts_minus") for q in (1482, 1495, 1508, 1517)]:
        r_st = 1 if (feat == "cuts_plus") == (strand == "+") else -1
        store = FragmentStore(
            {"chr1": np.array([p], dtype=np.int32)},
            {"chr1": np.array([p + 1], dtype=np.int32)},
            strands={"chr1": np.array([r_st], dtype=np.int8)},
            assay="chip_exo",
        )
        m = vp.to_matrix(store, anchors, upstream=up, downstream=dn, bin_size=1, feature=feat)
        b_idx = int(np.flatnonzero(m.values[0])[0])
        cor = tab.correct_matrix(m, seqs, strands=strands, pseudocount=0, preserve_scale=False)
        kmer = g[p - off : p - off + k] if r_st > 0 else reverse_complement(g[p + 1 - k + off : p + 1 + off])
        assert 1.0 / cor.values[0, b_idx] == pytest.approx(tab.score_sequence(kmer)[off])
        if orient:
            via_genome = tab.correct_matrix(m, {"chr1": g}, anchors=anchors, pseudocount=0, preserve_scale=False)
            np.testing.assert_allclose(via_genome.values, cor.values)


def test_from_cuts_exclude_drops_masked_kmers_from_both_counts():
    """Cuts and background inside `exclude` are ignored: a preference planted only there vanishes."""
    import pandas as pd

    rng = np.random.default_rng(3)
    seq = "".join(rng.choice(list("ACGT"), size=20_000))
    hot = [i + 2 for i in range(50, 9_800) if seq[i : i + 4] == "GATC"]
    bg = rng.integers(50, 19_700, size=2000)
    starts = np.sort(np.r_[np.repeat(hot, 15), bg]).astype(np.int32)
    store = FragmentStore(starts={"chr1": starts}, ends={"chr1": starts + 80}, assay="chec")
    full = KmerBiasTable.from_cuts(store, {"chr1": seq}, k=4, cut_offset=2)
    assert full["GATC"] > 3.0
    # the planted GATC cuts, and their fragments' right ends, all fall in [0, 9_900)
    for exclude in (pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [9_900]}), [("chr1", 0, 9_900)]):
        masked = KmerBiasTable.from_cuts(store, {"chr1": seq}, k=4, cut_offset=2, exclude=exclude)
        assert masked["GATC"] < 1.6
    same = KmerBiasTable.from_cuts(store, {"chr1": seq}, k=4, cut_offset=2, exclude=[("chr2", 0, 9_900)])
    np.testing.assert_allclose(same.weights, full.weights)
    with pytest.raises(ValueError, match="missing columns"):
        KmerBiasTable.from_cuts(store, {"chr1": seq}, k=4, cut_offset=2, exclude=pd.DataFrame({"chrom": ["chr1"]}))


def test_from_cuts_pseudocount_shrinks_absent_kmers_to_one():
    """Rare/absent k-mers must shrink smoothly toward neutral 1.0, never inflate by ~total_bg/total_obs."""
    rng = np.random.default_rng(7)
    seq = "".join(rng.choice(list("ACGT"), size=20_000))
    starts = np.sort(rng.integers(20, 19_900, size=200)).astype(np.int32)
    store = FragmentStore({"chr1": starts}, {"chr1": starts + 60}, assay="chec")

    # With k=6 (4096 kmers) and only 400 cuts on 20kb, most 6-mers have 0 observed cuts and small bg
    tbl = KmerBiasTable.from_cuts(store, {"chr1": seq}, k=6, pseudocount=1.0)
    assert np.all(np.isfinite(tbl.weights))
    # Absent k-mers (0 obs, 0 bg) must stay near 1.0, not jump to ~100x
    assert float(np.max(tbl.weights)) < 10.0
    assert 0.8 <= float(np.median(tbl.weights)) <= 1.2


def test_count_kmers_both_strands_matches_two_pass():
    from pyvplot.bias import _count_kmers, _count_kmers_both_strands, _rc_kmer_lut

    rng = np.random.default_rng(13)
    seq = "".join(rng.choice(list("ACGTN"), size=10_000, p=[0.24, 0.24, 0.24, 0.24, 0.04]))
    k = 5
    fwd_starts = rng.integers(-5, 10_005, size=2_000)
    rev_starts = rng.integers(-5, 10_005, size=2_000)

    bg_both, obs_both = _count_kmers_both_strands(seq, k, fwd_starts, rev_starts, _rc_kmer_lut(k), chunk=1_000)
    bg_f, obs_f = _count_kmers(seq, k, fwd_starts, chunk=1_000)
    rc_seq = reverse_complement(seq)
    rc_starts = (len(seq) - k) - rev_starts
    bg_r, obs_r = _count_kmers(rc_seq, k, rc_starts, chunk=1_000)
    np.testing.assert_array_equal(bg_both, bg_f + bg_r)
    np.testing.assert_array_equal(obs_both, obs_f + obs_r)


def test_kmer_bias_save_load_csv_gz_and_validation(tmp_path: Path):
    import gzip

    tbl = KmerBiasTable.from_dict({"GATC": 4.0, "ATAT": 0.5}, cut_offset=2, normalize=True)
    df = tbl.to_dataframe()
    assert list(df.columns) == ["kmer", "weight"] and len(df) == 256

    for name in ("bias.npz", "bias.tsv", "bias.tsv.gz", "bias.csv.gz"):
        p = tbl.save(tmp_path / name)
        back = KmerBiasTable.load(p)
        assert back.k == tbl.k and back.cut_offset == tbl.cut_offset
        np.testing.assert_allclose(back.weights, tbl.weights, rtol=1e-6)

    # External .csv.gz table
    csv_gz = tmp_path / "ext.csv.gz"
    with gzip.open(csv_gz, "wt", encoding="utf-8") as fh:
        fh.write("kmer,score\nAAAA,2.0\nTTTT,0.5\n")
    ext = KmerBiasTable.from_table(csv_gz, normalize=False)
    assert ext["AAAA"] == 2.0 and ext["TTTT"] == 0.5

    # BED file path works for exclude=
    bed = tmp_path / "ex.bed"
    bed.write_text("chr1\t0\t5000\n", encoding="utf-8")
    rng = np.random.default_rng(1)
    seq = "".join(rng.choice(list("ACGT"), size=10_000))
    starts = np.sort(rng.integers(50, 9_800, size=500)).astype(np.int32)
    store = FragmentStore({"chr1": starts}, {"chr1": starts + 60}, assay="chec")
    t_bed = KmerBiasTable.from_cuts(store, {"chr1": seq}, k=3, exclude=bed)
    t_tup = KmerBiasTable.from_cuts(store, {"chr1": seq}, k=3, exclude=[("chr1", 0, 5000)])
    np.testing.assert_allclose(t_bed.weights, t_tup.weights)

    # Validation guards
    with pytest.raises(ValueError, match="between 1 and 12"):
        KmerBiasTable.from_dict({"A" * 15: 2.0})
    with pytest.raises(ValueError, match="non-negative"):
        KmerBiasTable(k=2, weights=np.array([-1.0] + [1.0] * 15))


def test_bias_correction_custom_stranded_assay_guards_and_scale():
    from pyvplot.assays import AssayConfig

    custom_exo = AssayConfig(name="my_unregistered_exo", paired_end=False, default_feature="cuts_stranded")
    store = FragmentStore(
        {"chr1": np.array([50], dtype=np.int32)},
        {"chr1": np.array([51], dtype=np.int32)},
        strands={"chr1": np.array([-1], dtype=np.int8)},
        assay=custom_exo,
    )
    import pandas as pd

    anchors = pd.DataFrame({"chrom": ["chr1"], "center": [50], "strand": ["+"]})
    mat = store.to_matrix(anchors, flank=10, bin_size=1, feature="cuts_minus")
    assert mat.is_stranded is True

    tbl = KmerBiasTable.from_dict({"AC": 4.0}, cut_offset=1, normalize=False)
    # Put forward 'GT' (reverse 'AC') at bases 50..51 -> minus cut at base 50 has 5' boundary 51
    seq = "A" * 50 + "GT" + "A" * 50
    cor = tbl.correct_matrix(mat, {"chr1": seq}, anchors=anchors, pseudocount=0.0, preserve_scale=False)
    assert cor.is_stranded is True
    assert cor.normalization == "raw+kmer_bias"
    assert cor.raw_count_scale() == 1.0
    assert cor.normalize("cpm").normalization == "cpm+kmer_bias"
    assert cor.normalize("cpm").raw_count_scale() == pytest.approx(1e6 / store.n_fragments)

    # Double bias correction & signed normalizations are rejected
    with pytest.raises(ValueError, match="already k-mer bias corrected"):
        tbl.correct_matrix(cor, {"chr1": seq}, anchors=anchors)
    zmat = mat.normalize("zscore")
    with pytest.raises(ValueError, match="signed normalization"):
        tbl.correct_matrix(zmat, {"chr1": seq}, anchors=anchors)

    # normalize_by_control validates windows / region_index / signed inputs
    m1 = SignalMatrix(values=np.ones((2, 4)), region_index=np.array(["a", "b"]), upstream=2, downstream=2, bin_size=1)
    m2 = SignalMatrix(values=np.ones((2, 4)), region_index=np.array(["b", "a"]), upstream=2, downstream=2, bin_size=1)
    m3 = SignalMatrix(values=np.ones((2, 4)), region_index=np.array(["a", "b"]), upstream=4, downstream=0, bin_size=1)
    with pytest.raises(ValueError, match="anchor order"):
        normalize_by_control(m1, m2)
    with pytest.raises(ValueError, match="Window/bin mismatch"):
        normalize_by_control(m1, m3)
    with pytest.raises(ValueError, match="values \\+ pseudocount > 0"):
        normalize_by_control(m1.normalize("zscore"), m1.normalize("zscore"), mode="log2fc", pseudocount=0.0)
    with pytest.raises(ValueError, match="Length of `strands`"):
        tbl.expected_matrix(["ACGT", "TGCA"], strands=["+"])
    with pytest.raises(TypeError, match="same type"):
        normalize_by_control(m1, np.ones((2, 4)))
