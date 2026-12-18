# pyvplot

**pyvplot** is a fast, assay-aware Python toolkit for paired-end and single-end chromatin fragment geometry. It stores fragments once in a compact sorted cache and makes it straightforward to build **V-plots**, **single-locus 2D fragment plots**, **size-selected per-anchor matrices**, **1-bp cleavage footprints**, **nucleosome phasograms**, **k-mer cleavage bias models**, and **genome tracks** — with presets for ChEC-seq, ATAC-seq, MNase-seq, CUT&RUN, CUT&Tag, and ChIP-exo.

All plots render directly in `matplotlib`, and every result exports a tidy pandas DataFrame (`.to_dataframe()`) for custom figures or R/`ggplot2`.

![WT ChEC-seq V-plot and Mutant vs. WT Differential V-plot](img/vplot_hero.png)

## Quick cheat sheet

| Goal | One-liner |
| :--- | :--- |
| Build & cache a store | `store = vp.FragmentStore.from_bam("sample.bam", assay="chec"); store.save("sample.frags.npz")` |
| Reload (whole genome or one chrom) | `store = vp.FragmentStore.load("sample.frags.parquet", chroms=["chr1"])` |
| Filter or depth-match | `store.filter(len_range="tf")` · `store.downsample(n=5_000_000, seed=0)` |
| Aggregate V-plot (+ 1D marginals) | `store.vplot("motifs.bed", flank=300, pos_bin=5, len_bin=5).normalize("expected").plot(marginals=True)` |
| Differential V-plot (KO vs. WT) | `v_ko.diff(v_wt, smooth_sigma=(1.5, 1.5)).plot()` |
| Multi-condition V-plot grid | `vp.VPlotCollection().add(v_wt, cond="WT").add(v_ko, cond="KO").plot(cols="cond")` |
| Single-locus 2D fragment plot | `store.locus_vplot("chr1:7170-7970", motif="chr1:7560-7580:+", feature="cuts").plot()` |
| Per-anchor matrix & heatmap | `store.to_matrix("motifs.bed", flank=500, bin_size=10, feature="midpoint", len_range="tf").normalize("cpm").plot()` |
| 1-bp cut-site footprint & score | `store.cut_site_footprint("motifs.bed", flank=100, len_range="tf").plot()` · `store.footprint_score("motifs.bed", len_range="tf")` |
| QC, FRiP & nucleosome phasing | `store.qc_summary(peaks="peaks.bed")` · `store.phasogram(len_range="mononucleosome").plot()` |
| K-mer cleavage bias correction | `bias = vp.KmerBiasTable.from_cuts(naked_dna, "genome.fa", k=6); bias.correct_matrix(mat, "genome.fa", anchors=anchors)` |
| Genome-wide track export | `vp.to_bedgraph(...)` · `vp.to_bigwig(...)` · `vp.to_pymisha(...)` |

## Minimal example

```python
import pyvplot as vp

# 1. Read BAM once and cache (reload takes < 1s)
store = vp.FragmentStore.from_bam("chec.bam", assay="chec", min_mapq=20)
store.save("chec.frags.npz")

# 2. V-plot normalized per length row against its flanks
v = store.vplot("motifs.bed", flank=300, min_len=20, max_len=250, pos_bin=5, len_bin=5)
v.normalize("expected").plot(marginals=True)
```

No data on hand? `store, anchors = vp.datasets.simulate_chec()` gives a ready-to-use simulated ChEC-seq store and motif table.

## Where to go next

1. **[Installation](installation.md)** — core dependencies and optional extras (`numba`, `bam`, `io`, `plot`, `bigwig`).
2. **[How pyvplot works](concepts.md)** — the six choices behind every analysis (assay shift, anchors, window, feature, length range, normalisation). *Read this first.*
3. **[Quick start](tutorials/quickstart.md)** — runnable walkthrough on simulated data, then **[Your own data](tutorials/your-data.md)** for a cluster-ready BAM-to-figures workflow (`pyvplot-report`).
4. **Topic tutorials** — [V-plots & single loci](tutorials/vplots-and-diff.md), [Matrices & footprints](tutorials/matrices-and-footprints.md), [QC & phasing](tutorials/qc-and-phasing.md), and [Cleavage bias & track export](tutorials/bias-and-export.md).
5. **[Claude Code skill](claude-skill.md)** — install the bundled agent skill with `pyvplot-install-skills`.
