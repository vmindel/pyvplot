# pyvplot

[![tests](https://github.com/vmindel/pyvplot/actions/workflows/tests.yml/badge.svg)](https://github.com/vmindel/pyvplot/actions/workflows/tests.yml)
[![docs](https://img.shields.io/badge/docs-vmindel.github.io%2Fpyvplot-teal)](https://vmindel.github.io/pyvplot/)

**pyvplot** is a fast, assay-aware Python toolkit for paired-end and single-end chromatin fragment geometry. Store fragments once in a compact sorted cache (`.npz` or `.parquet`), then query **V-plots**, **differential V-plots**, **single-locus 2D fragment plots**, **size-selected per-anchor matrices & heatmaps**, **1-bp cut-site footprints**, **nucleosome phasograms**, **k-mer cleavage bias models**, and **genome tracks**. Presets cover ChEC-seq, ATAC-seq, MNase-seq, CUT&RUN, CUT&Tag, and ChIP-exo.

All plots render in `matplotlib`, and every object exports a tidy DataFrame (`.to_dataframe()`).

![WT ChEC-seq V-plot and Mutant vs. WT Differential V-plot](docs/img/vplot_hero.png)

## Install

pyvplot is not on PyPI yet. Install from GitHub:

```bash
pip install "pyvplot[all] @ git+https://github.com/vmindel/pyvplot.git"
```

`[all]` adds Numba (parallel compiled kernels), pysam (BAM/FASTA), pyarrow (`.parquet` caches), and matplotlib/scipy (plotting and smoothing). The core depends only on NumPy and pandas. See [installation](https://vmindel.github.io/pyvplot/installation/) for individual extras.

## Quick start

```python
import pyvplot as vp

# 1. Read the BAM once (single pass) and cache; reload takes < 1 s (supports chroms=["chr1"]).
store = vp.FragmentStore.from_bam("chec.bam", assay="chec", min_mapq=20, exclude_regions="blacklist.bed.gz")
store.save("chec.frags.npz")

# 2. V-plot normalized per length row against its flanks (+ optional 1D marginals).
v = store.vplot("motifs.bed", flank=300, min_len=20, max_len=250, pos_bin=5, len_bin=5)
v.normalize("expected").plot(marginals=True)

# 3. Single-locus 2D fragment plot: every fragment end in a window, shaded motif.
store.locus_vplot("chr1:7170-7970", motif="chr1:7560-7580:+", feature="cuts").plot()

# 4. Short-fragment 1-bp cut-site footprint, per-motif score, and per-anchor heatmap.
fp = store.cut_site_footprint("motifs.bed", flank=100, len_range="tf")
scores = store.footprint_score("motifs.bed", len_range="tf")
store.to_matrix("motifs.bed", flank=500, bin_size=10, feature="midpoint", len_range="tf").normalize("cpm").plot()

# 5. Differential V-plot (KO vs WT) and multi-condition shared-scale grid.
v_ko = vp.FragmentStore.load("ko.frags.npz").vplot("motifs.bed", flank=300, pos_bin=5, len_bin=5)
v_ko.diff(v, smooth_sigma=(1.5, 1.5)).plot()
vp.VPlotCollection().add(v.normalize("expected"), cond="WT").add(v_ko.normalize("expected"), cond="KO").plot(cols="cond")
```

No data on hand? `store, anchors = vp.datasets.simulate_chec()` returns a simulated store and anchor table that work with every example in the docs.

## What's included

| Area | Main entry points |
| :--- | :--- |
| **Storage & filtering** | `FragmentStore.from_bam`, `from_fragments_bed`, `save`/`load(chroms=...)`, `filter(len_range=...)`, `exclude_regions`, `downsample`, `merge` |
| **V-plots & grids** | `store.vplot`, `VPlot.normalize`, `VPlot.diff`, `VPlot.plot(marginals=True)`, `VPlotCollection.plot(rows=..., cols=...)` |
| **Single-locus 2D plots** | `store.locus_vplot`, `LocusVPlot.plot`, `LocusVPlot.to_vplot` |
| **Matrices & footprints** | `store.to_matrix`, `SignalMatrix.plot`, `store.cut_site_footprint`, `store.footprint_score`, `store.extract_events` |
| **QC & phasing** | `store.qc_summary`, `store.insert_size_distribution`, `store.frip`, `store.phasogram` |
| **Cleavage bias** | `KmerBiasTable.from_cuts` (with `exclude=`), `save`/`load`, `correct_matrix`, `correct_footprint`, `normalize_by_control` |
| **Track export** | `to_binned_track`, `to_bedgraph`, `to_bigwig`, `to_pymisha` |

## Documentation & CLI

- **[How pyvplot works](https://vmindel.github.io/pyvplot/concepts/)** — the six core choices (assay shift, anchors, window, feature, length range, normalisation). *Read this first.*
- **[Quick start](https://vmindel.github.io/pyvplot/tutorials/quickstart/)** & **[Your own data](https://vmindel.github.io/pyvplot/tutorials/your-data/)** — simulated walkthrough and cluster-ready BAM-to-figures script.
- **Topic tutorials:** [V-plots & single loci](https://vmindel.github.io/pyvplot/tutorials/vplots-and-diff/), [Matrices & footprints](https://vmindel.github.io/pyvplot/tutorials/matrices-and-footprints/), [QC & phasing](https://vmindel.github.io/pyvplot/tutorials/qc-and-phasing/), [Cleavage bias & track export](https://vmindel.github.io/pyvplot/tutorials/bias-and-export/).
- **[API reference](https://vmindel.github.io/pyvplot/api/store/)**.
- **CLI report:** `pyvplot-report --bam chec.bam --motifs motifs.bed --out results/chec` (supports `--threads`, `--blacklist`, `--dedup`).
- **Claude Code skill:** `pyvplot-install-skills` (re-run with `--force` after upgrading; [details](https://vmindel.github.io/pyvplot/claude-skill/)).

## Development

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev,docs]"
.venv/bin/pytest                      # includes executing every tutorial
.venv/bin/ruff check src tests examples
.venv/bin/mkdocs build --strict
python docs/run_docs.py --update      # refresh printed outputs in tutorials after a behaviour change
```
