# Changelog

## Unreleased

### Removed (scope cleanup; archived at git tag `archive/pillars-v0`)
- Removed `plotnine` integration (`plot_*_plotnine`, `.plot_plotnine()`, and the `plotnine` optional dependency) to keep plotting focused on `matplotlib` while keeping tidy `.to_dataframe()` export everywhere. Added `VPlotCollection.plot(rows=..., cols=..., ncols=...)` as a shared-scale `matplotlib` grid renderer and `VPlot.plot(marginals=True)` for 1D position/length marginal plots.
- Removed the experimental de-novo footprint / cut-pillar scanner (`pillars.py`, `scan_locus_pillars`, `scan_genome_pillars`, `LocusPillarScan`, `occupancy_profile`, `pillar_expected_cuts`, `find_active_windows`, and `benchmarks/footprints/`).

### Fixed
- `KmerBiasTable.from_cuts`: scaled the empirical-Bayes pseudocount to expected counts `(obs + pc) / (expected_obs + pc)` so absent/rare k-mers (e.g., 8-mers) shrink smoothly toward `1.0` instead of inflating by `~total_bg / total_obs`. Also reduced `_mask_sequence` peak memory from ~8 GB to ~250 MB on human chr1, closed owned `pysam.FastaFile` handles, accepted BED paths in `exclude=`, fixed `.csv.gz` parsing in `from_table`, guarded `1 <= k <= 12` before allocation in `from_dict`, rejected negative/non-finite weights, and used `SignalMatrix.is_stranded` in `correct_matrix` so unregistered custom stranded assays are handled cleanly.
- `extract.py`: replaced reciprocal multiplication (`* inv_bin`) with exact division (`/ bin_size`) across all Numba and NumPy kernels to prevent IEEE-754 boundary mis-binning for non-power-of-2 bin sizes (e.g. `49`). Added `NaN`/`inf` anchor rejection and MACS3 relative-summit out-of-interval warning in `normalize_anchors`.
- `merge_intervals` / `exclude_regions` / `frip`: drop zero-width intervals (`end <= start`) so `[p, p)` no longer matches spanning fragments under `mode="overlap"`. Added chromosome-naming mismatch warning to `frip`.
- `FragmentStore.from_fragments_bed`: fixed 6-column stranded BED parsing when column 4 (name) is `"-"`/`"+"`, skipped `count <= 0` rows under `use_count=True`, and rejected BEDPE inputs on single-end stranded assays.
- `SignalMatrix`: preserved `+kmer_bias` suffix in `normalize()` and exact `raw_count_scale()` on `cpm+kmer_bias`/`rpkm+kmer_bias`; fixed `subset()` for `slice` and scalar `int`; replaced hardcoded/SciPy `ci` lookup with stdlib `statistics.NormalDist().inv_cdf`; rejected non-linear normalizations (`row_sum`, `zscore`, `row_zscore`) in `cut_site_footprint(split_strands=True)` and signed/negative inputs in `footprint_score` / `correct_matrix` / `normalize_by_control`.
- `VPlot`: fixed `marginal_position` at `len_bin=1` to include upper inclusive bounds (e.g. `"tf"` includes 120 bp; single-value ranges `(50, 50)` work), guarded `diff(mode="log2fc"|"ratio")` against signed inputs, warned on double smoothing with `smooth_before=False`, and guarded `to_dataframe` against reserved column collisions.
- `plotting.py`: auto-selected diverging `RdBu_r` centred at `0` for `log2_oe` and `row_zscore` V-plots and `TwoSlopeNorm(vcenter=1.0)` for `diff:ratio` V-plots; fixed `plot_insert_size_matplotlib(..., log_y=True)` with zero counts; handled 0-row `SignalMatrix.plot()` cleanly and added `fig=` support for `SubFigure` composition.
- `export.py`: fixed `to_binned_track(..., feature="coverage", chrom_sizes=...)` to clip fragments before summing and divide partial trailing bins by actual width (preserving base-pair coverage conservation); auto-fetched `chrom_sizes` from `pymisha.gintervals_all()` in `to_pymisha` and warned on unknown contigs.
- `locus.py`: accepted duck-typed region objects (`.chrom`, `.start`, `.end`, optional `.strand`), rejected negative `start`, and preserved `Categorical` dtypes on empty `LocusVPlot.points`.
- `qc.py`: respected non-unit lag spacing in `estimate_nrl`, and computed same-strand pairs on stranded stores in `phasogram(mode="start"|"end")`.

### Added
- `FragmentStore.filter(len_range=...)` supporting named assay size bins, `FragmentStore.downsample(n=..., fraction=..., seed=...)`, and selective chromosome loading `FragmentStore.load(..., chroms=...)` for both `.npz` and `.parquet`.
- `KmerBiasTable.save()` / `.load()` (`.npz`, `.tsv[.gz]`, `.csv[.gz]`) and `.to_dataframe()`.
- `VPlotCollection.plot(rows=..., cols=..., ncols=...)` and `VPlot.plot(marginals=True)`.

### Performance
- `FragmentStore`: cached lazy `_length_counts()` histogram avoids allocating full `store.lengths()` in `vplot`, `locus_vplot`, `insert_size_distribution`, and `qc_summary`; Parquet stores write one row group per dictionary-encoded chromosome for fast selective loads and handle external string-strand Parquet files cleanly.
- `KmerBiasTable`: single-pass forward + reverse-complement k-mer counting (eliminating the 250 MB RC chromosome copy) and vectorized 2D `expected_matrix`.
- `cut_site_footprint(split_strands=True)`: single-pass dual-output Numba/NumPy accumulation (`accumulate_matrix_pair`).
- `phasogram`: collapses duplicate positions into weighted unique counts (`np.unique`) with parallel chunked Numba accumulation, eliminating $O(N^2)$ pileup blowups.
- `to_bedgraph` and `to_bigwig`: vectorized CSV output and single-pass chromosome grouping.

### Changed (V-plot CPM naming; anchor count)
- `VPlot.normalize("cpm_per_anchor")` is the new name for what `VPlot.normalize("cpm")` computed: `counts / (n_fragments / 1e6) / n_anchors`. It is now the default of `VPlot.normalize()` and of `VPlot.diff(normalize_first=...)`, and the label is `normalization == "cpm_per_anchor"`. `"cpm"` on a V-plot still works as an alias with the same values but raises a `FutureWarning`, because elsewhere (`SignalMatrix.normalize`, `to_binned_track`) `"cpm"` is plain library-size CPM. `"cpm_total"` remains the library-size CPM of a V-plot. Code that checks `v.normalization == "cpm"` needs updating.
- `VPlot.n_anchors` counts only anchors on chromosomes where the store has fragments; the number passed in is in `metadata["n_anchors_input"]`. Anchors on absent chromosomes (usually a `chr1` vs `1` mismatch) used to dilute `cpm_per_anchor` and `per_anchor` values by the fraction missing. Counts and all other normalisations are unchanged.
- `SignalMatrix.on_store` (set by `to_matrix`): one boolean per row, `False` for anchors on chromosomes absent from the store. Their zero rows are kept, so rows still line up with the anchors, but `mean_profile()`, the profile panel of `SignalMatrix.plot()`, `cut_site_footprint(agg="mean")` and `KmerBiasTable.correct_footprint` leave them out, so they match a `cpm_per_anchor` V-plot's marginal. `CutSiteFootprint.n_anchors` and the new `SignalMatrix.n_anchors_on_store` give the count used. The mask is carried through `normalize`, `subset`, `correct_matrix` and `normalize_by_control` (rows on the store in both inputs). `agg="sum"`, per-anchor scores and `zscore` normalisations are unchanged; hand-built matrices default to `on_store=None` (all rows).
- `pyvplot-report` labels the V-plot panel "CPM per anchor"; docs and skill references use the new name.

### Added (occupancy track; bias tables with excluded regions)
- `occupancy_profile(store, region, *, tf_len_range=(20, 120), inner=5, outer=60, background=(40, 150), score="llr")`: at each boundary `c`, the short fragments with start in `[c - outer, c - inner]` and end in `[c + inner, c + outer]` (they bracket the site), scored against their mean at `c ± background` as a signed Poisson LLR (`"log2"` and `"counts"` also available). Indexed like `pillar_score`. It does not need an uncut core, so it follows MNase's GC preference less than depletion does. On KLF5 ChEC-seq it ranked FiNeMo KLF hits above other positions within coverage × GC bins better than the protection profile (site AUROC 0.74 vs 0.69, held-out chromosomes), but with broad peaks.
- `LocusPillarScan.occupancy_score` (computed by `scan_locus_pillars` with the scan's `tf_len_range`), an `occupancy_score` column in `.motifs` of both callers and of `scan_genome_pillars` (the track at each call's `center`; calls are unchanged), `to_track_df("occupancy_score")`, a `to_pygenomic_tracks()` entry and `plot(ax=ax, what="occupancy")`.
- `KmerBiasTable.from_cuts(..., exclude=intervals)`: k-mers overlapping any excluded `chrom, start, end` interval are dropped from both the observed and the background counts, e.g. to fit a sample's own cuts away from its peaks and motif matches.
- Docs: tutorial section on the occupancy track; the API page no longer says motifs are called from pillar pairs only.

### Changed (pillar scanner: calls are peaks of the protection profile)
- `scan_locus_pillars`, `scan_genome_pillars`, their `FragmentStore` methods and `LocusPillarScan.call` take `caller="profile"` (new default) or `"pairs"`. The profile caller calls peaks of the 1-bp `protection_score` profile, each spanning its best width with both edges moved to the tallest `pillar_score` within `flank_pad`, so calls always sit on the profile; `"pairs"` is the previous pillar-pair caller, unchanged. On KLF5 ChEC-seq, scored against FiNeMo hits from a sequence model inside 64k ISM tiles, profile peaks had higher precision and recall than pillar pairs at every call density (29% / 34% at ~10 calls/kb against 22% / 20% at 7.7/kb). `min_protection_score` now defaults to `None`: 1.0 for `"profile"`, 0.75 for `"pairs"`.
- `scan_genome_pillars` takes `footprint_widths` and `flank_pad`, and computes the profile per active window for the profile caller.
- `expected_cuts` now also divides `pillar_score` before the profile is computed (it used to correct pair scoring only), and `scan.call(expected_cuts=...)` recomputes `protection_score`, `protection_2d`, `raw_protection_2d` and `best_widths`.
- Docs: tutorial and skill reference describe both callers, and a *Real data* section reports the KLF5 benchmark, including that 10-bp GC content alone ranks FiNeMo hit centres better than the profile (partly cleavage preference, partly circular) and that cuts away from peaks still carry weak binding, so a bias table fitted there absorbs it.
- `benchmarks/footprints/`: the scripts behind those numbers (bsub jobs; lab paths).

### Added (de-novo cut-pillar & motif footprint scanner)
- `scan_locus_pillars` and `scan_genome_pillars` (and their `FragmentStore` methods) identify multi-length cleavage pillars (`pillar_score`) and protected motif footprints from paired-end fragment cleavage geometry. Index `p` of `left_cuts`/`right_cuts`/`pillar_score` represents the cut boundary at genomic `L + p`; candidate motifs are called as pairs `(l, r)` of called pillars with `r - l` in `motif_width_range` scored by core depletion between them, producing exact `[l, r)` intervals without single-flank shadow calls. Pillars are detected on the `pillar_window`-smoothed score, then placed at the centroid of their unsmoothed cut stack, so a stack 1 bp wide is not shifted to a noise-chosen edge of the smoothing plateau.
- `LocusPillarScan` provides `.call(...)` for instant re-thresholding (including an optional `expected_cuts` hook for sequence-bias normalization), `.to_track_df(...)` and `.to_pygenomic_tracks(...)` returning `chrom, start, end` DataFrames ready for `pygenomic_tracks`, and `.plot(ax=...)` for single-axis track rendering or standalone multi-panel QC figures.
- `motif_width_range` bounds the pillar-pair width `r - l` exactly (inclusive). `min_raw_protection` is the minimum unweighted `log2((flank + pseudocount) / (core + pseudocount))` of a pillar pair. `expected_cuts` (any scale, rescaled to mean 1; a wrong length raises) is kept on the scan and reused by `.call()`; `scan_genome_pillars(expected_cuts=)` takes a function `(chrom, start, end) -> array` called per active window. `protection_score` / `protection_2d` are an exploratory sliding-window profile that `footprint_widths` and `flank_pad` shape; motifs are not called from it, and `scan_genome_pillars` does not take those two parameters.
- `pillar_expected_cuts(table, genome)` turns a `KmerBiasTable` into the per-boundary expected cut rate (fragment starts plus fragment ends, the frames `KmerBiasTable.from_cuts` estimates) as a function `(chrom, start, end) -> array` for `expected_cuts=`; `scan_locus_pillars` now also accepts that function. New tutorial "De-novo footprints from cut pillars" (output columns, thresholds, bias correction, calibration on a control, limits) and skill reference `references/pillar-scanning.md`.
- `LocusPillarScan.plot()` draws each called motif as a bar at its pair `protection_score` with `min_protection_score` against those bars; the 1-bp profile is grey context (the threshold used to be drawn on the profile, which calls are not made from). The default figure is four panels (fragment ends or cut matrix, protection, pillar score, TF-size coverage) with no second y-axis, and every panel spans exactly the scanned window. Tutorial figures for a scanned locus and for threshold calibration on a control.

### Fixed (bias sequence extraction)
- `extract_anchor_sequences(..., orient=False)` cut `-` anchors with the `+` anchor window, so after `correct_matrix(strands=...)` their k-mers were shifted: by 1 bp at integer centres with even `k` or half-integer centres with odd `k`, and by `downstream - upstream` bp with asymmetric windows. `-` anchors now keep their own window and are only left un-reverse-complemented. The default `orient=True` and `correct_matrix(anchors=)` were not affected.
- Stranded single-end stores (`chip_exo`): on `-` anchors every cut was placed 1 bp off its mirror image, so averaging motifs on both strands blurred footprints by 1 bp and every `-` anchor read was scored with the k-mer one base off. A read is stored as its 5' base `[s, s + 1)`; reversing the strand maps base `x` to `2c - 1 - x`, but the matrix and V-plot kernels and `extract_events(overlap_mode="cuts")` used `c - s` instead of `c - s - 1`. They now place a read at the base's leading edge in anchor orientation (`s` on `+`, `s + 1` on `-`), matching `extract_events`' `rel_left`. `-` anchor profiles from stranded stores move by 1 bp; `+` anchors, paired-end stores and midpoints are unchanged. `extract_anchor_sequences` needs no stranded variant.
- `locus_vplot(..., orient=False)` on a `-` strand motif keeps the motif's 5'->3' biological end selection (`upstream`/`downstream`/`proximal`/`distal`) while leaving the relative `x` axis and `xlim` unflipped.

### Added (bias correction helpers)
- `extract_anchor_sequences` extracts 5'->3' anchor-oriented DNA sequences (with edge-exact k-mer padding and `-` strand reverse-complementation) from a genome FASTA or `{chrom: seq}` dict. `KmerBiasTable.correct_matrix` accepts a genome FASTA/dict directly when `anchors=` is provided (it must be the table the matrix was built from, in the same order, or it raises), and `KmerBiasTable.correct_footprint` bias-corrects a `CutSiteFootprint` (strand-split or combined).

### Changed (locus end labels)
- With a motif, `locus_vplot(feature="cuts_plus")` / `"cuts_minus"` label their points `upstream` / `downstream` (in the motif's 5'->3' orientation) instead of `left` / `right`; without a motif they stay `left` / `right`. Use the new names as `palette=` keys for motif plots.

### Fixed (single-locus, footprint score, and BED anchors)
- `locus_vplot` with a `-` strand motif and `coords="genomic"` now preserves the motif's 5'->3' biological orientation for `cuts_plus`/`cuts_minus` and proximal/distal tie-breaking.
- `LocusVPlot.to_vplot` uses strict half-open length and position bins `[min_len, max_len)` matching `store.vplot` (instead of `np.histogram2d`'s closed upper bin) and populates `genome_len_counts` so `normalize("expected", expected_from="genome")` works. The store's fragment lengths are kept as a 1-bp histogram, not copied into every `LocusVPlot`.
- `footprint_score` scales `pseudocount` by `raw_count_scale()` when `normalize` is used (e.g. `"cpm"` or `"rpkm"`), so `protection_score` with `normalize=` equals the raw-count score instead of changing with the units. The pseudocount stays in raw cuts per bp, so scores still depend on depth as before.
- `_read_anchors_bed` deduplicates repeated column-4 motif names (`CTCF_0`, `CTCF_1`, ...) so `footprint_score` and `SignalMatrix.to_dataframe()` keep distinct per-locus identifiers.
- `VPlot.diff` warns when `smooth_sigma` is passed and one or both V-plots were already smoothed before `diff()`.

### Added (merge provenance)
- `FragmentStore.merge` keeps each input's metadata (including `ingest_stats` and `exclude_regions`) in `metadata["merged_inputs"]`, and with `dedup=True` records `metadata["removed_coord_dedup"]`.

### Added (locus plot colours)
- `LocusVPlot.plot(palette=)` / `plot_plotnine(palette=)`: a `{level: colour}` dict merged over the default colours for `color_by="end"` (midpoint/proximal/distal/left/right) or `"motif_overlap"` (full/partial/none). Unknown levels raise.

### Added (ingestion progress)
- `FragmentStore.from_bam(verbose=True)` prints progress to stderr (on each new chromosome and every 5M records) and a final summary of records read, skipped (SAM flags, pairing, MAPQ, chromosome, length), removed by coordinate dedup and blacklist, and kept. The same counts are always stored in `metadata["ingest_stats"]`.

### Added (blacklist)
- `FragmentStore.exclude_regions(regions, mode=)` drops fragments overlapping (or with their midpoint in) a BED file or DataFrame of regions; `from_bam` / `from_fragments_bed` take `exclude_regions=` and `exclude_mode=`; `pyvplot-report` takes `--blacklist` and `--blacklist-mode`. The removal is recorded in `metadata["exclude_regions"]`.

### Fixed
- `KmerBiasTable.from_cuts` placed right-end cuts one base out in the reverse-complement frame, so right ends taught the table nothing. `correct_matrix` now scores left-end (`cuts_plus`), right-end (`cuts_minus`) and combined (`cuts`) matrices in the matching frame, and rejects non-cut features.
- `frip(..., return_per_peak=True)` raised `IndexError` for peaks DataFrames without a default index.
- `FragmentStore.save(path, format="npz")` returned a path that did not exist when `path` lacked the `.npz` suffix.
- `VPlot.smooth` rejected NumPy integer `sigma`.
- `to_bigwig` silently dropped bins on chromosomes missing from `chrom_sizes`; it now warns.
- Single-locus view: `motif_overlap` is empty without a motif, and `to_vplot()` carries the store's fragment count so CPM matches the aggregate V-plots.
- BED-like readers name the file and line when a header line is not prefixed with `#`/`track`/`browser`.

### Changed (behaviour)
- `VPlot.normalize` and `SignalMatrix.normalize` raise on an already normalised object.
- `VPlot.diff` raises when the two V-plots are in different units.
- `normalize_by_control` defaults to `pseudocount=None` (half a raw count in the inputs' units) instead of `1.0`, and raises on mixed units.
- Stranded stores reduce read intervals to their 5' base in `from_arrays` / `from_dataframe`, and the constructor rejects longer intervals.
- `FragmentStore.merge` raises when assays differ (pass `assay=`), and records the inputs' sources.
- `cut_site_footprint(split_strands=False, split_by="proximity")` raises.
- `extract_events` adds an `anchor` column with the anchor's index label.

### Added
- `pyvplot-report` console command (the former `examples/bam_to_vplot.py`), `from_bam(threads=)`, `SignalMatrix.raw_count_scale`, `KmerBiasTable.score_sequence_reverse`, `LICENSE`, `py.typed`, single-sourced version.

### Performance
- BAM and BED ingestion keep coordinates in compact arrays (about 35 bytes per fragment instead of about 105). `KmerBiasTable.from_cuts` encodes chromosomes in windows instead of all at once.
