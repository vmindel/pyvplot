# V-Plots & Differential V-Plots

`vp.vplot` streams fragments directly into a 2D `(n_len, n_pos)` grid using binary search + parallel chunked Numba accumulation (zero intermediate fragment table allocation).

## Computing & Normalizing a V-Plot

```python
import pyvplot as vp

vp_wt = vp.vplot(
    frags_wt,
    anchors,
    flank=300,              # or asymmetric upstream=500, downstream=200
    min_len=20,
    max_len=250,            # half-open [min_len, max_len)
    pos_bin=1,
    len_bin=1,
    feature="midpoint",     # "midpoint" (default), "cuts", "cuts_plus", "cuts_minus", "cuts_proximal", "cuts_distal"
    motif_overlap=None,     # None, "any" (>= 1 bp overlap with the motif interval), "full" (contains it), "none"
)

vp_cpm = vp_wt.normalize("cpm_per_anchor")
vp_oe = vp_wt.normalize("expected", expected_from="flank", flank_frac=0.2)
vp_oe_genome = vp_wt.normalize("expected", expected_from="genome")
vp_log2oe = vp_wt.normalize("log2_oe", expected_from="flank", pseudocount=0.1)
vp_sm = vp_oe.smooth(sigma=(1.5, 1.5))
```

| `normalize(method=...)` | Formula / Meaning |
|---|---|
| `"cpm_per_anchor"` | `counts / (n_fragments / 1e6) / n_anchors` (mean CPM per anchor) |
| `"cpm_total"` | `counts / (n_fragments / 1e6)` (library-size CPM, summed over anchors) |
| `"cpm"` | Deprecated alias of `"cpm_per_anchor"` (`FutureWarning`). Not plain CPM, unlike `SignalMatrix.normalize("cpm")` |
| `"per_anchor"` | `counts / n_anchors` |
| `"density"` | `counts / counts.sum()` |
| `"expected"` | Divide each length row by expected background (`expected_from="flank"`, `"genome"`, or `"row_mean"`) |
| `"log2_oe"` | `log2((obs + pseudocount) / (expected + pseudocount))` |
| `"row_zscore"` | Z-score each length row independently across positions |

## Differential V-Plots

```python
vp_diff = vp_mut.diff(
    vp_wt,
    mode="log2fc",          # "log2fc", "subtract", "ratio", "zscore"
    pseudocount=None,       # default: half a raw count per cell, shared by both samples (depth-invariant; empty-in-both cells = 0)
    smooth_sigma=(1.5, 1.5),
    normalize_first="cpm_per_anchor",  # auto-normalizes raw VPlots before differencing
    smooth_before=True,
)
```

`vp_diff.is_diff` is `True`, so `.plot()` automatically switches to a diverging red-white-blue scale centered at `0` (or at `1.0` for `mode="ratio"`). Signed normalizations (`"log2_oe"`, `"row_zscore"`) also auto-select a diverging scale centered at `0`. Pass `marginals=True` to `.plot()` to attach 1D positional and length marginals alongside the heatmap.

## Marginals, Tidy Export & Multi-Panel `VPlotCollection`

```python
tf_profile = vp_wt.marginal_position(len_range=(30, 120))   # or len_range="tf"
center_lens = vp_wt.marginal_length(pos_range=(-30, 30))

coll = (
    vp.VPlotCollection()
    .add(vp_wt.normalize("cpm_per_anchor"), tf="CTCF", condition="WT")
    .add(vp_mut.normalize("cpm_per_anchor"), tf="CTCF", condition="Mut")
)
df = coll.to_dataframe()
fig, axes = coll.plot(rows="tf", cols="condition", cmap="magma")   # shared-scale matplotlib grid
```

## Footguns

- **Nucleosomes drowning out TF V-signatures:** Raw or CPM V-plots are dominated by abundant ~150 bp nucleosome rows. Always inspect `.normalize("expected", expected_from="flank")` or `"log2_oe"` when looking for 40–100 bp TF footprints alongside nucleosomes.
- **Half-open length bins:** `min_len=20, max_len=250, len_bin=1` creates 230 uniform bins `[20, 21), ..., [249, 250)`. A fragment of exact length `250` is excluded; pass `max_len=251` if you want length `250` included.
- **Divisibility:** `upstream + downstream` must be divisible by `pos_bin`, and `max_len - min_len` must be divisible by `len_bin`.
- **Fixed pseudocounts after CPM:** CPM-per-anchor cells on a 10M+ fragment library are ~0.1, so a fixed `pseudocount=0.5` flattens log2FC towards 0 (measured: -0.35 vs true -3.35 at 10M fragments). Leave `pseudocount=None` unless the inputs are `expected`/`density`-normalised, where the default falls back to 0.5 in those units; then set one deliberately (e.g. 0.1 for O/E).
- **Empty flanks with `expected`:** rows with counts but no flank background are divided by `pseudocount=1e-6` and dominate the plot; pyvplot warns. Widen `flank`, coarsen `len_bin`, add anchors, or use `expected_from="genome"`.
- **`"cpm"` means two things:** on a V-plot it is the deprecated alias of `"cpm_per_anchor"` (divides by `n_anchors`); on a `SignalMatrix` or `to_binned_track` it is plain library-size CPM. Use `"cpm_total"` for library-size CPM on a V-plot.
- **`n_anchors` excludes anchors on chromosomes absent from the store** (the number passed in is in `metadata["n_anchors_input"]`), so a naming mismatch on some anchors no longer dilutes per-anchor values. Matrices keep their zero rows (so rows line up with the anchors), flagged `False` in `mat.on_store`, and leave them out of `mean_profile()`, the heatmap profile and `cut_site_footprint(agg="mean")`, so those match the V-plot's marginal.
- **`diff` argument order:** `a.diff(b)` is `a` relative to `b`; pass the treatment first.
- **Diffing pre-normalized V-plots:** `normalize_first="cpm_per_anchor"` only runs when **both** V-plots have `normalization == "raw"`. If you already normalized one V-plot, normalize the other with the same method before calling `.diff()`; mixed units raise a `ValueError`. `normalize()` on an already-normalised V-plot also raises, so always normalise from the raw one.
