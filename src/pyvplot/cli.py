"""BAM + motif BED -> cached fragment store, QC, V-plot, cut-site footprint, per-motif scores.

    pyvplot-report --bam sample.bam --motifs motifs.bed --out results/sample

Outputs (all prefixed by --out):
    .frags.npz             fragment store; reused if newer than the BAM and built with the same settings
    .qc.json               fragment counts, length stats, size-bin fractions
    .vplot.png             V-plot, CPM per anchor and flank-normalised side by side
    .vplot.tsv.gz          tidy V-plot (pos, length, value) for ggplot2
    .footprint.png         strand-separated 1-bp cut profile
    .footprint.tsv.gz      tidy cut profile (pos, strand, signal)
    .heatmap.png           one row per motif, short-fragment midpoints, strongest first
    .scores.tsv            per-motif protection scores
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyvplot as vp


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bam", required=True, type=Path)
    p.add_argument("--motifs", required=True, type=Path, help="BED with strand in column 6")
    p.add_argument("--out", required=True, type=Path, help="output prefix")
    p.add_argument("--assay", default="chec", help="preset: chec, atac, mnase, cutrun, cuttag")
    p.add_argument("--flank", type=int, default=300, help="V-plot half-window (bp)")
    p.add_argument("--min-mapq", type=int, default=20)
    p.add_argument("--exclude-chroms", nargs="*", default=["chrM", "MT"])
    p.add_argument("--dedup", action="store_true", help="drop SAM-flagged duplicates")
    p.add_argument("--threads", type=int, default=1, help="BAM decompression threads")
    p.add_argument("--blacklist", type=Path, help="BED of regions to drop at load (plain or .gz)")
    p.add_argument(
        "--blacklist-mode", choices=["overlap", "midpoint"], default="overlap",
        help="drop fragments overlapping a region, or only those whose midpoint is inside",
    )
    return p.parse_args(argv)


def load_store(args: argparse.Namespace) -> vp.FragmentStore:
    cache = args.out.with_name(args.out.name + ".frags.npz")
    settings = {
        "bam": str(args.bam.resolve()),
        "assay": args.assay,
        "min_mapq": args.min_mapq,
        "exclude_chroms": sorted(args.exclude_chroms),
        "dedup": args.dedup,
        "blacklist": None if args.blacklist is None else str(args.blacklist.resolve()),
        "blacklist_mtime_ns": None if args.blacklist is None else args.blacklist.stat().st_mtime_ns,
        "blacklist_mode": args.blacklist_mode,
    }
    if cache.exists() and cache.stat().st_mtime > args.bam.stat().st_mtime:
        store = vp.FragmentStore.load(cache)
        if store.metadata.get("ingest_settings") == settings:
            print(f"Loading cached store {cache}")
            return store
        print("Ingestion settings changed; rebuilding the store")
    print(f"Reading {args.bam}")
    store = vp.FragmentStore.from_bam(
        args.bam,
        assay=args.assay,
        min_mapq=args.min_mapq,
        exclude_chroms=args.exclude_chroms,
        dedup="flag" if args.dedup else False,
        threads=args.threads,
        exclude_regions=args.blacklist,
        exclude_mode=args.blacklist_mode,
    )
    store.metadata["ingest_settings"] = settings
    store.save(cache)
    return store


def main(argv: list[str] | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")  # no display on cluster nodes
    import matplotlib.pyplot as plt

    args = parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    prefix = str(args.out)

    store = load_store(args)
    print(store)

    qc = store.qc_summary()
    Path(prefix + ".qc.json").write_text(json.dumps(qc, indent=2))
    print("Size-bin fractions:", {k: round(v, 3) for k, v in qc["size_band_fractions"].items()})

    v = store.vplot(args.motifs, flank=args.flank, min_len=20, max_len=250, pos_bin=5, len_bin=5)
    v.to_dataframe().to_csv(prefix + ".vplot.tsv.gz", sep="\t", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    v.normalize("cpm_per_anchor").plot(ax=axes[0], title="CPM per anchor")
    v.normalize("expected", expected_from="flank").plot(ax=axes[1], title="Observed / flank")
    fig.tight_layout()
    fig.savefig(prefix + ".vplot.png", dpi=150)
    plt.close(fig)

    # Short fragments carry the TF footprint; fall back to all lengths if the
    # preset has no "tf"-like bin.
    bins = store.assay.size_bins
    short = next((b for b in ("tf", "nfr", "short", "subnucleosome") if b in bins), None)
    fp = store.cut_site_footprint(args.motifs, flank=100, len_range=short)
    fp.to_dataframe().to_csv(prefix + ".footprint.tsv.gz", sep="\t", index=False)
    fig, ax = fp.plot(title=f"Cut sites, {short or 'all'} fragments")
    fig.savefig(prefix + ".footprint.png", dpi=150)
    plt.close(fig)

    scores = store.footprint_score(args.motifs, len_range=short)
    scores.to_csv(prefix + ".scores.tsv", sep="\t", index_label="motif")

    mat = store.to_matrix(args.motifs, flank=500, bin_size=10, feature="midpoint", len_range=short)
    fig, _ = mat.normalize("cpm").plot(title=f"Midpoints, {short or 'all'} fragments")
    fig.savefig(prefix + ".heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {prefix}.*")


if __name__ == "__main__":
    main()
