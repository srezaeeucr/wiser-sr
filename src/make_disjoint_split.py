"""Split the paired cutouts by sky position rather than by source.

Splitting by catalog source still lets cutouts around neighbouring sources
overlap, because in a crowded field the cutouts are wider than the typical
source separation. Here the field is tiled into blocks, whole blocks go to
train, validation or test, and cutouts within half a cutout width of a
different class are dropped. A train and a test cutout can then touch at a
boundary but never share a pixel.

Writes a figure, a JSON summary, and the assignment itself.

    python src/make_disjoint_split.py --processed ./processed_data --out ./out
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

CUTOUT_ARCSEC = 38.4           # 64 Spitzer pixels at 0.6 arcsec
BLOCK_ARCSEC = 360.0           # 6 arcmin
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 20260823

C_TRAIN = "#4C72B0"
C_TEST = "#D55E00"
C_VAL = "#2CA02C"
C_DROP = "#BBBBBB"


def load_all(proc, train_file):
    """All cutout centres, across the existing splits."""
    parts = []
    for fname, key in [(train_file, "train"),
                       ("val_data.npz", "val"),
                       ("test_data.npz", "test")]:
        with np.load(proc / fname) as d:
            parts.append((d[f"ra_{key}"].astype(float),
                          d[f"dec_{key}"].astype(float)))
    ra = np.concatenate([p[0] for p in parts])
    dec = np.concatenate([p[1] for p in parts])
    return ra, dec


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--processed", required=True, type=Path,
                   help="directory holding the preprocessed npz splits")
    p.add_argument("--out", default=Path("."), type=Path,
                   help="where to write the figure and the JSON summary")
    p.add_argument("--train-file", default="train_data.npz",
                   help="name of the training npz inside --processed")
    p.add_argument("--block-arcsec", default=BLOCK_ARCSEC, type=float,
                   help="side length of the assignment blocks")
    p.add_argument("--buffer-arcsec", default=CUTOUT_ARCSEC / 2, type=float,
                   help="buffer at a class boundary. 0 disables it")
    p.add_argument("--seed", default=SEED, type=int)
    p.add_argument("--tag", default="", help="suffix for the output filenames")
    args = p.parse_args()

    block = args.block_arcsec
    buffer_arcsec = args.buffer_arcsec
    ra, dec = load_all(args.processed, args.train_file)
    ra0, dec0 = np.median(ra), np.median(dec)

    # tangent plane, arcsec
    x = (ra - ra0) * np.cos(np.deg2rad(dec)) * 3600.0
    y = (dec - dec0) * 3600.0

    bx = np.floor(x / block).astype(int)
    by = np.floor(y / block).astype(int)

    # whole blocks go to one class each
    rng_blocks = np.random.default_rng(args.seed)
    bx_min, by_min = bx.min(), by.min()
    nbx, nby = bx.max() - bx_min + 1, by.max() - by_min + 1
    probs = [FRACTIONS["train"], FRACTIONS["val"], FRACTIONS["test"]]
    block_class = rng_blocks.choice(np.array([0, 1, 2]), size=(nbx, nby), p=probs)
    own = block_class[bx - bx_min, by - by_min]

    # Drop anything within the buffer of a different class. All eight
    # neighbours matter, since overlap needs closeness in both axes at once.
    dx_lo = x - bx * block
    dx_hi = (bx + 1) * block - x
    dy_lo = y - by * block
    dy_hi = (by + 1) * block - y

    in_buffer = np.zeros(len(x), dtype=bool)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            if i == 0 and j == 0:
                continue
            gap_x = np.zeros_like(x) if i == 0 else (dx_lo if i < 0 else dx_hi)
            gap_y = np.zeros_like(y) if j == 0 else (dy_lo if j < 0 else dy_hi)
            dist = np.maximum(gap_x, gap_y)
            ni = np.clip(bx + i - bx_min, 0, nbx - 1)
            nj = np.clip(by + j - by_min, 0, nby - 1)
            in_buffer |= (block_class[ni, nj] != own) & (dist < buffer_arcsec)

    sel_train = (own == 0) & (~in_buffer)
    sel_val = (own == 1) & (~in_buffer)
    sel_test = (own == 2) & (~in_buffer)

    # Check it worked. Overlap means |dx| < L and |dy| < L, so the Chebyshev
    # distance to the nearest training centre has to be at least L.
    tree = cKDTree(np.column_stack([x[sel_train], y[sel_train]]))
    cheb, _ = tree.query(np.column_stack([x[sel_test], y[sel_test]]), k=1, p=np.inf)
    n_violate = int((cheb < CUTOUT_ARCSEC).sum())
    min_cheb = float(cheb.min())

    cheb_val, _ = tree.query(np.column_stack([x[sel_val], y[sel_val]]), k=1, p=np.inf)
    n_violate_val = int((cheb_val < CUTOUT_ARCSEC).sum())
    tree_test = cKDTree(np.column_stack([x[sel_test], y[sel_test]]))
    cheb_vt, _ = tree_test.query(np.column_stack([x[sel_val], y[sel_val]]), k=1, p=np.inf)
    n_violate_vt = int((cheb_vt < CUTOUT_ARCSEC).sum())

    # same measurement on the split the data arrived with, for panel (c)
    with np.load(args.processed / args.train_file) as d:
        ra_in_tr = d["ra_train"].astype(float)
        dec_in_tr = d["dec_train"].astype(float)
    with np.load(args.processed / "test_data.npz") as d:
        ra_in_te = d["ra_test"].astype(float)
        dec_in_te = d["dec_test"].astype(float)
    xo_tr = (ra_in_tr - ra0) * np.cos(np.deg2rad(dec_in_tr)) * 3600.0
    yo_tr = (dec_in_tr - dec0) * 3600.0
    xo_te = (ra_in_te - ra0) * np.cos(np.deg2rad(dec_in_te)) * 3600.0
    yo_te = (dec_in_te - dec0) * 3600.0
    tree_in = cKDTree(np.column_stack([xo_tr, yo_tr]))
    cheb_in, _ = tree_in.query(np.column_stack([xo_te, yo_te]), k=1, p=np.inf)

    L = CUTOUT_ARCSEC
    ov_new = np.maximum(0, L - cheb) ** 2 / L ** 2       # shared area, upper bound
    ov_in = np.maximum(0, L - cheb_in) ** 2 / L ** 2

    # figure
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2))
    rng = np.random.default_rng(args.seed)

    ax = axes[0]
    frac = 0.25
    for sel, c, lab in [(in_buffer, C_DROP, f"Buffer, dropped ({in_buffer.sum():,})"),
                        (sel_val, C_VAL, f"Validation region ({sel_val.sum():,})"),
                        (sel_train, C_TRAIN, f"Training region ({sel_train.sum():,})"),
                        (sel_test, C_TEST, f"Test region ({sel_test.sum():,})")]:
        idx = np.where(sel)[0]
        idx = rng.choice(idx, int(frac * len(idx)), replace=False)
        ax.scatter(x[idx] / 3600.0, y[idx] / 3600.0, s=0.7, c=c, alpha=0.6,
                   edgecolors="none", rasterized=True, label=lab)
    ax.set_xlabel(r"$\Delta$RA (deg)")
    ax.set_ylabel(r"$\Delta$Dec (deg)")
    ax.set_title("(a) spatially disjoint split\n"
                 f"{block/60:.0f} arcmin blocks (25% of each shown)", fontsize=12)
    ax.set_aspect("equal")
    ax.invert_xaxis()
    leg = ax.legend(loc="upper right", fontsize=8, markerscale=10, framealpha=0.92)
    for h in leg.legend_handles:
        h.set_alpha(1.0)

    ax = axes[1]
    half = 1.2 * block
    for sel, c, lab, s in [(in_buffer, C_DROP, "Buffer, dropped", 10),
                           (sel_val, C_VAL, "Validation", 14),
                           (sel_train, C_TRAIN, "Training", 14),
                           (sel_test, C_TEST, "Test", 14)]:
        m = sel & (np.abs(x) < half) & (np.abs(y) < half)
        ax.scatter(x[m], y[m], s=s, c=c, alpha=0.85, edgecolors="none", label=lab)
    for gx in np.arange(-2, 3) * block:
        ax.axvline(gx, color="k", lw=0.8, alpha=0.5)
        ax.axhline(gx, color="k", lw=0.8, alpha=0.5)
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_xlabel(r"$\Delta$RA (arcsec)")
    ax.set_ylabel(r"$\Delta$Dec (arcsec)")
    ax.set_title("(b) block corners up close\n"
                 f"{buffer_arcsec:.1f} arcsec buffer where classes meet", fontsize=12)
    ax.set_aspect("equal")
    ax.invert_xaxis()
    ax.legend(loc="upper right", fontsize=8, framealpha=0.92)

    ax = axes[2]
    bins = np.linspace(0, 1, 41)
    ax.hist(ov_in, bins=bins, color=C_TEST, alpha=0.75,
            label=f"input split (median {np.median(ov_in)*100:.0f}%)")
    ax.hist(ov_new, bins=bins, color=C_TRAIN, alpha=0.9,
            label=f"disjoint split (max {ov_new.max()*100:.0f}%)")
    ax.set_yscale("log")
    ax.set_xlabel("shared area with the nearest training cutout")
    ax.set_ylabel("number of test cutouts")
    ax.set_title("(c) overlap removed\nevery test cutout now shares zero sky", fontsize=12)
    ax.legend(loc="upper center", fontsize=9, framealpha=0.92)

    for a in axes:
        a.grid(True, alpha=0.2, lw=0.5, ls=":")

    plt.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    fig_path = args.out / f"disjoint_split{args.tag}.png"
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close()

    results = {
        "block_arcsec": block,
        "buffer_arcsec": buffer_arcsec,
        "cutout_arcsec": CUTOUT_ARCSEC,
        "n_total": int(len(ra)),
        "fractions_requested": FRACTIONS,
        "n_blocks": int(nbx * nby),
        "n_train": int(sel_train.sum()),
        "n_val": int(sel_val.sum()),
        "n_test": int(sel_test.sum()),
        "n_buffer_dropped": int(in_buffer.sum()),
        "frac_kept": float((sel_train.sum() + sel_val.sum() + sel_test.sum()) / len(ra)),
        "verification": {
            "metric": "Chebyshev distance to nearest training centre, arcsec",
            "threshold_for_zero_overlap": CUTOUT_ARCSEC,
            "n_test_cutouts_violating_vs_train": n_violate,
            "n_val_cutouts_violating_vs_train": n_violate_val,
            "n_val_cutouts_violating_vs_test": n_violate_vt,
            "min_distance_found": min_cheb,
        },
        "input_split_for_comparison": {
            "median_shared_area": float(np.median(ov_in)),
            "frac_sharing_any": float((ov_in > 0).mean()),
        },
    }
    json_path = args.out / f"disjoint_split{args.tag}.json"
    json_path.write_text(json.dumps(results, indent=2))

    # the assignment, for a retraining run to consume
    assign_path = args.processed / "disjoint_split_assignment.npz"
    np.savez_compressed(
        assign_path,
        ra=ra, dec=dec,
        is_train=sel_train, is_val=sel_val, is_test=sel_test, in_buffer=in_buffer,
        block_arcsec=block, buffer_arcsec=buffer_arcsec, seed=args.seed,
    )

    print(f"wrote {fig_path}")
    print(f"wrote {json_path}")
    print(f"wrote {assign_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
