"""Compute LIBERO action / state percentile statistics for the world model.

Reads annotation JSONs produced by ``scripts/preprocess_libero_for_wm.py``
and writes a stat.json compatible with the DROID format.

Example:
    python scripts/compute_libero_norm_stats.py \\
        --processed_root data/libero_processed \\
        --suite libero_10 \\
        --output dataset_meta_info/libero/stat.json

Simulator datasets (``scripts/collect_sim_data.py``) work the same way; the
stats have one entry per conditioning dim (7 for RoboCasa, 22 for single-arm
DexJoCo: pos 3 + rot 3 + 16 hand joints)::

    python scripts/compute_libero_norm_stats.py --processed_root data/dexjoco_wm \\
        --suite dexjoco_water_plant_random --output data/dexjoco_wm/stat.json --quantile 0.001 --min_range 0.05
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def collect(processed_root: Path, suite: str) -> np.ndarray:
    annotation_dir = processed_root / suite / "annotation"
    if not annotation_dir.exists():
        raise FileNotFoundError(f"No annotation dir at {annotation_dir}")
    rows = []
    for split in ("train", "val"):
        split_dir = annotation_dir / split
        if not split_dir.exists():
            continue
        for jf in sorted(split_dir.glob("*.json")):
            with open(jf) as f:
                ann = json.load(f)
            cart = np.asarray(ann["observation.state.cartesian_position"], dtype=np.float32)  # (T, 6)
            grip = np.asarray(ann["observation.state.gripper_position"], dtype=np.float32)
            if grip.ndim == 1:
                grip = grip[:, None]
            rows.append(np.concatenate([cart, grip], axis=-1))
    if not rows:
        raise RuntimeError(f"No episodes found under {annotation_dir}")
    return np.concatenate(rows, axis=0)  # (sumT, 7)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed_root", type=Path, required=True)
    ap.add_argument(
        "--suite",
        nargs="+",
        default=["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"],
        help="One or more processed LIBERO suite names. Stats are pooled.",
    )
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--quantile",
        type=float,
        default=0.01,
        help="Lower bound quantile q; bounds are [q, 1-q] (default 0.01 = p01/p99, the LIBERO "
             "setting). Pooled datasets with different spreads need a smaller q (e.g. 0.001) or "
             "the wider ones get clipped.",
    )
    ap.add_argument(
        "--min_range",
        type=float,
        default=0.0,
        help="Floor on the per-dim range p99 - p01, widened symmetrically about its middle (e.g. 0.05 rad "
             "for dexterous-hand joints, so a joint that barely moves is not normalised into full-scale "
             "noise). Applies to every dim; 0 (default) = off.",
    )
    args = ap.parse_args()

    pooled = []
    for suite in args.suite:
        try:
            pooled.append(collect(args.processed_root, suite))
        except FileNotFoundError as e:
            print(f"[skip] {e}")
    if not pooled:
        raise SystemExit("No LIBERO data found.")
    dims = sorted({p.shape[1] for p in pooled})
    if len(dims) > 1:
        raise SystemExit(f"suites have different conditioning dims {dims}; pool only datasets of one layout")
    data = np.concatenate(pooled, axis=0)
    if not 0.0 <= args.quantile < 0.5:
        raise SystemExit("--quantile must be in [0, 0.5)")
    if args.min_range < 0:
        raise SystemExit("--min_range must be >= 0")
    p01 = np.quantile(data, args.quantile, axis=0)
    p99 = np.quantile(data, 1.0 - args.quantile, axis=0)
    out = {"state_01": p01.tolist(), "state_99": p99.tolist(), "quantile": args.quantile}
    if args.min_range > 0:
        narrow = (p99 - p01) < args.min_range
        mid = (p99 + p01) / 2
        p01 = np.where(narrow, mid - args.min_range / 2, p01)
        p99 = np.where(narrow, mid + args.min_range / 2, p99)
        out = {"state_01": p01.tolist(), "state_99": p99.tolist(), "quantile": args.quantile,
               "min_range": args.min_range, "widened_dims": np.flatnonzero(narrow).tolist()}
        print(f"widened {int(narrow.sum())} dims to range {args.min_range}: {np.flatnonzero(narrow).tolist()}")
    p01, p99 = out["state_01"], out["state_99"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    clipped = ((data < np.asarray(p01)) | (data > np.asarray(p99))).mean(axis=0)
    print(f"wrote {args.output} from {len(data)} timesteps across {len(pooled)} suite(s); "
          f"fraction outside bounds per dim: {np.round(clipped, 4).tolist()}")


if __name__ == "__main__":
    main()
