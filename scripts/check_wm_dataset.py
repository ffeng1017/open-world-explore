"""Sanity-check world-model training data against a training config.

    python scripts/check_wm_dataset.py --config configs/training/robocasa_wm.py \\
        [--decode --out_dir outputs/check]   # also VAE-decode latents vs raw frames

Checks, per dataset in the config:

1. every annotation's state arrays, latent videos and raw videos have the same
   number of frames, and latents have the spatial size the config expects;
2. ``LiberoLatentDataset`` (the trainer's loader) builds for train and val and
   returns items of the expected shapes, finite, with actions in [-1, 1];
   reports how often each action dim saturates at the normalisation bounds;
3. the conditioning signal is usable: per-dim spread, gripper not constant,
   large frame-to-frame jumps in the rotation part (axis-angle wrap-around, per
   arm), and how often each dataset's frames are clipped by the pooled
   ``stat.json`` bounds. The conditioning dim is ``cartesian + gripper`` dims of
   each annotation (``gripper`` may be ``(T, n)``: several arms or dexterous
   hands, described by ``conditioning_layout``). Hand joints get warnings
   instead of hard failures: joints that barely move, a stat.json range that
   would amplify jitter (use ``compute_libero_norm_stats.py --min_range``),
   clipping and saturation at the normalisation bounds;
4. consistency: rotation representation, rate, cameras and image size agree
   across all episodes and all mixed datasets; ``{train,val}_sample.json`` are
   non-empty; demo-derived episodes carry the demo's recorded instruction;
5. ``--decode``: decodes latents of one episode (``--decode_episodes N``: the
   first N train episodes) with the SVD VAE and compares them with the raw mp4
   frames (PSNR), saving side-by-side PNGs.

Exits non-zero if a hard check fails; softer issues are listed under "warnings".
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def load_args(config_path: str):
    spec = importlib.util.spec_from_file_location("wm_cfg", config_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.get_args()


_DEMO_LANG: dict[tuple[str, int], str] = {}


def _demo_language(dataset: str, ep: int) -> str | None:
    if (dataset, ep) not in _DEMO_LANG:
        path = Path(dataset) / "meta" / "episodes.jsonl"
        if not path.exists():
            return None
        for line in path.read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                _DEMO_LANG[(dataset, int(e["episode_index"]))] = (e.get("tasks") or [""])[0]
    return _DEMO_LANG.get((dataset, ep))


SHARED_FIELDS = ("rotation_repr", "fps", "camera_names", "image_size", "down_sample_from_env")
#: written only by non-default conditioning specs (multi-arm / dexterous hands); null for 7-D data
COND_FIELDS = ("gripper_repr", "conditioning_layout")

#: hand checks: a joint whose pooled range is below this barely moves (rad)
HAND_MIN_RANGE = 0.05
#: an episode "moves the hand" when some joint spans more than this (rad)
HAND_MOTION_THRESHOLD = 0.05
#: warn when a hand dim saturates at the normalisation bounds in more than this fraction of loader samples
HAND_SATURATION_WARN = 0.2


def _load_stat(args):
    for p in (Path(args.dataset_meta_info_path) / "stat.json",):
        if p.exists():
            st = json.loads(p.read_text())
            return np.asarray(st["state_01"], np.float32), np.asarray(st["state_99"], np.float32)
    return None


def conditioning_blocks(ann: dict, cart_dim: int, grip_dim: int) -> list[tuple[str, int, int]]:
    """``(name, start, end)`` blocks of ``concat([cartesian, gripper])`` for one annotation.

    From ``conditioning_layout`` when the writer recorded one; otherwise the
    one-arm layout of 7-D data: ``right_pos``, ``right_rot``, ``right_gripper``.
    """
    lay = ann.get("conditioning_layout")
    if lay:
        out, off = [], 0
        for name, dim in lay:
            out.append((str(name), off, off + int(dim)))
            off += int(dim)
        return out
    return [("right_pos", 0, 3), ("right_rot", 3, cart_dim), ("right_gripper", cart_dim, cart_dim + grip_dim)]


def _hand_dims(blocks) -> list[int]:
    return [i for name, a, b in blocks if name.endswith("_hand") for i in range(a, b)]


def check_episodes(root: Path, args, problems: list[str], warnings: list[str], stat) -> dict:
    import torch

    per_cam_h, w = args.height // 8, args.width // 8
    n_eps, frames, jumps, max_jump, grip_ranges = 0, 0, 0, 0.0, []
    arm_jumps: dict[str, list] = {}  # arm -> [jumps > 1 rad, max step]
    shared: dict[str, set] = {k: set() for k in SHARED_FIELDS + COND_FIELDS}
    rows, lang_mismatch = [], []
    blocks, n_pose = None, None
    for split in ("train", "val"):
        for p in sorted((root / "annotation" / split).glob("*.json")):
            ann = json.loads(p.read_text())
            n_eps += 1
            for k in SHARED_FIELDS + COND_FIELDS:
                shared[k].add(json.dumps(ann.get(k)))
            src = ann.get("start") or {}
            demo_ds = src.get("demo_dataset") or ann.get("demo_dataset")
            demo_ep = src.get("demo_episode", ann.get("demo_episode"))
            if demo_ds is not None and demo_ep is not None:
                want_lang = _demo_language(demo_ds, int(demo_ep))
                if want_lang is not None and ann["texts"][0] != want_lang:
                    lang_mismatch.append(f"{p.stem}: {ann['texts'][0]!r} vs demo {want_lang!r}")
            cart = np.asarray(ann["observation.state.cartesian_position"], dtype=np.float32)
            grip = np.asarray(ann["observation.state.gripper_position"], dtype=np.float32)
            T = len(cart)
            frames += T
            if len(grip) != T:
                problems.append(f"{p}: gripper length {len(grip)} != {T}")
            grip = grip.reshape(len(grip), -1)  # (T,) parallel gripper -> (T, 1); (T, n) hands stay
            cond_dim = cart.shape[1] + grip.shape[1]
            if cond_dim != args.action_dim:
                problems.append(f"{p}: conditioning dim {cond_dim} != config action_dim {args.action_dim}")
            ep_blocks = conditioning_blocks(ann, cart.shape[1], grip.shape[1])
            if ep_blocks[-1][2] != cond_dim:
                problems.append(f"{p}: conditioning_layout covers {ep_blocks[-1][2]} dims, the arrays have {cond_dim}")
            blocks, n_pose = ep_blocks, cart.shape[1]
            names = [s.get("cam") for s in ann.get("latent_videos", [])]
            want = list(args.camera_names) if getattr(args, "camera_names", None) else names[: args.num_cams]
            for spec in ann.get("latent_videos", []):
                if spec.get("cam") not in want:
                    continue
                lat = torch.load(root / spec["latent_video_path"], map_location="cpu")
                if lat.shape[0] != T:
                    problems.append(f"{p}: latent {spec['cam']} has {lat.shape[0]} frames, state has {T}")
                if tuple(lat.shape[1:]) != (4, per_cam_h, w):
                    problems.append(f"{p}: latent {spec['cam']} shape {tuple(lat.shape[1:])} != {(4, per_cam_h, w)}")
            if len([c for c in want if c in names]) < args.num_cams:
                problems.append(f"{p}: has latents for {names}, config needs {want}")
            if "conditioning_layout" not in ann:
                if cart.shape[1] == 6 and T > 1:
                    d = np.abs(np.diff(cart[:, 3:6], axis=0)).max(axis=1)
                    jumps += int((d > 1.0).sum())
                    max_jump = max(max_jump, float(d.max()))
                grip_ranges.append(float(grip.max() - grip.min()))
            else:
                # per arm: axis-angle wrap-around in each 3-D rotation block
                for name, a, b in ep_blocks:
                    if name.endswith("_rot") and b - a == 3 and b <= cart.shape[1] and T > 1:
                        d = np.abs(np.diff(cart[:, a:b], axis=0)).max(axis=1)
                        arm = arm_jumps.setdefault(name[: -len("_rot")], [0, 0.0])
                        arm[0] += int((d > 1.0).sum())
                        arm[1] = max(arm[1], float(d.max()))
                        jumps += int((d > 1.0).sum())
                        max_jump = max(max_jump, float(d.max()))
                g0 = cart.shape[1]
                grip_ranges.append({name: float((grip[:, a - g0 : b - g0].max(0) - grip[:, a - g0 : b - g0].min(0)).max())
                                    for name, a, b in ep_blocks if a >= g0})
            rows.append(np.concatenate([cart, grip], axis=-1))
    for k, vals in shared.items():
        if len(vals) > 1:
            problems.append(f"{root.name}: episodes disagree on {k}: {sorted(vals)}")
    if lang_mismatch:
        problems.append(f"{root.name}: {len(lang_mismatch)} episodes have a different instruction than their "
                        f"source demo, e.g. {lang_mismatch[:3]}")
    hand_dims = _hand_dims(blocks) if blocks else []
    widths = {r.shape[1] for r in rows}
    if len(widths) > 1:
        problems.append(f"{root.name}: episodes have different conditioning dims {sorted(widths)}")
        rows = []
    clipped = None
    hand_report = None
    if stat is not None and rows:
        data = np.concatenate(rows)
        if data.shape[1] == len(stat[0]):
            clipped = np.round(((data < stat[0]) | (data > stat[1])).mean(0), 4).tolist()
            if max(clipped[:n_pose]) > 0.03:
                warnings.append(f"{root.name}: pooled stat.json clips up to {max(clipped[:n_pose]):.1%} of frames "
                                f"in a pose dim (per dim {clipped}); consider a smaller --quantile")
            if hand_dims:
                hand_report = _hand_checks(root.name, data, stat, hand_dims, clipped, warnings)
        else:
            problems.append(f"{root.name}: conditioning dim {data.shape[1]} != stat.json dim {len(stat[0])}")
    for split in ("train", "val"):
        sp = root / f"{split}_sample.json"
        n = len(json.loads(sp.read_text())) if sp.exists() else 0
        if n == 0:
            (problems if split == "train" else warnings).append(
                f"{root.name}: {split}_sample.json is empty or missing" +
                ("" if split == "train" else " (skipped for validation)"))
    report = {
        "shared_settings": {k: json.loads(next(iter(v))) for k, v in shared.items()
                            if len(v) == 1 and (k in SHARED_FIELDS or json.loads(next(iter(v))) is not None)},
        "frac_outside_stat_bounds_per_dim": clipped,
        "episodes": n_eps,
        "wm_frames": frames,
        "rotation_jumps_gt_1rad": jumps,
        "max_rotation_step": round(max_jump, 4),
    }
    scalar = [r for r in grip_ranges if not isinstance(r, dict)]
    per_block = [r for r in grip_ranges if isinstance(r, dict)]
    if scalar or not per_block:
        report["episodes_with_gripper_motion"] = int(sum(r > 0.005 for r in scalar))
    if per_block:
        report["rotation_jumps_per_arm"] = {k: {"jumps_gt_1rad": v[0], "max_step": round(v[1], 4)}
                                            for k, v in arm_jumps.items()}
        for name in sorted({k for r in per_block for k in r}):
            thr = HAND_MOTION_THRESHOLD if name.endswith("_hand") else 0.005
            report[f"episodes_with_{name}_motion"] = int(sum(r.get(name, 0.0) > thr for r in per_block))
    if hand_report is not None:
        report["hand"] = hand_report
    return report


def _hand_checks(name: str, data: np.ndarray, stat, hand_dims: list[int], clipped, warnings: list[str]) -> dict:
    """Range / saturation warnings for dexterous-hand joint dims (radians)."""
    h = data[:, hand_dims]
    lo, hi = stat[0][hand_dims], stat[1][hand_dims]
    span = np.quantile(h, 0.99, axis=0) - np.quantile(h, 0.01, axis=0)
    still = [hand_dims[i] for i in np.flatnonzero(span < HAND_MIN_RANGE)]
    if still:
        warnings.append(f"{name}: hand dims {still} barely move (p01-p99 span < {HAND_MIN_RANGE} rad); "
                        "the explorer may not be driving those joints")
    narrow = [hand_dims[i] for i in np.flatnonzero((hi - lo) < HAND_MIN_RANGE)]
    if narrow:
        warnings.append(f"{name}: stat.json range < {HAND_MIN_RANGE} rad in hand dims {narrow}: normalisation turns "
                        "sim jitter there into full-scale signal; recompute the stats with --min_range 0.05")
    hand_clip = [clipped[i] for i in hand_dims]
    if max(hand_clip) > 0.03:
        warnings.append(f"{name}: pooled stat.json clips up to {max(hand_clip):.1%} of frames in a hand dim")
    return {
        "dims": [hand_dims[0], hand_dims[-1] + 1],
        "span_p01_p99_rad": np.round(span, 3).tolist(),
        "stat_range_rad": np.round(hi - lo, 3).tolist(),
        "frac_at_stat_bounds": np.round(((h <= lo) | (h >= hi)).mean(0), 3).tolist(),
    }


def check_loader(args, problems: list[str], n: int, warnings: list[str] | None = None,
                 hand_dims: list[int] | tuple = ()) -> dict:
    """Build the trainer's loader and check items; ``hand_dims`` (dexterous-hand joint dims) only warn
    when constant or saturated, every other dim keeps the hard checks."""
    from openworld.training.world_model.dataset import LiberoLatentDataset

    warnings = warnings if warnings is not None else problems
    hand = set(int(i) for i in hand_dims)

    out = {}
    F = args.num_history + args.num_frames
    exp_latent = (F, 4, args.num_cams * (args.height // 8), args.width // 8)
    for mode in ("train", "val"):
        try:
            ds = LiberoLatentDataset(args, mode=mode)
        except (ValueError, RuntimeError) as exc:
            problems.append(f"loader ({mode}): {exc}")
            continue
        out[f"{mode}_len"] = len(ds)
        if len(ds) == 0:
            problems.append(f"{mode} split is empty (the trainer renders validation videos from val)")
            continue
        acts = []
        rng = np.random.default_rng(0)
        for i in rng.integers(0, len(ds), size=min(n, len(ds))):
            item = ds[int(i)]
            lat, act = item["latent"], item["action"]
            if tuple(lat.shape) != exp_latent:
                problems.append(f"{mode}[{i}] latent shape {tuple(lat.shape)} != {exp_latent}")
            if tuple(act.shape) != (F, args.action_dim):
                problems.append(f"{mode}[{i}] action shape {tuple(act.shape)} != {(F, args.action_dim)}")
            if not (np.isfinite(lat.numpy()).all() and np.isfinite(act.numpy()).all()):
                problems.append(f"{mode}[{i}] non-finite values")
            if not item["text"]:
                problems.append(f"{mode}[{i}] empty text")
            acts.append(act.numpy())
        a = np.concatenate(acts)
        if np.abs(a).max() > 1.0 + 1e-6:
            problems.append(f"{mode}: actions outside [-1, 1]")
        out[f"{mode}_action_std_per_dim"] = np.round(a.std(0), 3).tolist()
        sat = (np.abs(a) > 0.999).mean(0)
        out[f"{mode}_action_saturated_frac_per_dim"] = np.round(sat, 3).tolist()
        const = np.where(a.std(0) < 1e-3)[0].tolist()
        if [i for i in const if i not in hand]:
            problems.append(f"{mode}: constant action dims {[i for i in const if i not in hand]}")
        if [i for i in const if i in hand]:
            warnings.append(f"{mode}: constant hand dims {[i for i in const if i in hand]} (joint not explored, "
                            "or widened by --min_range)")
        hot = [i for i in sorted(hand) if i < len(sat) and sat[i] > HAND_SATURATION_WARN]
        if hot:
            warnings.append(f"{mode}: hand dims {hot} sit at the normalisation bounds in "
                            f"{max(sat[i] for i in hot):.0%} of samples (joint limits or a too-narrow stat.json)")
    return out


def decode_check(args, root: Path, out_dir: Path, problems: list[str], n_episodes: int = 1) -> dict:
    """Decode 3 latent frames (first, middle, last) of the first ``n_episodes`` train episodes and compare
    them with the raw mp4 frames. With one episode the report keeps its original shape
    (``episode``, ``psnr_db``); with more it adds ``per_episode``."""
    import imageio.v3 as iio
    import torch
    from PIL import Image

    from openworld.datasets.wm_writer import SVDLatentEncoder

    ann_paths = sorted((root / "annotation" / "train").glob("*.json"))[: max(1, int(n_episodes))]
    enc = SVDLatentEncoder(args.svd_model_path, device="cuda" if torch.cuda.is_available() else "cpu",
                           target_h=args.height, target_w=args.width)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_episode = {}
    for ann_path in ann_paths:
        ann = json.loads(ann_path.read_text())
        raw = {s["cam"]: s["video_path"] for s in ann.get("raw_videos", [])}
        psnrs = {}
        for spec in ann["latent_videos"]:
            cam = spec["cam"]
            if cam not in raw:
                continue
            lat = torch.load(root / spec["latent_video_path"], map_location="cpu")
            idx = [0, len(lat) // 2, len(lat) - 1]
            dec = enc.decode(lat[idx])
            ref = iio.imread(root / raw[cam])[idx]
            ref = np.stack([np.asarray(Image.fromarray(f).resize((args.width, args.height), Image.BICUBIC)) for f in ref])
            mse = np.mean((dec.astype(np.float64) - ref.astype(np.float64)) ** 2)
            psnrs[cam] = round(float(10 * np.log10(255.0**2 / max(mse, 1e-9))), 2)
            Image.fromarray(np.concatenate([np.concatenate([r, d], axis=1) for r, d in zip(ref, dec)], axis=0)).save(
                out_dir / f"{root.name}_{ann_path.stem}_{cam}.png")
            if psnrs[cam] < 22:
                problems.append(f"{root.name}/{ann_path.stem}/{cam}: decoded latents vs raw frames PSNR "
                                f"{psnrs[cam]} dB (< 22)")
        per_episode[ann_path.stem] = psnrs
    first = ann_paths[0].stem
    out = {"episode": first, "psnr_db": per_episode[first]}
    if len(per_episode) > 1:
        out["per_episode"] = per_episode
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--num_samples", type=int, default=64)
    ap.add_argument("--decode", action="store_true")
    ap.add_argument("--decode_episodes", type=int, default=1, help="with --decode: how many train episodes to decode")
    ap.add_argument("--out_dir", default="outputs/check_wm_dataset")
    a = ap.parse_args()

    args = load_args(a.config)
    problems: list[str] = []
    warnings: list[str] = []
    report = {"config": a.config, "datasets": {}}
    stat = _load_stat(args)
    if stat is None:
        problems.append(f"no pooled stat.json at {args.dataset_meta_info_path}")
    for name in args.dataset_names.split("+"):
        root = Path(args.dataset_root_path) / name
        if not root.is_dir():
            problems.append(f"missing dataset dir {root}")
            continue
        if (root / "stat.json").exists():
            problems.append(f"{root}/stat.json exists: it would override the pooled stats for this dataset only")
        report["datasets"][name] = check_episodes(root, args, problems, warnings, stat)
        if a.decode:
            report["datasets"][name]["decode"] = decode_check(args, root, Path(a.out_dir), problems, a.decode_episodes)
    settings = {n: r.get("shared_settings", {}) for n, r in report["datasets"].items()}
    for k in ("rotation_repr", "fps", "camera_names", "image_size"):
        vals = {json.dumps(v.get(k)) for v in settings.values() if k in v}
        if len(vals) > 1:
            problems.append(f"mixed datasets disagree on {k}: {sorted(vals)}")
    for k in COND_FIELDS:  # absent (null) for 7-D data
        vals = {json.dumps(v.get(k)) for v in settings.values()}
        if len(vals) > 1:
            problems.append(f"mixed datasets disagree on {k}: {sorted(vals)}")
    hand_dims = sorted({i for r in report["datasets"].values() if "hand" in r
                        for i in range(*r["hand"]["dims"])})
    if not hand_dims:  # stat.json missing / mismatched: take them from the layout
        for r in report["datasets"].values():
            lay = r.get("shared_settings", {}).get("conditioning_layout")
            if lay:
                hand_dims = _hand_dims(conditioning_blocks({"conditioning_layout": lay}, 0, 0))
                break
    if not problems:
        report["loader"] = check_loader(args, problems, a.num_samples, warnings, hand_dims)
    report["warnings"] = warnings
    report["problems"] = problems
    report["ok"] = not problems
    print(json.dumps(report, indent=2))
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()
