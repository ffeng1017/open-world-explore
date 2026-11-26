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
   large frame-to-frame jumps in the rotation part (axis-angle wrap-around), and
   how often each dataset's frames are clipped by the pooled ``stat.json`` bounds;
4. consistency: rotation representation, rate, cameras and image size agree
   across all episodes and all mixed datasets; ``{train,val}_sample.json`` are
   non-empty; demo-derived episodes carry the demo's recorded instruction;
5. ``--decode``: decodes latents of one episode with the SVD VAE and compares
   them with the raw mp4 frames (PSNR), saving side-by-side PNGs.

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


def _load_stat(args):
    for p in (Path(args.dataset_meta_info_path) / "stat.json",):
        if p.exists():
            st = json.loads(p.read_text())
            return np.asarray(st["state_01"], np.float32), np.asarray(st["state_99"], np.float32)
    return None


def check_episodes(root: Path, args, problems: list[str], warnings: list[str], stat) -> dict:
    import torch

    per_cam_h, w = args.height // 8, args.width // 8
    n_eps, frames, jumps, max_jump, grip_ranges = 0, 0, 0, 0.0, []
    shared: dict[str, set] = {k: set() for k in SHARED_FIELDS}
    rows, lang_mismatch = [], []
    for split in ("train", "val"):
        for p in sorted((root / "annotation" / split).glob("*.json")):
            ann = json.loads(p.read_text())
            n_eps += 1
            for k in SHARED_FIELDS:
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
            if cart.shape[1] + 1 != args.action_dim:
                problems.append(f"{p}: conditioning dim {cart.shape[1] + 1} != config action_dim {args.action_dim}")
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
            if cart.shape[1] == 6 and T > 1:
                d = np.abs(np.diff(cart[:, 3:6], axis=0)).max(axis=1)
                jumps += int((d > 1.0).sum())
                max_jump = max(max_jump, float(d.max()))
            grip_ranges.append(float(grip.max() - grip.min()))
            rows.append(np.concatenate([cart, grip.reshape(-1, 1)], axis=-1))
    for k, vals in shared.items():
        if len(vals) > 1:
            problems.append(f"{root.name}: episodes disagree on {k}: {sorted(vals)}")
    if lang_mismatch:
        problems.append(f"{root.name}: {len(lang_mismatch)} episodes have a different instruction than their "
                        f"source demo, e.g. {lang_mismatch[:3]}")
    clipped = None
    if stat is not None and rows:
        data = np.concatenate(rows)
        if data.shape[1] == len(stat[0]):
            clipped = np.round(((data < stat[0]) | (data > stat[1])).mean(0), 4).tolist()
            if max(clipped[:-1]) > 0.03:
                warnings.append(f"{root.name}: pooled stat.json clips up to {max(clipped[:-1]):.1%} of frames "
                                f"in a pose dim (per dim {clipped}); consider a smaller --quantile")
    for split in ("train", "val"):
        sp = root / f"{split}_sample.json"
        n = len(json.loads(sp.read_text())) if sp.exists() else 0
        if n == 0:
            (problems if split == "train" else warnings).append(
                f"{root.name}: {split}_sample.json is empty or missing" +
                ("" if split == "train" else " (skipped for validation)"))
    return {
        "shared_settings": {k: json.loads(next(iter(v))) for k, v in shared.items() if len(v) == 1},
        "frac_outside_stat_bounds_per_dim": clipped,
        "episodes": n_eps,
        "wm_frames": frames,
        "rotation_jumps_gt_1rad": jumps,
        "max_rotation_step": round(max_jump, 4),
        "episodes_with_gripper_motion": int(sum(r > 0.005 for r in grip_ranges)),
    }


def check_loader(args, problems: list[str], n: int) -> dict:
    from openworld.training.world_model.dataset import LiberoLatentDataset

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
        out[f"{mode}_action_saturated_frac_per_dim"] = np.round((np.abs(a) > 0.999).mean(0), 3).tolist()
        if (a.std(0) < 1e-3).any():
            problems.append(f"{mode}: constant action dims {np.where(a.std(0) < 1e-3)[0].tolist()}")
    return out


def decode_check(args, root: Path, out_dir: Path, problems: list[str]) -> dict:
    import imageio.v3 as iio
    import torch
    from PIL import Image

    from openworld.datasets.wm_writer import SVDLatentEncoder

    ann_path = sorted((root / "annotation" / "train").glob("*.json"))[0]
    ann = json.loads(ann_path.read_text())
    enc = SVDLatentEncoder(args.svd_model_path, device="cuda" if torch.cuda.is_available() else "cpu",
                           target_h=args.height, target_w=args.width)
    raw = {s["cam"]: s["video_path"] for s in ann.get("raw_videos", [])}
    out_dir.mkdir(parents=True, exist_ok=True)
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
            problems.append(f"{root.name}/{cam}: decoded latents vs raw frames PSNR {psnrs[cam]} dB (< 22)")
    return {"episode": ann_path.stem, "psnr_db": psnrs}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--num_samples", type=int, default=64)
    ap.add_argument("--decode", action="store_true")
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
            report["datasets"][name]["decode"] = decode_check(args, root, Path(a.out_dir), problems)
    settings = {n: r.get("shared_settings", {}) for n, r in report["datasets"].items()}
    for k in ("rotation_repr", "fps", "camera_names", "image_size"):
        vals = {json.dumps(v.get(k)) for v in settings.values() if k in v}
        if len(vals) > 1:
            problems.append(f"mixed datasets disagree on {k}: {sorted(vals)}")
    if not problems:
        report["loader"] = check_loader(args, problems, a.num_samples)
    report["warnings"] = warnings
    report["problems"] = problems
    report["ok"] = not problems
    print(json.dumps(report, indent=2))
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()
