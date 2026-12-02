#!/usr/bin/env python
"""Evaluate a CrtlWorld world model (or the untrained "init" model) on held-out simulator episodes.

Runs in the main venv (openworld + torch + diffusers + torchmetrics). Reads the WM format written by
``scripts/collect_sim_data.py`` (annotation/<split>/<ep>.json, latent_videos/<cam>/<ep>.pt,
raw_videos/<cam>/<ep>.mp4). One chunk = one pipeline call, exactly as in training: 6 history frames
at spacing 4 going back from frame_now, frame_now, then frame_now+1..frame_now+4; the 22-D
conditioning of all 11 frames is the measured state normalized with the TRAINING stat.json
(``--stat``); the call returns 5 latents for frame_now..frame_now+4, of which pred[0] is frame_now
itself, so a chunk adds 4 new frames.

Modes (``--modes``, comma list)
  rollout  closed loop. Per episode: start at ``--rollout_anchor`` (24) with the real history
           (frames 0,4,..,20) and real current frame, then autoregress chunk by chunk to the end of
           the episode (6 chunks, frames 25..48 for 51-frame episodes). Later chunks condition on the
           model's own predictions (as history and current frame); the conditioning is always the
           true recorded state. The real anchor frame is never replaced; each chunk's pred[0] is only
           logged as a diagnostic (``--overwrite_current 1`` mimics replay_libero_wm_traj.py, which
           writes pred[0] back over frame_now). Metrics per horizon (frames ahead 1..24) and overall.
  tf       teacher forced, one chunk per anchor: anchors 24,26,..,46 (``--tf_anchors``), real history
           and real current frame; metrics for frames a+1..a+4 (horizon 1..4).
  cf       counterfactual action response, from ``--branches_dir`` (scripts/make_wm_branches.py output,
           one ``<ep>_a<anchor>.pt`` per (episode, anchor) sample with K branches of H=8 frames). For
           each sample and branch k: 2 chunks closed loop from the real history/current latents;
           conditioning = dataset annotation for history/current frames, branch k's ``cond`` for the
           future frames. All branches of a sample get the same noise. Prediction k is compared with the
           GT of every branch j: error matrix E[k, j].

Baseline "copy": the anchor frame's latent repeated for every future frame (decoded like the
predictions). Its prediction does not depend on the action.

Metrics (per camera "front"/"wrist", plus "both" = the unweighted mean of the two cameras everywhere)
  latent_mse   MSE of the stored (scaled) VAE latents, on that camera's block of the stacked latent.
  pix_mse      MSE of decoded frames in [0,1]; psnr = 10 log10(255^2 / MSE_uint8) (data range 255).
  ssim         torchmetrics SSIM, data_range=1, on [0,1] float frames.
  The reference is always the DECODED ground-truth latent, decoded with exactly the same temporal
  chunking as the prediction (the SVD VAE decoder is temporal), so the VAE error cancels. Each
  sequence is decoded per camera (as decode_per_cam does) in balanced chunks of at most
  ``decode_chunk_size`` frames. summary.json/vae_context gives decoded-GT vs raw-video PSNR once, for
  context. rollout/tf: per-frame values; "overall" = mean over horizons; psnr is the mean of per-frame
  PSNRs. The wrist camera moves with the TCP, whose pose is in the conditioning, so wrist numbers
  mostly measure ego-motion; hand/object effects show in the front camera: read the cameras separately.

cf metrics. Per camera, E[k, j] = MSE over the cell's pixels (or latents), horizon "all" pools the
squared errors and counts of the H frames (psnr = 10 log10(1/E), i.e. of the pooled MSE); "both" =
mean of the two cameras' E. pix_mse_masked uses, per frame and camera, the motion mask = pixels where
any IN-DISTRIBUTION GT branch differs from the decoded anchor frame by more than ``--mask_thr`` (0.1 in
[0,1]) on any channel; pix_mse_masked_all builds the mask from all K branches (use it for the OOD
probes). A mask is shared by all (k, j) of a sample, so E rows and columns are comparable.
  Branch sets (from the file's in_distribution_by_design / branch_info role): "in_dist" = orig, rand_*,
  orig_hand_toggle, rand_a_orig_hand (rows AND columns restricted to them: chance 1/K_in; PRIMARY);
  "ood_probe" = hold, hand_toggle (arm braked, never in the training data; rows scored against all K
  columns, chance 1/K); "all" = every branch (chance 1/K).
  Per row k of a set: matched = E[k,k]; mismatched = mean_{j!=k} E[k,j]; gap = mismatched - matched;
  retrieval_acc = [E[k,k] < min_{j!=k} E[k,j]] (ties fail). Column versions (the action-ablated
  baseline: the same GT k, the same model and noise, other conditioning): col_mismatched =
  mean_{j!=k} E[j,k], col_gap, col_retrieval_acc = [E[k,k] < min_{j!=k} E[j,k]].
  response_ratio of a set = mean_{k<l} D(pred_k, pred_l) / mean_{k<l} D(gt_k, gt_l), D the same
  (masked) MSE between two branches.
  Contrast pairs (the file's contrast_pairs: hand-only orig|orig_hand_toggle and
  rand_a|rand_a_orig_hand, arm-only orig|rand_a_orig_hand, OOD hold|hand_toggle), per pair (x, y):
  afc_acc = [E[x,x] + E[y,y] < E[x,y] + E[y,x]] (symmetric 2-AFC, immune to column "attractors"),
  two_way_acc = mean([E[x,x] < E[x,y]], [E[y,y] < E[y,x]]), matched / swapped (diagonal / off-diagonal
  means), gap = swapped - matched, gap_norm = gap / D(gt_x, gt_y) (1 = perfect, 0 = no discrimination),
  response_ratio = D(pred_x, pred_y) / D(gt_x, gt_y). Chance is 0.5 for a predictor whose outputs
  differ at random; ties fail, so a branch-blind predictor (copy, or a model ignoring the action with
  the same noise) scores 0 on afc_acc and col_retrieval_acc and its gap / gap_norm / ratio are 0;
  two_way_acc and row retrieval_acc stay exposed to column attractors (copy gets 0.5 / 1/K there).
  Breakdowns: per camera, per horizon, per branch type, contact yes/no (hand-object contact inside
  the evaluated window, from the file's contacts), per pair group and per pair.

Aggregation: every number in summary.json is a mean over episodes of per-episode means, with a 95%
percentile bootstrap CI over episodes (``--n_boot``), plus paired model-minus-copy differences. The
summary is a pure function of per_sample.jsonl + cf_samples.jsonl (``--summarize_only`` rebuilds it,
``--merge_from`` merges runs sharded by ``--episodes``). Non-finite values are counted
(summary.json/non_finite_or_missing_values); a non-finite model prediction fails its whole sample.

Noise: the pipeline ignores both ``generator`` and ``latents`` (it calls ``torch.randn_like`` on the
global CUDA RNG), so each chunk runs inside ``torch.random.fork_rng`` after ``torch.manual_seed(s)``
with s = hash(--seed, mode, episode, anchor, chunk). For cf the branch is deliberately NOT part of s:
every branch of a sample gets the same noise. Branches are run one at a time: a batched call would
draw different noise per batch element (the pipeline offers no way to pass it in). cudnn is set
deterministic and the first chunk is run twice to check that results are reproducible
(summary.json/determinism). The "init" model is constructed after torch.manual_seed(--seed), so its
fresh action encoder is reproducible too. Use the same --seed for every checkpoint and for init.

Checkpoint: a train_wm ``checkpoint-<N>.pt`` (CrtlWorld.state_dict()) or the literal ``init``.
Every tensor must match in shape; a missing key raises, except non-learned ``position_ids``
buffers and a frozen module (vae / image_encoder / text_encoder) omitted as a whole (train_wm never
updates them, so the pretrained weights are what training used). Unexpected keys raise unless
``--allow_unexpected_keys``.

Guards (checked before the model is loaded)
  train/test overlap  every evaluated episode's (episode_seed, env_kwargs) is looked up in the training
                      datasets (``--train_dataset``, default: the config's dataset_root_path +
                      dataset_names, all splits). A trained checkpoint is refused on overlapping
                      episodes (or when no training dataset is found) unless ``--allow_train_overlap``.
                      NOTE: the dev dataset (seeds 0..39) and its branch files are training episodes
                      of dexjoco_water_plant_random_400: never score a trained checkpoint on them.
  stats               ``--stat`` must lie outside the evaluated dataset, and for a trained checkpoint
                      must equal the stat.json training read (config dataset_meta_info_path, as
                      dataset._load_stat finds it) unless ``--allow_stat_mismatch``.
  branch files        one file per (episode, anchor): duplicates (e.g. a parent dir holding several
                      make_wm_branches runs) raise; files of another dataset are skipped; episode_seed
                      must equal the annotation's; the file's anchor latent / anchor cond must equal the
                      dataset's within ``--branch_tol`` (else the sample fails).

Branch files (``--branches_dir``, searched recursively for *.pt / *.pth / *.npz; one file = one
(episode, anchor) sample, or a list of them / a dict with "samples"). Pass the
``<out_dir>/<dataset>`` folder of ONE make_wm_branches.py run. Keys read:
  episode_id, anchor (else parsed from "<ep>_a<anchor>"), cond (K, H, 22) RAW conditioning (normalized
  here with --stat; (K, H+1, 22) anchor-first accepted), latents (K, H, 4, num_cams*h, w) stacked in
  camera_order (or a dict per camera, or latents_<cam>), branches / branch_types,
  in_distribution_by_design, contrast_pairs, branch_info[k].role, contacts.hand_object_contacts
  (K, env steps), anchor_latent / anchor_cond, episode_seed, dataset_dir, settings, frame_ids,
  includes_anchor. A true ``cond_normalized`` is refused. Files without in_distribution_by_design /
  roles count every branch as in-distribution (flagged in_dist_known False).

Outputs (``--out_dir``)
  settings.json     argv, eval_key (everything a resume / merge must share), checkpoint fingerprint
                    (size + sha256 of its first and last 64 MB), sha256 of config, stat, this script,
                    replay_libero_wm_traj.py and every branch file used (+ their stored settings), git
                    commit / status, train-overlap and stat checks, versions, GPU
  per_sample.jsonl / per_sample.csv   rollout + tf rows (episode, anchor, horizon, cam, method, metrics)
  progress.jsonl    one line per finished (episode, rollout|tf): chunk times, pred0, vae context
  cf_samples.jsonl  one record per cf sample: branch names / types / roles / in_dist / contrast pairs /
                    contacts, sanity numbers, mask fractions, E[method][metric][cam][horizon] (K x K) and
                    the pairwise distances D[pred|gt][metric][cam][horizon] (K x K), chunk times
  failures.jsonl    samples that raised (logged, skipped; more than ``--max_failures`` in one run aborts)
  preds/            ``--save_preds`` (default 1): predicted latents (fp16) per rollout / tf episode and
                    per cf sample, so new metrics need no new inference
  summary.json      aggregates with CIs, paired differences, headline (+ headline_text), timing,
                    determinism, vae_context, counts, failures, settings
  videos/           --save_videos N: rollout_<ep>.mp4 (GT | pred, front over wrist) and
                    rollout_<ep>_strip.png for the first N episodes; cf/<ep>_a<anchor>.png grid
                    (rows = branches, "[ood]" = OOD probe, "*" = contact; columns = anchor then GT/pred
                    pairs over time) for the first N cf samples
  An out_dir with results is refused unless ``--resume`` (skip finished (episode, mode) units and cf
  samples, append; the eval_key must match) or ``--overwrite``. SIGTERM / Ctrl-C still writes the
  summary of what finished. Exit status: 0 complete, 1 failures or aborted, 3 interrupted.

Workload: per episode 6 rollout + 12 tf + 3 anchors x 8 branches x 2 = 48 cf chunks = 66 chunks;
the 40-episode test set is 2640 chunks (6.5 s each on a lightly loaded H200, 15-21 s on a busy one).

Usage (from the checkout, main venv; MUJOCO is not needed)::

    export PATH=$HOME/.local/bin:$PATH CUDA_VISIBLE_DEVICES=$(python3 scripts/gpu_pick.py 30)
    timeout -k 120 36000 ~/proj/venv/bin/python scripts/eval_wm_sim.py \\
        --config /data/yc/exp/dexjoco_wm_v0/tools/train_cfg_v0.py \\
        --checkpoint /data/yc/exp/dexjoco_wm_v0/ckpt/checkpoint-5000.pt \\
        --data_root /data/yc/exp/dexjoco_wm_v0/data --dataset dexjoco_water_plant_random_test \\
        --stat /data/yc/exp/dexjoco_wm_v0/data/stat.json --episodes all --modes rollout,tf,cf \\
        --branches_dir /data/yc/exp/dexjoco_wm_v0/branches/dexjoco_water_plant_random_test \\
        --out_dir /data/yc/exp/dexjoco_wm_v0/eval/ckpt5000 --save_videos 4
    # killed / timed out: the same command with --resume continues it
    # rebuild the summary (or merge shards): --summarize_only [--merge_from dirA,dirB]
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import importlib.util
import io
import json
import math
import os
import platform
import re
import signal
import socket
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _import_replay():
    """scripts/replay_libero_wm_traj.py is not a package: load it by path (it is not modified)."""
    path = REPO / "scripts" / "replay_libero_wm_traj.py"
    spec = importlib.util.spec_from_file_location("replay_libero_wm_traj", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _import_replay()  # load_full_episode, normalize_actions, build_frame_ids, decode_per_cam, write_video
from openworld.world_models.ctrl_world import CrtlWorld, CtrlWorldDiffusionPipeline  # noqa: E402

SKIP, SKIP_HIS = 1, 4  # deterministic eval layout: future stride 1, history stride 4 (training: skip in {1,2})
FROZEN_MODULES = ("vae.", "image_encoder.", "text_encoder.")  # requires_grad False in CrtlWorld
BUFFER_SUFFIXES = ("position_ids",)  # non-learned buffers; their persistence varies across transformers versions
METHODS = ("model", "copy")
RT_MODES = ("rollout", "tf")
CF_METRICS = ("latent_mse", "pix_mse", "pix_mse_masked", "pix_mse_masked_all")
FNAME_RE = re.compile(r"^(\d{6})_a(\d+)$")  # make_wm_branches.py: <ep>_a<anchor>.pt
RESULT_FILES = ("per_sample.jsonl", "cf_samples.jsonl", "progress.jsonl", "failures.jsonl")


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------


class Interrupted(BaseException):
    """SIGTERM (e.g. from `timeout`): stop evaluating, write the summary of the finished samples.
    A BaseException so that the per-sample ``except Exception`` handlers do not swallow it."""


class NonFinite(RuntimeError):
    """The model produced NaN / inf: the whole sample is excluded (counted in failures)."""


def _on_sigterm(signum, frame):
    raise Interrupted(f"signal {signum}")


def log(msg: str) -> None:
    print(f"[eval_wm_sim {datetime.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def sample_seed(*parts) -> int:
    """Stable 63-bit seed from the parts (independent of PYTHONHASHSEED)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def file_fingerprint(path: str, block: int = 64 << 20) -> dict:
    """Cheap identity of a large file: sha256 of its size + first and last ``block`` bytes (whole file if small)."""
    st = os.stat(path)
    h = hashlib.sha256(str(st.st_size).encode())
    with open(path, "rb") as f:
        h.update(f.read(block))
        if st.st_size > 2 * block:
            f.seek(st.st_size - block)
        h.update(f.read(block if st.st_size > 2 * block else st.st_size))
    return {"sha256_size_head_tail_64MB": h.hexdigest(), "bytes": st.st_size,
            "mtime": datetime.datetime.fromtimestamp(st.st_mtime).isoformat()}


def git_info() -> dict:
    def run(*cmd):
        try:
            return subprocess.check_output(["git", "-C", str(REPO), *cmd], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    status = run("status", "--porcelain")
    lines = status.splitlines() if status else []
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty_tracked": any(not l.startswith("??") for l in lines),
            "status_porcelain": lines[:40]}


def balanced_segments(n: int, max_len: int) -> list[tuple[int, int]]:
    """Split range(n) into ceil(n / max_len) contiguous segments of near-equal length."""
    k = max(1, math.ceil(n / max(1, max_len)))
    edges = np.linspace(0, n, k + 1).round().astype(int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(k) if edges[i + 1] > edges[i]]


def finite(x) -> bool:
    return x is not None and isinstance(x, (int, float, np.floating)) and math.isfinite(float(x))


def psnr_from_mse(mse):
    """PSNR of an MSE on [0,1] images (== data range 255 on uint8)."""
    mse = np.asarray(mse, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10.0 * np.log10(1.0 / np.maximum(mse, 1e-10))


def jround(x, sig: int = 7):
    """Numbers / arrays / nested containers -> JSON-safe values; floats rounded to ``sig`` significant
    digits, NaN / inf -> None. cf records are rounded BEFORE they are aggregated, so a summary rebuilt
    from cf_samples.jsonl equals the one written by the run."""
    if isinstance(x, dict):
        return {str(k): jround(v, sig) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jround(v, sig) for v in x]
    if isinstance(x, np.ndarray):
        return jround(x.tolist(), sig)
    if torch.is_tensor(x):
        return jround(x.detach().cpu().double().numpy(), sig)
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return float(f"{x:.{sig}g}") if math.isfinite(x) else None
    return x


def read_jsonl(path: Path) -> list[tuple[dict, str]]:
    """[(record, raw line)]; a truncated last line (killed run) is dropped."""
    out = []
    if not path.exists():
        return out
    with open(path) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                out.append((json.loads(line), line))
            except json.JSONDecodeError:
                log(f"WARNING {path}: dropping unparseable line {i + 1} (truncated by a kill?)")
    return out


def rewrite_jsonl(path: Path, lines: list[str]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for line in lines:
            f.write(line + "\n")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# config / model
# ---------------------------------------------------------------------------


def repo_path(p: str) -> str:
    """Config paths are relative to the checkout (train_wm runs from there)."""
    return p if os.path.isabs(p) else str(REPO / p)


def load_config(path: str):
    spec = importlib.util.spec_from_file_location("eval_wm_cfg", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "get_args"):
        raise AttributeError(f"{path} must define get_args()")
    cfg = mod.get_args()
    for k in ("svd_model_path", "clip_model_path"):  # relative to the checkout, whatever the cwd
        v = getattr(cfg, k)
        if v and not os.path.isabs(v) and not os.path.exists(v) and (REPO / v).exists():
            setattr(cfg, k, str(REPO / v))
    return cfg


def check_and_load_state_dict(model: torch.nn.Module, sd: dict, allow_unexpected: bool = False) -> dict:
    """Load ``sd`` into ``model`` and raise unless every trained weight is loaded (see module doc)."""
    own = model.state_dict()
    bad_shape = [(k, tuple(v.shape), tuple(own[k].shape)) for k, v in sd.items()
                 if k in own and hasattr(v, "shape") and tuple(v.shape) != tuple(own[k].shape)]
    if bad_shape:
        raise ValueError(f"checkpoint does not fit the model: {len(bad_shape)} tensor(s) differ in shape, e.g. "
                         + ", ".join(f"{k} {a} vs model {b}" for k, a, b in bad_shape[:8])
                         + " (wrong config / action_dim / num_cams?)")
    missing = sorted(k for k in own if k not in sd)
    unexpected = sorted(k for k in sd if k not in own)
    allowed_missing, bad_missing = [], []
    for k in missing:
        prefix = next((p for p in FROZEN_MODULES if k.startswith(p)), None)
        if k.endswith(BUFFER_SUFFIXES) or (prefix and not any(s.startswith(prefix) for s in sd)):
            allowed_missing.append(k)
        else:
            bad_missing.append(k)
    if bad_missing:
        raise RuntimeError(f"checkpoint is missing {len(bad_missing)} trained key(s), e.g. {bad_missing[:8]}: the "
                           "model would be half loaded. (Only position_ids buffers or a whole frozen module "
                           f"{FROZEN_MODULES} may be absent.)")
    bad_unexpected = [k for k in unexpected if not k.endswith(BUFFER_SUFFIXES)]
    if bad_unexpected and not allow_unexpected:
        raise RuntimeError(f"checkpoint has {len(bad_unexpected)} key(s) the model does not have, e.g. "
                           f"{bad_unexpected[:8]} (another architecture or config, e.g. use_weights?). "
                           "Pass --allow_unexpected_keys to ignore them.")
    res = model.load_state_dict(sd, strict=False)
    if sorted(res.missing_keys) != missing:  # paranoia: torch's view must agree with ours
        raise RuntimeError(f"load_state_dict reported other missing keys: {res.missing_keys[:8]}")
    return {"n_keys_checkpoint": len(sd), "n_keys_model": len(own), "allowed_missing": allowed_missing,
            "unexpected": unexpected}


def load_model(cfg, checkpoint: str, device: torch.device, seed: int, allow_unexpected: bool):
    torch.manual_seed(seed)  # the fresh action encoder (and any non-SVD UNet layer) of "init" is reproducible
    model = CrtlWorld(cfg)
    info: dict = {"checkpoint": checkpoint}
    if checkpoint != "init":
        try:
            sd = torch.load(checkpoint, map_location="cpu", mmap=True)
        except (TypeError, RuntimeError):
            sd = torch.load(checkpoint, map_location="cpu")
        if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
            sd = sd["state_dict"]
        if any(k.startswith("module.") for k in sd):
            sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
        info.update(check_and_load_state_dict(model, sd, allow_unexpected))
        del sd
        log(f"loaded {checkpoint}: {info['n_keys_checkpoint']} keys, allowed missing {len(info['allowed_missing'])}, "
            f"unexpected {len(info['unexpected'])}")
    else:
        info["note"] = "untrained: CrtlWorld(cfg) as constructed (UNet from SVD, fresh action encoder), seeded"
        log("using the untrained 'init' model")
    model.to(device).eval()
    model.pipeline.set_progress_bar_config(disable=True)
    return model, info


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


def load_stat(path: str, dataset: str) -> tuple[np.ndarray, np.ndarray, str]:
    if os.path.isdir(path):
        for cand in (os.path.join(path, dataset, "stat.json"), os.path.join(path, "stat.json")):
            if os.path.isfile(cand):
                path = cand
                break
        else:
            raise FileNotFoundError(f"no stat.json under {path}")
    with open(path) as f:
        stat = json.load(f)
    p01 = np.asarray(stat["state_01"], dtype=np.float32)[None, :]
    p99 = np.asarray(stat["state_99"], dtype=np.float32)[None, :]
    return p01, p99, os.path.abspath(path)


def training_stat_check(cfg, p01: np.ndarray, p99: np.ndarray) -> dict:
    """Compare --stat with the stat.json train_wm read (dataset._load_stat's lookup under dataset_meta_info_path)."""
    meta = repo_path(str(cfg.dataset_meta_info_path))
    res: dict = {"meta_root": meta, "files": []}
    for name in [n for n in str(cfg.dataset_names).split("+") if n]:
        for cand in (os.path.join(meta, name, "stat.json"), os.path.join(meta, "stat.json"),
                     os.path.join(meta, "libero", "stat.json")):
            if os.path.isfile(cand):
                with open(cand) as f:
                    st = json.load(f)
                eq = (np.array_equal(np.asarray(st["state_01"], np.float32)[None], p01)
                      and np.array_equal(np.asarray(st["state_99"], np.float32)[None], p99))
                res["files"].append({"dataset": name, "path": os.path.abspath(cand), "equal_to_stat": bool(eq)})
                break
        else:
            res["files"].append({"dataset": name, "path": None, "equal_to_stat": None})
    found = [f for f in res["files"] if f["path"]]
    res["match"] = None if not found else all(f["equal_to_stat"] for f in found)
    return res


def list_episodes(data_root: str, dataset: str, split: str) -> list[tuple[str, str]]:
    splits = ("train", "val") if split == "all" else (split,)
    out = []
    for s in splits:
        d = Path(data_root) / dataset / "annotation" / s
        if d.is_dir():
            out += [(p.stem, s) for p in sorted(d.glob("*.json"))]
    ids = [e for e, _ in out]
    if len(set(ids)) != len(ids):
        raise ValueError(f"episode ids occur in more than one split of {dataset}")
    if not out:
        raise FileNotFoundError(f"no annotations under {Path(data_root) / dataset / 'annotation'} for split {split}")
    return sorted(out)


def select_episodes(all_eps: list[tuple[str, str]], spec: str) -> list[tuple[str, str]]:
    by_id = dict(all_eps)
    spec = spec.strip()
    if spec in ("all", "0", ""):
        return all_eps
    if "," in spec or spec in by_id:
        wanted = [s.strip() for s in spec.split(",") if s.strip()]
        missing = [w for w in wanted if w not in by_id]
        if missing:
            raise ValueError(f"episodes not in the dataset/split: {missing}")
        return [(w, by_id[w]) for w in wanted]
    if spec.isdigit():
        return all_eps[: int(spec)]
    raise ValueError(f"--episodes {spec!r}: give a count, 'all', or a comma list of episode ids")


def training_dataset_dirs(spec: str, cfg, data_root: str) -> list[str]:
    if spec == "none":
        return []
    if spec == "auto":
        root = repo_path(str(cfg.dataset_root_path))
        return [os.path.join(root, n) for n in str(cfg.dataset_names).split("+") if n]
    return [x.strip() if os.path.isabs(x.strip()) else os.path.join(data_root, x.strip())
            for x in spec.split(",") if x.strip()]


def episode_key(label: dict) -> tuple:
    """Identity of a collected episode: the env seed and the env construction kwargs."""
    return (label.get("episode_seed"), json.dumps(label.get("env_kwargs"), sort_keys=True, default=str))


def check_train_overlap(train_dirs: list[str], data_root: str, dataset: str, episodes) -> dict:
    test_dir = os.path.realpath(os.path.join(data_root, dataset))
    test = {}
    for ep, split in episodes:
        with open(Path(data_root) / dataset / "annotation" / split / f"{ep}.json") as f:
            test[ep] = episode_key(json.load(f))
    info: dict = {"train_datasets": [], "overlap": [],
                  "unchecked_no_seed": sorted(ep for ep, k in test.items() if k[0] is None)}
    for d in train_dirs:
        ann = Path(d) / "annotation"
        entry = {"path": d, "found": ann.is_dir(), "n_episodes": 0}
        info["train_datasets"].append(entry)
        if not ann.is_dir():
            continue
        same = os.path.realpath(d) == test_dir
        keys: dict = defaultdict(list)
        for p in sorted(ann.glob("*/*.json")):
            with open(p) as f:
                keys[episode_key(json.load(f))].append(f"{p.parent.name}/{p.stem}")
            entry["n_episodes"] += 1
        for ep, k in test.items():
            if same or (k[0] is not None and k in keys):
                info["overlap"].append({"episode": ep, "train_dataset": d,
                                        "train_episodes": keys.get(k, ["(the evaluated dataset itself)"])})
    info["n_overlap"] = len({o["episode"] for o in info["overlap"]})
    info["found_any"] = any(e["found"] for e in info["train_datasets"])
    return info


class Episode:
    def __init__(self, a, cfg, ep_id: str, split: str, p01: np.ndarray, p99: np.ndarray):
        self.ep_id, self.split = ep_id, split
        latent, state, text, fps = R.load_full_episode(a.data_root, a.dataset, ep_id, cfg, split)
        ann = Path(a.data_root) / a.dataset / cfg.annotation_name / split / f"{ep_id}.json"
        with open(ann) as f:
            self.label = json.load(f)
        n_state = len(self.label["observation.state.cartesian_position"])
        if n_state != latent.shape[0]:
            raise ValueError(f"{ann}: {n_state} states but {latent.shape[0]} latent frames")
        if state.shape[-1] != cfg.action_dim or p01.shape[-1] != cfg.action_dim:
            raise ValueError(f"{ann}: conditioning dim {state.shape[-1]}, stat {p01.shape[-1]}, "
                             f"config action_dim {cfg.action_dim}: they must agree")
        self.latent = latent  # (T, 4, num_cams*h, w) float32, cams stacked along H in camera_names order
        self.state = state.astype(np.float32)  # (T, D) raw
        self.cond = R.normalize_actions(self.state, p01, p99).astype(np.float32)  # (T, D) in [-1, 1]
        self.text, self.fps, self.T = text, fps, int(latent.shape[0])
        self.seed = self.label.get("episode_seed")


# ---------------------------------------------------------------------------
# world-model wrapper
# ---------------------------------------------------------------------------


class WM:
    """One pipeline call per chunk, with per-call seeded noise, timing and an optional determinism check."""

    def __init__(self, model, cfg, device, steps: int, check_determinism: bool, decode_chunk: int):
        self.model, self.cfg, self.device, self.steps = model, cfg, device, steps
        self.pipeline = model.pipeline
        self.nh, self.nf = cfg.num_history, cfg.num_frames
        self.cams = list(cfg.camera_names) if cfg.camera_names else [f"cam{i}" for i in range(cfg.num_cams)]
        self.ph = cfg.height // 8  # latent rows per camera
        self.decode_chunk = decode_chunk
        self.chunk_times: list[float] = []
        self.decode_time = 0.0
        self.check_determinism = check_determinism
        self.determinism: dict | None = None

    @torch.no_grad()
    def _call(self, history, current, action, text, seed):
        cfg = self.cfg
        with torch.random.fork_rng(devices=[self.device.index or 0] if self.device.type == "cuda" else []):
            torch.manual_seed(seed)
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
                action_latent = self.model.action_encoder(
                    action, [text], self.model.tokenizer, self.model.text_encoder, cfg.frame_level_cond)
                _, pred = CtrlWorldDiffusionPipeline.__call__(
                    self.pipeline, image=current, text=action_latent,
                    width=cfg.width, height=int(cfg.num_cams * cfg.height),
                    num_frames=self.nf, history=history,
                    num_inference_steps=self.steps, decode_chunk_size=cfg.decode_chunk_size,
                    max_guidance_scale=cfg.guidance_scale, fps=cfg.fps,
                    motion_bucket_id=cfg.motion_bucket_id, mask=None,
                    output_type="latent", return_dict=False,
                    frame_level_cond=cfg.frame_level_cond, his_cond_zero=cfg.his_cond_zero,
                    flow_map_type=cfg.flow_map_type, flow_map_loss_type=cfg.flow_map_loss_type,
                )
        return pred[0].float().cpu()  # (num_frames, 4, num_cams*h, w)

    def chunk(self, history: torch.Tensor, current: torch.Tensor, action: np.ndarray, text: str, seed: int):
        hist = history.unsqueeze(0).to(self.device)
        cur = current.unsqueeze(0).to(self.device)
        act = torch.as_tensor(action, dtype=torch.float32).unsqueeze(0).to(self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred = self._call(hist, cur, act, text, seed)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.chunk_times.append(time.perf_counter() - t0)
        bad = ~torch.isfinite(pred)
        if bad.any():
            raise NonFinite(f"model prediction has {int(bad.sum())} non-finite values (fp16 overflow?)")
        if self.check_determinism and self.determinism is None:
            again = self._call(hist, cur, act, text, seed)
            other = self._call(hist, cur, act, text, seed + 1)
            self.determinism = {
                "same_seed_max_abs_diff": float((pred - again).abs().max()),
                "same_seed_identical": bool(torch.equal(pred, again)),
                "other_seed_max_abs_diff": float((pred - other).abs().max()),
            }
            log(f"determinism check: same seed max|diff|={self.determinism['same_seed_max_abs_diff']:.3g}, "
                f"other seed max|diff|={self.determinism['other_seed_max_abs_diff']:.3g}")
        return pred

    @torch.no_grad()
    def decode(self, lat_seq: torch.Tensor) -> np.ndarray:
        """(T, 4, num_cams*h, w) -> (num_cams, T, H, W, 3) uint8; each camera decoded separately, balanced chunks."""
        t0 = time.perf_counter()
        T = int(lat_seq.shape[0])
        segs = balanced_segments(T, self.decode_chunk)
        # decode_per_cam splits by args.decode_chunk_size: make it the segment bound, so one VAE call per segment
        shim = SimpleNamespace(num_cams=self.cfg.num_cams, decode_chunk_size=max(e - s for s, e in segs))
        outs = [R.decode_per_cam(lat_seq[s:e], self.pipeline, shim) for s, e in segs]
        full = np.concatenate(outs, 0)  # (T, num_cams*H, W, 3)
        H = full.shape[1] // self.cfg.num_cams
        self.decode_time += time.perf_counter() - t0
        return full.reshape(T, self.cfg.num_cams, H, full.shape[2], 3).transpose(1, 0, 2, 3, 4)

    def cam_latent(self, lat: torch.Tensor, ci: int) -> torch.Tensor:
        return lat[..., ci * self.ph:(ci + 1) * self.ph, :]


def closed_loop(wm: WM, real_latent: torch.Tensor, cond: np.ndarray, anchor: int, n_chunks: int, text: str,
                seed_parts: tuple, overwrite_current: bool = False):
    """Autoregress ``n_chunks`` chunks from ``anchor``. Frames <= anchor come from ``real_latent``; later frames
    are the model's own predictions. ``cond`` (normalized) must cover frames 0..anchor + n_chunks*(nf-1).
    Returns ({frame: latent}, [pred0 latent MSE per chunk])."""
    step = wm.nf - 1
    rolled = {t: real_latent[t] for t in range(min(anchor + 1, real_latent.shape[0]))}
    preds, pred0_mse = {}, []
    if cond.shape[0] < anchor + n_chunks * step + 1:
        raise ValueError(f"conditioning covers {cond.shape[0]} frames, need {anchor + n_chunks * step + 1}")
    for c in range(n_chunks):
        fn = anchor + c * step
        ids = R.build_frame_ids(fn, wm.nh, wm.nf, SKIP, SKIP_HIS)
        clamped = [max(i, 0) for i in ids]  # an anchor < 24 collapses the history onto frame 0, as in replay
        history = torch.stack([rolled[i] for i in clamped[: wm.nh]], 0)
        current = rolled[fn]
        pred = wm.chunk(history, current, cond[clamped], text, sample_seed(*seed_parts, c))
        pred0_mse.append(float(((pred[0] - current) ** 2).mean()))
        for k in range(1, wm.nf):
            rolled[fn + k] = pred[k]
            preds[fn + k] = pred[k]
        if overwrite_current:
            rolled[fn] = pred[0]
    return preds, pred0_mse


# ---------------------------------------------------------------------------
# rollout / tf metrics
# ---------------------------------------------------------------------------


def read_frames(path: str, idx: list[int]) -> np.ndarray:
    """(len(idx), H, W, 3) uint8 from an mp4. decord first: mediapy.read_video passes -vsync, which ffmpeg >= 8
    (the server's ~/.local/bin/ffmpeg) rejects."""
    try:
        from decord import VideoReader, cpu
        vr = VideoReader(path, ctx=cpu(0))
        if max(idx) >= len(vr):
            raise ValueError(f"{path} has {len(vr)} frames, need index {max(idx)}")
        return vr.get_batch(list(idx)).asnumpy()
    except ImportError:
        import mediapy
        return np.asarray(mediapy.read_video(path))[idx]


def _to_float(u8: np.ndarray, device) -> torch.Tensor:
    """(T, H, W, 3) uint8 -> (T, 3, H, W) float in [0, 1] on device."""
    return torch.from_numpy(np.ascontiguousarray(u8)).to(device).permute(0, 3, 1, 2).float() / 255.0


@torch.no_grad()
def frame_metrics(pred_u8: np.ndarray, gt_u8: np.ndarray, device) -> dict[str, np.ndarray]:
    from torchmetrics.functional import structural_similarity_index_measure as ssim_fn
    p, g = _to_float(pred_u8, device), _to_float(gt_u8, device)
    mse = ((p - g) ** 2).mean(dim=(1, 2, 3))
    ssim = ssim_fn(p, g, data_range=1.0, reduction="none")
    mse = mse.double().cpu().numpy()
    return {"pix_mse": mse, "psnr": psnr_from_mse(mse), "ssim": ssim.reshape(-1).double().cpu().numpy()}


def seq_rows(wm: WM, mode: str, ep: Episode, anchor: int, frames: list[int], pred_lat: torch.Tensor,
             gt_lat: torch.Tensor, device) -> tuple[list[dict], dict]:
    """Rows for model and copy vs decoded GT for one predicted sequence (frames > anchor)."""
    copy_lat = ep.latent[anchor].unsqueeze(0).expand(len(frames), -1, -1, -1).contiguous()
    dec = {"gt": wm.decode(gt_lat), "model": wm.decode(pred_lat), "copy": wm.decode(copy_lat)}
    lats = {"model": pred_lat, "copy": copy_lat}
    rows = []
    for method in METHODS:
        per_cam = {}
        for ci, cam in enumerate(wm.cams):
            lm = ((wm.cam_latent(lats[method], ci) - wm.cam_latent(gt_lat, ci)) ** 2).mean(dim=(1, 2, 3)).double().numpy()
            fm = frame_metrics(dec[method][ci], dec["gt"][ci], device)
            per_cam[cam] = {"latent_mse": lm, **fm}
        per_cam["both"] = {m: np.mean([per_cam[c][m] for c in wm.cams], axis=0) for m in per_cam[wm.cams[0]]}
        for cam, ms in per_cam.items():
            for i, t in enumerate(frames):
                rows.append({"mode": mode, "episode": ep.ep_id, "split": ep.split, "anchor": anchor,
                             "horizon": t - anchor, "frame": t, "cam": cam, "method": method,
                             **{m: float(v[i]) for m, v in ms.items()}})
    return rows, dec


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------


class Acc:
    """values[key][episode] -> list; summaries are means over episodes of per-episode means."""

    def __init__(self):
        self.v: dict = defaultdict(lambda: defaultdict(list))
        self.dropped: Counter = Counter()  # non-finite / missing values per mode

    def add(self, key: tuple, episode: str, value) -> None:
        if finite(value):
            self.v[key][episode].append(float(value))
        else:
            self.dropped[key[0]] += 1

    def per_episode(self, key: tuple) -> dict[str, float]:
        return {e: float(np.mean(x)) for e, x in self.v.get(key, {}).items() if x}


def bootstrap(vals: list[float], n_boot: int, rng: np.random.Generator) -> dict | None:
    x = np.asarray([v for v in vals if finite(v)], dtype=np.float64)
    if x.size == 0:
        return None
    out = {"mean": float(x.mean()), "n_episodes": int(x.size)}
    if x.size == 1:
        out["ci95"] = [float(x[0]), float(x[0])]
    else:
        idx = rng.integers(0, x.size, size=(n_boot, x.size))
        means = x[idx].mean(axis=1)
        out["ci95"] = [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
    return out


def put(nested: dict, keys: tuple, value) -> None:
    d = nested
    for k in keys[:-1]:
        d = d.setdefault(str(k), {})
    d[str(keys[-1])] = value


def summarize(acc: Acc, method_pos: int, n_boot: int, seed: int) -> dict:
    """Nested summary; key[0] is the mode. Adds model_minus_copy (paired over episodes) next to each method."""
    rng = np.random.default_rng(seed)
    out: dict = {}
    for key in sorted(acc.v, key=lambda k: tuple(str(x) for x in k)):
        per_ep = acc.per_episode(key)
        put(out, key, bootstrap(list(per_ep.values()), n_boot, rng))
        if key[method_pos] == "model":
            ckey = key[:method_pos] + ("copy",) + key[method_pos + 1:]
            if ckey in acc.v:
                cop = acc.per_episode(ckey)
                diff = [per_ep[e] - cop[e] for e in per_ep if e in cop]
                put(out, key[:method_pos] + ("model_minus_copy",) + key[method_pos + 1:], bootstrap(diff, n_boot, rng))
    return out


def add_rows(acc: Acc, rows: list[dict]) -> None:
    for r in rows:
        for m in ("latent_mse", "pix_mse", "psnr", "ssim"):
            acc.add((r["mode"], r["method"], r["cam"], m, str(r["horizon"])), r["episode"], r[m])
    # overall = per (episode, anchor) mean over horizons, then per-episode mean
    groups = defaultdict(list)
    for r in rows:
        groups[(r["mode"], r["method"], r["cam"], r["episode"], r["anchor"])].append(r)
    for (mode, method, cam, ep, _), rs in groups.items():
        for m in ("latent_mse", "pix_mse", "psnr", "ssim"):
            acc.add((mode, method, cam, m, "overall"), ep, float(np.mean([r[m] for r in rs])))


# ---------------------------------------------------------------------------
# counterfactual branches: reading
# ---------------------------------------------------------------------------


def _np(x):
    if torch.is_tensor(x):
        return x.detach().cpu().float().numpy() if x.is_floating_point() else x.detach().cpu().numpy()
    return np.asarray(x)


def _scalar(x):
    """0-d / 1-element tensor or array, bytes -> plain Python value; None stays None."""
    if torch.is_tensor(x):
        x = x.reshape(-1)[0].item()
    elif isinstance(x, np.ndarray):
        x = x.reshape(-1)[0].item() if x.size else None
    if isinstance(x, bytes):
        x = x.decode()
    return x


def _get(d: dict, names: tuple, required: bool = True, what: str = ""):
    for n in names:
        if n in d and d[n] is not None:
            return d[n]
    if required:
        raise KeyError(f"branch sample has none of {names} ({what}); keys: {sorted(d)}")
    return None


class BranchSample:
    pass


def parse_branch_sample(d: dict, path: Path, cfg, cams: list[str]) -> BranchSample:
    s = BranchSample()
    s.path = str(path)
    ep = _scalar(_get(d, ("episode_id", "episode", "ep_id", "ep"), required=False))
    if ep is None:
        m = re.search(r"(\d{6})", path.stem)
        if not m:
            raise KeyError(f"{path}: no episode_id and none in the file name")
        ep = m.group(1)
    s.episode = f"{int(ep):06d}" if isinstance(ep, (int, np.integer)) else str(ep)
    anchor = _scalar(_get(d, ("anchor", "anchor_frame", "frame_now", "anchor_wm_frame"), required=False))
    if anchor is None:
        m = re.search(r"a(\d+)", path.stem)
        if not m:
            raise KeyError(f"{path}: no anchor and no a<N> in the file name")
        anchor = m.group(1)
    s.anchor = int(anchor)
    for flag in ("cond_normalized", "cond_is_normalized"):
        if flag in d and bool(_scalar(d[flag])):
            raise ValueError(f"{path}: {flag} is true; the branch cond must be raw (eval normalizes with --stat)")
    s.cond = _np(_get(d, ("cond", "conditioning", "cond_raw"), what="raw conditioning")).astype(np.float32)
    if s.cond.ndim != 3 or s.cond.shape[-1] != cfg.action_dim:
        raise ValueError(f"{path}: cond shape {s.cond.shape}, expected (K, H, {cfg.action_dim})")
    lat = _get(d, ("latents", "gt_latents", "latent"), required=False)
    per_cam = []
    if isinstance(lat, dict):
        missing = [c for c in cams if c not in lat]
        if missing:
            raise KeyError(f"{path}: latents has no cameras {missing}; has {sorted(lat)}")
        per_cam = [_np(lat[c]) for c in cams]
    elif lat is not None:
        arr = _np(lat)
        ph = cfg.height // 8
        order = _get(d, ("camera_order", "camera_names"), required=False)
        order = [str(c) for c in (cams if order is None else list(np.asarray(order).reshape(-1)))]
        if sorted(order) != sorted(cams) or len(order) != len(cams):
            raise ValueError(f"{path}: latents stacked for cameras {order}, the model uses {cams}")
        if arr.ndim != 5 or arr.shape[3] != len(cams) * ph:
            raise ValueError(f"{path}: stacked latents shape {arr.shape}, expected (K, H, 4, {len(cams) * ph}, w)")
        blocks = {c: arr[:, :, :, i * ph:(i + 1) * ph] for i, c in enumerate(order)}
        per_cam = [blocks[c] for c in cams]  # re-stacked in the model's camera order
    else:
        for c in cams:
            per_cam.append(_np(_get(d, (f"latents_{c}", f"latent_{c}", f"{c}_latents", f"gt_latents_{c}"),
                                    what=f"GT latents of camera {c}")))
    shapes = {tuple(x.shape) for x in per_cam}
    if len(shapes) != 1:
        raise ValueError(f"{path}: per-camera latent shapes differ: {shapes}")
    s.latents_cam = [torch.as_tensor(x, dtype=torch.float32) for x in per_cam]  # each (K, H', 4, h, w)
    names = _get(d, ("branch_names", "names", "branches"), required=False)
    K = s.cond.shape[0]
    s.names = [str(x) for x in names] if names is not None else [f"branch_{k}" for k in range(K)]
    if len(set(s.names)) != len(s.names):
        raise ValueError(f"{path}: branch names are not unique: {s.names}")
    types = _get(d, ("branch_types", "types", "kinds"), required=False)
    # rand_a / rand_b / rand_7 -> rand; hold, hand_toggle, orig stay
    s.types = [str(x) for x in types] if types is not None else [re.sub(r"_(\d+|[a-z])$", "", n) for n in s.names]
    contacts = _get(d, ("contacts", "hand_object_contacts", "contact", "has_contact"), required=False)
    if isinstance(contacts, dict):  # make_wm_branches.py: {hand_object_contacts: (K, 10H), hand_static_contacts, ...}
        contacts = contacts.get("hand_object_contacts")
    s.contacts_raw = None if contacts is None else _np(contacts).reshape(K, -1)  # (K, steps) or (K, 1)
    s.contacts = None if s.contacts_raw is None else [bool(np.any(s.contacts_raw[k] > 0)) for k in range(K)]
    # in-distribution vs OOD probes and the contrast pairs (make_wm_branches.py K=8 files)
    info = d.get("branch_info")
    s.roles = ([str(b.get("role")) if isinstance(b, dict) and b.get("role") is not None else None for b in info]
               if isinstance(info, (list, tuple)) and len(info) == K else [None] * K)
    ind = d.get("in_distribution_by_design")
    s.in_dist_known = True
    if ind is not None:
        s.in_dist = [bool(x) for x in np.asarray(_np(ind) if torch.is_tensor(ind) else ind).reshape(-1)]
    elif any(r is not None for r in s.roles):
        s.in_dist = [r != "ood_probe" for r in s.roles]
    else:
        s.in_dist, s.in_dist_known = [True] * K, False
    if len(s.in_dist) != K:
        raise ValueError(f"{path}: in_distribution_by_design has {len(s.in_dist)} entries for K={K}")
    s.contrast_pairs = {}
    cp = d.get("contrast_pairs")
    for g, pairs in (dict(cp).items() if isinstance(cp, dict) else []):
        lst = []
        for pr in pairs:
            x, y = (str(v) for v in pr)
            if x not in s.names or y not in s.names:
                raise ValueError(f"{path}: contrast pair {g} ({x}, {y}) names a branch not in {s.names}")
            lst.append([x, y])
        if lst:
            s.contrast_pairs[str(g)] = lst
    s.includes_anchor = _scalar(d.get("includes_anchor"))
    # frame ids of the cond rows; NOT the uint8 "frames" make_wm_branches.py stores with --save_frames
    s.frames = _get(d, ("frame_ids", "wm_frames"), required=False)
    s.anchor_latent = d.get("anchor_latent")
    s.anchor_cond = d.get("anchor_cond")
    s.episode_seed = _scalar(d.get("episode_seed"))
    s.dataset_dir = d.get("dataset_dir")
    st = d.get("settings")
    s.settings = {k: v for k, v in st.items() if k != "provenance"} if isinstance(st, dict) else None
    s.script_md5 = (st.get("provenance") or {}).get("script_md5") if isinstance(st, dict) else None
    if not (len(s.names) == len(s.types) == K == s.latents_cam[0].shape[0]) or (s.contacts and len(s.contacts) != K):
        raise ValueError(f"{path}: inconsistent branch counts (cond {K}, latents {s.latents_cam[0].shape[0]}, "
                         f"names {len(s.names)}, types {len(s.types)})")
    return s


def load_branches(branches_dir: str, cfg, cams: list[str], wanted_eps: set, anchors: set) -> list[BranchSample]:
    """Every branch sample under ``branches_dir`` for the wanted episodes (and anchors). Files named
    <ep>_a<anchor> of other episodes are not loaded (the files are ~30 MB with --save_frames)."""
    files = sorted(p for p in Path(branches_dir).rglob("*") if p.is_file() and p.suffix in (".pt", ".pth", ".npz"))
    by_name = defaultdict(list)
    for p in files:
        m = FNAME_RE.match(p.stem)
        if m:
            by_name[(p.parent.name, m.group(1), int(m.group(2)))].append(str(p))
    dups = {k: v for k, v in by_name.items() if len(v) > 1}
    if dups:
        k, v = next(iter(dups.items()))
        raise SystemExit(f"--branches_dir {branches_dir} holds {len(dups)} duplicated (dataset, episode, anchor) "
                         f"samples, e.g. {k}: {v}. Pass the <out_dir>/<dataset> folder of ONE make_wm_branches run.")
    out = []
    for p in files:
        m = FNAME_RE.match(p.stem)
        if m and (m.group(1) not in wanted_eps or (anchors and int(m.group(2)) not in anchors)):
            continue
        data = p.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if p.suffix == ".npz":
            z = np.load(io.BytesIO(data), allow_pickle=True)
            obj = {k: z[k] for k in z.files}
            for k, v in list(obj.items()):  # 0-d object arrays (dicts / strings saved by np.savez)
                if isinstance(v, np.ndarray) and v.dtype == object and v.ndim == 0:
                    obj[k] = v.item()
        else:
            obj = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)  # our own files
        del data
        items = obj if isinstance(obj, list) else obj["samples"] if isinstance(obj, dict) and "samples" in obj else [obj]
        for it in items:
            s = parse_branch_sample(it, p, cfg, cams)
            s.sha256, s.nbytes = sha, p.stat().st_size
            out.append(s)
        del obj, items
    return out


def align_branch(s: BranchSample, ep: Episode, H_max: int, nf: int, tol: float) -> None:
    """Drop the anchor frame from cond/latents if present, truncate the scored horizon to H_max; sets s.H,
    s.cond_f, s.gt (K,H,...) and s.cond_run (the conditioning of all n_chunks*(nf-1) run frames, from the file
    as far as it reaches). Raises on a branch file that does not start from this episode's anchor state."""
    if s.episode_seed is not None and ep.seed is not None and int(s.episode_seed) != int(ep.seed):
        raise ValueError(f"{s.path}: episode_seed {s.episode_seed} but {ep.ep_id} of the dataset has seed {ep.seed} "
                         "(branches of another dataset?)")
    cond, lats = s.cond, s.latents_cam
    Hc, Hl = cond.shape[1], lats[0].shape[1]
    anchor_state = ep.state[s.anchor]
    drop_c = drop_l = False
    if s.includes_anchor is not None:
        drop_c = drop_l = bool(s.includes_anchor)
    elif s.frames is not None:
        fr = [int(x) for x in np.asarray(_np(s.frames)).reshape(-1)]
        if len(fr) != Hc or fr[1:] != list(range(fr[0] + 1, fr[0] + Hc)) or fr[0] not in (s.anchor, s.anchor + 1):
            raise ValueError(f"{s.path}: frame_ids {fr} do not describe consecutive frames from anchor {s.anchor}")
        drop_c = fr[0] == s.anchor
        drop_l = drop_c if Hl == Hc else Hl == Hc + 1
    elif Hc == Hl + 1:
        drop_c = True
    elif Hl == Hc + 1:
        drop_l = True
    elif np.allclose(cond[:, 0], anchor_state[None], atol=1e-5):
        drop_c = drop_l = True
    # sanity: the branch's own anchor vs the dataset (0 for a bit-exact replay + same encoder)
    a_lat = None
    if drop_l:
        a_lat = torch.cat([x[:, 0] for x in lats], dim=-2)  # (K, 4, num_cams*h, w)
    elif s.anchor_latent is not None:
        a_lat = torch.as_tensor(_np(s.anchor_latent), dtype=torch.float32).unsqueeze(0)
    s.anchor_latent_mse = None if a_lat is None else float(((a_lat - ep.latent[s.anchor].unsqueeze(0)) ** 2).mean())
    a_cond = cond[:, 0] if drop_c else (None if s.anchor_cond is None else _np(s.anchor_cond).reshape(1, -1))
    s.anchor_cond_max_abs = None if a_cond is None else float(np.abs(a_cond - anchor_state[None]).max())
    if s.anchor_cond_max_abs is not None and s.anchor_cond_max_abs > tol:
        raise ValueError(f"{s.path}: the branch anchor conditioning differs from {ep.ep_id} frame {s.anchor} by "
                         f"{s.anchor_cond_max_abs:.3g} > --branch_tol {tol}")
    if s.anchor_latent_mse is not None and s.anchor_latent_mse > tol:
        raise ValueError(f"{s.path}: the branch anchor latent differs from {ep.ep_id} frame {s.anchor} (MSE "
                         f"{s.anchor_latent_mse:.3g} > --branch_tol {tol})")
    if drop_c:
        cond = cond[:, 1:]
    lats = [x[:, 1:] if drop_l else x for x in lats]
    H = min(cond.shape[1], lats[0].shape[1], H_max)
    if s.contacts_raw is not None and s.contacts_raw.shape[1] > 1 and H < cond.shape[1]:
        n = s.contacts_raw.shape[1] * H // cond.shape[1]  # per-env-step contacts: keep the evaluated window
        s.contacts = [bool(np.any(s.contacts_raw[k, :n] > 0)) for k in range(s.contacts_raw.shape[0])]
    if cond.shape[1] != lats[0].shape[1]:
        log(f"WARNING {s.path}: cond has {cond.shape[1]} future frames, latents {lats[0].shape[1]}; using {H}")
    if H < 1:
        raise ValueError(f"{s.path}: no future frames")
    s.H = H
    s.n_chunks = math.ceil(H / (nf - 1))
    n_run = s.n_chunks * (nf - 1)
    s.cond_f = cond[:, :H]
    s.gt = torch.cat([x[:, :H] for x in lats], dim=-2).float()  # (K, H, 4, num_cams*h, w)
    # the last chunk may run past H (H not a multiple of nf-1): use the file's real conditioning there, and
    # hold the last state only where the file itself ends
    s.cond_padded = max(0, n_run - cond.shape[1])
    s.cond_run = cond[:, :n_run]
    if s.cond_padded:
        s.cond_run = np.concatenate([s.cond_run, np.repeat(cond[:, -1:], s.cond_padded, axis=1)], axis=1)
    s.orig_vs_dataset_latent_mse = None  # the orig branch replays the episode: its GT should be the dataset's
    if "orig" in s.names:
        k = s.names.index("orig")
        s.orig_vs_dataset_latent_mse = [float(((s.gt[k, h] - ep.latent[s.anchor + 1 + h]) ** 2).mean())
                                        for h in range(H) if s.anchor + 1 + h < ep.T]


# ---------------------------------------------------------------------------
# counterfactual branches: metrics
# ---------------------------------------------------------------------------


@torch.no_grad()
def sq_matrix(P: torch.Tensor, G: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """P (Kp, H, ...), G (Kg, H, ...) -> squared-error sums (Kp, Kg, H) (masked over the last 2 dims + channel)."""
    out = torch.zeros(P.shape[0], G.shape[0], P.shape[1], dtype=torch.float64, device=P.device)
    for k in range(P.shape[0]):
        d = (P[k].unsqueeze(0) - G) ** 2  # (Kg, H, ...)
        if mask is None:
            out[k] = d.flatten(2).sum(-1).double()
        else:  # pixels (Kg, H, 3, h, w), mask (H, h, w)
            out[k] = (d.sum(2) * mask.unsqueeze(0)).flatten(2).sum(-1).double()
    return out


def cf_metrics(wm: WM, s: BranchSample, ep: Episode, pred: torch.Tensor, dec_pred, dec_gt, dec_copy,
               mask_thr: float, device) -> dict:
    """pred (K,H,C,Htot,W) latents; dec_* (K, cams, H, h, w, 3) / copy (cams, H, h, w, 3). Returns the
    per-sample record (rounded, JSON-ready): error matrices E and pairwise distances D (see module doc)."""
    K, H = pred.shape[:2]
    I = [k for k in range(K) if s.in_dist[k]] or list(range(K))
    copy_lat = ep.latent[s.anchor].unsqueeze(0).expand(H, -1, -1, -1).unsqueeze(0)  # (1, H, ...)
    sq = {m: {metric: {} for metric in CF_METRICS} for m in METHODS}  # [method][metric][cam] = (S (K,K,H), N (H,))
    pair = {kind: {metric: {} for metric in CF_METRICS} for kind in ("pred", "gt")}
    mask_frac = {"in_dist": {}, "all": {}}
    for ci, cam in enumerate(wm.cams):
        P_l = wm.cam_latent(pred, ci).to(device)
        G_l = wm.cam_latent(s.gt, ci).to(device)
        C_l = wm.cam_latent(copy_lat, ci).to(device)
        cnt_lat = torch.full((H,), float(np.prod(P_l.shape[2:])), dtype=torch.float64, device=device)
        P = torch.stack([_to_float(dec_pred[k][ci], device) for k in range(K)])  # (K, H, 3, h, w)
        G = torch.stack([_to_float(dec_gt[k][ci], device) for k in range(K)])
        C = _to_float(dec_copy[ci], device).unsqueeze(0)  # (1, H, 3, h, w); decoded anchor frame per h
        moved = (G - C).abs().amax(dim=2) > mask_thr  # (K, H, h, w)
        masks = {"pix_mse_masked": moved[I].any(dim=0).double(), "pix_mse_masked_all": moved.any(dim=0).double()}
        mask_frac["in_dist"][cam] = masks["pix_mse_masked"].flatten(1).mean(-1).cpu().tolist()
        mask_frac["all"][cam] = masks["pix_mse_masked_all"].flatten(1).mean(-1).cpu().tolist()
        cnt_pix = torch.full((H,), float(np.prod(P.shape[2:])), dtype=torch.float64, device=device)
        for m, (XL, XP) in (("model", (P_l, P)), ("copy", (C_l, C))):
            sq[m]["latent_mse"][cam] = (sq_matrix(XL, G_l, None), cnt_lat)
            sq[m]["pix_mse"][cam] = (sq_matrix(XP, G, None), cnt_pix)
            for name, mk in masks.items():
                sq[m][name][cam] = (sq_matrix(XP, G, mk), mk.flatten(1).sum(-1) * 3)
        for kind, (XL, XP) in (("pred", (P_l, P)), ("gt", (G_l, G))):
            pair[kind]["latent_mse"][cam] = (sq_matrix(XL, XL, None), cnt_lat)
            pair[kind]["pix_mse"][cam] = (sq_matrix(XP, XP, None), cnt_pix)
            for name, mk in masks.items():
                pair[kind][name][cam] = (sq_matrix(XP, XP, mk), mk.flatten(1).sum(-1) * 3)

    def cells(entry_by_cam):
        """-> {cam: {horizon: E}}: per camera MSE per frame and pooled over the horizon ('all');
        cam 'both' = mean of the cameras' E (as rollout/tf average the cameras)."""
        res = {}
        for cam, (S, N) in entry_by_cam.items():
            S, N = S.cpu().numpy(), N.cpu().numpy()
            r = {str(h + 1): (S[..., h] / N[h] if N[h] > 0 else np.full(S.shape[:2], np.nan)) for h in range(H)}
            r["all"] = S.sum(-1) / N.sum() if N.sum() > 0 else np.full(S.shape[:2], np.nan)
            res[cam] = r
        res["both"] = {h: np.mean([res[c][h] for c in wm.cams], axis=0) for h in res[wm.cams[0]]}
        return res

    E = {m: {metric: cells(sq[m][metric]) for metric in CF_METRICS} for m in METHODS}
    for metric in CF_METRICS:  # copy rows are identical: broadcast (1, K) -> (K, K)
        for cam in E["copy"][metric]:
            for h in E["copy"][metric][cam]:
                E["copy"][metric][cam][h] = np.repeat(E["copy"][metric][cam][h], K, axis=0)
    D = {kind: {metric: cells(pair[kind][metric]) for metric in CF_METRICS} for kind in pair}
    return jround({
        "episode": ep.ep_id, "anchor": s.anchor, "K": K, "H": H, "file": s.path, "file_sha256": s.sha256,
        "branch_names": s.names, "branch_types": s.types, "roles": s.roles, "in_dist": s.in_dist,
        "in_dist_known": s.in_dist_known, "contrast_pairs": s.contrast_pairs, "contacts": s.contacts,
        "anchor_cond_max_abs": s.anchor_cond_max_abs, "branch_anchor_latent_mse": s.anchor_latent_mse,
        "orig_vs_dataset_latent_mse": s.orig_vs_dataset_latent_mse, "cond_padded_frames": s.cond_padded,
        "mask_frac": mask_frac, "E": E, "D": D})


def _row_stats(Em: np.ndarray, k: int, cols: list[int], pix: bool, metric: str) -> dict | None:
    """Row k of E restricted to columns ``cols`` (which contain k), plus the column (action-ablated) view."""
    others = [j for j in cols if j != k]
    if not others:
        return None
    row, col = Em[k], Em[others, k]
    if not (np.isfinite(row[[k] + others]).all() and np.isfinite(col).all()):
        return None
    o = row[others]
    st = {"matched": row[k], "mismatched": o.mean(), "gap": o.mean() - row[k],
          "retrieval_acc": float(row[k] < o.min()),
          "col_mismatched": col.mean(), "col_gap": col.mean() - row[k], "col_retrieval_acc": float(row[k] < col.min())}
    if pix:
        pm = "psnr" + metric[len("pix_mse"):]
        st[pm + "_matched"] = float(psnr_from_mse(row[k]))
        st[pm + "_mismatched"] = float(psnr_from_mse(o).mean())
    return st


def _pair_stats(Em: np.ndarray, Dp: np.ndarray | None, Dg: np.ndarray, x: int, y: int) -> dict | None:
    exx, eyy, exy, eyx, dg = Em[x, x], Em[y, y], Em[x, y], Em[y, x], Dg[x, y]
    if not np.isfinite([exx, eyy, exy, eyx, dg]).all():
        return None
    dp = 0.0 if Dp is None else Dp[x, y]  # Dp None: copy (its predictions do not depend on the branch)
    matched, swapped = (exx + eyy) / 2, (exy + eyx) / 2
    return {"afc_acc": float(exx + eyy < exy + eyx), "two_way_acc": (float(exx < exy) + float(eyy < eyx)) / 2,
            "matched": matched, "swapped": swapped, "gap": swapped - matched,
            "gap_norm": (swapped - matched) / dg if dg > 0 else None,
            "response_ratio": dp / dg if dg > 0 and finite(dp) else None}


def _block_ratio(Dp: np.ndarray, Dg: np.ndarray, idx: list[int]) -> float | None:
    if len(idx) < 2:
        return None
    a, b = np.triu_indices(len(idx), 1)
    ii, jj = np.asarray(idx)[a], np.asarray(idx)[b]
    num, den = np.nanmean(Dp[ii, jj]), np.nanmean(Dg[ii, jj])
    return float(num / den) if finite(num) and finite(den) and den > 0 else None


def pair_group_in_dist(rec: dict, group: str) -> bool:
    ind = dict(zip(rec["branch_names"], rec.get("in_dist") or [True] * rec["K"]))
    return all(ind[x] and ind[y] for x, y in rec["contrast_pairs"][group])


def add_cf(acc: Acc, rec: dict) -> None:
    """All cf statistics of one sample record (a pure function of the record, so --summarize_only reproduces it)."""
    K, ep, names, types = rec["K"], rec["episode"], rec["branch_names"], rec["branch_types"]
    in_dist = rec.get("in_dist") or [True] * K
    I = [k for k in range(K) if in_dist[k]]
    O = [k for k in range(K) if not in_dist[k]]
    contacts = rec.get("contacts")
    pairs = {g: [(names.index(x), names.index(y), f"{x}|{y}") for x, y in prs]
             for g, prs in (rec.get("contrast_pairs") or {}).items()}
    blocks = {"in_dist": (I, I), "all": (list(range(K)), list(range(K))), "ood_probe": (O, list(range(K)))}
    if len(I) > 1:
        acc.add(("cf", "in_dist", "chance", "-", "-", "retrieval_acc", "all"), ep, 1.0 / len(I))
    acc.add(("cf", "all", "chance", "-", "-", "retrieval_acc", "all"), ep, 1.0 / K)
    if O:
        acc.add(("cf", "ood_probe", "chance", "-", "-", "retrieval_acc", "all"), ep, 1.0 / K)
    for method, by_metric in rec["E"].items():
        for metric, by_cam in by_metric.items():
            pix = metric.startswith("pix")
            for cam, by_h in by_cam.items():
                for h, Elist in by_h.items():
                    Em = np.asarray(Elist, dtype=np.float64)
                    Dg = np.asarray(rec["D"]["gt"][metric][cam][h], dtype=np.float64)
                    Dp = np.asarray(rec["D"]["pred"][metric][cam][h], dtype=np.float64) if method == "model" else None
                    for block, (rows, cols) in blocks.items():
                        for k in rows:
                            st = _row_stats(Em, k, cols, pix, metric)
                            if st is None:
                                acc.dropped["cf"] += 1
                                continue
                            subs = [block]
                            if h == "all":  # breakdowns: whole horizon only
                                subs.append(f"{block}/type:{types[k]}")
                                if contacts is not None and block != "all":
                                    subs.append(f"{block}/contact:{'yes' if contacts[k] else 'no'}")
                            for sub in subs:
                                for name, v in st.items():
                                    acc.add(("cf", sub, method, metric, cam, name, h), ep, v)
                    for block, idx in (("in_dist", I), ("all", list(range(K))), ("ood_probe", O)):
                        if len(idx) < 2:
                            continue
                        r = _block_ratio(Dp, Dg, idx) if Dp is not None else (0.0 if _block_ratio(Dg, Dg, idx) else None)
                        acc.add(("cf", block, method, metric, cam, "response_ratio", h), ep, r)
                    for g, prs in pairs.items():
                        vals = defaultdict(list)
                        for x, y, label in prs:
                            st = _pair_stats(Em, Dp, Dg, x, y)
                            if st is None:
                                acc.dropped["cf"] += 1
                                continue
                            for name, v in st.items():
                                vals[name].append(v)
                                if h == "all":
                                    acc.add(("cf", f"pair:{g}:{label}", method, metric, cam, name, h), ep, v)
                        for name, vs in vals.items():  # one value per sample: the mean over the group's pairs
                            vs = [v for v in vs if finite(v)]
                            acc.add(("cf", f"pair:{g}", method, metric, cam, name, h), ep,
                                    float(np.mean(vs)) if vs else None)


# ---------------------------------------------------------------------------
# visualisation
# ---------------------------------------------------------------------------


def _label(img: np.ndarray, text: str) -> np.ndarray:
    from PIL import Image, ImageDraw
    im = Image.fromarray(np.ascontiguousarray(img))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 6 * len(text) + 4, 12], fill=(0, 0, 0))
    d.text((2, 1), text, fill=(255, 255, 255))
    return np.asarray(im)


def _tile(img: np.ndarray, size: int) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.fromarray(np.ascontiguousarray(img)).resize((size, size), Image.BILINEAR))


def _save_png(path: Path, img: np.ndarray) -> None:
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path)


def save_rollout_media(out: Path, ep: Episode, dec: dict, frames: list[int], anchor: int, fps: int, cams) -> None:
    gt, pr = dec["gt"], dec["model"]  # (cams, T, H, W, 3)
    sep = np.full((gt.shape[2], 4, 3), 255, np.uint8)
    video = []
    for i, t in enumerate(frames):
        rows = [np.concatenate([_label(gt[c, i], f"GT {cams[c]} t={t}"), sep, _label(pr[c, i], f"pred h={t - anchor}")], 1)
                for c in range(gt.shape[0])]
        video.append(np.concatenate(rows, 0))
    try:
        R.write_video(np.stack(video), out / f"rollout_{ep.ep_id}.mp4", fps)
    except Exception as e:  # ffmpeg missing etc.: keep the PNG strip
        log(f"WARNING video not written ({e}); is ~/.local/bin (ffmpeg) on PATH?")
    hs = [h for h in (1, 2, 4, 8, 12, 16, 20, 24) if h <= len(frames)]
    rows = []
    for c in range(gt.shape[0]):
        for name, arr in (("GT", gt), ("pred", pr)):
            rows.append(np.concatenate([_label(_tile(arr[c, h - 1], 160), f"{name} {cams[c]} h{h}") for h in hs], 1))
    _save_png(out / f"rollout_{ep.ep_id}_strip.png", np.concatenate(rows, 0))


def save_cf_grid(path: Path, s: BranchSample, dec_pred, dec_gt, dec_copy, cams, tile: int = 128) -> None:
    blocks = []
    for c in range(len(cams)):
        for k in range(len(s.names)):
            name = (s.names[k] + ("*" if s.contacts and s.contacts[k] else "")  # * = hand-object contact
                    + ("" if s.in_dist[k] else " [ood]"))
            row = [_label(_tile(dec_copy[c][0], tile), f"{cams[c][:2]} {name}"[:21])]
            for h in range(dec_gt[k].shape[1]):
                row.append(_label(_tile(dec_gt[k][c][h], tile), f"GT {h + 1}"))
                row.append(_label(_tile(dec_pred[k][c][h], tile), f"P {h + 1}"))
            blocks.append(np.concatenate(row, 1))
        blocks.append(np.full((6, blocks[-1].shape[1], 3), 255, np.uint8))
    _save_png(path, np.concatenate(blocks, 0))


# ---------------------------------------------------------------------------
# results state (shared by a run, --resume and --summarize_only)
# ---------------------------------------------------------------------------


class Results:
    def __init__(self):
        self.acc = Acc()
        self.rows: list[dict] = []
        self.progress: list[dict] = []
        self.cf_meta: list[dict] = []
        self.done_rt: set = set()  # (episode, mode)
        self.done_cf: set = set()  # (episode, anchor)
        self.failures: list[dict] = []  # every failure record read or produced

    def add_rt(self, prog: dict, rows: list[dict]) -> None:
        self.done_rt.add((prog["episode"], prog["mode"]))
        self.progress.append(prog)
        self.rows += rows
        add_rows(self.acc, rows)

    def add_cf(self, rec: dict) -> None:
        self.done_cf.add((rec["episode"], int(rec["anchor"])))
        add_cf(self.acc, rec)
        self.cf_meta.append({k: rec.get(k) for k in ("episode", "anchor", "K", "H", "chunk_s", "pred0", "in_dist",
                                                      "contrast_pairs", "branch_names", "anchor_cond_max_abs",
                                                      "branch_anchor_latent_mse", "orig_vs_dataset_latent_mse")})

    def unresolved_failures(self) -> list[dict]:
        out = []
        for f in self.failures:
            ep, kind = f.get("episode"), f.get("kind")
            if kind in RT_MODES and (ep, kind) in self.done_rt:
                continue
            if kind == "cf" and (ep, f.get("anchor")) in self.done_cf:
                continue
            if kind == "episode" and any(e == ep for e, _ in self.done_rt | self.done_cf):
                continue
            out.append(f)
        return out


def load_results(dirs: list[Path], res: Results, rewrite: bool) -> None:
    """Read finished units from result dirs (first dir wins on duplicates). ``rewrite`` (resume, one dir): rewrite
    the files with only the finished, parseable content, so a run killed mid-write appends cleanly."""
    for d in dirs:
        prog_lines, keep_prog = [], []
        seen = set()
        for prog, line in read_jsonl(d / "progress.jsonl"):
            key = (prog["episode"], prog["mode"])
            if key in seen or key in res.done_rt:
                continue
            seen.add(key)
            prog_lines.append(prog)
            keep_prog.append(line)
        rows_by = defaultdict(list)
        keep_rows = []
        for r, line in read_jsonl(d / "per_sample.jsonl"):
            if (r["episode"], r["mode"]) in seen:
                rows_by[(r["episode"], r["mode"])].append(r)
                keep_rows.append(line)
        for prog in prog_lines:
            res.add_rt(prog, rows_by[(prog["episode"], prog["mode"])])
        keep_cf = []
        path = d / "cf_samples.jsonl"
        if path.exists():
            with open(path) as f:
                for i, line in enumerate(f):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        log(f"WARNING {path}: dropping unparseable line {i + 1} (truncated by a kill?)")
                        continue
                    if (rec["episode"], int(rec["anchor"])) in res.done_cf:
                        continue
                    res.add_cf(rec)
                    keep_cf.append(line)
        fails = read_jsonl(d / "failures.jsonl")
        res.failures += [f for f, _ in fails]
        if rewrite:
            rewrite_jsonl(d / "progress.jsonl", keep_prog)
            rewrite_jsonl(d / "per_sample.jsonl", keep_rows)
            rewrite_jsonl(d / "cf_samples.jsonl", keep_cf)
        log(f"loaded {len(prog_lines)} finished rollout/tf units and {len(keep_cf)} cf samples from {d}")


def build_summary(res: Results, settings: dict, n_boot: int, seed: int, session: dict | None,
                  interrupted: str | None, aborted: str | None) -> dict:
    acc_rt, acc_cf = Acc(), Acc()
    for key, v in res.acc.v.items():
        (acc_cf if key[0] == "cf" else acc_rt).v[key] = v
    summary: dict = {}
    summary.update(summarize(acc_rt, method_pos=1, n_boot=n_boot, seed=seed))
    if acc_cf.v:
        summary.update(summarize(acc_cf, method_pos=2, n_boot=n_boot, seed=seed))
    cams = list(settings["cfg"]["camera_names"]) + ["both"]

    def g(*keys):
        d = summary
        for k in keys:
            if not isinstance(d, dict) or str(k) not in d:
                return None
            d = d[str(k)]
        return d

    def fmt(d) -> str:
        return "n/a" if not d else f"{d['mean']:.4g} [{d['ci95'][0]:.4g}, {d['ci95'][1]:.4g}] (n={d['n_episodes']})"

    headline: dict = {}
    text: list[str] = []
    for mode in RT_MODES:
        if mode in summary:
            headline[mode] = {cam: {f"{m}_{metric}": g(mode, m, cam, metric, "overall")
                                    for m in ("model", "copy", "model_minus_copy")
                                    for metric in ("psnr", "ssim", "latent_mse")} for cam in cams}
            for cam in cams:
                text.append(f"{mode} {cam}: PSNR model {fmt(g(mode, 'model', cam, 'psnr', 'overall'))} | copy "
                            f"{fmt(g(mode, 'copy', cam, 'psnr', 'overall'))}; SSIM model "
                            f"{fmt(g(mode, 'model', cam, 'ssim', 'overall'))} | copy {fmt(g(mode, 'copy', cam, 'ssim', 'overall'))}")
    if "cf" in summary:
        groups = sorted({gname for m in res.cf_meta for gname in (m.get("contrast_pairs") or {})})
        g_in = {gname: all(pair_group_in_dist(m, gname) for m in res.cf_meta if gname in (m.get("contrast_pairs") or {}))
                for gname in groups}
        row_stats = [("retrieval_acc", "pix_mse_masked"), ("retrieval_acc", "latent_mse"),
                     ("col_retrieval_acc", "pix_mse_masked"), ("col_retrieval_acc", "latent_mse"),
                     ("gap", "pix_mse_masked"), ("col_gap", "pix_mse_masked"), ("matched", "pix_mse_masked"),
                     ("response_ratio", "pix_mse_masked"), ("response_ratio", "latent_mse")]
        short = {"pix_mse_masked": "pix_masked", "pix_mse_masked_all": "pix_masked_all", "latent_mse": "latent"}
        hc: dict = {"chance": {"in_dist_retrieval": g("cf", "in_dist", "chance", "-", "-", "retrieval_acc", "all"),
                               "all_retrieval": g("cf", "all", "chance", "-", "-", "retrieval_acc", "all"),
                               "pair_afc": 0.5,
                               "note": "ties fail: a branch-blind predictor (copy) scores 0 on afc / col_retrieval"},
                    "in_dist": {}, "pairs": {}, "ood_probe": {}}
        for cam in cams:
            hc["in_dist"][cam] = {m: {f"{st}_{short[metric]}": g("cf", "in_dist", m, metric, cam, st, "all")
                                      for st, metric in row_stats}
                                  for m in ("model", "copy", "model_minus_copy")}
            hc["ood_probe"][cam] = {m: {f"{st}_{short[metric]}": g("cf", "ood_probe", m, metric, cam, st, "all")
                                        for st, metric in (("retrieval_acc", "pix_mse_masked_all"),
                                                           ("retrieval_acc", "latent_mse"),
                                                           ("matched", "pix_mse_masked_all"))}
                                    for m in ("model", "copy")}
        for gname in groups:
            pm = "pix_mse_masked" if g_in[gname] else "pix_mse_masked_all"
            hc["pairs"][gname] = {"in_distribution": g_in[gname]}
            for cam in cams:
                hc["pairs"][gname][cam] = {
                    m: {f"{st}_{short[metric]}": g("cf", f"pair:{gname}", m, metric, cam, st, "all")
                        for st in ("afc_acc", "two_way_acc", "gap_norm", "response_ratio")
                        for metric in (pm, "latent_mse")}
                    for m in ("model", "copy")}
        headline["cf"] = hc
        ch = g("cf", "in_dist", "chance", "-", "-", "retrieval_acc", "all")
        for cam in cams:
            text.append(f"cf in_dist {cam} (masked px): retrieval model "
                        f"{fmt(g('cf', 'in_dist', 'model', 'pix_mse_masked', cam, 'retrieval_acc', 'all'))} | copy "
                        f"{fmt(g('cf', 'in_dist', 'copy', 'pix_mse_masked', cam, 'retrieval_acc', 'all'))} "
                        f"(chance {ch['mean'] if ch else 'n/a'}); col_retrieval model "
                        f"{fmt(g('cf', 'in_dist', 'model', 'pix_mse_masked', cam, 'col_retrieval_acc', 'all'))}; "
                        f"response ratio {fmt(g('cf', 'in_dist', 'model', 'pix_mse_masked', cam, 'response_ratio', 'all'))}")
        for gname in groups:
            pm = "pix_mse_masked" if g_in[gname] else "pix_mse_masked_all"
            for cam in cams:
                text.append(f"cf pair {gname} {cam} ({pm}): 2-AFC model "
                            f"{fmt(g('cf', f'pair:{gname}', 'model', pm, cam, 'afc_acc', 'all'))} (chance 0.5); gap_norm "
                            f"{fmt(g('cf', f'pair:{gname}', 'model', pm, cam, 'gap_norm', 'all'))}; response ratio "
                            f"{fmt(g('cf', f'pair:{gname}', 'model', pm, cam, 'response_ratio', 'all'))}")
    summary["headline"] = headline
    summary["headline_text"] = text

    cts = [t for p in res.progress for t in (p.get("chunk_s") or [])] + \
          [t for m in res.cf_meta for t in (m.get("chunk_s") or [])]
    ct = np.asarray(cts, dtype=np.float64)
    summary["timing"] = {
        "chunks": int(ct.size),
        "num_inference_steps": settings["eval_key"]["num_inference_steps"],
        "s_per_chunk_mean": float(ct.mean()) if ct.size else None,
        "s_per_chunk_median": float(np.median(ct)) if ct.size else None,
        "s_per_chunk_min": float(ct.min()) if ct.size else None,
        "s_per_chunk_max": float(ct.max()) if ct.size else None,
        "inference_s_total": float(ct.sum()),
        "note": "over every finished unit of every session (resumes included); the determinism re-runs of the "
                "first chunk are not timed",
        "this_session": session,
    }
    pred0 = defaultdict(list)
    for p in res.progress:
        pred0[p["mode"]] += p.get("pred0") or []
    for m in res.cf_meta:
        pred0["cf"] += m.get("pred0") or []
    summary["pred0_latent_mse"] = {k: float(np.mean(v)) for k, v in pred0.items() if v}  # model's re-generation of frame_now
    vae = defaultdict(list)
    for p in res.progress:
        for cam, v in (p.get("vae_ctx") or {}).items():
            vae[cam] += v
    summary["vae_context"] = {
        "what": "PSNR of decoded GT latents (resized to the raw size) vs raw_videos frames, rollout frames; "
                "the raw mp4s are themselves compressed",
        **{cam: (float(np.mean([x for x in v if finite(x)])) if cam != "error" else v) for cam, v in vae.items()}}
    sanity = defaultdict(list)
    for m in res.cf_meta:
        for k in ("anchor_cond_max_abs", "branch_anchor_latent_mse"):
            if finite(m.get(k)):
                sanity[k].append(m[k])
        sanity["orig_vs_dataset_latent_mse"] += [x for x in (m.get("orig_vs_dataset_latent_mse") or []) if finite(x)]
    summary["cf_branch_sanity_max"] = {k: float(np.max(v)) for k, v in sanity.items() if v}
    eps_rt = {e for e, _ in res.done_rt}
    eps_cf = {e for e, _ in res.done_cf}
    unresolved = res.unresolved_failures()
    summary["counts"] = {"episodes_selected": len(settings.get("episodes", [])),
                         "episodes_evaluated": len(eps_rt | eps_cf),
                         "rollout_episodes": sum(m == "rollout" for _, m in res.done_rt),
                         "tf_episodes": sum(m == "tf" for _, m in res.done_rt),
                         "cf_episodes": len(eps_cf),
                         "rollout_rows": sum(r["mode"] == "rollout" for r in res.rows),
                         "tf_rows": sum(r["mode"] == "tf" for r in res.rows),
                         "cf_samples": len(res.done_cf),
                         "cf_samples_selected": settings.get("branches", {}).get("n_samples_selected"),
                         "failures_unresolved": len(unresolved)}
    summary["failures"] = unresolved
    summary["non_finite_or_missing_values"] = dict(res.acc.dropped)
    summary["train_overlap"] = settings.get("train_overlap", {}).get("n_overlap")
    summary["interrupted"] = interrupted  # None = complete run
    summary["aborted"] = aborted
    summary["settings"] = settings
    return summary


def write_outputs(out: Path, res: Results, summary: dict) -> None:
    if res.rows:
        with open(out / "per_sample.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(res.rows[0].keys()))
            w.writeheader()
            w.writerows(res.rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    for line in summary.get("headline_text", []):
        log(line)


def key_diff(old: dict | None, new: dict) -> list[str]:
    if old is None:
        return ["the other settings.json has no eval_key"]
    return [f"{k}: {old.get(k)!r} vs {new.get(k)!r}" for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)]


def summarize_only(a) -> None:
    out = Path(a.out_dir)
    settings = json.loads((out / "settings.json").read_text())
    dirs = [out] + [Path(x.strip()) for x in (a.merge_from or "").split(",") if x.strip()]
    for d in dirs[1:]:
        diff = key_diff(json.loads((d / "settings.json").read_text()).get("eval_key"), settings.get("eval_key"))
        if diff:
            raise SystemExit(f"--merge_from {d}: its eval_key differs from {out}'s: {diff}")
    res = Results()
    load_results(dirs, res, rewrite=False)
    summary = build_summary(res, settings, a.n_boot, int(settings["eval_key"]["seed"]), None, None, None)
    summary["summarized_from"] = [str(d) for d in dirs]
    write_outputs(out, res, summary)
    log(f"wrote {out}/summary.json from {len(dirs)} result dir(s)")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def parse_anchors(spec: str, T: int, nf: int) -> list[int]:
    """'start:stop:step' (stop default T-(nf-1), i.e. last anchor T-1-(nf-1); step default 2) or a comma list."""
    if ":" in spec:
        parts = [x.strip() for x in spec.split(":")] + ["", ""]
        start = int(parts[0]) if parts[0] else 0
        stop = int(parts[1]) if parts[1] else T - (nf - 1)
        step = int(parts[2]) if parts[2] else 2
        return list(range(start, stop, step))
    return [int(x) for x in spec.split(",") if x.strip()]


def run_rollout(a, wm: WM, ep: Episode, cams, device, out: Path, ei: int):
    step = wm.nf - 1
    n_chunks = (ep.T - 1 - a.rollout_anchor) // step
    if a.rollout_chunks > 0:
        n_chunks = min(n_chunks, a.rollout_chunks)
    if n_chunks < 1:
        raise ValueError(f"{ep.ep_id}: episode too short for a rollout from {a.rollout_anchor} (T={ep.T})")
    preds, p0 = closed_loop(wm, ep.latent, ep.cond, a.rollout_anchor, n_chunks, ep.text,
                            (a.seed, "rollout", ep.ep_id, a.rollout_anchor), bool(a.overwrite_current))
    frames = list(range(a.rollout_anchor + 1, a.rollout_anchor + 1 + n_chunks * step))
    pred = torch.stack([preds[t] for t in frames])
    rows, dec = seq_rows(wm, "rollout", ep, a.rollout_anchor, frames, pred, ep.latent[frames], device)
    vae_ctx: dict = {}
    try:  # context: decoded GT vs the raw (256 px, mp4) frames
        import torch.nn.functional as F
        for ci, cam in enumerate(cams):
            spec = next(v for v in ep.label["raw_videos"] if v.get("cam") == cam)
            raw = read_frames(str(Path(a.data_root) / a.dataset / spec["video_path"]), frames)
            gd = _to_float(dec["gt"][ci], device)
            gd = F.interpolate(gd, size=raw.shape[1:3], mode="bilinear", antialias=True, align_corners=False)
            gd = (gd.clamp(0, 1) * 255).round() / 255
            r = _to_float(raw, device)
            vae_ctx[cam] = psnr_from_mse(((gd - r) ** 2).mean(dim=(1, 2, 3)).double().cpu().numpy()).tolist()
    except Exception as e:
        vae_ctx = {"error": [repr(e)]}
    if ei < a.save_videos:
        save_rollout_media(out / "videos", ep, dec, frames, a.rollout_anchor, a.video_fps, cams)
    if a.save_preds:
        (out / "preds").mkdir(exist_ok=True)
        torch.save({"episode": ep.ep_id, "anchor": a.rollout_anchor, "frames": frames, "pred": pred.half()},
                   out / "preds" / f"rollout_{ep.ep_id}.pt")
    return rows, {"pred0": p0, "vae_ctx": vae_ctx}


def run_tf(a, wm: WM, ep: Episode, device, out: Path):
    step = wm.nf - 1
    anchors = [x for x in parse_anchors(a.tf_anchors, ep.T, wm.nf) if x + step <= ep.T - 1]
    if not anchors:
        raise ValueError(f"{ep.ep_id}: no tf anchor fits (T={ep.T}, --tf_anchors {a.tf_anchors})")
    rows, p0s, preds_all = [], [], []
    for anc in anchors:
        preds, p0 = closed_loop(wm, ep.latent, ep.cond, anc, 1, ep.text, (a.seed, "tf", ep.ep_id, anc))
        p0s += p0
        frames = list(range(anc + 1, anc + 1 + step))
        pred = torch.stack([preds[t] for t in frames])
        preds_all.append(pred)
        r, _ = seq_rows(wm, "tf", ep, anc, frames, pred, ep.latent[frames], device)
        rows += r
    if a.save_preds:
        (out / "preds").mkdir(exist_ok=True)
        torch.save({"episode": ep.ep_id, "anchors": anchors, "pred": torch.stack(preds_all).half()},
                   out / "preds" / f"tf_{ep.ep_id}.pt")
    return rows, {"pred0": p0s, "anchors": anchors}


def run_cf(a, wm: WM, ep: Episode, s: BranchSample, p01, p99, device, out: Path, save_grid: bool):
    if not 0 <= s.anchor < ep.T:
        raise ValueError(f"{s.path}: anchor {s.anchor} outside episode {ep.ep_id} (T={ep.T})")
    align_branch(s, ep, a.cf_horizon, wm.nf, a.branch_tol)
    K, H = s.cond_f.shape[0], s.H
    cond_hist = ep.cond[: s.anchor + 1]
    t0 = len(wm.chunk_times)
    preds_k, p0s = [], []
    for k in range(K):  # one at a time, same seed for every branch (seed has no branch term)
        cond = np.concatenate([cond_hist, R.normalize_actions(s.cond_run[k], p01, p99).astype(np.float32)], 0)
        pk, p0 = closed_loop(wm, ep.latent, cond, s.anchor, s.n_chunks, ep.text,
                             (a.seed, "cf", ep.ep_id, s.anchor), bool(a.overwrite_current))
        p0s += p0
        preds_k.append(torch.stack([pk[s.anchor + 1 + h] for h in range(H)]))
    chunk_s = wm.chunk_times[t0:]
    pred = torch.stack(preds_k)  # (K, H, C, Htot, W)
    copy_lat = ep.latent[s.anchor].unsqueeze(0).expand(H, -1, -1, -1).contiguous()
    dec_pred = [wm.decode(pred[k]) for k in range(K)]
    dec_gt = [wm.decode(s.gt[k]) for k in range(K)]
    dec_copy = wm.decode(copy_lat)
    rec = cf_metrics(wm, s, ep, pred, dec_pred, dec_gt, dec_copy, a.mask_thr, device)
    rec["chunk_s"] = jround(chunk_s, 5)
    rec["pred0"] = jround(p0s)
    if a.save_preds:
        (out / "preds").mkdir(exist_ok=True)
        torch.save({"episode": ep.ep_id, "anchor": s.anchor, "branch_names": s.names, "pred": pred.half()},
                   out / "preds" / f"cf_{ep.ep_id}_a{s.anchor:03d}.pt")
    if save_grid:
        save_cf_grid(out / "videos" / "cf" / f"{ep.ep_id}_a{s.anchor:03d}.png", s, dec_pred, dec_gt, dec_copy, wm.cams)
    return rec


def cf_log_line(rec: dict, cams: list[str]) -> str:
    tmp = Acc()
    add_cf(tmp, rec)
    ep = rec["episode"]

    def v(*key):
        x = tmp.per_episode(("cf",) + key).get(ep)
        return "n/a" if x is None else f"{x:.2f}"
    n_in = sum(rec.get("in_dist") or [True] * rec["K"])
    parts = [f"K={rec['K']} (in-dist {n_in}) H={rec['H']}"]
    for cam in cams:
        parts.append(f"{cam}: in-dist retrieval {v('in_dist', 'model', 'pix_mse_masked', cam, 'retrieval_acc', 'all')} "
                     f"(chance {1 / max(n_in, 1):.2f}), ratio {v('in_dist', 'model', 'pix_mse_masked', cam, 'response_ratio', 'all')}"
                     + "".join(f", {gname} 2AFC {v(f'pair:{gname}', 'model', 'pix_mse_masked', cam, 'afc_acc', 'all')}"
                               for gname in (rec.get("contrast_pairs") or {}) if pair_group_in_dist(rec, gname)))
    return "; ".join(parts)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="training config .py with get_args() (the one the checkpoint used)")
    p.add_argument("--checkpoint", required=True, help="train_wm checkpoint-<N>.pt, or 'init' (untrained)")
    p.add_argument("--data_root", required=True)
    p.add_argument("--dataset", required=True, help="test dataset directory name under data_root")
    p.add_argument("--split", default="all", choices=["train", "val", "all"])
    p.add_argument("--stat", required=True, help="the TRAINING stat.json (file, or a dir holding stat.json)")
    p.add_argument("--episodes", default="all", help="count (first N), 'all', or comma list of episode ids")
    p.add_argument("--modes", default="rollout,tf", help="comma list of rollout,tf,cf")
    p.add_argument("--branches_dir", default=None,
                   help="the <out_dir>/<dataset> folder of ONE scripts/make_wm_branches.py run (cf mode)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_videos", type=int, default=0, help="media for the first N rollout episodes / cf samples")
    p.add_argument("--save_preds", type=int, default=1, help="save predicted latents (fp16) under <out_dir>/preds")
    p.add_argument("--rollout_anchor", type=int, default=24)
    p.add_argument("--rollout_chunks", type=int, default=0, help="cap on rollout chunks (0 = to the episode end)")
    p.add_argument("--tf_anchors", default="24::2", help="start:stop:step (stop default T-4) or comma list")
    p.add_argument("--cf_horizon", type=int, default=8, help="scored future frames per branch (2 chunks)")
    p.add_argument("--cf_max_samples", type=int, default=0, help="cap on cf samples (0 = all)")
    p.add_argument("--cf_anchors", default="", help="comma list: only branch samples at these anchors (default all)")
    p.add_argument("--mask_thr", type=float, default=0.1, help="motion-mask threshold in [0,1] (cf)")
    p.add_argument("--branch_tol", type=float, default=1e-4,
                   help="max |anchor cond diff| and anchor latent MSE of a branch file vs the dataset")
    p.add_argument("--overwrite_current", type=int, default=0,
                   help="1 = write each chunk's pred[0] back over frame_now (replay_libero_wm_traj.py behaviour)")
    p.add_argument("--decode_chunk", type=int, default=0, help="max frames per VAE decode call (0 = config value)")
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--video_fps", type=int, default=5)
    p.add_argument("--deterministic", type=int, default=1, help="cudnn.deterministic, no benchmark")
    p.add_argument("--check_determinism", type=int, default=1, help="run the first chunk 3x (same seed twice)")
    p.add_argument("--allow_unexpected_keys", action="store_true")
    p.add_argument("--train_dataset", default="auto",
                   help="training dataset dir(s) for the overlap check: 'auto' (config dataset_root_path + "
                        "dataset_names), comma list (absolute or under --data_root), or 'none'")
    p.add_argument("--allow_train_overlap", action="store_true",
                   help="evaluate a trained checkpoint even on training episodes (or without the check)")
    p.add_argument("--allow_stat_mismatch", action="store_true",
                   help="evaluate a trained checkpoint with a --stat that differs from the config's training stat")
    p.add_argument("--max_failures", type=int, default=3, help="abort the run after more failed samples than this")
    p.add_argument("--resume", action="store_true", help="continue the run in --out_dir (skip finished units)")
    p.add_argument("--overwrite", action="store_true", help="discard the results in --out_dir")
    p.add_argument("--summarize_only", action="store_true", help="rebuild summary.json from --out_dir's jsonl files")
    p.add_argument("--merge_from", default="", help="with --summarize_only: comma list of more result dirs to merge")
    a = p.parse_args()
    out = Path(a.out_dir)
    if a.summarize_only:
        summarize_only(a)
        return

    t_start = time.time()
    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    bad = [m for m in modes if m not in ("rollout", "tf", "cf")]
    if bad:
        raise SystemExit(f"unknown modes {bad}")
    if "cf" in modes and not a.branches_dir:
        raise SystemExit("cf mode needs --branches_dir")
    if a.resume and a.overwrite:
        raise SystemExit("--resume and --overwrite exclude each other")
    out.mkdir(parents=True, exist_ok=True)
    existing = [n for n in RESULT_FILES if (out / n).exists() and (out / n).stat().st_size > 0]
    if existing and not (a.resume or a.overwrite):
        raise SystemExit(f"{out} already holds results ({existing}): pass --resume to continue or --overwrite")
    if a.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = load_config(a.config)
    cams = list(cfg.camera_names) if cfg.camera_names else [f"cam{i}" for i in range(cfg.num_cams)]
    p01, p99, stat_path = load_stat(a.stat, a.dataset)
    test_dir = os.path.abspath(os.path.join(a.data_root, a.dataset))
    if stat_path.startswith(test_dir + os.sep):
        raise SystemExit(f"--stat {stat_path} lies inside the evaluated dataset: use the TRAINING stats")
    all_eps = list_episodes(a.data_root, a.dataset, a.split)
    episodes = select_episodes(all_eps, a.episodes)
    trained = a.checkpoint != "init"
    log(f"{len(episodes)} episodes from {a.dataset} ({a.split}); modes {modes}; steps {a.num_inference_steps}")

    # ---- guards, before the (slow) model load ----
    stat_check = training_stat_check(cfg, p01, p99)
    if stat_check["match"] is False:
        msg = (f"--stat {stat_path} differs from the stat.json the config's training read "
               f"({[f['path'] for f in stat_check['files'] if f['path']]})")
        if trained and not a.allow_stat_mismatch:
            raise SystemExit(msg + ": the checkpoint expects its training normalization (--allow_stat_mismatch)")
        log(f"WARNING {msg}")
    elif stat_check["match"] is None:
        log(f"WARNING could not find the config's training stat.json under {stat_check['meta_root']}: not checked")
    train_dirs = training_dataset_dirs(a.train_dataset, cfg, a.data_root)
    overlap = check_train_overlap(train_dirs, a.data_root, a.dataset, episodes)
    overlap["checked_against"] = a.train_dataset
    if trained and not overlap["found_any"] and not a.allow_train_overlap:
        raise SystemExit(f"cannot check train/test overlap: no training dataset found at {train_dirs}; pass "
                         "--train_dataset <dir> (or --allow_train_overlap to evaluate unchecked)")
    if overlap["n_overlap"]:
        eps_o = sorted({o["episode"] for o in overlap["overlap"]})
        msg = (f"{overlap['n_overlap']} evaluated episode(s) are TRAINING episodes (same seed + env_kwargs) of "
               f"{sorted({o['train_dataset'] for o in overlap['overlap']})}: {eps_o[:10]}")
        if trained and not a.allow_train_overlap:
            raise SystemExit(msg + ". Evaluate a held-out set (or pass --allow_train_overlap for a debug run).")
        log(f"WARNING {msg}" + (" (fine for the untrained init model)" if not trained else " (--allow_train_overlap)"))
    else:
        log(f"train/test overlap: none ({[(e['path'], e['n_episodes']) for e in overlap['train_datasets']]})")

    branches: list[BranchSample] = []
    sel = {e for e, _ in episodes}
    if "cf" in modes:
        anchors = {int(x) for x in a.cf_anchors.split(",") if x.strip()}
        branches = load_branches(a.branches_dir, cfg, cams, sel, anchors)
        other_ds = [b for b in branches if b.dataset_dir and Path(str(b.dataset_dir)).name != a.dataset]
        if other_ds:
            log(f"cf: skipping {len(other_ds)} branch samples made from other datasets (e.g. {other_ds[0].dataset_dir})")
            branches = [b for b in branches if b not in other_ds]
        unknown = sorted({b.episode for b in branches} - {e for e, _ in all_eps})
        if unknown:
            raise SystemExit(f"branch samples refer to episodes not in {a.dataset}/{a.split}: {unknown[:10]}")
        dup = [k for k, n in Counter((b.episode, b.anchor) for b in branches).items() if n > 1]
        if dup:
            paths = [b.path for b in branches if (b.episode, b.anchor) == dup[0]]
            raise SystemExit(f"cf: {len(dup)} duplicated (episode, anchor) samples, e.g. {dup[0]}: {paths}")
        branches = [b for b in branches if b.episode in sel and (not anchors or b.anchor in anchors)]
        branches.sort(key=lambda b: (b.episode, b.anchor))
        if a.cf_max_samples > 0:
            branches = branches[: a.cf_max_samples]
        log(f"cf: {len(branches)} branch samples from {a.branches_dir}")
        if not branches:
            raise SystemExit("cf: no branch samples for the selected episodes")
        if not all(b.in_dist_known for b in branches):
            log("WARNING cf: some branch files carry no in_distribution_by_design / roles: all their branches "
                "count as in-distribution")

    ckpt_fp = file_fingerprint(a.checkpoint) if trained else None
    eval_key = json.loads(json.dumps({
        "checkpoint": os.path.abspath(a.checkpoint) if trained else "init",
        "checkpoint_fingerprint": ckpt_fp["sha256_size_head_tail_64MB"] if ckpt_fp else None,
        "config_sha256": sha256_file(a.config), "stat_sha256": sha256_file(stat_path), "dataset_dir": test_dir,
        "decode_chunk": a.decode_chunk or cfg.decode_chunk_size,
        **{k: getattr(a, k) for k in ("num_inference_steps", "seed", "rollout_anchor", "rollout_chunks", "tf_anchors",
                                      "cf_horizon", "mask_thr", "overwrite_current", "deterministic")}}))
    branch_settings = Counter(json.dumps(b.settings, sort_keys=True, default=str) for b in branches)
    settings = {
        "argv": sys.argv, "args": vars(a), "started": datetime.datetime.now().isoformat(),
        "host": socket.gethostname(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "eval_key": eval_key,
        "checkpoint_file": ckpt_fp,
        "config": os.path.abspath(a.config), "stat": stat_path, "stat_check": stat_check,
        "data": test_dir, "episodes": [e for e, _ in episodes], "modes": modes,
        "train_overlap": overlap,
        "code": {"eval_wm_sim.py_sha256": sha256_file(__file__),
                 "replay_libero_wm_traj.py_sha256": sha256_file(REPO / "scripts" / "replay_libero_wm_traj.py")},
        "git": git_info(),
        "versions": {"python": platform.python_version(), "torch": torch.__version__},
        "cfg": {k: getattr(cfg, k) for k in ("num_cams", "camera_names", "height", "width", "num_frames",
                                              "num_history", "action_dim", "down_sample", "fps", "guidance_scale",
                                              "motion_bucket_id", "decode_chunk_size", "frame_level_cond",
                                              "his_cond_zero", "text_cond", "flow_map_type", "flow_map_loss_type",
                                              "svd_model_path", "clip_model_path", "dataset_root_path",
                                              "dataset_names", "dataset_meta_info_path")},
        "eval_layout": {"skip": SKIP, "skip_his": SKIP_HIS, "noise": "torch.manual_seed(hash(seed, mode, episode, "
                        "anchor, chunk)) in fork_rng; cf branches share noise; branches run one by one"},
        "branches": {"dir": os.path.abspath(a.branches_dir) if a.branches_dir else None,
                     "n_samples_selected": len(branches),
                     "files": [{"path": b.path, "sha256": b.sha256, "bytes": b.nbytes, "episode": b.episode,
                                "anchor": b.anchor, "K": len(b.names)} for b in branches],
                     "settings_variants": [{"n": n, "settings": json.loads(sv)} for sv, n in branch_settings.items()],
                     "script_md5": sorted({str(b.script_md5) for b in branches})},
    }
    try:
        import diffusers, torchmetrics, transformers
        settings["versions"].update(diffusers=diffusers.__version__, transformers=transformers.__version__,
                                    torchmetrics=torchmetrics.__version__)
    except Exception:
        pass

    res = Results()
    if a.resume and existing:
        old = json.loads((out / "settings.json").read_text()) if (out / "settings.json").exists() else {}
        diff = key_diff(old.get("eval_key"), eval_key)
        if diff:
            raise SystemExit(f"--resume: {out} was made with other settings: {diff}")
        if old.get("code", {}).get("eval_wm_sim.py_sha256") != settings["code"]["eval_wm_sim.py_sha256"]:
            log("WARNING --resume: eval_wm_sim.py changed since the earlier session")
        settings["resumed_sessions"] = old.get("resumed_sessions", []) + [old.get("started")]
        load_results([out], res, rewrite=True)
    elif a.overwrite:
        for n in RESULT_FILES + ("summary.json", "per_sample.csv"):
            if (out / n).exists():
                (out / n).unlink()
    (out / "settings.json").write_text(json.dumps(settings, indent=1, default=str))

    todo_eps = [(e, sp) for e, sp in episodes
                if any(m in modes and (e, m) not in res.done_rt for m in RT_MODES)
                or any((e, b.anchor) not in res.done_cf for b in branches if b.episode == e)]
    if not todo_eps:
        log("nothing left to evaluate: rebuilding the summary only")
        write_outputs(out, res, build_summary(res, settings, a.n_boot, a.seed, None, None, None))
        return
    model, ckpt_info = load_model(cfg, a.checkpoint, device, a.seed, a.allow_unexpected_keys)
    settings["checkpoint"] = ckpt_info
    (out / "settings.json").write_text(json.dumps(settings, indent=1, default=str))
    mem_after_load = None
    if device.type == "cuda":
        mem_after_load = torch.cuda.max_memory_allocated() / 2**30
        torch.cuda.reset_peak_memory_stats()
    wm = WM(model, cfg, device, a.num_inference_steps, bool(a.check_determinism), a.decode_chunk or cfg.decode_chunk_size)

    by_ep = defaultdict(list)
    for b in branches:
        by_ep[b.episode].append(b)
    files = {n: open(out / f"{n}.jsonl", "a") for n in ("per_sample", "cf_samples", "progress", "failures")}
    session_failures: list[dict] = []

    def fail(kind: str, ep_id: str, anchor, e: BaseException) -> None:
        rec = {"kind": kind, "episode": ep_id, "anchor": anchor, "error": f"{type(e).__name__}: {e}"[:2000],
               "traceback": traceback.format_exc()[-4000:], "time": datetime.datetime.now().isoformat()}
        log(f"FAILED {kind} {ep_id} {'' if anchor is None else f'a={anchor} '}: {rec['error'][:500]}")
        session_failures.append(rec)
        res.failures.append(rec)
        files["failures"].write(json.dumps(rec) + "\n")
        files["failures"].flush()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    interrupted = aborted = None
    ep_id = None
    # cf grids go to the first --save_videos samples in run order (episode order, then file order), like the rollout
    # media (episode index): a fixed rank, so a --resume session does not draw grids for more samples
    cf_rank: dict = {}
    for e, _ in episodes:
        for b in by_ep.get(e, []):
            cf_rank.setdefault((e, b.anchor), len(cf_rank))
    signal.signal(signal.SIGTERM, _on_sigterm)  # `timeout` sends SIGTERM: still write the summary
    try:
        for ei, (ep_id, split) in enumerate(episodes):
            todo_rt = [m for m in RT_MODES if m in modes and (ep_id, m) not in res.done_rt]
            todo_cf = [s for s in by_ep.get(ep_id, []) if (ep_id, s.anchor) not in res.done_cf]
            if not todo_rt and not todo_cf:
                continue
            try:
                ep = Episode(a, cfg, ep_id, split, p01, p99)
            except Exception as e:
                fail("episode", ep_id, None, e)
                ep = None
            for mode in (todo_rt if ep is not None else []):
                try:
                    t0 = len(wm.chunk_times)
                    if mode == "rollout":
                        rows, extra = run_rollout(a, wm, ep, cams, device, out, ei)
                    else:
                        rows, extra = run_tf(a, wm, ep, device, out)
                    prog = {"episode": ep_id, "mode": mode, "chunk_s": jround(wm.chunk_times[t0:], 5), **extra,
                            "time": datetime.datetime.now().isoformat()}
                    for r in rows:
                        files["per_sample"].write(json.dumps(r) + "\n")
                    files["per_sample"].flush()
                    files["progress"].write(json.dumps(jround(prog)) + "\n")  # marks the unit finished
                    files["progress"].flush()
                    res.add_rt(json.loads(json.dumps(jround(prog))), rows)
                    rb = [r for r in rows if r["cam"] == "both"]
                    log(f"[{ei + 1}/{len(episodes)}] {ep_id} {mode}: PSNR model "
                        f"{np.mean([r['psnr'] for r in rb if r['method'] == 'model']):.2f} / copy "
                        f"{np.mean([r['psnr'] for r in rb if r['method'] == 'copy']):.2f} dB, latent MSE model "
                        f"{np.mean([r['latent_mse'] for r in rb if r['method'] == 'model']):.4f} / copy "
                        f"{np.mean([r['latent_mse'] for r in rb if r['method'] == 'copy']):.4f}")
                except Exception as e:
                    fail(mode, ep_id, None, e)
            for s in (todo_cf if ep is not None else []):
                try:
                    rec = run_cf(a, wm, ep, s, p01, p99, device, out, cf_rank[(ep_id, s.anchor)] < a.save_videos)
                    files["cf_samples"].write(json.dumps(rec) + "\n")
                    files["cf_samples"].flush()
                    res.add_cf(rec)
                    log(f"[{ei + 1}/{len(episodes)}] {ep_id} cf a={s.anchor}: {cf_log_line(rec, cams)}")
                except Exception as e:
                    fail("cf", ep_id, s.anchor, e)
                finally:
                    s.gt = s.latents_cam = None  # free the branch latents of finished samples
            if len(session_failures) > a.max_failures:
                aborted = f"aborted after {len(session_failures)} failures (> --max_failures {a.max_failures})"
                log(aborted)
                break
    except (KeyboardInterrupt, Interrupted) as e:
        interrupted = f"{type(e).__name__} during episode {ep_id}: partial results"
        log(f"INTERRUPTED ({interrupted}); writing the summary of what finished")
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)  # a late SIGTERM must not cut the summary short (-k kills)
        for f in files.values():
            f.close()

    session = {
        "started": settings["started"], "wall_s": time.time() - t_start, "chunks": len(wm.chunk_times),
        "s_per_chunk_mean": float(np.mean(wm.chunk_times)) if wm.chunk_times else None,
        "decode_s_total": wm.decode_time, "failures": len(session_failures),
        "peak_gpu_mem_gb_after_load": mem_after_load,
        "peak_gpu_mem_gb_inference_allocated": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None,
        "peak_gpu_mem_gb_inference_reserved": torch.cuda.max_memory_reserved() / 2**30 if device.type == "cuda" else None,
        "determinism": wm.determinism,
    }
    summary = build_summary(res, settings, a.n_boot, a.seed, session, interrupted, aborted)
    summary["determinism"] = wm.determinism
    write_outputs(out, res, summary)
    log(f"timing (this session): {session}")
    log(f"wrote {out}/summary.json, per_sample.jsonl/.csv, cf_samples.jsonl, progress.jsonl, settings.json")
    if interrupted:
        sys.exit(3)
    if aborted or summary["counts"]["failures_unresolved"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
