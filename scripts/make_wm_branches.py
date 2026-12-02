"""Counterfactual ground truth for the world-model action-response test (DexJoCo datasets).

For every selected episode of a dataset written by ``scripts/collect_sim_data.py``
and every anchor WM frame ``a``, replay the episode bit-exactly up to env step
``down_sample * a``, take an exact ``snapshot()`` there, and roll out K branches
of H WM frames (``down_sample * H`` env steps) from that same simulator state,
each with different actions. Every branch is recorded the way the collector
records an episode: the rendered frames of a WM frame are read right after the
env step that ends it, encoded with the writer's ``SVDLatentEncoder`` (same
resize / fp16 / posterior-mean path, ``latent_size`` of the dataset), and the
22-D conditioning comes from ``conditioning_from_states`` with the env's
``conditioning_spec()`` and the dataset's rotation representation.

Runs in the DexJoCo venv::

    export CUDA_VISIBLE_DEVICES=$G MUJOCO_EGL_DEVICE_ID=$G MUJOCO_GL=egl OMP_NUM_THREADS=4
    /data/yc/venvs/dexjoco/bin/python scripts/make_wm_branches.py \\
        --dataset_dir /data/.../dexjoco_water_plant_random_test --split all --episodes 40 \\
        --out_dir /data/.../branches

Branches (``--branches``, default all, in this order):

* ``orig``        -- the recorded actions. Sanity check: reproduces the dataset's states
  and conditioning bit-exactly, and its latents for frames a+1..a+H bit-exactly
  except on an episode's last ``T % 16`` frames (48-50 of 51), which the
  collector pushed through the fp16 VAE in a smaller batch (up to ~0.07 there,
  against a mean |latent| of ~0.8). Branch frames are always encoded in full
  16-frame chunks (``_encode_aligned``); ``--full_episode_check`` re-encodes a
  whole replayed episode with the collector's exact call and must match bit for bit.
* ``hold``        -- ``env.neutral_action()`` every step (arm brakes, hand holds its target).
* ``hand_toggle`` -- arm part of ``neutral_action()`` (brake) while the hand target moves,
  in one step, along the closure synergy of ``env.hand_synergies()`` to the
  opposite closure level of the explorer (``hand_closure_levels``: closed if the
  commanded hand is at most midway closed, open otherwise). Only the closure
  coefficient changes; spread, thumb and the per-joint residual are kept. By
  default the target changes in one step, like the explorer's toggle
  (``--toggle_ramp_steps`` ramps it); the fingers then arrive within ~5-10 env
  steps, i.e. inside the first WM frame.
* ``rand_a/b/c``  -- alternative futures of the dataset's explorer (``meta/dataset_info.json``
  ``explorer``), each with its own RNG seed derived from (``--seed``, episode
  seed, anchor, branch index). ``--rand_mode fork`` (default): the episode's
  explorer is re-run in lockstep with the replay (reseeded from the episode seed
  as during collection; every one of its actions must equal the recorded one)
  and copied at the anchor with its OU state, current pull target, redraw
  schedule and hand processes; only the RNG is replaced. orig and rand_* are then
  exchangeable samples of the same conditional future distribution.
  ``--rand_mode fresh``: a new explorer reset at the anchor (zero OU state, a
  fresh pull target drawn at the anchor; pull centre = the episode's start TCP
  pose with ``--rand_start_pose episode`` or the anchor pose with ``anchor``).
* ``orig_hand_toggle`` -- in-distribution hand-only contrast to ``orig``: the episode's explorer
  forked at the anchor with its OWN random stream, and its closure synergy
  toggled at the anchor (an event the explorer itself does with probability
  ``hand_switch_prob`` per step). The arm gets the same noise as orig; it
  differs only through state feedback.
* ``rand_a_orig_hand`` -- rand_a's arm (same seed and random stream) with the recorded hand
  commands of orig. ``orig`` vs this isolates the arm, ``rand_a`` vs this the hand,
  both in distribution (the explorer's hand commands do not depend on the state).

``hold`` and ``hand_toggle`` brake the arm, which the random-exploration data never does: they are
out-of-distribution probes (``in_distribution_by_design`` False, ``branch_info[k]["role"]``). With
``--ood_ref_dataset`` (a TRAINING dataset; only its ``annotation/train`` is read) and ``--stat``
(the training stat.json) every branch also gets OOD scores: the percentile of its 8-frame window
statistics (mean |delta| of the normalized 22-D conditioning, overall / arm / hand, TCP path and hand
path at the WM frames) among all training windows of the same length.

Replay: ``reset(seed=episode_seed)`` (+ ``--settle_steps`` neutral steps, 0 as in
the collection) and the recorded float64 ``actions`` of ``extras/<ep>/traj.npz``.
Every env step is compared with the recorded ``state_*`` (float32) and
``sim_states`` (float64), every WM frame with the annotation's ``raw_*`` states
and conditioning, and (when a branch needs it) the lockstep explorer's action with
the recorded action; a deviation above ``--replay_tol`` raises (the episode fails,
the run exits with status 1). One replay pass serves all anchors of an episode
(snapshot -> branches -> restore -> continue the replay), so each anchor is
checked against the frames before it. Bit-exact replay needs the collection's
BLAS thread count (``ep_meta.json`` ``blas_thread_env``, normally
``OMP_NUM_THREADS=4``); this script sets 4 when the variable is unset and
refuses a mismatch (``--allow_blas_mismatch`` to try anyway).

Latents: the anchor latent and the orig latents on frames the collector encoded in full chunks must
equal the dataset within ``--latent_tol`` (default 0: bit-exact on the same hardware), as must the
``--full_episode_check`` re-encode. A mismatch is treated like a renderer failure (the episode is
retried once), then fails the episode (exit status 1) unless ``--allow_latent_mismatch``.

Output, one file per (episode, anchor): ``<out_dir>/<dataset_name>/<ep>_a<anchor>.pt``
(``torch.save`` of a dict of CPU tensors / plain values)::

    episode_id, split, episode_seed, dataset_dir, anchor, horizon, down_sample,
    frame_ids [H] (a+1..a+H), env_steps [H], branches [K names], camera_order,
    branch_types [K] (orig, hold, hand_toggle, rand, orig_hand_toggle, rand_orig_hand),
    in_distribution_by_design [K bool], contrast_pairs {name: [[branch, branch], ...]},
    settings       content-affecting settings (compared on resume) + provenance,
    latent_layout ("front rows 0-39, wrist rows 40-79" style string),
    latents        [K, H, 4, 80, 40] fp16   two camera latents stacked along H (dataset order)
    anchor_latent  [4, 80, 40] fp16         frame a (rendered at the snapshot)
    cond           [K, H, 22] float32       raw (unnormalised) conditioning, = annotation layout
    anchor_cond    [22]
    states         {key: [K, H, d]}         obs["state"] at the WM frames (eef_pos, eef_quat, hand_qpos, ...)
    states_env     {key: [K, 10H + 1, d]}   every env step, index 0 = the anchor state
    anchor_state   {key: [d]}
    actions        [K, 10H, 22] float64     the actions each branch sent
    contacts       {hand_object_contacts, hand_static_contacts [K, 10H] int32,
                    hand_limit_excess [K, 10H] float32, success, failure [K, 10H] bool}
    branch_info    [K dicts]                role, seeds, hand-toggle direction / levels, ...
    motion         [K dicts]                TCP displacement, rotation, hand change, contacts, latent /
                                            pixel change vs the anchor and difference to orig and hold
                                            (latent numbers for both cameras and per camera: *_<cam>),
                                            OOD scores (wm_*, wm_*_pct) with --ood_ref_dataset
    pairwise_latent_mad [n_cams, K, K, H]  mean |latent_k - latent_l| per camera and frame
    checks         {replay, orig, anchor_latent, latent_exact, full_episode}  exactness numbers
    record         the JSON summary record of this file
    frames         [K, H, n_cams, 256, 256, 3] uint8   only with --save_frames

plus ``<out_dir>/<dataset_name>/<ep>_a<anchor>.jpg`` (contact sheet: rows = branches, columns =
anchor + H frames, each cell the cameras side by side; ``--no-contact_sheet`` to skip) and
``<out_dir>/<dataset_name>/summary.json`` (settings, every record of the selected episodes,
per-branch statistics with n / mean / std / median / p10 / p90, per-anchor means, worst exactness
numbers, timings). Existing outputs whose stored settings match the run are skipped; a file made
with other settings (or by an older version without settings) stops the run unless ``--overwrite``.

Renderer failures (single-valued frame, EGL / mujoco FatalError) rebuild the env
and retry the episode once. Episodes run in spawned worker processes
(``--num_workers``, default 1; ``--in_process`` for debugging); a worker that dies
(SIGABRT in the renderer) has its running episode retried once and its other
episodes re-run.
"""

from __future__ import annotations

import os

# numpy's OpenBLAS reads the thread count when it loads: set it before numpy is imported.
# DexJoCo's controller inverts the mass matrix with numpy every substep, and bit-exact replay
# needs the collection's thread count (4 in configs/collection/dexjoco_random.yaml's command).
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse  # noqa: E402
import copy  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
if str(REPO / "scripts") not in sys.path:
    sys.path.append(str(REPO / "scripts"))

# the collector's own env construction, frame guard and renderer-failure test (exact same code path)
import collect_sim_data as csd  # noqa: E402
from openworld.datasets.wm_writer import (  # noqa: E402
    ROT_REF_QUAT_XYZW,
    conditioning_from_states,
    stack_states,
)
from openworld.utils.parallel import report_progress, run_chunks  # noqa: E402

logger = logging.getLogger("make_wm_branches")

# new names go at the END: _branch_seed uses the index in this tuple
ALL_BRANCHES = ("orig", "hold", "hand_toggle", "rand_a", "rand_b", "rand_c", "orig_hand_toggle", "rand_a_orig_hand")
RAND_BRANCHES = ("rand_a", "rand_b", "rand_c")
#: the type the eval groups by (eval_wm_sim.py reads ``branch_types``)
BRANCH_TYPES = {"orig": "orig", "hold": "hold", "hand_toggle": "hand_toggle", "rand_a": "rand", "rand_b": "rand",
                "rand_c": "rand", "orig_hand_toggle": "orig_hand_toggle", "rand_a_orig_hand": "rand_orig_hand"}
#: branches that brake the arm: the random-exploration training data never has a still arm
OOD_PROBES = ("hold", "hand_toggle")
#: (name, a, b): pairs of branches that differ in one factor
CONTRAST_PAIRS = (
    ("hand_only_in_distribution", "orig", "orig_hand_toggle"),
    ("hand_only_in_distribution", "rand_a", "rand_a_orig_hand"),
    ("arm_only_in_distribution", "orig", "rand_a_orig_hand"),
    ("hand_only_ood", "hold", "hand_toggle"),
)
STATE_KEYS = ("eef_pos", "eef_quat", "hand_qpos", "target_pos", "target_quat", "hand_target")
#: attempts per episode (first try + one retry after a renderer failure / latent mismatch / worker crash)
MAX_ATTEMPTS = 2
#: rounds in a row in which every worker died before finishing an episode: then stop
MAX_EMPTY_CRASH_ROUNDS = 2
#: settings that change a file's content: an existing file is reused only if they match
CONTENT_SETTINGS = ("dataset_dir", "horizon", "branches", "seed", "rand_mode", "rand_start_pose", "toggle_ramp_steps",
                    "settle_steps", "latent_size", "svd_path", "ood_ref")
#: OOD window statistics (see _window_stats)
OOD_METRICS = ("cond_delta_norm", "arm_cond_delta_norm", "hand_cond_delta_norm", "tcp_path_m", "hand_path_rad")
#: an OOD percentile outside [OOD_PCT_LO, OOD_PCT_HI] flags the metric
OOD_PCT_LO, OOD_PCT_HI = 1.0, 99.0


class ReplayMismatchError(RuntimeError):
    """The replayed episode left the recorded trajectory (not a renderer failure: never retried)."""


class LatentMismatchError(RuntimeError):
    """Rendered + encoded frames do not reproduce the dataset's latents (retried once like a renderer failure)."""


def _needs_lockstep(branches: list[str], rand_mode: str) -> bool:
    """Whether a branch forks the episode's explorer (re-run in lockstep with the replay)."""
    if "orig_hand_toggle" in branches:
        return True
    return rand_mode == "fork" and any(b in RAND_BRANCHES or b == "rand_a_orig_hand" for b in branches)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _r(x: float, nd: int = 6) -> float:
    return float(round(float(x), nd))


def _maxabs(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ReplayMismatchError(f"shape mismatch {a.shape} vs {b.shape}")
    return float(np.max(np.abs(a - b))) if a.size else 0.0


class DevTracker:
    """Max abs deviation per key (and where), raising once one exceeds the tolerance."""

    def __init__(self, tol: float, label: str, episode_id: str) -> None:
        self.tol = float(tol)
        self.label = label
        self.episode_id = episode_id
        self.max: dict[str, float] = {}
        self.where: dict[str, Any] = {}
        self.n = 0

    def add(self, key: str, got, ref, where: Any) -> None:
        dev = _maxabs(got, ref)
        self.n += 1
        if dev > self.max.get(key, -1.0):
            self.max[key] = dev
            self.where[key] = where
        if dev > self.tol:
            raise ReplayMismatchError(
                f"episode {self.episode_id}: {self.label} replay left the recorded trajectory at {where}: "
                f"max |{key} - recorded| = {dev:.3e} > tol {self.tol:.1e} (check OMP_NUM_THREADS against "
                f"ep_meta.json blas_thread_env, the env kwargs and the DexJoCo commit)"
            )

    def overall(self) -> float:
        return max(self.max.values()) if self.max else 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "max_abs": {k: float(v) for k, v in sorted(self.max.items())},
            "argmax": {k: self.where[k] for k in sorted(self.where)},
            "overall_max_abs": float(self.overall()),
            "bit_exact": bool(self.overall() == 0.0),
            "comparisons": int(self.n),
        }

    def check_step(self, t: int, obs: dict[str, Any], env, traj: dict[str, np.ndarray]) -> None:
        """obs state and integration state after env step t vs traj.npz row t."""
        st = obs["state"]
        for k in STATE_KEYS:
            tk = f"state_{k}"
            if tk in traj:
                self.add(tk, np.asarray(st[k], np.float32), traj[tk][t], {"env_step": int(t)})
        if "sim_states" in traj:
            self.add("sim_state", env.get_sim_state(), traj["sim_states"][t], {"env_step": int(t)})

    def check_wm(self, frame: int, state: dict[str, np.ndarray], ann: dict[str, Any]) -> None:
        """raw obs state at WM frame vs the annotation's observation.state.raw_* rows."""
        for k in STATE_KEYS:
            ak = f"observation.state.raw_{k}"
            if ak in ann:
                self.add(f"ann_raw_{k}", np.asarray(state[k], np.float32),
                         np.asarray(ann[ak][frame], np.float32), {"wm_frame": int(frame)})


def _cond(states: list[dict[str, np.ndarray]], cond_spec: dict, rotation_repr: str) -> np.ndarray:
    """22-D conditioning exactly as the writer builds it: concat(cartesian, gripper) of stacked states."""
    cart, grip, _ = conditioning_from_states(stack_states(states), cond_spec, rotation_repr)
    if grip.ndim == 1:
        grip = grip[:, None]
    return np.concatenate([cart, grip], axis=-1).astype(np.float32)


def _encode_aligned(encoder, frames: np.ndarray):
    """``encoder.encode`` with the batch padded (last frame repeated) to a multiple of its chunk.

    The VAE runs in fp16 and cuDNN picks kernels by batch size, so a frame encoded in a
    partial chunk differs by up to ~0.07 from the same frame in a full chunk (frames in full
    chunks are bit-identical whatever the other frames are). Padding puts every frame in a
    full chunk, as the collector does for all but an episode's last ``T % chunk`` frames.
    """
    n = len(frames)
    pad = (-n) % int(getattr(encoder, "chunk", 16))
    if pad:
        frames = np.concatenate([frames, np.repeat(frames[-1:], pad, axis=0)])
    return encoder.encode(frames)[:n]


def _branch_seed(base: int, episode_seed: int, anchor: int, branch: str) -> int:
    idx = ALL_BRANCHES.index(branch)  # index in the full list: stable under --branches selection
    return int(np.random.SeedSequence([int(base), int(episode_seed), int(anchor), idx]).generate_state(1)[0])


def _closure_tools(env):
    """(hand slice, basis, open, closure index) of the single hand part, from env.hand_synergies()."""
    spec = env.action_spec
    hands = spec.parts_of_kind("hand")
    if len(hands) != 1:
        raise ValueError(f"hand_toggle needs exactly one hand action part, got {hands}")
    syn = (env.hand_synergies() or {}).get(hands[0])
    if not syn:
        raise ValueError(f"env.hand_synergies() has no entry for hand part {hands[0]!r}")
    names = list(syn.get("names") or [])
    return (spec.slice(hands[0]), np.asarray(syn["basis"], np.float64), np.asarray(syn["open"], np.float64).reshape(-1),
            names.index("closure") if "closure" in names else 0)


def _closure_coef(h_u: np.ndarray, basis: np.ndarray, opn: np.ndarray, ci: int) -> float:
    """Closure coefficient that best explains a hand vector in action units (as RandomExplorer._init_hands)."""
    return float(np.linalg.lstsq(basis.T, np.asarray(h_u, np.float64) - opn, rcond=None)[0][ci])


def _make_explorer(name: str, kwargs: dict[str, Any], module, seed: int):
    csd._import_explorer_modules({"explorer": {"module": module}})  # spawned workers: custom explorer modules
    from openworld.exploration import make_explorer

    return make_explorer(name, seed=int(seed), **copy.deepcopy(kwargs))


def _fork_explorer(ex, env, seed: int | None):
    """Copy of a running explorer (OU state, pull targets, redraw schedule, hand processes, step count).

    ``seed`` None keeps the copied random stream (the copy then continues the recorded episode exactly),
    otherwise the copy gets ``default_rng(seed)``. The env is shared, not copied.
    """
    saved = ex.env
    ex.env = None
    try:
        f = copy.deepcopy(ex)
    finally:
        ex.env = saved
    f.env = env
    if seed is not None:
        f.rng = np.random.default_rng(int(seed))
    return f


def _toggles(ex) -> list[int] | None:
    hands = getattr(ex, "_hands", None) if ex is not None else None
    return [int(h.toggles) for h in hands] if hands else None


def _normalize(x: np.ndarray, p01: np.ndarray, p99: np.ndarray) -> np.ndarray:
    """The trainer's normalize_bound (float32): clip(2 * (x - p01) / (p99 - p01 + 1e-8) - 1, -1, 1)."""
    x = np.asarray(x, np.float32)
    return np.clip(2 * (x - p01) / (p99 - p01 + 1e-8) - 1, -1, 1)


def _window_stats(cond_rows: np.ndarray, eef_rows: np.ndarray, hand_rows: np.ndarray, p01: np.ndarray,
                  p99: np.ndarray) -> dict[str, float]:
    """Statistics of one window of WM frames (rows = start frame + H frames): mean |delta| of the normalized
    conditioning (all 22 dims, arm dims 0-5, hand dims 6-21) and TCP / hand-joint path length."""
    dn = np.abs(np.diff(_normalize(cond_rows, p01, p99), axis=0))
    return {
        "cond_delta_norm": float(dn.mean()),
        "arm_cond_delta_norm": float(dn[:, :6].mean()),
        "hand_cond_delta_norm": float(dn[:, 6:].mean()),
        "tcp_path_m": float(np.linalg.norm(np.diff(np.asarray(eef_rows, np.float64), axis=0), axis=1).sum()),
        "hand_path_rad": float(np.linalg.norm(np.diff(np.asarray(hand_rows, np.float64), axis=0), axis=1).sum()),
    }


def _ood_reference(ref_ds: Path, stat_path: Path, H: int) -> dict[str, Any]:
    """Window statistics of every H-frame window of a TRAINING dataset's annotation/train episodes."""
    import hashlib

    stat = json.loads(stat_path.read_text())
    p01 = np.asarray(stat["state_01"], np.float32)[None]
    p99 = np.asarray(stat["state_99"], np.float32)[None]
    files = sorted((ref_ds / "annotation" / "train").glob("*.json"))
    if not files:
        raise SystemExit(f"--ood_ref_dataset {ref_ds}: no annotation/train/*.json")
    vals: dict[str, list[float]] = {k: [] for k in OOD_METRICS}
    for p in files:
        ann = json.loads(p.read_text())
        cart = np.asarray(ann["observation.state.cartesian_position"], np.float32)
        grip = np.asarray(ann["observation.state.gripper_position"], np.float32).reshape(len(cart), -1)
        cond = np.concatenate([cart, grip], axis=-1)
        eef = np.asarray(ann["observation.state.raw_eef_pos"], np.float64)
        hand = np.asarray(ann["observation.state.raw_hand_qpos"], np.float64)
        for s in range(len(cond) - H):
            w = _window_stats(cond[s: s + H + 1], eef[s: s + H + 1], hand[s: s + H + 1], p01, p99)
            for k in OOD_METRICS:
                vals[k].append(w[k])
    arrs = {k: np.sort(np.asarray(v, np.float64)) for k, v in vals.items()}
    qs = (0.1, 1, 5, 50, 95, 99, 99.9)
    return {
        "ref_dataset_dir": str(ref_ds), "stat": str(stat_path),
        "stat_sha1": hashlib.sha1(stat_path.read_bytes()).hexdigest(), "horizon": int(H),
        "episodes": len(files), "windows": int(len(arrs[OOD_METRICS[0]])),
        "quantiles": {k: {f"p{q:g}": _r(np.percentile(a, q)) for q in qs} | {"min": _r(a[0]), "max": _r(a[-1])}
                      for k, a in arrs.items()},
        "p01": p01, "p99": p99, "sorted": arrs,
    }


def _ood_scores(cond_rows, eef_rows, hand_rows, ref: dict[str, Any]) -> dict[str, Any]:
    w = _window_stats(cond_rows, eef_rows, hand_rows, ref["p01"], ref["p99"])
    out: dict[str, Any] = {}
    flags = []
    for k in OOD_METRICS:
        a = ref["sorted"][k]
        pct = 100.0 * np.searchsorted(a, w[k], side="right") / len(a)
        out[f"wm_{k}"] = _r(w[k])
        out[f"wm_{k}_pct"] = _r(pct, 3)
        if not OOD_PCT_LO <= pct <= OOD_PCT_HI:
            flags.append(k)
    out["ood_flags"] = flags
    return out


def _settings_mismatch(old: dict[str, Any] | None, new: dict[str, Any]) -> list[str]:
    """Keys in which an existing file's settings make it unusable for this run (empty: reuse it)."""
    if not old:
        return ["no settings stored (made by an older version of this script)"]
    bad = [k for k in CONTENT_SETTINGS if json.dumps(old.get(k), sort_keys=True) != json.dumps(new.get(k), sort_keys=True)]
    for k in ("replay_tol", "latent_tol"):  # a file checked with a looser tolerance does not satisfy a stricter one
        if old.get(k) is None or float(old[k]) > float(new[k]):
            bad.append(k)
    for k in ("allow_latent_mismatch", "allow_blas_mismatch"):
        if old.get(k) and not new.get(k):
            bad.append(k)
    if new.get("save_frames") and not old.get("save_frames"):
        bad.append("save_frames")
    return bad


def _contact_sheet(path: Path, anchor_frames: dict[str, np.ndarray], frames: np.ndarray, branches: list[str],
                   cams: list[str], motion: list[dict], anchor: int, frame_ids: list[int], px: int) -> None:
    """JPEG grid: rows = branches, columns = anchor frame + H frames, each cell the cameras side by side."""
    from PIL import Image, ImageDraw

    K, H = frames.shape[:2]
    cell_w, cell_h, gap, label_w, head_h = px * len(cams), px, 2, 190, 30

    def tile(views) -> Image.Image:
        return Image.fromarray(np.concatenate(
            [np.asarray(Image.fromarray(np.asarray(v)).resize((px, px), Image.BILINEAR)) for v in views], axis=1))

    img = Image.new("RGB", (label_w + (H + 1) * (cell_w + gap), head_h + K * (cell_h + gap)), (255, 255, 255))
    dr = ImageDraw.Draw(img)
    dr.text((4, 3), f"anchor {anchor}; cells: {' | '.join(cams)}", fill=(0, 0, 0))
    for j, txt in enumerate([f"frame {anchor} (anchor)"] + [f"frame {f} (+{f - anchor})" for f in frame_ids]):
        dr.text((label_w + j * (cell_w + gap) + 2, 16), txt, fill=(0, 0, 0))
    anchor_tile = tile([anchor_frames[c] for c in cams])
    for k, name in enumerate(branches):
        y = head_h + k * (cell_h + gap)
        m = motion[k]
        lines = [name, f"tcp disp {m['tcp_disp_end_m']:.3f} m", f"rot {m['rot_change_end_rad']:.2f} rad",
                 f"hand change {m['hand_change_end_l2_rad']:.2f} rad", f"obj contact steps {m['object_contact_steps']}"]
        if name in OOD_PROBES:
            lines.append("(OOD probe)")
        for i, line in enumerate(lines):
            dr.text((4, y + 4 + 14 * i), line, fill=(0, 0, 0))
        img.paste(anchor_tile, (label_w, y))
        for h in range(H):
            img.paste(tile([frames[k, h, ci] for ci in range(len(cams))]), (label_w + (h + 1) * (cell_w + gap), y))
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    img.save(tmp, "JPEG", quality=88)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# branch policies
# ---------------------------------------------------------------------------


def make_policy(name: str, env, obs_a: dict[str, Any], ctx: dict[str, Any]) -> tuple[Callable, dict[str, Any], Any]:
    """-> (act(obs) -> action, branch info, explorer or None). Called right after restoring the anchor."""
    a, n = ctx["anchor"], ctx["n_steps"]
    d = ctx["down_sample"]
    if name == "orig":
        rec = ctx["actions"][d * a: d * a + n]
        if len(rec) != n:
            raise ValueError(f"episode has {len(ctx['actions'])} actions; orig needs steps {d * a}..{d * a + n - 1}")
        it = iter(rec)
        return (lambda obs: np.asarray(next(it), dtype=np.float64)), {"source": "recorded actions"}, None
    if name == "hold":
        return (lambda obs: env.neutral_action()), {"source": "env.neutral_action()"}, None
    if name == "hand_toggle":
        sl, basis, opn, ci = _closure_tools(env)
        lo, hi = ctx["closure_levels"]
        spec = env.action_spec
        h_cur = np.asarray(env.neutral_action(), np.float64)[sl].copy()  # commanded hand, action units
        c_now = _closure_coef(h_cur, basis, opn, ci)
        closed_now = bool(np.clip(c_now, -1.0, 1.0) > 0.5 * (lo + hi))  # RandomExplorer's rule
        level = lo if closed_now else hi
        h_tgt = np.clip(h_cur + basis[ci] * (level - c_now), np.asarray(spec.low)[sl], np.asarray(spec.high)[sl])
        meas_u = env.hand_to_action(np.asarray(obs_a["state"]["hand_qpos"], np.float64))
        ramp = max(0, int(ctx.get("toggle_ramp_steps", 0)))
        step = iter(range(1, 10**9))

        def act(obs):
            u = np.asarray(env.neutral_action(), np.float64)
            w = 1.0 if ramp == 0 else min(1.0, next(step) / ramp)  # linear ramp of the hand target (0: one step)
            u[sl] = h_cur + w * (h_tgt - h_cur)
            return u

        info = {
            "source": "neutral arm + closure synergy " + (f"ramp over {ramp} steps" if ramp else "step"),
            "direction": "open" if closed_now else "close",
            "closure_commanded_now": _r(c_now),
            "closure_measured_now": _r(_closure_coef(meas_u, basis, opn, ci)),
            "closure_target_level": float(level),
            "closure_levels": [float(lo), float(hi)],
            "hand_target_change_max_units": _r(np.max(np.abs(h_tgt - h_cur))),
            "hand_target_change_max_rad": _r(np.max(np.abs(env.action_to_hand(h_tgt) - env.action_to_hand(h_cur)))),
        }
        return act, info, None
    if name == "orig_hand_toggle":
        lock = ctx.get("lockstep")
        if lock is None:
            raise RuntimeError("orig_hand_toggle needs the episode's explorer re-run in lockstep")
        ex = _fork_explorer(lock, env, None)  # the recorded episode's own random stream
        hands = getattr(ex, "_hands", None)
        if not hands or len(hands) != 1 or hands[0].mode != "synergy" or hands[0].mean is None:
            raise ValueError("orig_hand_toggle needs a RandomExplorer with one hand in synergy mode")
        h = hands[0]
        lo, hi = ex.hand_closure_levels
        was_closed = bool(h.closed)
        c_now = float(np.clip(h.mean + h.c, -1.0, 1.0)[h.closure])
        # the explorer's own toggle (_hand_action), forced at the anchor; the random draws stay aligned with orig
        h.closed = not was_closed
        h.toggles += 1
        h.mean[h.closure] = hi if h.closed else lo
        info = {"source": "episode explorer forked at the anchor with its own random stream, closure synergy "
                          "toggled at the anchor",
                "direction": "open" if was_closed else "close", "closure_coef_now": _r(c_now),
                "closure_target_level": float(hi if h.closed else lo), "closure_levels": [float(lo), float(hi)]}
        return ex.act, info, ex
    if name in RAND_BRANCHES or name == "rand_a_orig_hand":
        src = "rand_a" if name == "rand_a_orig_hand" else name
        seed = _branch_seed(ctx["seed"], ctx["episode_seed"], a, src)
        if ctx["rand_mode"] == "fork":
            lock = ctx.get("lockstep")
            if lock is None:
                raise RuntimeError("--rand_mode fork needs the episode's explorer re-run in lockstep")
            ex = _fork_explorer(lock, env, seed)
            info = {"source": f"episode explorer {ctx['explorer_name']!r} forked at the anchor, new RNG",
                    "seed": seed, "rand_mode": "fork",
                    "next_pull_redraw_env_step": getattr(ex, "_next_anchor_t", None)}
        else:
            ex = _make_explorer(ctx["explorer_name"], ctx["explorer_kwargs"], ctx["explorer_module"], seed)
            state = {k: np.asarray(v).copy() for k, v in obs_a["state"].items()}
            if ctx["rand_start_pose"] == "episode":  # pull toward start TCP (+ anchor-box offset), as when collecting
                state["eef_pos"] = np.asarray(ctx["start_state"]["eef_pos"], np.float32).copy()
                state["eef_quat"] = np.asarray(ctx["start_state"]["eef_quat"], np.float32).copy()
            pseudo = {"images": obs_a["images"], "state": state, "language": obs_a.get("language", "")}
            # base.Explorer.reset reseeds the RNG from the context seed (default_rng(seed + 1_000_003))
            ex.reset(env, pseudo, {"seed": seed, "episode_id": ctx["episode_id"], "horizon": n,
                                   "branch": name, "anchor": a})
            info = {"source": f"fresh explorer {ctx['explorer_name']!r} reset at the anchor", "seed": seed,
                    "rand_mode": "fresh", "start_pose": ctx["rand_start_pose"]}
        if name != "rand_a_orig_hand":
            return ex.act, info, ex
        hands = env.action_spec.parts_of_kind("hand")
        rec = ctx["actions"][d * a: d * a + n]
        if not hands or len(rec) != n:
            raise ValueError("rand_a_orig_hand needs a hand action part and the recorded actions of the horizon")
        hsl = [env.action_spec.slice(p) for p in hands]
        it = iter(rec)

        def act_mix(obs):
            u = np.asarray(ex.act(obs), np.float64).copy()
            r = np.asarray(next(it), np.float64)
            for s in hsl:
                u[s] = r[s]  # the explorer's hand commands do not depend on the state: recorded = orig's
            return u

        info = {**info, "source": info["source"] + "; arm of rand_a (same seed), hand = recorded actions"}
        return act_mix, info, ex
    raise ValueError(f"unknown branch {name!r}; choose from {ALL_BRANCHES}")


# ---------------------------------------------------------------------------
# one anchor
# ---------------------------------------------------------------------------


def _motion(states_env: dict[str, np.ndarray], closure: tuple | None, env, contacts: dict[str, np.ndarray]) -> dict:
    from scipy.spatial.transform import Rotation as R

    p = states_env["eef_pos"].astype(np.float64)
    disp = np.linalg.norm(p - p[0], axis=1)
    rot = (R.from_quat(states_env["eef_quat"][0].astype(np.float64)).inv()
           * R.from_quat(states_env["eef_quat"].astype(np.float64))).magnitude()
    hq = states_env["hand_qpos"].astype(np.float64)
    dh = hq[-1] - hq[0]
    ht = states_env["hand_target"].astype(np.float64)
    out = {
        "tcp_disp_end_m": _r(disp[-1]),
        "tcp_disp_max_m": _r(disp.max()),
        "tcp_path_m": _r(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()),
        "rot_change_end_rad": _r(rot[-1]),
        "rot_change_max_rad": _r(rot.max()),
        "hand_change_end_l2_rad": _r(np.linalg.norm(dh)),
        "hand_change_end_maxabs_rad": _r(np.abs(dh).max()),
        "hand_path_l2_rad": _r(np.linalg.norm(np.diff(hq, axis=0), axis=1).sum()),
        "hand_target_change_end_maxabs_rad": _r(np.abs(ht[-1] - ht[0]).max()),
        "object_contact_steps": int((contacts["hand_object_contacts"] > 0).sum()),
        "static_contact_steps": int((contacts["hand_static_contacts"] > 0).sum()),
        "hand_limit_excess_max_rad": _r(np.nanmax(contacts["hand_limit_excess"])),
        "success_steps": int(contacts["success"].sum()),
        "failure_steps": int(contacts["failure"].sum()),
    }
    if closure is not None:
        _, basis, opn, ci = closure
        c0 = _closure_coef(env.hand_to_action(hq[0]), basis, opn, ci)
        c1 = _closure_coef(env.hand_to_action(hq[-1]), basis, opn, ci)
        out.update(closure_measured_start=_r(c0), closure_measured_end=_r(c1), closure_measured_change=_r(c1 - c0))
    return out


def run_anchor(env, encoder, obs_a: dict[str, Any], ctx: dict[str, Any], orig_dev: DevTracker,
               traj: dict[str, np.ndarray]) -> tuple[dict[str, Any], dict[str, Any]]:
    """All branches from the current env state (= anchor frame). Returns (output dict, restored obs)."""
    import torch

    t0 = time.time()
    a, H, d = ctx["anchor"], ctx["horizon"], ctx["down_sample"]
    n = d * H
    cams = ctx["cams"]
    branches = ctx["branches"]
    K = len(branches)
    check = True
    anchor_frames = {c: np.asarray(csd._frame(obs_a, c, d * a, check)) for c in cams}
    anchor_state = {k: np.asarray(v).copy() for k, v in obs_a["state"].items()}
    snap = env.snapshot()
    try:
        closure = _closure_tools(env)
    except ValueError:
        closure = None

    frames = np.zeros((K, H, len(cams)) + anchor_frames[cams[0]].shape, dtype=np.uint8)
    wm_states: list[list[dict]] = []
    env_states: list[list[dict]] = []
    actions = np.zeros((K, n, env.action_spec.dim), dtype=np.float64)
    ckeys = ("hand_object_contacts", "hand_static_contacts", "hand_limit_excess", "success", "failure")
    cdt = {"hand_object_contacts": np.int32, "hand_static_contacts": np.int32, "hand_limit_excess": np.float32,
           "success": bool, "failure": bool}
    contacts = {k: np.zeros((K, n), dtype=cdt[k]) for k in ckeys}
    infos, sim_seconds = [], []
    lock = ctx.get("lockstep")
    ep_horizon = int(ctx["episode_horizon"])
    for bi, name in enumerate(branches):
        tb = time.time()
        obs = env.restore(snap)
        act, binfo, explorer = make_policy(name, env, obs, ctx)
        binfo = {"role": "ood_probe" if name in OOD_PROBES else "in_distribution", "type": BRANCH_TYPES[name],
                 **binfo}
        # orig: the lockstep explorer's copy must keep reproducing the recorded actions over the horizon
        shadow = _fork_explorer(lock, env, None) if (name == "orig" and lock is not None) else None
        tracked = explorer if explorer is not None else shadow
        tog0 = _toggles(tracked)
        wms, envs = [], [obs["state"]]
        for j in range(n):
            u = np.asarray(act(obs), dtype=np.float64)
            if shadow is not None:
                orig_dev.add("explorer_action", np.asarray(shadow.act(obs), np.float64), u,
                             {"env_step": int(d * a + j)})
            nobs, rew, done, info = env.step(u)
            info["t"], info["last_step"] = d * a + j, (d * a + j == ep_horizon - 1) or bool(done)
            t_ep = d * a + j + 1  # env step index within the recorded episode
            # read the frames right after the step, as the collector does (before any explorer callback)
            if (j + 1) % d == 0:
                h = (j + 1) // d - 1
                for ci_, c in enumerate(cams):
                    frames[bi, h, ci_] = csd._frame(nobs, c, t_ep, check)
                wms.append(nobs["state"])
            if name == "orig":
                orig_dev.check_step(t_ep, nobs, env, traj)
                if (j + 1) % d == 0:
                    orig_dev.check_wm(t_ep // d, nobs["state"], ctx["ann"])
            if explorer is not None:
                explorer.observe(obs, u, nobs, rew, done, info)
            if shadow is not None:
                shadow.observe(obs, u, nobs, rew, done, info)
            actions[bi, j] = u
            contacts["hand_object_contacts"][bi, j] = int(info.get("hand_object_contacts", -1))
            contacts["hand_static_contacts"][bi, j] = int(info.get("hand_static_contacts", -1))
            contacts["hand_limit_excess"][bi, j] = float(info.get("hand_limit_excess", np.nan))
            contacts["success"][bi, j] = bool(info.get("success", False))
            contacts["failure"][bi, j] = bool(info.get("failure", False))
            envs.append(nobs["state"])
            obs = nobs
            if done:
                raise RuntimeError(f"env reported done at branch {name} step {j}; "
                                   "branches need continue_after_failure=True")
        if tog0 is not None:
            # closure toggles the explorer drew itself during the branch (orig_hand_toggle's forced one excluded);
            # orig and orig_hand_toggle share the random stream, so they toggle at the same steps
            binfo["explorer_closure_toggles_in_horizon"] = [x - y for x, y in zip(_toggles(tracked), tog0)]
        wm_states.append(wms)
        env_states.append(envs)
        infos.append(binfo)
        sim_seconds.append(time.time() - tb)
    obs_back = env.restore(snap)

    # --- conditioning (writer's code path) ---
    cond = np.stack([_cond(w, ctx["cond_spec"], ctx["rotation_repr"]) for w in wm_states])  # [K, H, 22]
    anchor_cond = _cond([anchor_state], ctx["cond_spec"], ctx["rotation_repr"])[0]
    states = {k: np.stack([np.stack([np.asarray(s[k], np.float32) for s in w]) for w in wm_states])
              for k in anchor_state}
    states_env = {k: np.stack([np.stack([np.asarray(s[k], np.float32) for s in e]) for e in env_states])
                  for k in anchor_state}

    # --- latents (writer's SVDLatentEncoder; one call per camera: anchor frame + K*H frames, full chunks) ---
    te = time.time()
    per_cam = []
    for ci_, c in enumerate(cams):
        batch = np.concatenate([anchor_frames[c][None], frames[:, :, ci_].reshape((K * H,) + frames.shape[3:])])
        per_cam.append(_encode_aligned(encoder, batch))  # (1 + K*H, 4, h/8, w/8) fp16, CPU
    stacked = torch.cat(per_cam, dim=-2)  # cameras stacked along H, dataset / trainer order
    anchor_latent = stacked[0].clone()
    latents = stacked[1:].reshape((K, H) + tuple(stacked.shape[1:])).clone()
    enc_seconds = time.time() - te

    # --- exactness checks ---
    checks: dict[str, Any] = {}
    lat_ds = ctx["lat_ds"]
    tol = float(ctx["latent_tol"])
    problems: list[str] = []
    # the collector encoded each camera's T frames in chunks of `chunk`: its last T % chunk frames went
    # through the VAE in a smaller batch (slightly different fp16 kernels), the others in full chunks
    T_ds = int(lat_ds[cams[0]].shape[0])
    chunk = int(getattr(encoder, "chunk", 16))
    full_end = T_ds - T_ds % chunk
    anc = {}
    for ci_, c in enumerate(cams):
        diff = (per_cam[ci_][0].float() - lat_ds[c][a].float()).abs()
        mx = float(diff.max().item())
        anc[c] = {"max_abs": _r(mx, 9), "mean_abs": _r(diff.mean().item(), 9), "collector_full_chunk": a < full_end}
        if a < full_end and mx > tol:
            problems.append(f"anchor latent camera {c} max |diff| {mx:.3g}")
    checks["anchor_latent"] = anc
    ann = ctx["ann"]
    if "orig" in branches:
        k0 = branches.index("orig")
        in_full = np.arange(a + 1, a + 1 + H) < full_end
        lat = {}
        for ci_, c in enumerate(cams):
            mine = per_cam[ci_][1 + k0 * H: 1 + (k0 + 1) * H].float()
            ref = lat_ds[c][a + 1: a + 1 + H].float()
            diff = (mine - ref).abs()
            per_frame = diff.amax(dim=(1, 2, 3)).numpy().astype(np.float64)
            full_mx = float(per_frame[in_full].max()) if in_full.any() else None
            lat[c] = {"max_abs": _r(diff.max().item(), 9), "mean_abs": _r(diff.mean().item(), 9),
                      "max_abs_per_frame": [_r(x, 9) for x in per_frame],
                      "max_abs_collector_full_chunk_frames": None if full_mx is None else _r(full_mx, 9),
                      "max_abs_collector_partial_chunk_frames": (_r(per_frame[~in_full].max(), 9)
                                                                 if (~in_full).any() else None),
                      "ref_abs_mean": _r(ref.abs().mean().item())}
            if full_mx is not None and full_mx > tol:
                problems.append(f"orig latents camera {c} max |diff| {full_mx:.3g} on frames the collector encoded "
                                f"in full chunks")
        ref_cond = np.concatenate([np.asarray(ann["observation.state.cartesian_position"], np.float32),
                                   np.asarray(ann["observation.state.gripper_position"], np.float32).reshape(
                                       len(ann["observation.state.gripper_position"]), -1)], axis=-1)
        checks["orig"] = {
            **orig_dev.to_json(),
            "cond_max_abs_vs_annotation": _r(_maxabs(cond[k0], ref_cond[a + 1: a + 1 + H]), 9),
            "latent_vs_dataset": lat,
        }
        orig_dev.max.clear()
        orig_dev.where.clear()
        orig_dev.n = 0
    checks["latent_exact"] = not problems
    checks["latent_tol"] = tol
    if problems:
        msg = (f"episode {ctx['episode_id']} anchor {a}: rendered + encoded frames do not reproduce the dataset "
               f"latents (tol {tol:g}): " + "; ".join(problems))
        if not ctx["allow_latent_mismatch"]:
            raise LatentMismatchError(msg)
        logger.warning("%s (--allow_latent_mismatch: kept)", msg)

    # --- motion statistics ---
    rows = int(per_cam[0].shape[-2])
    cam_rows = {c: slice(i * rows, (i + 1) * rows) for i, c in enumerate(cams)}
    lat_f = latents.float()
    anc_f = anchor_latent.float()
    # pairwise mean |latent_k - latent_l| per camera and frame: [n_cams, K, K, H]
    pairwise = torch.stack([(lat_f[:, None, :, :, cam_rows[c]] - lat_f[None, :, :, :, cam_rows[c]]).abs()
                            .mean(dim=(-3, -2, -1)) for c in cams])
    ood_ref = ctx.get("ood_ref")
    motion = []
    for bi, name in enumerate(branches):
        cb = {k: v[bi] for k, v in contacts.items()}
        m = _motion({k: v[bi] for k, v in states_env.items()}, closure, env, cb)
        fr = frames[bi].astype(np.int16)
        m["pixel_mad_end_vs_anchor"] = {c: _r(np.abs(fr[-1, ci_] - anchor_frames[c].astype(np.int16)).mean(), 3)
                                       for ci_, c in enumerate(cams)}
        m["latent_mad_end_vs_anchor"] = _r((lat_f[bi, -1] - anc_f).abs().mean().item())
        for c in cams:
            m[f"latent_mad_end_vs_anchor_{c}"] = _r((lat_f[bi, -1, :, cam_rows[c]] - anc_f[:, cam_rows[c]])
                                                    .abs().mean().item())
        for ref_name in ("orig", "hold"):
            if ref_name in branches and ref_name != name:
                kr = branches.index(ref_name)
                m[f"tcp_dist_end_vs_{ref_name}_m"] = _r(np.linalg.norm(
                    states["eef_pos"][bi, -1].astype(np.float64) - states["eef_pos"][kr, -1]))
                m[f"hand_dist_end_vs_{ref_name}_l2_rad"] = _r(np.linalg.norm(
                    states["hand_qpos"][bi, -1].astype(np.float64) - states["hand_qpos"][kr, -1]))
                m[f"latent_mad_vs_{ref_name}"] = [_r(x) for x in (lat_f[bi] - lat_f[kr]).abs()
                                                  .mean(dim=(1, 2, 3)).tolist()]
                for ci_, c in enumerate(cams):
                    m[f"latent_mad_vs_{ref_name}_{c}"] = [_r(x) for x in pairwise[ci_, bi, kr].tolist()]
                frr = frames[kr].astype(np.int16)
                m[f"pixel_mad_vs_{ref_name}"] = {c: _r(np.abs(fr[:, ci_] - frr[:, ci_]).mean(), 3)
                                                for ci_, c in enumerate(cams)}
        if ood_ref is not None:
            m.update(_ood_scores(np.concatenate([anchor_cond[None], cond[bi]]),
                                 np.concatenate([anchor_state["eef_pos"][None], states["eef_pos"][bi]]),
                                 np.concatenate([anchor_state["hand_qpos"][None], states["hand_qpos"][bi]]), ood_ref))
        m["sim_seconds"] = _r(sim_seconds[bi], 3)
        motion.append(m)
    pairs = {}
    for pname, x, y in CONTRAST_PAIRS:
        if x in branches and y in branches:
            pairs.setdefault(pname, []).append([x, y])
    rand_idx = [branches.index(b) for b in RAND_BRANCHES if b in branches]
    diversity = {
        "pairwise_latent_mad_end": {c: [[_r(v) for v in row] for row in pairwise[ci_, :, :, -1].tolist()]
                                    for ci_, c in enumerate(cams)},
        "pairwise_latent_mad_mean": {c: [[_r(v) for v in row] for row in pairwise[ci_].mean(dim=-1).tolist()]
                                     for ci_, c in enumerate(cams)},
    }
    if len(rand_idx) >= 2:
        rr = [(i, j) for ii, i in enumerate(rand_idx) for j in rand_idx[ii + 1:]]
        diversity["rand_rand_latent_mad_end"] = {c: _r(np.mean([pairwise[ci_, i, j, -1].item() for i, j in rr]))
                                                 for ci_, c in enumerate(cams)}
        diversity["rand_rand_tcp_dist_end_m"] = _r(np.mean([np.linalg.norm(
            states["eef_pos"][i, -1].astype(np.float64) - states["eef_pos"][j, -1]) for i, j in rr]))

    seconds = time.time() - t0
    out = {
        "episode_id": ctx["episode_id"],
        "split": ctx["split"],
        "episode_seed": ctx["episode_seed"],
        "dataset_dir": ctx["dataset_dir"],
        "anchor": a,
        "horizon": H,
        "down_sample": d,
        "frame_ids": list(range(a + 1, a + H + 1)),
        "env_steps": [d * f for f in range(a + 1, a + H + 1)],
        "branches": list(branches),
        "branch_types": [BRANCH_TYPES[b] for b in branches],
        "in_distribution_by_design": [b not in OOD_PROBES for b in branches],
        "contrast_pairs": pairs,
        "camera_order": list(cams),
        "latent_layout": ", ".join(f"{c} rows {i * rows}-{(i + 1) * rows - 1}" for i, c in enumerate(cams)),
        "latents": latents,
        "anchor_latent": anchor_latent,
        "cond": torch.from_numpy(cond),
        "anchor_cond": torch.from_numpy(anchor_cond),
        "states": {k: torch.from_numpy(v) for k, v in states.items()},
        "states_env": {k: torch.from_numpy(v) for k, v in states_env.items()},
        "anchor_state": {k: torch.from_numpy(np.asarray(v, np.float32)) for k, v in anchor_state.items()},
        "actions": torch.from_numpy(actions),
        "contacts": {k: torch.from_numpy(v) for k, v in contacts.items()},
        "branch_info": infos,
        "motion": motion,
        "pairwise_latent_mad": pairwise,
        "diversity": diversity,
        "checks": checks,
        "timing": {"seconds": _r(seconds, 3), "sim_seconds": _r(sum(sim_seconds), 3),
                   "encode_seconds": _r(enc_seconds, 3)},
    }
    if ctx["save_frames"]:
        out["frames"] = torch.from_numpy(frames)
    # popped before saving: the contact sheet needs the frames whether or not they are stored
    out["_sheet"] = (anchor_frames, frames)
    return out, obs_back


# ---------------------------------------------------------------------------
# one episode
# ---------------------------------------------------------------------------


def _record(out: dict[str, Any], path: Path) -> dict[str, Any]:
    return {
        "episode_id": out["episode_id"], "split": out["split"], "episode_seed": out["episode_seed"],
        "anchor": out["anchor"], "horizon": out["horizon"], "branches": out["branches"],
        "branch_types": out["branch_types"], "in_distribution_by_design": out["in_distribution_by_design"],
        "contrast_pairs": out["contrast_pairs"], "file": str(path), "settings": out["settings"],
        "checks": out["checks"], "branch_info": out["branch_info"],
        "motion": {b: m for b, m in zip(out["branches"], out["motion"])}, "diversity": out["diversity"],
        "timing": out["timing"],
    }


def _check_blas(ep_meta: dict[str, Any], allow: bool, episode_id: str) -> dict[str, Any]:
    rec = ep_meta.get("blas_thread_env") or {}
    now = {k: os.environ.get(k) for k in rec}
    if rec and now != rec:
        msg = (f"episode {episode_id}: BLAS thread settings {now} differ from the collection's {rec}; DexJoCo "
               f"replay is only bit-exact with the same values (export them before starting)")
        if not allow:
            raise ReplayMismatchError(msg)
        logger.warning("%s", msg)
    return {"collection": rec, "now": now}


def process_episode(env, encoder, job: dict[str, Any], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    import torch

    t_ep = time.time()
    ds = Path(cfg["dataset_dir"])
    ep = job["episode_id"]
    with open(job["ann_path"]) as f:
        ann = json.load(f)
    ex_dir = ds / ann.get("extras_dir", f"extras/{ep}")
    traj = dict(np.load(ex_dir / "traj.npz"))
    ep_meta = json.loads((ex_dir / "ep_meta.json").read_text()) if (ex_dir / "ep_meta.json").exists() else {}
    blas = _check_blas(ep_meta, cfg["allow_blas_mismatch"], ep)

    # --- consistency of the episode with the env we built ---
    for key in ("env_kwargs", "image_size"):
        if key in ann and ann[key] != cfg["dataset_info"].get(key):
            raise ValueError(f"episode {ep}: annotation {key} {ann[key]} differs from meta/dataset_info.json "
                             f"{cfg['dataset_info'].get(key)}")
    cams = [s["cam"] for s in ann["latent_videos"]]
    if sorted(cams) != sorted(env.camera_names):
        raise ValueError(f"episode {ep}: latent cameras {cams} vs env cameras {list(env.camera_names)}")
    rotation_repr = ann.get("rotation_repr", "axisangle_rel")
    if rotation_repr == "axisangle_rel" and list(ann.get("rotation_ref_quat_xyzw") or ROT_REF_QUAT_XYZW) != \
            list(ROT_REF_QUAT_XYZW):
        raise ValueError(f"episode {ep}: rotation_ref_quat_xyzw {ann.get('rotation_ref_quat_xyzw')} differs from "
                         f"the writer's {list(ROT_REF_QUAT_XYZW)}")
    cond_spec = env.conditioning_spec()
    if ann.get("conditioning_spec") is not None and json.loads(json.dumps(cond_spec)) != ann["conditioning_spec"]:
        raise ValueError(f"episode {ep}: env.conditioning_spec() {cond_spec} != annotation {ann['conditioning_spec']}")
    d = int(ann.get("down_sample_from_env", cfg["dataset_info"]["down_sample_from_env"]))
    T = len(ann["observation.state.cartesian_position"])
    if "wm_frame_env_steps" in traj and not np.array_equal(traj["wm_frame_env_steps"], d * np.arange(T)):
        raise ValueError(f"episode {ep}: wm_frame_env_steps is not {d} * arange({T})")
    actions = np.asarray(traj["actions"])
    if actions.dtype != np.float64:
        logger.warning("episode %s: actions are %s, not float64: replay may not be exact", ep, actions.dtype)
    anchors = sorted(job["anchors"])
    H = int(cfg["horizon"])
    for a in anchors:
        if a + H > T - 1 or d * (a + H) > len(actions):
            raise ValueError(f"episode {ep}: anchor {a} + horizon {H} exceeds the episode ({T} WM frames)")
    lat_ds = {s["cam"]: torch.load(ds / s["latent_video_path"], map_location="cpu") for s in ann["latent_videos"]}

    ctx_base = {
        "episode_id": ep, "split": job["split"], "episode_seed": int(ann["episode_seed"]),
        "dataset_dir": str(ds), "horizon": H, "down_sample": d, "n_steps": d * H, "cams": cams,
        "branches": list(cfg["branches"]), "actions": actions, "ann": ann, "lat_ds": lat_ds,
        "cond_spec": cond_spec, "rotation_repr": rotation_repr, "seed": int(cfg["seed"]),
        "explorer_name": cfg["explorer_name"], "explorer_kwargs": cfg["explorer_kwargs"],
        "explorer_module": cfg["explorer_module"], "rand_mode": cfg["rand_mode"],
        "closure_levels": tuple(ann.get("explorer_info", {}).get("hand_closure_levels")
                                or cfg["explorer_kwargs"].get("hand_closure_levels") or (-0.5, 0.8)),
        "rand_start_pose": cfg["rand_start_pose"], "save_frames": cfg["save_frames"],
        "toggle_ramp_steps": cfg["toggle_ramp_steps"], "latent_tol": cfg["latent_tol"],
        "allow_latent_mismatch": cfg["allow_latent_mismatch"], "ood_ref": cfg.get("ood_ref"),
        # the collector's context["horizon"]: the episode ran to it unless the env ended it early
        "episode_horizon": int(ann.get("episode_env_steps") or len(actions)),
        "start_state": {"eef_pos": traj["state_eef_pos"][0], "eef_quat": traj["state_eef_quat"][0]},
    }

    # --- replay ---
    tr = time.time()
    obs = env.reset(seed=int(ann["episode_seed"]))
    for _ in range(int(cfg["settle_steps"])):
        obs = env.step(env.neutral_action())[0]
    rep = DevTracker(cfg["replay_tol"], "recorded-action", ep)
    orig_dev = DevTracker(cfg["replay_tol"], "orig-branch", ep)
    rep.check_step(0, obs, env, traj)
    rep.check_wm(0, obs["state"], ann)
    wm_states = [obs["state"]]
    full = bool(cfg["full_episode_check"])
    full_frames = {c: [np.asarray(csd._frame(obs, c, 0, True))] for c in cams} if full else None
    lock = None
    if _needs_lockstep(list(cfg["branches"]), cfg["rand_mode"]):
        # the dataset's explorer, reset as the collector does (after frame 0; base.reset reseeds its RNG from
        # the episode seed, so the constructor seed is irrelevant); every action must equal the recorded one
        lock = _make_explorer(cfg["explorer_name"], cfg["explorer_kwargs"], cfg["explorer_module"], 0)
        lock.reset(env, obs, {"seed": int(ann["episode_seed"]), "episode_id": ep,
                              "horizon": ctx_base["episode_horizon"]})
    ctx_base["lockstep"] = lock
    end = len(actions) if full else d * anchors[-1]
    ref_cond = np.concatenate([np.asarray(ann["observation.state.cartesian_position"], np.float32),
                               np.asarray(ann["observation.state.gripper_position"], np.float32).reshape(T, -1)],
                              axis=-1)
    outputs, anchor_seconds = [], 0.0
    t = 0
    while True:
        if t % d == 0 and t // d in anchors:
            a = t // d
            # conditioning of every WM frame up to the anchor, built by the writer's code path
            rep.add("ann_cond", _cond(wm_states, cond_spec, rotation_repr), ref_cond[: a + 1], {"wm_frames": f"0..{a}"})
            replay_snapshot = rep.to_json()
            ta = time.time()
            out, obs = run_anchor(env, encoder, obs, {**ctx_base, "anchor": a}, orig_dev, traj)
            anchor_seconds += time.time() - ta
            out["checks"]["replay"] = {**replay_snapshot, "blas": blas, "replayed_env_steps": int(t),
                                       "explorer_lockstep": lock is not None}
            outputs.append(out)
        if t >= end:
            break
        if lock is not None:
            rep.add("explorer_action", np.asarray(lock.act(obs), np.float64), actions[t], {"env_step": int(t)})
        nobs, rew, done, info = env.step(actions[t])
        if lock is not None:
            info["t"], info["last_step"] = t, (t == ctx_base["episode_horizon"] - 1) or bool(done)
            lock.observe(obs, actions[t], nobs, rew, done, info)
        obs = nobs
        t += 1
        rep.check_step(t, obs, env, traj)
        if t % d == 0:
            wm_states.append(obs["state"])
            rep.check_wm(t // d, obs["state"], ann)
            if full:
                for c in cams:
                    full_frames[c].append(np.asarray(csd._frame(obs, c, t, True)))
    replay_seconds = time.time() - tr - anchor_seconds

    full_check = None
    if full:
        full_check = {"replay": rep.to_json(), "latent_vs_dataset": {}}
        bad = []
        for c in cams:
            lat = encoder.encode(np.stack(full_frames[c]))  # the collector's exact call: all frames, chunk 16
            diff = (lat.float() - lat_ds[c].float()).abs()
            mx = float(diff.max().item())
            full_check["latent_vs_dataset"][c] = {"max_abs": _r(mx, 9), "mean_abs": _r(diff.mean().item(), 9),
                                                  "bit_exact": bool(torch.equal(lat, lat_ds[c]))}
            if mx > float(cfg["latent_tol"]):
                bad.append(f"camera {c} max |diff| {mx:.3g}")
        if bad:
            msg = (f"episode {ep}: full-episode re-encode does not reproduce the dataset latents "
                   f"(tol {cfg['latent_tol']:g}): " + "; ".join(bad))
            if not cfg["allow_latent_mismatch"]:
                raise LatentMismatchError(msg)
            logger.warning("%s (--allow_latent_mismatch: kept)", msg)

    out_dir = Path(cfg["out_dir"])
    records = []
    for out in outputs:
        if full_check is not None:
            out["checks"]["full_episode"] = full_check
        out["timing"]["episode_replay_seconds"] = _r(replay_seconds, 3)
        out["timing"]["episode_seconds"] = _r(time.time() - t_ep, 3)
        out["settings"] = cfg["settings"]
        anchor_frames, frames = out.pop("_sheet")
        path = out_dir / f"{ep}_a{out['anchor']:02d}.pt"
        out["record"] = _record(out, path)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        torch.save(out, tmp)
        tmp.replace(path)
        if cfg["contact_sheet"]:
            _contact_sheet(path.with_suffix(".jpg"), anchor_frames, frames, out["branches"], out["camera_order"],
                           out["motion"], out["anchor"], out["frame_ids"], int(cfg["sheet_px"]))
        records.append(out["record"])
        o = out["checks"].get("orig", {})
        logger.info("episode %s anchor %d: %.1fs; replay max dev %.2e, orig max dev %s, orig latent max (full-chunk "
                    "frames) %s, anchor latent max %s; %s",
                    ep, out["anchor"], out["timing"]["seconds"], out["checks"]["replay"]["overall_max_abs"],
                    o.get("overall_max_abs"),
                    {c: v["max_abs_collector_full_chunk_frames"] for c, v in o.get("latent_vs_dataset", {}).items()},
                    {c: v["max_abs"] for c, v in out["checks"]["anchor_latent"].items()},
                    ", ".join(f"{b}: tcp {m['tcp_disp_end_m']:.3f} m hand {m['hand_change_end_l2_rad']:.2f}"
                              for b, m in zip(out["branches"], out["motion"])))
    return records


# ---------------------------------------------------------------------------
# workers
# ---------------------------------------------------------------------------


def _build_env(cfg: dict[str, Any]):
    """The collector's env construction (csd._build_env) with its renderer-failure retries."""
    for k in range(1, csd.ENV_BUILD_TRIES + 1):
        try:
            return csd._build_env({"env": copy.deepcopy(cfg["env"])}, None)
        except Exception as exc:
            if k == csd.ENV_BUILD_TRIES or not csd._is_render_failure(exc):
                raise
            logger.warning("building the env failed with a renderer error (try %d/%d): %r", k, csd.ENV_BUILD_TRIES, exc)
            time.sleep(csd.ENV_BUILD_RETRY_S)


def _worker(payload):
    wid, jobs, cfg = payload
    os.environ.setdefault("MUJOCO_GL", "egl")
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s [w{wid}] %(levelname)s: %(message)s")
    try:
        from openworld.datasets.wm_writer import SVDLatentEncoder

        h, w = cfg["latent_size"]
        encoder = SVDLatentEncoder(cfg["svd_path"], device=cfg["device"], target_h=int(h), target_w=int(w))
        try:
            import torch

            gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else None
        except Exception:  # noqa: BLE001 - provenance is best effort
            gpu = None
        prov = {**cfg["settings"]["provenance"], "gpu": gpu}
        cfg = {**cfg, "settings": {**cfg["settings"], "provenance": prov}}  # a copy: in-process runs share cfg
    except Exception as exc:
        logger.error("worker setup failed: %s\n%s", exc, traceback.format_exc())
        out = [{"episode_id": j["episode_id"], "error": f"worker setup: {exc!r}"} for j in jobs]
        for r in out:
            report_progress(r)
        return out
    env, results = None, []
    for job in jobs:
        attempt = int(job.get("attempt", 1))
        t0 = time.time()
        while True:
            try:
                if env is None:
                    env = _build_env(cfg)
                recs = process_episode(env, encoder, job, cfg)
                r = {"episode_id": job["episode_id"], "records": recs, "seconds": _r(time.time() - t0, 2)}
                break
            except Exception as exc:
                # a latent mismatch may come from a corrupted (non-constant) frame: retried like a renderer failure
                render = csd._is_render_failure(exc) or isinstance(exc, LatentMismatchError)
                retry = render and attempt < MAX_ATTEMPTS
                logger.error("episode %s failed (attempt %d%s): %s\n%s", job["episode_id"], attempt,
                             ", rebuilding the env and retrying" if retry else "", exc, traceback.format_exc())
                if render and env is not None:
                    try:
                        env.close()
                    except Exception:  # noqa: BLE001 - replaced anyway
                        pass
                    env = None
                if not retry:
                    r = {"episode_id": job["episode_id"], "error": repr(exc),
                         "error_type": type(exc).__name__}
                    break
                attempt += 1
        if attempt > 1:
            r["attempts"] = attempt
        results.append(r)
        report_progress(r)
    if env is not None:
        env.close()
    return results


def run_jobs(jobs: list[dict[str, Any]], cfg: dict[str, Any], num_workers: int, in_process: bool) -> dict[str, Any]:
    """Run episode jobs in spawned workers; re-run the unfinished episodes of a worker that died."""
    results: dict[str, Any] = {}
    todo = list(jobs)
    empty_rounds = 0
    while todo:
        n = max(1, min(num_workers, len(todo)))
        chunks = [todo[w::n] for w in range(n)]
        todo = []
        round_empty, last_err = True, None
        for (wid, chunk, _), res, err in run_chunks(_worker, [(w, chunks[w], cfg) for w in range(n)], n,
                                                     in_process=in_process):
            if err is None:
                round_empty = False
                for r in res:
                    results[r["episode_id"]] = r
                continue
            last_err = err
            finished = {r["episode_id"]: r for r in (getattr(err, "progress", None) or [])}
            round_empty = round_empty and not finished
            results.update(finished)
            missing = [j for j in chunk if j["episode_id"] not in finished]
            if not missing:
                continue
            crashed, rest = missing[0], missing[1:]
            attempt = int(crashed.get("attempt", 1))
            logger.error("worker %d died (%s) during episode %s (attempt %d)", wid, err, crashed["episode_id"], attempt)
            if attempt < MAX_ATTEMPTS:
                todo.append({**crashed, "attempt": attempt + 1})
            else:
                results[crashed["episode_id"]] = {"episode_id": crashed["episode_id"], "attempts": attempt,
                                                  "error": f"worker died: {err!r}"}
            todo += rest
        empty_rounds = empty_rounds + 1 if round_empty else 0
        if todo and empty_rounds >= MAX_EMPTY_CRASH_ROUNDS:
            for j in todo:
                results[j["episode_id"]] = {"episode_id": j["episode_id"],
                                            "error": f"not run: every worker died {empty_rounds} rounds in a row "
                                                     f"(last error {last_err!r})"}
            todo = []
    return results


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def _list_episodes(ds: Path, split: str) -> list[tuple[str, str, Path]]:
    splits = ("train", "val") if split == "all" else (split,)
    out = []
    for s in splits:
        d = ds / "annotation" / s
        if d.is_dir():
            out += [(p.stem, s, p) for p in d.glob("*.json") if p.stem.isdigit()]
    return sorted(out)


def _select(eps: list[tuple[str, str, Path]], spec: str | None) -> list[tuple[str, str, Path]]:
    if spec is None or spec == "all":
        return eps
    s = spec.strip()
    if "," not in s and s.isdigit() and len(s) < 6:
        return eps[: int(s)]
    want = [x.strip() for x in s.split(",") if x.strip()]
    want = [x.zfill(6) if x.isdigit() else x for x in want]
    by_id = {e[0]: e for e in eps}
    missing = [w for w in want if w not in by_id]
    if missing:
        raise SystemExit(f"episodes {missing} not found in the selected split(s)")
    return [by_id[w] for w in want]


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _num_keys(ms: list[dict]) -> list[str]:
    """Scalar numeric keys present in every dict (records of other settings never get this far: resume refuses)."""
    return [k for k, v in ms[0].items() if _is_num(v) and all(_is_num(m.get(k)) for m in ms)]


def _frame_keys(ms: list[dict]) -> list[str]:
    """Per-frame list keys present in every dict with one common length."""
    out = []
    for k, v in ms[0].items():
        if isinstance(v, list) and v and all(_is_num(x) for x in v):
            lists = [m.get(k) for m in ms]
            if all(isinstance(x, list) and len(x) == len(v) for x in lists):
                out.append(k)
    return out


def _dist(vals) -> dict[str, Any]:
    a = np.asarray(vals, np.float64)
    return {"n": int(a.size), "mean": _r(a.mean()), "std": _r(a.std(ddof=1)) if a.size > 1 else 0.0,
            "median": _r(np.median(a)), "p10": _r(np.percentile(a, 10)), "p90": _r(np.percentile(a, 90))}


def _aggregate(records: list[dict[str, Any]], branches: list[str]) -> dict[str, Any]:
    agg: dict[str, Any] = {"per_branch_mean": {}, "per_branch_median": {}, "per_branch_stats": {},
                           "per_branch_mean_by_anchor": {}, "per_branch_ood_flag_counts": {},
                           "toggle_by_direction": {}}
    anchors = sorted({r["anchor"] for r in records})
    for b in branches:
        ms = [r["motion"][b] for r in records if b in r.get("motion", {})]
        if not ms:
            continue
        keys = _num_keys(ms)
        agg["per_branch_mean"][b] = {k: _r(np.mean([m[k] for m in ms])) for k in keys}
        agg["per_branch_median"][b] = {k: _r(np.median([m[k] for m in ms])) for k in keys}
        agg["per_branch_stats"][b] = {k: _dist([m[k] for m in ms]) for k in keys}
        for k in _frame_keys(ms):
            agg["per_branch_mean"][b][k + "_per_frame"] = [_r(x) for x in np.mean([m[k] for m in ms], axis=0)]
        agg["per_branch_mean_by_anchor"][b] = {}
        for a in anchors:
            ma = [r["motion"][b] for r in records if r["anchor"] == a and b in r.get("motion", {})]
            if ma:
                agg["per_branch_mean_by_anchor"][b][str(a)] = {"n": len(ma), **{k: _r(np.mean([m[k] for m in ma]))
                                                                                for k in _num_keys(ma)}}
        if any("ood_flags" in m for m in ms):
            counts: dict[str, int] = {}
            for m in ms:
                for f in m.get("ood_flags", []):
                    counts[f] = counts.get(f, 0) + 1
            agg["per_branch_ood_flag_counts"][b] = {"records": len(ms), **counts}
    for b in ("hand_toggle", "orig_hand_toggle"):
        groups: dict[str, list[dict]] = {}
        for r in records:
            if b in r.get("branches", []):
                k = r["branches"].index(b)
                groups.setdefault(str(r["branch_info"][k].get("direction")), []).append(r["motion"][b])
        if groups:
            agg["toggle_by_direction"][b] = {dname: {"n": len(ms), **{k: _r(np.mean([m[k] for m in ms]))
                                                                     for k in _num_keys(ms)}}
                                             for dname, ms in sorted(groups.items())}
    same = [r for r in records if r.get("branches") == list(branches) and "diversity" in r]
    if same:
        dv: dict[str, Any] = {"records": len(same), "branches": list(branches)}
        cams = sorted(same[0]["diversity"]["pairwise_latent_mad_end"])
        dv["pairwise_latent_mad_end_mean"] = {c: np.mean([r["diversity"]["pairwise_latent_mad_end"][c] for r in same],
                                                         axis=0).round(5).tolist() for c in cams}
        rr = [r["diversity"]["rand_rand_latent_mad_end"] for r in same if "rand_rand_latent_mad_end" in r["diversity"]]
        if rr:
            dv["rand_rand_latent_mad_end"] = {c: _dist([x[c] for x in rr]) for c in cams}
            dv["rand_rand_tcp_dist_end_m"] = _dist([r["diversity"]["rand_rand_tcp_dist_end_m"] for r in same
                                                    if "rand_rand_tcp_dist_end_m" in r["diversity"]])
        agg["diversity"] = dv
    le = [r["checks"].get("latent_exact") for r in records if "latent_exact" in r.get("checks", {})]
    agg["latent_exact_all"] = bool(le) and all(le)
    rep = [r["checks"]["replay"]["overall_max_abs"] for r in records if "replay" in r.get("checks", {})]
    org = [r["checks"]["orig"] for r in records if "orig" in r.get("checks", {})]
    agg["replay_overall_max_abs"] = float(max(rep)) if rep else None
    agg["replay_bit_exact_all"] = bool(rep) and all(x == 0.0 for x in rep)
    if org:
        agg["orig_state_overall_max_abs"] = float(max(o["overall_max_abs"] for o in org))
        agg["orig_cond_max_abs"] = float(max(o["cond_max_abs_vs_annotation"] for o in org))
        cams = sorted(org[0]["latent_vs_dataset"])
        agg["orig_latent_max_abs"] = {c: float(max(o["latent_vs_dataset"][c]["max_abs"] for o in org)) for c in cams}
        agg["orig_latent_mean_abs"] = {c: _r(np.mean([o["latent_vs_dataset"][c]["mean_abs"] for o in org]), 8)
                                       for c in cams}
        for part in ("full", "partial"):
            key = f"max_abs_collector_{part}_chunk_frames"
            agg[f"orig_latent_{key}"] = {c: max([o["latent_vs_dataset"][c][key] for o in org
                                                 if o["latent_vs_dataset"][c].get(key) is not None], default=None)
                                         for c in cams}
    anc = [r["checks"]["anchor_latent"] for r in records if "anchor_latent" in r.get("checks", {})]
    if anc:
        agg["anchor_latent_max_abs"] = {c: float(max(x[c]["max_abs"] for x in anc)) for c in anc[0]}
    fe = [r["checks"]["full_episode"] for r in records if "full_episode" in r.get("checks", {})]
    if fe:
        agg["full_episode_latent_max_abs"] = {c: float(max(x["latent_vs_dataset"][c]["max_abs"] for x in fe))
                                              for c in fe[0]["latent_vs_dataset"]}
        agg["full_episode_latent_bit_exact_all"] = all(v["bit_exact"] for x in fe
                                                       for v in x["latent_vs_dataset"].values())
    tm = [r["timing"] for r in records]
    if tm:
        agg["seconds_per_anchor_mean"] = _r(np.mean([t["seconds"] for t in tm]), 3)
        agg["seconds_per_episode_anchor_incl_replay_mean"] = _r(np.mean(
            [t["seconds"] + t.get("episode_replay_seconds", 0.0) / max(1, sum(
                1 for r in records if r["episode_id"] == rr["episode_id"]))
             for t, rr in zip(tm, records)]), 3)
        agg["encode_seconds_mean"] = _r(np.mean([t["encode_seconds"] for t in tm]), 3)
    return agg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_dir", required=True, help="<output_root>/<dataset_name> written by collect_sim_data.py")
    ap.add_argument("--split", default="all", choices=("train", "val", "all"))
    ap.add_argument("--episodes", default=None, help="count (first N, e.g. 3), comma list of ids, or 'all' (default)")
    ap.add_argument("--anchors", default="24,33,42", help="comma list of anchor WM frames (default 24,33,42)")
    ap.add_argument("--horizon", type=int, default=8, help="WM frames per branch after the anchor (default 8)")
    ap.add_argument("--branches", default=",".join(ALL_BRANCHES), help=f"subset of {','.join(ALL_BRANCHES)}")
    ap.add_argument("--out_dir", required=True, help="files go to <out_dir>/<dataset_name>/")
    ap.add_argument("--save_frames", action="store_true", help="also store the rendered uint8 frames")
    ap.add_argument("--num_workers", type=int, default=1, help="spawned worker processes (episodes split round-robin)")
    ap.add_argument("--in_process", action="store_true", help="run in this process (debugging; a renderer abort "
                                                                "then kills the run)")
    ap.add_argument("--contact_sheet", action=argparse.BooleanOptionalAction, default=True,
                    help="write <ep>_a<anchor>.jpg next to each file (rows = branches, columns = anchor + H frames)")
    ap.add_argument("--sheet_px", type=int, default=128, help="contact sheet: pixels per camera view")
    ap.add_argument("--seed", type=int, default=0, help="base seed of the rand_* branches")
    ap.add_argument("--rand_mode", default="fork", choices=("fork", "fresh"),
                    help="rand_*: fork the episode's explorer at the anchor (its OU state, pull target, redraw "
                         "schedule and hand processes; new RNG) or reset a fresh explorer there")
    ap.add_argument("--rand_start_pose", default="episode", choices=("episode", "anchor"),
                    help="--rand_mode fresh: pose the explorers pull toward (+ anchor-box offset): the episode's "
                         "start TCP pose (as during collection) or the anchor's")
    ap.add_argument("--toggle_ramp_steps", type=int, default=0,
                    help="hand_toggle: move the hand target linearly over this many env steps (0 = in one step, as "
                         "the explorer's closure toggle; the Allegro fingers then get there within ~5-10 env steps, "
                         "i.e. inside the first WM frame)")
    ap.add_argument("--min_anchor", type=int, default=24,
                    help="smallest allowed anchor (num_history * skip_his = 6 * 4: a full real history)")
    ap.add_argument("--settle_steps", type=int, default=0, help="collection env.settle_steps (0 for the DexJoCo YAML)")
    ap.add_argument("--replay_tol", type=float, default=1e-6, help="max abs deviation of replayed states (raise above)")
    ap.add_argument("--latent_tol", type=float, default=0.0,
                    help="max abs difference of the anchor latent / orig latents (frames the collector encoded in "
                         "full chunks) / full-episode re-encode vs the dataset (default 0: bit-exact)")
    ap.add_argument("--allow_latent_mismatch", action="store_true",
                    help="only warn when latents exceed --latent_tol (default: retry the episode once, then fail)")
    ap.add_argument("--ood_ref_dataset", default=None,
                    help="TRAINING dataset dir (only annotation/train is read) for the per-branch OOD percentiles")
    ap.add_argument("--stat", default=None, help="training stat.json (state_01 / state_99) for the OOD scores")
    ap.add_argument("--full_episode_check", action="store_true",
                    help="replay each episode to its end, render all WM frames and re-encode them with the "
                         "collector's exact encoder call; compares with the dataset latents (expect bit-exact)")
    ap.add_argument("--svd_path", default="external/stable-video-diffusion-img2vid",
                    help="SVD checkpoint dir (relative to the repo unless absolute), as save.svd_path")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true", help="redo (episode, anchor) files that already exist")
    ap.add_argument("--allow_blas_mismatch", action="store_true")
    ap.add_argument("--force", action="store_true", help="run although the backend's resolved settings differ "
                                                          "from meta/dataset_info.json env_resolved")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    ds = Path(args.dataset_dir).resolve()
    info = json.loads((ds / "meta" / "dataset_info.json").read_text())
    if info.get("simulator") != "dexjoco":
        raise SystemExit(f"{ds}: simulator {info.get('simulator')!r}; this script handles DexJoCo datasets only")
    branches = [b.strip() for b in args.branches.split(",") if b.strip()]
    bad = [b for b in branches if b not in ALL_BRANCHES]
    if bad or len(set(branches)) != len(branches) or not branches:
        raise SystemExit(f"--branches must be distinct names from {ALL_BRANCHES}, got {branches}")
    anchors = sorted({int(x) for x in args.anchors.split(",") if x.strip()})
    H = int(args.horizon)
    if H < 1:
        raise SystemExit("--horizon must be >= 1")
    if anchors[0] < args.min_anchor:
        raise SystemExit(f"anchor {anchors[0]} < --min_anchor {args.min_anchor} (no full real history)")

    # the collector's env construction config, from what the dataset recorded
    env_cfg = {"type": "dexjoco", "simulator": "dexjoco", "task": info["task"],
               "camera_names": list(info["camera_names"]), "image_size": list(info["image_size"]),
               "kwargs": copy.deepcopy(info.get("env_kwargs") or {}), "split": None}
    resolved = csd._resolved_env_settings({"env": env_cfg})
    if info.get("env_resolved") is not None:
        diff = {k: {"dataset": info["env_resolved"].get(k), "now": v} for k, v in
                json.loads(json.dumps(resolved)).items() if info["env_resolved"].get(k) != v}
        if diff:
            msg = f"backend settings differ from the dataset's env_resolved: {json.dumps(diff)}"
            if not args.force:
                raise SystemExit(msg + " (--force to run anyway)")
            logger.warning("%s", msg)
    ex = info.get("explorer") or {}
    ex_name = ex.get("name") or "random"
    ex_kwargs = copy.deepcopy(ex.get("kwargs") or {})
    if any(b in RAND_BRANCHES or b in ("orig_hand_toggle", "rand_a_orig_hand") for b in branches):
        _make_explorer(ex_name, ex_kwargs, ex.get("module"), 0)  # fail fast on bad options
        if ex_name != "random":
            logger.warning("dataset explorer is %r, not 'random': rand_* branches use it", ex_name)
    if "orig_hand_toggle" in branches and (ex_name != "random" or ex_kwargs.get("hand_mode", "synergy") != "synergy"):
        raise SystemExit("orig_hand_toggle needs a 'random' explorer with hand_mode synergy; drop it from --branches")

    import hashlib

    import torch

    svd = Path(args.svd_path)
    svd = svd if svd.is_absolute() else REPO / svd
    ood_ref, ood_desc = None, None
    if args.ood_ref_dataset or args.stat:
        if not (args.ood_ref_dataset and args.stat):
            raise SystemExit("--ood_ref_dataset and --stat go together")
        ref_ds = Path(args.ood_ref_dataset).resolve()
        if ref_ds == ds:
            logger.warning("--ood_ref_dataset is the dataset being branched: its annotation/train windows are the "
                           "reference (use the training dataset for test-set branches)")
        tr0 = time.time()
        ood_ref = _ood_reference(ref_ds, Path(args.stat).resolve(), H)
        ood_desc = {k: ood_ref[k] for k in ("ref_dataset_dir", "stat", "stat_sha1", "horizon")}
        logger.info("OOD reference: %d windows of %d WM frames from %d training episodes (%.1fs)", ood_ref["windows"],
                    H, ood_ref["episodes"], time.time() - tr0)
    settings = {
        "dataset_dir": str(ds), "horizon": H, "down_sample": int(info["down_sample_from_env"]), "branches": branches,
        "seed": int(args.seed), "rand_mode": args.rand_mode, "rand_start_pose": args.rand_start_pose,
        "toggle_ramp_steps": int(args.toggle_ramp_steps), "settle_steps": int(args.settle_steps),
        "latent_size": list(info.get("latent_size") or [320, 320]), "svd_path": str(svd), "ood_ref": ood_desc,
        "replay_tol": float(args.replay_tol), "latent_tol": float(args.latent_tol),
        "allow_latent_mismatch": bool(args.allow_latent_mismatch),
        "allow_blas_mismatch": bool(args.allow_blas_mismatch), "save_frames": bool(args.save_frames),
        "provenance": {"script_md5": hashlib.md5(Path(__file__).read_bytes()).hexdigest(),
                       "git_state": csd._git_state(), "torch": torch.__version__,
                       "cudnn": torch.backends.cudnn.version(), "mujoco": csd._package_version("mujoco"),
                       "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                       "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                       "created": datetime.datetime.now().isoformat(timespec="seconds")},
    }

    eps = _select(_list_episodes(ds, args.split), args.episodes)
    if not eps:
        raise SystemExit(f"no episodes selected in {ds} (split {args.split}, episodes {args.episodes})")
    out_dir = Path(args.out_dir).resolve() / ds.name
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs, existing, mismatched = [], {}, []
    for ep, split, path in eps:
        with open(path) as f:
            T = len(json.load(f)["observation.state.cartesian_position"])
        bad_a = [a for a in anchors if a + H > T - 1]
        if bad_a:
            raise SystemExit(f"episode {ep}: anchors {bad_a} + horizon {H} exceed its {T} WM frames")
        todo = []
        for a in anchors:
            p = out_dir / f"{ep}_a{a:02d}.pt"
            if args.overwrite or not p.exists():
                todo.append(a)
                continue
            try:
                old = torch.load(p, map_location="cpu", weights_only=False)
                bad = _settings_mismatch(old.get("settings"), settings)
                rec = old["record"]
                del old
            except Exception as exc:  # noqa: BLE001 - reported below
                bad, rec = [f"unreadable ({exc!r})"], None
            if bad:
                mismatched.append((p.name, bad))
            else:
                existing[(ep, a)] = rec
        if todo:
            jobs.append({"episode_id": ep, "split": split, "ann_path": str(path), "anchors": todo})
    if mismatched:
        raise SystemExit(f"{len(mismatched)} existing file(s) in {out_dir} do not match this run's settings, e.g. "
                         + "; ".join(f"{n}: {', '.join(b)}" for n, b in mismatched[:5])
                         + " -- pass --overwrite to redo them or use another --out_dir")
    cfg = {
        "dataset_dir": str(ds), "dataset_info": info, "env": env_cfg, "out_dir": str(out_dir),
        "horizon": H, "branches": branches, "seed": args.seed, "rand_mode": args.rand_mode,
        "rand_start_pose": args.rand_start_pose, "explorer_name": ex_name, "explorer_kwargs": ex_kwargs,
        "explorer_module": ex.get("module"), "save_frames": bool(args.save_frames),
        "toggle_ramp_steps": int(args.toggle_ramp_steps),
        "settle_steps": args.settle_steps, "replay_tol": args.replay_tol, "latent_tol": float(args.latent_tol),
        "allow_latent_mismatch": bool(args.allow_latent_mismatch), "ood_ref": ood_ref,
        "contact_sheet": bool(args.contact_sheet), "sheet_px": int(args.sheet_px), "settings": settings,
        "full_episode_check": bool(args.full_episode_check), "svd_path": str(svd), "device": args.device,
        "latent_size": list(info.get("latent_size") or [320, 320]), "allow_blas_mismatch": args.allow_blas_mismatch,
    }
    logger.info("%d episode(s) x %d anchor(s) %s, horizon %d WM frames, branches %s (rand_mode %s) -> %s (%d file(s) "
                "with matching settings exist, skipped); OMP_NUM_THREADS=%s", len(eps), len(anchors), anchors, H,
                branches, args.rand_mode, out_dir, len(existing), os.environ.get("OMP_NUM_THREADS"))
    t0 = time.time()
    results = run_jobs(jobs, cfg, max(1, args.num_workers), True if args.in_process else False) if jobs else {}

    records, errors = [], []
    for ep, split, _ in eps:
        r = results.get(ep)
        if r is not None and "error" in r:
            errors.append(r)
        new = {rec["anchor"]: rec for rec in (r or {}).get("records", [])}
        for a in anchors:
            if a in new:
                records.append(new[a])
            elif (ep, a) in existing:
                records.append(existing[(ep, a)])
    summary = {
        "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "wall_seconds": _r(time.time() - t0, 1),
        "settings": settings,
        "args": vars(args),
        "dataset_dir": str(ds),
        "env": env_cfg,
        "explorer": {"name": ex_name, "kwargs": ex_kwargs},
        "episodes": [e[0] for e in eps],
        "anchors": anchors,
        "branches": branches,
        "branch_types": [BRANCH_TYPES[b] for b in branches],
        "ood_probes": [b for b in branches if b in OOD_PROBES],
        "contrast_pairs": [[n, x, y] for n, x, y in CONTRAST_PAIRS if x in branches and y in branches],
        "ood_reference": None if ood_ref is None else {k: v for k, v in ood_ref.items()
                                                       if k not in ("p01", "p99", "sorted")},
        "num_records": len(records),
        "num_records_reused": len(existing),
        "aggregate": _aggregate(records, branches),
        "retried_episodes": {ep: r["attempts"] for ep, r in results.items() if r.get("attempts", 1) > 1},
        "errors": errors,
        "records": records,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    agg = summary["aggregate"]
    logger.info("done in %.1fs: %d record(s), %d failed episode(s); replay bit-exact everywhere: %s (max %s); "
                "orig state max %s; latents exact everywhere: %s (orig max on full-chunk frames %s, on the "
                "collector's partial last chunk %s, anchor latent max %s); summary %s", time.time() - t0, len(records),
                len(errors), agg.get("replay_bit_exact_all"), agg.get("replay_overall_max_abs"),
                agg.get("orig_state_overall_max_abs"), agg.get("latent_exact_all"),
                agg.get("orig_latent_max_abs_collector_full_chunk_frames"),
                agg.get("orig_latent_max_abs_collector_partial_chunk_frames"), agg.get("anchor_latent_max_abs"),
                out_dir / "summary.json")
    for b, m in agg.get("per_branch_mean", {}).items():
        logger.info("  %-16s tcp_disp_end %.4f m  rot_end %.3f rad  hand_change_l2 %.3f rad  latent_mad_end_vs_anchor"
                    " %.4f (%s)  obj_contact_steps %.1f%s", b, m.get("tcp_disp_end_m", np.nan),
                    m.get("rot_change_end_rad", np.nan), m.get("hand_change_end_l2_rad", np.nan),
                    m.get("latent_mad_end_vs_anchor", np.nan),
                    ", ".join(f"{k.rsplit('_', 1)[-1]} {v:.4f}" for k, v in m.items()
                              if k.startswith("latent_mad_end_vs_anchor_")),
                    m.get("object_contact_steps", np.nan),
                    f"  cond_delta_norm pct {m['wm_cond_delta_norm_pct']:.1f}" if "wm_cond_delta_norm_pct" in m else "")
    if errors:
        for e in errors:
            logger.error("episode %s FAILED: %s", e["episode_id"], e["error"])
        sys.exit(1)


if __name__ == "__main__":
    main()
