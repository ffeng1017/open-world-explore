"""Collect interaction data in simulation with an exploration policy and write it
in the world-model training format (read by ``LiberoLatentDataset``).

    MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=7 MUJOCO_EGL_DEVICE_ID=7 OMP_NUM_THREADS=1 \\
    python scripts/collect_sim_data.py --config configs/collection/robocasa_random.yaml

Each episode: build/rebuild a scene -> ``explorer.reset`` -> step the env with
``explorer.act`` for ``horizon`` env steps (RoboCasa 20 Hz, DexJoCo 50 Hz), or
until the env reports ``done`` -> keep every ``down_sample``-th frame (5 Hz) for
the world model, plus full-rate actions, proprioception and MuJoCo states in
``extras/<id>/traj.npz``.

Simulators (``env.type``; ``env.simulator`` is an older name for the same key):

* ``robocasa`` (default) -- ``split`` / ``clutter_mode`` choose the kitchens;
  all three start modes below;
* ``dexjoco`` -- Franka + Allegro hand tasks (single-arm only for now), run in
  the DexJoCo venv; reset starts only; ``env.kwargs`` go to ``DexJoCoEnv``
  (regime, action_mode, shadows, offsamples, ...); default horizon 500 env
  steps (10 s) and ``down_sample`` 10 (50 Hz -> 5 Hz).

Episodes start from one of (``start.mode``):

* ``reset``        -- a fresh scene (RoboCasa: sampled from ``env.split``);
* ``demo_start``   -- the first frame of a recorded demo (same kitchen and objects);
* ``demo_random``  -- a random frame of a recorded demo, e.g. a half-open
  drawer, so exploration covers task-relevant states.

Demo-started episodes use the demo's instruction and go to the same train/val
split as that demo does in ``scripts/convert_robocasa_demos.py`` (same
``val_fraction`` and ``start.demo_split_seed``), so validation scenes stay out
of training.

Runs append to an existing dataset (new episode ids), refuse to mix settings
with what is already there (``meta/dataset_info.json``), hold a lock so two runs
cannot write the same dataset, and rebuild ``{train,val}_sample.json`` over
everything on disk.

Renderer failures (EGL on a busy GPU) are retried once per episode: a frame
that is a single value, or an exception from the renderer, rebuilds the env
inside the worker; building the env itself is tried up to 3 times on a
renderer error (also at worker start). Workers are always spawned processes,
also with one worker: a worker that dies (e.g. SIGABRT in ``mjr_readPixels``)
has its running episode retried once and its unstarted ones re-run in a new
worker; if every worker dies before finishing an episode two rounds in a row,
the remaining episodes fail with a "setup crash" error.

Provenance: the run log (``meta/collection_*.json``) records ``git_state``
(commit, dirty flag, hash of the uncommitted changes); collecting from a dirty
tree logs a warning.

Command-line overrides: ``--num_episodes``, ``--num_workers``, ``--output_root``,
``--dataset_name``, ``--seed``, ``--no_latents``, ``--horizon``.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import importlib
import json
import logging
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from openworld.datasets.wm_writer import (  # noqa: E402
    ROTATION_DIMS,
    BlankFrameError,
    assign_split,
    dataset_lock,
    ensure_dataset_info,
    min_wm_frames_for_samples,
    next_episode_index,
    rebuild_sample_lists,
    sample_counts,
)
from openworld.utils.parallel import report_progress, run_chunks  # noqa: E402

logger = logging.getLogger("collect_sim_data")


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

# ``None`` in env / save means "use the env type's default" (ENV_TYPES below).
DEFAULTS: dict[str, Any] = {
    "env": {
        "type": None,            # robocasa | dexjoco (default robocasa)
        "simulator": None,       # older name of ``type``
        "task": None,
        "split": None,
        "camera_names": None,
        "image_size": None,
        "horizon": None,
        "settle_steps": None,
        "clutter_mode": None,
        "kwargs": {},            # extra constructor arguments of the backend
    },
    "explorer": {"name": "random", "module": None, "kwargs": {}},
    "start": {
        "mode": "reset",
        "demo_dataset": None,
        "demo_task": None,
        "demo_split": "target",
        "demo_source": "human",
        "demo_episodes": None,
        "min_remaining_steps": 40,
        "demo_split_seed": 0,
    },
    "collection": {"num_episodes": 10, "seed": 0, "num_workers": 1, "stop_on_success": False},
    "save": {
        "output_root": None,
        "dataset_name": None,
        "down_sample": None,
        "val_fraction": 0.1,
        "write_raw": True,
        "encode_latents": True,
        "svd_path": "external/stable-video-diffusion-img2vid",
        "latent_size": [320, 320],
        "device": "cuda",
        "rotation_repr": "axisangle_rel",
        "save_sim_states": True,
        "save_model_xml": True,
        "num_history": 6,
        "num_frames": 5,
        "check_blank_frames": True,   # a single-valued frame is a failed render: retry the episode
    },
}
FREE_FORM = {("explorer", "kwargs"), ("env", "kwargs")}

#: per env type: defaults for the env / save keys left at None, and the start modes it supports
ENV_TYPES: dict[str, dict[str, Any]] = {
    "robocasa": {
        "env": {
            "task": "OpenDrawer",
            "split": "target",
            "camera_names": ["robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right"],
            "image_size": [256, 256],
            "horizon": None,  # RoboCasa task horizon
            "settle_steps": 0,
            "clutter_mode": 1,
        },
        "save": {"output_root": "data/robocasa_wm", "down_sample": 4},
        "start_modes": ("reset", "demo_start", "demo_random"),
    },
    "dexjoco": {
        "env": {
            "task": "water_plant",
            "camera_names": None,  # task default, resolved in resolve_camera_names
            "image_size": [256, 256],
            "horizon": 500,
            "settle_steps": 0,
        },
        "save": {"output_root": "data/dexjoco_wm", "down_sample": 10},
        "start_modes": ("reset",),
    },
}
_ENV_GENERIC_KEYS = ("type", "simulator", "kwargs")

#: DexJoCo camera defaults (LeRobot camera sets), used when openworld.sim.dexjoco_env does not export them
_DEXJOCO_CAMERAS = {"click_mouse": ["ego_right", "wrist"]}
_DEXJOCO_SINGLE_CAMERAS = ["front", "wrist"]
_DEXJOCO_BIMANUAL_CAMERAS = ["ego", "wrist_left", "wrist_right"]

#: attempts per episode (first try + one retry after a renderer failure / worker crash)
MAX_ATTEMPTS = 2
#: env constructions per build when the renderer fails (EGL context creation on a busy GPU)
ENV_BUILD_TRIES = 3
#: seconds between those tries
ENV_BUILD_RETRY_S = 2.0
#: rounds in a row in which every worker died before finishing an episode: then stop (setup crash)
MAX_EMPTY_CRASH_ROUNDS = 2
#: a measured hand joint more than this far (rad) outside its range counts as a limit-excess step
HAND_LIMIT_TOL = 0.05


def _merge(base: dict, over: dict, path: tuple = ()) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if k not in base and path not in FREE_FORM:
            raise ValueError(f"unknown config key {'.'.join(path + (k,))!r}")
        if isinstance(v, dict) and isinstance(out.get(k), dict) and path + (k,) not in FREE_FORM:
            out[k] = _merge(out[k], v, path + (k,))
        else:
            out[k] = v
    return out


def _resolve_env_type(cfg: dict[str, Any]) -> None:
    """Fill ``env.type`` / ``env.simulator`` and the type's defaults; reject keys the type does not use."""
    e, s = cfg["env"], cfg["save"]
    typ, sim = e.get("type"), e.get("simulator")
    if typ and sim and typ != sim:
        raise ValueError(f"env.type {typ!r} and env.simulator {sim!r} disagree (they are the same setting)")
    typ = typ or sim or "robocasa"
    if typ not in ENV_TYPES:
        raise ValueError(f"unknown env.type {typ!r}; choose from {sorted(ENV_TYPES)}")
    e["type"] = e["simulator"] = typ
    tdef = ENV_TYPES[typ]
    for k in e:
        if k not in _ENV_GENERIC_KEYS and k not in tdef["env"] and e[k] is not None:
            raise ValueError(f"env.{k} is not used by env.type {typ!r}")
    for k, v in tdef["env"].items():
        if e.get(k) is None:
            e[k] = copy.deepcopy(v)
    for k, v in tdef["save"].items():
        if s.get(k) is None:
            s[k] = copy.deepcopy(v)
    if e.get("kwargs") is None:
        e["kwargs"] = {}


def _validate(cfg: dict[str, Any]) -> None:
    e, s, st, c = cfg["env"], cfg["save"], cfg["start"], cfg["collection"]
    if st["mode"] not in ("reset", "demo_start", "demo_random"):
        raise ValueError(f"start.mode must be reset | demo_start | demo_random, got {st['mode']!r}")
    modes = ENV_TYPES[e["type"]]["start_modes"]
    if st["mode"] not in modes:
        raise ValueError(f"env.type {e['type']!r} supports start.mode {' | '.join(modes)} only, got {st['mode']!r}")
    if e["horizon"] is not None and int(e["horizon"]) <= 0:
        raise ValueError("env.horizon must be null or > 0")
    if int(e["settle_steps"]) < 0:
        raise ValueError("env.settle_steps must be >= 0")
    if not isinstance(e["kwargs"], dict):
        raise ValueError("env.kwargs must be a mapping")
    if int(s["down_sample"]) < 1:
        raise ValueError("save.down_sample must be >= 1")
    if not 0.0 <= float(s["val_fraction"]) < 1.0:
        raise ValueError("save.val_fraction must be in [0, 1)")
    for key in ("image_size", "latent_size"):
        sec = e if key == "image_size" else s
        if len(sec[key]) != 2:
            raise ValueError(f"{key} must be [height, width]")
    if s["rotation_repr"] not in ROTATION_DIMS:
        raise ValueError(f"save.rotation_repr must be one of {sorted(ROTATION_DIMS)}")
    if int(c["num_workers"]) < 1 or int(c["num_episodes"]) < 1:
        raise ValueError("collection.num_workers and num_episodes must be >= 1")


def load_config(path: str | None, args: argparse.Namespace) -> dict[str, Any]:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path) as f:
            cfg = _merge(cfg, yaml.safe_load(f) or {})
    if args.num_episodes is not None:
        cfg["collection"]["num_episodes"] = args.num_episodes
    if args.num_workers is not None:
        cfg["collection"]["num_workers"] = args.num_workers
    if args.seed is not None:
        cfg["collection"]["seed"] = args.seed
    if args.output_root is not None:
        cfg["save"]["output_root"] = args.output_root
    if args.dataset_name is not None:
        cfg["save"]["dataset_name"] = args.dataset_name
    if args.horizon is not None:
        cfg["env"]["horizon"] = args.horizon
    if args.no_latents:
        cfg["save"]["encode_latents"] = False
    _resolve_env_type(cfg)
    if not cfg["save"]["dataset_name"]:
        cfg["save"]["dataset_name"] = f"{cfg['env']['type']}_{cfg['env']['task']}_{cfg['explorer']['name']}"
    _validate(cfg)
    return cfg


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


#: untracked files larger than this are listed by name only in the working-tree hash
_GIT_HASH_MAX_BYTES = 5_000_000


def _git_state() -> dict[str, Any]:
    """Commit plus whether the working tree differs from it (``git_commit`` alone cannot reproduce data
    collected from uncommitted code). ``diff_sha1`` hashes ``git diff HEAD`` and the untracked,
    not-ignored files, so two runs from the same dirty tree get the same value."""
    out: dict[str, Any] = {"commit": _git_commit(), "dirty": None, "diff_sha1": None, "changed_files": None}
    if out["commit"] is None:
        return out
    try:
        import hashlib

        git = ["git", "-C", str(REPO)]
        status = subprocess.check_output(git + ["status", "--porcelain"], text=True)
        out["dirty"] = bool(status.strip())
        out["changed_files"] = len(status.splitlines())
        if out["dirty"]:
            h = hashlib.sha1(subprocess.check_output(git + ["diff", "HEAD", "--binary"]))
            untracked = subprocess.check_output(git + ["ls-files", "--others", "--exclude-standard", "-z"])
            for rel in sorted(p for p in untracked.decode().split("\0") if p):
                path = REPO / rel
                h.update(rel.encode() + b"\0")
                if path.is_file() and path.stat().st_size <= _GIT_HASH_MAX_BYTES:
                    h.update(path.read_bytes())
            out["diff_sha1"] = h.hexdigest()
    except Exception as exc:  # provenance is best effort
        logger.debug("git state unavailable: %r", exc)
    return out


def _import_explorer_modules(cfg: dict[str, Any]) -> None:
    mods = cfg["explorer"].get("module") or []
    for m in [mods] if isinstance(mods, str) else mods:
        importlib.import_module(m)


def _package_version(name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return None


def _tuplify(x: Any) -> Any:
    """YAML lists -> tuples (backend arguments such as ``leash`` / ``workspace`` are tuples)."""
    if isinstance(x, list):
        return tuple(_tuplify(v) for v in x)
    if isinstance(x, dict):
        return {k: _tuplify(v) for k, v in x.items()}
    return x


def resolve_camera_names(cfg: dict[str, Any]) -> list[str]:
    """Camera names the episodes will have (fills a DexJoCo ``camera_names: null`` with the task default)."""
    e = cfg["env"]
    if e["camera_names"]:
        return list(e["camera_names"])
    if e["type"] == "dexjoco":
        try:
            mod = importlib.import_module("openworld.sim.dexjoco_env")
            fn = getattr(mod, "default_camera_names", None)
            if callable(fn):
                return list(fn(e["task"]))
            if hasattr(mod, "DEFAULT_CAMERAS") and hasattr(mod, "DEFAULT_CAMERAS_OTHER"):
                return list(mod.DEFAULT_CAMERAS.get(e["task"], mod.DEFAULT_CAMERAS_OTHER))
        except Exception as exc:  # the workers will report a broken backend; fall back to the known defaults
            logger.debug("openworld.sim.dexjoco_env.default_camera_names unavailable: %r", exc)
        if str(e["task"]).startswith("bimanual_"):
            return list(_DEXJOCO_BIMANUAL_CAMERAS)
        return list(_DEXJOCO_CAMERAS.get(e["task"], _DEXJOCO_SINGLE_CAMERAS))
    raise ValueError(f"env.camera_names must be set for env.type {e['type']!r}")


# ---------------------------------------------------------------------------
# demos / env construction
# ---------------------------------------------------------------------------


def _demo_set(cfg: dict[str, Any]):
    st = cfg["start"]
    if st["mode"] == "reset":
        return None
    from openworld.sim.robocasa_demos import RoboCasaDemoSet, resolve_dataset_path

    path = st["demo_dataset"] or resolve_dataset_path(
        st["demo_task"] or cfg["env"]["task"], st["demo_split"], st["demo_source"]
    )
    return RoboCasaDemoSet(path)


def _build_env(cfg: dict[str, Any], demos):
    from openworld.sim import make_env

    e = cfg["env"]
    typ = e["type"]
    extra = dict(e.get("kwargs") or {})
    if typ == "robocasa":
        kwargs = dict(task=e["task"], camera_names=e["camera_names"], image_size=tuple(e["image_size"]), split=e["split"])
        if demos is not None:
            kwargs["env_meta"] = demos.env_meta  # identical controller config / scene settings for replay
        else:
            kwargs["clutter_mode"] = e["clutter_mode"]
    else:
        cams = e["camera_names"]
        kwargs = dict(task=e["task"], camera_names=tuple(cams) if cams else None, image_size=tuple(e["image_size"]))
        extra = _tuplify(extra)
    clash = sorted(set(kwargs) & set(extra))
    if clash:
        raise ValueError(f"env.kwargs must not repeat {clash}; set them as env.<key>")
    env = make_env(typ, **kwargs, **extra)
    if e["camera_names"] and list(env.camera_names) != list(e["camera_names"]):
        raise RuntimeError(f"env renders cameras {list(env.camera_names)}, config asks for {list(e['camera_names'])}")
    return env


def resolve_horizon(cfg: dict[str, Any]) -> int:
    if cfg["env"]["horizon"]:
        return int(cfg["env"]["horizon"])
    if cfg["env"]["type"] == "robocasa":
        from openworld.sim.robocasa_env import task_horizon

        h = task_horizon(cfg["env"]["task"])
        if h:
            return h
    raise ValueError(f"no default horizon for task {cfg['env']['task']!r}; set env.horizon")


def episode_specs(cfg: dict[str, Any], start_index: int, dataset_root: Path, demos) -> list[dict[str, Any]]:
    c, s, st = cfg["collection"], cfg["save"], cfg["start"]
    vf = float(s["val_fraction"])
    rng = np.random.default_rng([int(c["seed"]), int(start_index)])
    demo_eps = None
    if demos is not None:
        demo_eps = list(st["demo_episodes"]) if st["demo_episodes"] is not None else demos.episode_indices()
    specs = []
    for k in range(int(c["num_episodes"])):
        idx = start_index + k
        spec: dict[str, Any] = {"index": idx, "episode_id": f"{idx:06d}", "seed": int(c["seed"]) * 1_000_003 + idx}
        if demos is not None:
            # cycle demos by global episode index so appended runs cover new demos
            ep = int(demo_eps[idx % len(demo_eps)])
            T = demos.length(ep)
            t0 = 0
            if st["mode"] == "demo_random":
                t0 = int(rng.integers(0, max(1, T - int(st["min_remaining_steps"]))))
            spec.update(demo_episode=ep, demo_start=t0, split=assign_split(ep, vf, int(st["demo_split_seed"])))
        else:
            spec["split"] = assign_split(idx, vf, int(c["seed"]))
        specs.append(spec)
    # The trainer opens val_sample.json and renders validation videos from it.
    if vf > 0 and demos is None and len(specs) >= 2 and sample_counts(dataset_root)["val"] == 0:
        if not any(sp["split"] == "val" for sp in specs):
            specs[-1]["split"] = "val"
    return specs


# ---------------------------------------------------------------------------
# one episode
# ---------------------------------------------------------------------------


def _frame(obs: dict[str, Any], cam: str, env_step: int, check: bool) -> np.ndarray:
    img = obs["images"][cam]
    if check:
        a = np.asarray(img)
        if a.size and a.min() == a.max():
            raise BlankFrameError(f"camera {cam!r} rendered a single-valued frame ({int(a.flat[0])}) at env "
                                  f"step {env_step}: renderer failure")
    return img


def _per_step(values: list, dtype, fill) -> np.ndarray | None:
    """Per-step info values -> array (None if the env never reported them)."""
    if all(v is None for v in values):
        return None
    return np.asarray([fill if v is None else v for v in values], dtype=dtype)


def run_episode(env, explorer, encoder, demos, spec: dict[str, Any], cfg: dict[str, Any], dataset_root: Path):
    from openworld.datasets.wm_writer import stack_states, write_sim_episode

    e, s, st = cfg["env"], cfg["save"], cfg["start"]
    d = int(s["down_sample"])
    horizon = int(e["horizon"])
    check = bool(s.get("check_blank_frames", True))
    t_start = time.time()

    context: dict[str, Any] = {"seed": spec["seed"], "episode_id": spec["episode_id"]}
    source: dict[str, Any] = {"start_mode": st["mode"]}
    if demos is None:
        obs = env.reset(seed=spec["seed"])
        for _ in range(int(e["settle_steps"])):
            obs = env.step(env.neutral_action())[0]
        language = obs["language"]
    else:
        ep, t0 = spec["demo_episode"], spec["demo_start"]
        states = demos.sim_states(ep)
        actions = demos.env_actions(ep)
        obs = env.reset_to_scene(demos.model_xml(ep), demos.ep_meta(ep), states[t0], action_history=actions[:t0])
        context.update(actions=actions, start_index=t0, demo_episode=ep)
        source.update(demo_dataset=str(demos.path), demo_episode=int(ep), demo_start_step=int(t0))
        language = demos.language(ep)  # the recorded instruction, not a re-sampled one
        if cfg["explorer"]["name"] == "replay":
            horizon = min(horizon, len(actions) - t0)
    context["horizon"] = horizon

    ep_meta = env.episode_metadata()
    model_xml = env.get_model_xml() if (s["save_model_xml"] and hasattr(env, "get_model_xml")) else None
    cams = list(env.camera_names)
    # first frames before explorer.reset: images may be rendered lazily and an
    # explorer that probes with snapshot/restore would make them stale
    frames = {c: [_frame(obs, c, 0, check)] for c in cams}
    explorer.reset(env, obs, context)

    wm_states, wm_steps = [obs["state"]], [0]
    full_states = [obs["state"]]
    sim_states = [env.get_sim_state()] if s["save_sim_states"] else None
    actions_log, rewards, successes = [], [], []
    contacts, natives, failures, failure_reason, done_step = [], [], [], None, None
    static_contacts, limit_excess = [], []

    for t in range(horizon):
        action = np.asarray(explorer.act(obs), dtype=np.float64)
        next_obs, reward, done, info = env.step(action)
        info["t"], info["last_step"] = t, (t == horizon - 1) or bool(done)
        # record the step before explorer.observe(): an explorer may probe there with snapshot/restore,
        # and lazily rendered images must be read while the env is at next_obs's state
        if (t + 1) % d == 0:
            for c in cams:
                frames[c].append(_frame(next_obs, c, t + 1, check))
            wm_states.append(next_obs["state"])
            wm_steps.append(t + 1)
        full_states.append(next_obs["state"])
        if sim_states is not None:
            sim_states.append(env.get_sim_state())
        explorer.observe(obs, action, next_obs, reward, done, info)
        actions_log.append(action)
        rewards.append(reward)
        successes.append(bool(info.get("success", False)))
        contacts.append(info.get("hand_object_contacts"))
        static_contacts.append(info.get("hand_static_contacts"))
        limit_excess.append(info.get("hand_limit_excess"))
        natives.append(info.get("native_action"))
        failures.append(info.get("failure"))
        if info.get("failure") and failure_reason is None:
            failure_reason = (t + 1, info.get("failure_reason"))
        obs = next_obs
        if done:
            done_step = t + 1
            break
        if explorer.should_stop() or (cfg["collection"]["stop_on_success"] and successes[-1]):
            break

    n_steps = len(actions_log)
    first_success = int(np.argmax(successes)) + 1 if any(successes) else None
    traj = {f"state_{k}": v for k, v in stack_states(full_states).items()}  # (n_steps + 1, .)
    # actions[t]: state[t] -> state[t+1]. RoboCasa keeps its float32 (unchanged datasets); other backends
    # store the explorer's float64 actions, because e.g. DexJoCo integrates delta actions on its own
    # state and float32 rounding (~3e-8) grows into different trajectories in contact-rich replays.
    act_dtype = np.float32 if e["type"] == "robocasa" else np.float64
    traj.update(
        actions=np.asarray(actions_log, dtype=act_dtype).reshape(n_steps, -1),
        rewards=np.asarray(rewards, dtype=np.float32),
        success=np.asarray(successes, dtype=bool),
        wm_frame_env_steps=np.asarray(wm_steps, dtype=np.int32),
    )
    if sim_states is not None:
        traj["sim_states"] = np.asarray(sim_states, dtype=np.float64)
    # backend extras, only when the env reports them (DexJoCo)
    contact_arr = _per_step(contacts, np.int32, -1)
    if contact_arr is not None:
        traj["hand_object_contacts"] = contact_arr  # contacts after step t
    static_arr = _per_step(static_contacts, np.int32, -1)
    if static_arr is not None:
        traj["hand_static_contacts"] = static_arr  # robot vs static scenery (table, plant, ...) after step t
    excess_arr = _per_step(limit_excess, np.float32, np.nan)
    if excess_arr is not None:
        traj["hand_limit_excess"] = excess_arr  # rad the measured hand is outside its joint range after step t
    natives = [None if v is None else np.asarray(v, dtype=np.float64).reshape(-1) for v in natives]
    if any(v is not None for v in natives):
        width = next(v for v in natives if v is not None).shape[0]
        # the action the backend actually sent (DexJoCo: [xyz, quat wxyz, hand 16]) per step
        traj["native_actions"] = np.stack([np.full(width, np.nan) if v is None else v for v in natives])
    failure_arr = _per_step(failures, bool, False)
    if failure_arr is not None:
        traj["failure"] = failure_arr

    extra = {
        "source": "sim_replay" if cfg["explorer"]["name"] == "replay" else "sim_exploration",
        "simulator": e["type"],
        "env_name": getattr(env, "task", e["task"]),
        "scene_split": e["split"] if demos is None else "demo_scene",
        "clutter_mode": getattr(env, "clutter_mode", None),
        "episode_seed": spec["seed"],
        "env_control_freq": env.control_freq,
        "down_sample_from_env": d,
        "episode_env_steps": n_steps,
        "is_success": bool(any(successes)),
        "first_success_env_step": first_success,
        "explorer_info": explorer.episode_info(),
        "start": source,
        "action_layout": env.action_spec.to_json()["layout"],
        "image_size": list(e["image_size"]),
        "git_commit": cfg.get("_git_commit"),
    }
    # keys below only appear when they carry information, so 7-D RoboCasa annotations are unchanged
    if env.action_spec.kinds:
        extra["action_kinds"] = dict(env.action_spec.kinds)
    if e.get("kwargs"):
        extra["env_kwargs"] = copy.deepcopy(e["kwargs"])
    if e["type"] != "robocasa" and cfg.get("_git_state"):
        extra["git_dirty"] = cfg["_git_state"].get("dirty")
        extra["git_diff_sha1"] = cfg["_git_state"].get("diff_sha1")
    contact_steps = None
    if contact_arr is not None:
        contact_steps = int((contact_arr > 0).sum())
        extra["hand_object_contact_steps"] = contact_steps
        extra["hand_object_contact_step_frac"] = round(contact_steps / max(1, n_steps), 6)
    excess_steps = None
    if static_arr is not None:
        extra["hand_static_contact_steps"] = int((static_arr > 0).sum())
    if excess_arr is not None:
        excess_steps = int((excess_arr > HAND_LIMIT_TOL).sum())
        extra["hand_limit_excess_steps"] = excess_steps  # steps with a finger > HAND_LIMIT_TOL rad past its range
        extra["hand_limit_excess_max"] = round(float(np.nanmax(excess_arr)) if n_steps else 0.0, 6)
    if failure_reason is not None:
        extra["first_failure_env_step"], extra["failure_reason"] = failure_reason
    if done_step is not None:
        extra["env_done_step"] = done_step
    cond_fn = getattr(env, "conditioning_spec", None)
    write_sim_episode(
        dataset_root=dataset_root,
        split=spec["split"],
        episode_id=spec["episode_id"],
        frames=frames,
        states=wm_states,
        language=language,
        fps=int(round(env.control_freq / d)),
        rotation_repr=s["rotation_repr"],
        encoder=encoder,
        write_raw=bool(s["write_raw"]),
        extra_annotation=extra,
        traj_arrays=traj,
        ep_meta=ep_meta,
        model_xml=model_xml,
        conditioning_spec=cond_fn() if callable(cond_fn) else None,
        check_blank_frames=check,
    )
    summary = {
        "episode_id": spec["episode_id"],
        "split": spec["split"],
        "env_steps": n_steps,
        "wm_frames": len(wm_steps),
        "success": bool(any(successes)),
        "seconds": round(time.time() - t_start, 1),
    }
    if contact_steps is not None:
        summary["contact_steps"] = contact_steps
        summary["contact_step_frac"] = round(contact_steps / max(1, n_steps), 4)
    if excess_steps is not None:
        summary["hand_limit_excess_steps"] = excess_steps
        summary["hand_limit_excess_max"] = extra["hand_limit_excess_max"]
    if failure_reason is not None:
        summary["failure_env_step"], summary["failure_reason"] = failure_reason
    if done_step is not None:
        summary["done_env_step"] = done_step
    explorer.end_episode(summary)
    return summary


# ---------------------------------------------------------------------------
# workers
# ---------------------------------------------------------------------------


def _is_render_failure(exc: BaseException) -> bool:
    """Environmental rendering failures that a fresh env usually fixes (not code bugs)."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        # BlankFrameError (collector), RenderError (DexJoCoEnv's own constant-frame guard), mujoco.FatalError
        if isinstance(exc, BlankFrameError) or type(exc).__name__ in ("RenderError", "FatalError"):
            return True
        msg = str(exc).lower()
        if any(k in msg for k in ("egl", "opengl", "mjr_", "gl context", "glfw")):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _worker(payload):
    worker_id, specs, cfg = payload
    os.environ.setdefault("MUJOCO_GL", "egl")
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s [w{worker_id}] %(levelname)s: %(message)s")
    dataset_root = Path(cfg["save"]["output_root"]) / cfg["save"]["dataset_name"]

    def build_env(demos):
        # renderer failures while creating the env (EGL context on a busy GPU) are retried; other errors raise
        for k in range(1, ENV_BUILD_TRIES + 1):
            try:
                env = _build_env(cfg, demos)
                try:
                    if demos is None:
                        env.reset(seed=specs[0]["seed"] if specs else 0)  # instantiate controllers / action spec
                except BaseException:
                    env.close()
                    raise
                return env
            except Exception as exc:
                if k == ENV_BUILD_TRIES or not _is_render_failure(exc):
                    raise
                logger.warning("building the env failed with a renderer error (try %d/%d), retrying in %.0f s: %r",
                               k, ENV_BUILD_TRIES, ENV_BUILD_RETRY_S, exc)
                time.sleep(ENV_BUILD_RETRY_S)

    try:
        _import_explorer_modules(cfg)
        from openworld.exploration import make_explorer

        demos = _demo_set(cfg)
        env = build_env(demos)
        explorer = make_explorer(
            cfg["explorer"]["name"], seed=int(cfg["collection"]["seed"]) + worker_id, **(cfg["explorer"]["kwargs"] or {})
        )
        encoder = None
        if cfg["save"]["encode_latents"]:
            from openworld.datasets.wm_writer import SVDLatentEncoder

            h, w = cfg["save"]["latent_size"]
            encoder = SVDLatentEncoder(cfg["save"]["svd_path"], device=cfg["save"]["device"], target_h=h, target_w=w)
    except Exception as exc:
        logger.error("worker setup failed: %s\n%s", exc, traceback.format_exc())
        out = [{"episode_id": sp["episode_id"], "error": f"worker setup: {exc!r}"} for sp in specs]
        for r in out:
            report_progress(r)
        return out

    results = []
    for spec in specs:
        attempt = int(spec.get("attempt", 1))
        while True:
            if env is None:  # an earlier rebuild failed: try again for this episode
                try:
                    env = build_env(demos)
                except Exception as exc:
                    logger.error("env rebuild failed: %s\n%s", exc, traceback.format_exc())
                    r = {"episode_id": spec["episode_id"], "error": f"env build failed: {exc!r}"}
                    break
            try:
                r = run_episode(env, explorer, encoder, demos, spec, cfg, dataset_root)
                contact = f", hand-object contact in {100 * r['contact_step_frac']:.1f}% of steps" \
                    if "contact_step_frac" in r else ""
                logger.info("episode %s (%s): %d env steps, %d WM frames, success=%s%s, %.1fs",
                            r["episode_id"], r["split"], r["env_steps"], r["wm_frames"], r["success"], contact,
                            r["seconds"])
                break
            except Exception as exc:  # keep the other episodes going
                retry = attempt < MAX_ATTEMPTS and _is_render_failure(exc)
                logger.error("episode %s failed (attempt %d%s): %s\n%s", spec["episode_id"], attempt,
                             ", rebuilding the env and retrying" if retry else "", exc, traceback.format_exc())
                render_failure = _is_render_failure(exc)
                if render_failure:  # the env's renderer is suspect: never reuse it
                    try:
                        env.close()
                    except Exception:  # noqa: BLE001 - the env is being replaced anyway
                        pass
                    env = None  # rebuilt (with renderer-failure retries) at the top of the loop / next episode
                if not retry:
                    r = {"episode_id": spec["episode_id"], "error": repr(exc)}
                    break
                attempt += 1
        if attempt > 1:
            r["attempts"] = attempt
        results.append(r)
        report_progress(r)  # lets the parent tell finished episodes from unfinished ones if this worker dies
    try:
        explorer.close(dataset_root / "meta")
    finally:
        if env is not None:
            env.close()
    return results


def dataset_info(cfg: dict[str, Any]) -> dict[str, Any]:
    """Settings every episode of a dataset shares (``meta/dataset_info.json``; appends must match).

    Call after :func:`resolve_camera_names`. RoboCasa keeps exactly its original keys so existing
    datasets still accept appends; other env types add ``env_type``, ``env_kwargs`` and the MuJoCo version.
    """
    e, s = cfg["env"], cfg["save"]
    info = {
        "simulator": e["type"],
        "task": e["task"],
        "camera_names": list(e["camera_names"]),
        "image_size": list(e["image_size"]),
        "down_sample_from_env": int(s["down_sample"]),
        "rotation_repr": s["rotation_repr"],
        "encode_latents": bool(s["encode_latents"]),
        "latent_size": list(s["latent_size"]) if s["encode_latents"] else None,
    }
    if e["type"] != "robocasa":
        info["env_type"] = e["type"]
        info["env_kwargs"] = copy.deepcopy(e["kwargs"])
        info["mujoco_version"] = _package_version("mujoco")
        # the backend's resolved settings (defaults filled in, backend version, simulator commit), so an
        # append is refused when a backend default changed, not only when the YAML differs
        info["env_resolved"] = _resolved_env_settings(cfg)
        info["explorer"] = {"name": cfg["explorer"]["name"], "module": cfg["explorer"].get("module"),
                            "kwargs": copy.deepcopy(cfg["explorer"].get("kwargs") or {})}
    return info


def _resolved_env_settings(cfg: dict[str, Any]) -> dict[str, Any] | None:
    e = cfg["env"]
    if e["type"] == "dexjoco":
        from openworld.sim.dexjoco_env import resolved_settings

        kw = dict(_tuplify(dict(e.get("kwargs") or {})))
        kw.update(camera_names=tuple(e["camera_names"]) if e["camera_names"] else None,
                  image_size=tuple(e["image_size"]))
        return resolved_settings(e["task"], **kw)
    return None


def collect(specs: list[dict[str, Any]], cfg: dict[str, Any], num_workers: int,
            worker_errors: list | None = None) -> list[dict[str, Any]]:
    """Run every episode spec in spawned worker processes; re-run the unfinished episodes of a worker that died.

    Every round runs in child processes, even with one worker or one episode left: a renderer crash
    (SIGABRT) kills its process, which must not be the collector that holds the dataset lock. A worker
    that died has its running episode retried once (``MAX_ATTEMPTS``) and its unstarted ones re-run.
    When every worker of ``MAX_EMPTY_CRASH_ROUNDS`` rounds in a row died before finishing a single
    episode (a setup crash: driver, EGL init, imports), the remaining episodes fail instead of being
    blamed one per round. Errors a worker raised after its episodes (``explorer.close``, ``env.close``)
    keep the finished episodes and are appended to ``worker_errors``.
    """
    results: dict[str, dict[str, Any]] = {}
    todo = list(specs)
    rnd = empty_rounds = 0
    while todo:
        n = max(1, min(num_workers, len(todo)))
        chunks = [todo[w::n] for w in range(n)]
        todo = []
        if rnd:
            logger.info("re-running %d episode(s) of crashed workers with %d worker(s)", sum(map(len, chunks)), n)
        round_empty, last_err = True, None
        for (wid, chunk, _), res, err in run_chunks(_worker, [(w, chunks[w], cfg) for w in range(n)], n,
                                                     in_process=False):
            if err is None:
                round_empty = False
                for r in res:
                    results[r["episode_id"]] = r
                continue
            last_err = err
            finished = {r["episode_id"]: r for r in (getattr(err, "progress", None) or [])}
            round_empty = round_empty and not finished
            results.update(finished)
            missing = [sp for sp in chunk if sp["episode_id"] not in finished]
            if not missing:
                logger.error("worker %d failed after finishing its episodes (kept): %s", wid, err)
                if worker_errors is not None:
                    worker_errors.append({"worker": wid, "episodes": [sp["episode_id"] for sp in chunk],
                                          "error": str(err)[:4000]})
                continue
            crashed, rest = missing[0], missing[1:]  # episodes run in order: the first unfinished one was running
            attempt = int(crashed.get("attempt", 1))
            logger.error("worker %d died (%s) during episode %s (attempt %d); %d later episode(s) not started",
                         wid, err, crashed["episode_id"], attempt, len(rest))
            if attempt < MAX_ATTEMPTS:
                todo.append({**crashed, "attempt": attempt + 1})
            else:
                results[crashed["episode_id"]] = {"episode_id": crashed["episode_id"], "attempts": attempt,
                                                  "error": f"worker died: {err!r}"}
            todo += rest
        empty_rounds = empty_rounds + 1 if round_empty else 0
        if todo and empty_rounds >= MAX_EMPTY_CRASH_ROUNDS:
            msg = (f"not run: every worker died before finishing an episode in {empty_rounds} rounds in a row "
                   f"(a setup crash, not this episode; last error: {last_err!r})")
            logger.error("%s; giving up on %d episode(s)", msg, len(todo))
            for sp in todo:
                results[sp["episode_id"]] = {"episode_id": sp["episode_id"], "attempts": int(sp.get("attempt", 1)),
                                             "error": msg}
            todo = []
        rnd += 1
    return [results[sp["episode_id"]] for sp in specs]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--num_episodes", type=int, default=None)
    ap.add_argument("--num_workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--output_root", type=str, default=None)
    ap.add_argument("--dataset_name", type=str, default=None)
    ap.add_argument("--horizon", type=int, default=None)
    ap.add_argument("--no_latents", action="store_true", help="skip SVD-VAE encoding (raw videos only)")
    ap.add_argument("--force", action="store_true", help="append even if settings differ from meta/dataset_info.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    cfg = load_config(args.config, args)
    cfg["_git_state"] = _git_state()
    cfg["_git_commit"] = cfg["_git_state"]["commit"]
    if cfg["_git_state"]["dirty"]:
        logger.warning("collecting from a working tree with %d uncommitted change(s): git_commit %s alone cannot "
                       "reproduce this data (the run log and non-RoboCasa annotations record git_diff_sha1 %s); "
                       "commit first for clean provenance", cfg["_git_state"]["changed_files"],
                       cfg["_git_commit"], cfg["_git_state"]["diff_sha1"])
    _import_explorer_modules(cfg)  # fail fast on a bad module path
    from openworld.exploration import get_explorer_class

    explorer_cls = get_explorer_class(cfg["explorer"]["name"])
    explorer_cls(**(cfg["explorer"]["kwargs"] or {}))  # fail fast on bad options
    if explorer_cls.stateful and int(cfg["collection"]["num_workers"]) > 1:
        logger.warning("explorer %r learns across episodes; using 1 worker instead of %d",
                       cfg["explorer"]["name"], cfg["collection"]["num_workers"])
        cfg["collection"]["num_workers"] = 1

    demos = _demo_set(cfg)
    if demos is not None and demos.env_meta["env_name"] != cfg["env"]["task"]:
        raise SystemExit(f"start demos are for {demos.env_meta['env_name']!r} but env.task is {cfg['env']['task']!r}")
    cfg["env"]["horizon"] = resolve_horizon(cfg)
    cfg["env"]["camera_names"] = resolve_camera_names(cfg)
    s = cfg["save"]
    n_wm = cfg["env"]["horizon"] // int(s["down_sample"]) + 1
    if n_wm < min_wm_frames_for_samples(int(s["num_history"]), int(s["num_frames"])):
        logger.warning("horizon %d gives %d WM frames per episode: too short for any training sample",
                       cfg["env"]["horizon"], n_wm)

    dataset_root = Path(s["output_root"]) / s["dataset_name"]
    info = dataset_info(cfg)
    with dataset_lock(dataset_root):
        ensure_dataset_info(dataset_root, info, force=args.force)
        start_index = next_episode_index(dataset_root)
        specs = episode_specs(cfg, start_index, dataset_root, demos)
        n_workers = max(1, min(int(cfg["collection"]["num_workers"]), len(specs)))
        logger.info("collecting %d episodes into %s (ids %06d..%06d) with %d worker(s)",
                    len(specs), dataset_root, start_index, start_index + len(specs) - 1, n_workers)

        t0 = time.time()
        worker_errors: list[dict[str, Any]] = []
        results = collect(specs, cfg, n_workers, worker_errors)

        counts = rebuild_sample_lists(dataset_root, int(s["num_history"]), int(s["num_frames"]))
        ok = [r for r in results if "error" not in r]
        failed = [r for r in results if "error" in r]
        run_log = {
            "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "wall_seconds": round(time.time() - t0, 1),
            "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
            "git_commit": cfg["_git_commit"],
            "git_state": cfg["_git_state"],
            "episodes": sorted(results, key=lambda r: r["episode_id"]),
            "sample_counts": counts,
        }
        if worker_errors:
            run_log["worker_errors"] = worker_errors
        with_contacts = [r for r in ok if "contact_steps" in r]
        if with_contacts:
            c_steps = sum(r["contact_steps"] for r in with_contacts)
            n_steps = sum(r["env_steps"] for r in with_contacts)
            run_log["hand_object_contact"] = {
                "contact_steps": c_steps, "env_steps": n_steps, "step_frac": round(c_steps / max(1, n_steps), 6),
                "episodes_with_contact": sum(r["contact_steps"] > 0 for r in with_contacts),
                "episodes": len(with_contacts),
            }
        with_excess = [r for r in ok if "hand_limit_excess_steps" in r]
        if with_excess:
            x_steps = sum(r["hand_limit_excess_steps"] for r in with_excess)
            n_steps = sum(r["env_steps"] for r in with_excess)
            run_log["hand_limit_excess"] = {
                "tolerance_rad": HAND_LIMIT_TOL, "steps": x_steps, "env_steps": n_steps,
                "step_frac": round(x_steps / max(1, n_steps), 6),
                "episodes_with_excess": sum(r["hand_limit_excess_steps"] > 0 for r in with_excess),
                "max_rad": max(r["hand_limit_excess_max"] for r in with_excess),
            }
        meta_dir = dataset_root / "meta"
        meta_dir.mkdir(exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        with open(meta_dir / f"collection_{stamp}_{os.getpid()}.json", "w") as f:
            json.dump(run_log, f, indent=2, default=str)
    logger.info("done in %.1fs: %d ok, %d failed, %d successes; samples train=%d val=%d",
                time.time() - t0, len(ok), len(failed), sum(r["success"] for r in ok), counts["train"], counts["val"])
    retried = [r["episode_id"] for r in results if r.get("attempts", 1) > 1]
    if retried:
        logger.info("%d episode(s) needed a retry (renderer failure or crashed worker): %s", len(retried), retried)
    if "hand_object_contact" in run_log:
        hc = run_log["hand_object_contact"]
        logger.info("hand-object contact in %.2f%% of env steps (%d/%d); %d/%d episodes had contact",
                    100 * hc["step_frac"], hc["contact_steps"], hc["env_steps"], hc["episodes_with_contact"],
                    hc["episodes"])
    if "hand_limit_excess" in run_log:
        hx = run_log["hand_limit_excess"]
        logger.info("a finger was > %.2f rad past its joint range in %.2f%% of env steps (%d/%d, %d episodes, "
                    "max %.3f rad)", hx["tolerance_rad"], 100 * hx["step_frac"], hx["steps"], hx["env_steps"],
                    hx["episodes_with_excess"], hx["max_rad"])
    if worker_errors:
        logger.error("%d worker(s) failed after finishing their episodes (episodes kept; see worker_errors in "
                     "the run log)", len(worker_errors))
    if counts["val"] == 0:
        logger.warning("%s has no val samples: it is skipped for validation, and training needs at "
                       "least one mixed-in dataset with val samples", dataset_root.name)
    sys.exit(1 if (failed or worker_errors) else 0)


if __name__ == "__main__":
    main()
