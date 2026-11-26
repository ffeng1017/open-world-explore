"""Collect interaction data in simulation with an exploration policy and write it
in the world-model training format (read by ``LiberoLatentDataset``).

    MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=7 MUJOCO_EGL_DEVICE_ID=7 OMP_NUM_THREADS=1 \\
    python scripts/collect_sim_data.py --config configs/collection/robocasa_random.yaml

Each episode: build/rebuild a scene -> ``explorer.reset`` -> step the env with
``explorer.act`` for ``horizon`` env steps (20 Hz) -> keep every
``down_sample``-th frame (5 Hz) for the world model, plus full-rate actions,
proprioception and MuJoCo states in ``extras/<id>/traj.npz``.

Episodes start from one of (``start.mode``):

* ``reset``        -- a fresh RoboCasa scene sampled from ``env.split``;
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
    assign_split,
    dataset_lock,
    ensure_dataset_info,
    min_wm_frames_for_samples,
    next_episode_index,
    rebuild_sample_lists,
    sample_counts,
)
from openworld.utils.parallel import run_chunks  # noqa: E402

logger = logging.getLogger("collect_sim_data")


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

DEFAULTS: dict[str, Any] = {
    "env": {
        "simulator": "robocasa",
        "task": "OpenDrawer",
        "split": "target",
        "camera_names": ["robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right"],
        "image_size": [256, 256],
        "horizon": None,
        "settle_steps": 0,
        "clutter_mode": 1,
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
        "output_root": "data/robocasa_wm",
        "dataset_name": None,
        "down_sample": 4,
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
    },
}
FREE_FORM = {("explorer", "kwargs")}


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


def _validate(cfg: dict[str, Any]) -> None:
    e, s, st, c = cfg["env"], cfg["save"], cfg["start"], cfg["collection"]
    if st["mode"] not in ("reset", "demo_start", "demo_random"):
        raise ValueError(f"start.mode must be reset | demo_start | demo_random, got {st['mode']!r}")
    if e["horizon"] is not None and int(e["horizon"]) <= 0:
        raise ValueError("env.horizon must be null or > 0")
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
    if not cfg["save"]["dataset_name"]:
        cfg["save"]["dataset_name"] = f"{cfg['env']['simulator']}_{cfg['env']['task']}_{cfg['explorer']['name']}"
    _validate(cfg)
    return cfg


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def _import_explorer_modules(cfg: dict[str, Any]) -> None:
    mods = cfg["explorer"].get("module") or []
    for m in [mods] if isinstance(mods, str) else mods:
        importlib.import_module(m)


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
    kwargs = dict(task=e["task"], camera_names=e["camera_names"], image_size=tuple(e["image_size"]), split=e["split"])
    if demos is not None:
        kwargs["env_meta"] = demos.env_meta  # identical controller config / scene settings for replay
    else:
        kwargs["clutter_mode"] = e["clutter_mode"]
    return make_env(e["simulator"], **kwargs)


def resolve_horizon(cfg: dict[str, Any]) -> int:
    if cfg["env"]["horizon"]:
        return int(cfg["env"]["horizon"])
    if cfg["env"]["simulator"] == "robocasa":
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


def run_episode(env, explorer, encoder, demos, spec: dict[str, Any], cfg: dict[str, Any], dataset_root: Path):
    from openworld.datasets.wm_writer import stack_states, write_sim_episode

    e, s, st = cfg["env"], cfg["save"], cfg["start"]
    d = int(s["down_sample"])
    horizon = int(e["horizon"])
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
    explorer.reset(env, obs, context)

    cams = list(env.camera_names)
    frames = {c: [obs["images"][c]] for c in cams}
    wm_states, wm_steps = [obs["state"]], [0]
    full_states = [obs["state"]]
    sim_states = [env.get_sim_state()] if s["save_sim_states"] else None
    actions_log, rewards, successes = [], [], []

    for t in range(horizon):
        action = np.asarray(explorer.act(obs), dtype=np.float64)
        next_obs, reward, done, info = env.step(action)
        info["t"], info["last_step"] = t, t == horizon - 1
        explorer.observe(obs, action, next_obs, reward, done, info)
        actions_log.append(action)
        rewards.append(reward)
        successes.append(bool(info.get("success", False)))
        full_states.append(next_obs["state"])
        if sim_states is not None:
            sim_states.append(env.get_sim_state())
        obs = next_obs
        if (t + 1) % d == 0:
            for c in cams:
                frames[c].append(obs["images"][c])
            wm_states.append(obs["state"])
            wm_steps.append(t + 1)
        if explorer.should_stop() or (cfg["collection"]["stop_on_success"] and successes[-1]):
            break

    n_steps = len(actions_log)
    first_success = int(np.argmax(successes)) + 1 if any(successes) else None
    traj = {f"state_{k}": v for k, v in stack_states(full_states).items()}  # (n_steps + 1, .)
    traj.update(
        actions=np.asarray(actions_log, dtype=np.float32).reshape(n_steps, -1),  # actions[t]: state[t] -> state[t+1]
        rewards=np.asarray(rewards, dtype=np.float32),
        success=np.asarray(successes, dtype=bool),
        wm_frame_env_steps=np.asarray(wm_steps, dtype=np.int32),
    )
    if sim_states is not None:
        traj["sim_states"] = np.asarray(sim_states, dtype=np.float64)

    extra = {
        "source": "sim_replay" if cfg["explorer"]["name"] == "replay" else "sim_exploration",
        "simulator": e["simulator"],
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
    )
    summary = {
        "episode_id": spec["episode_id"],
        "split": spec["split"],
        "env_steps": n_steps,
        "wm_frames": len(wm_steps),
        "success": bool(any(successes)),
        "seconds": round(time.time() - t_start, 1),
    }
    explorer.end_episode(summary)
    return summary


# ---------------------------------------------------------------------------
# workers
# ---------------------------------------------------------------------------


def _worker(payload):
    worker_id, specs, cfg = payload
    os.environ.setdefault("MUJOCO_GL", "egl")
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s [w{worker_id}] %(levelname)s: %(message)s")
    dataset_root = Path(cfg["save"]["output_root"]) / cfg["save"]["dataset_name"]
    try:
        _import_explorer_modules(cfg)
        from openworld.exploration import make_explorer

        demos = _demo_set(cfg)
        env = _build_env(cfg, demos)
        if demos is None:
            env.reset(seed=specs[0]["seed"] if specs else 0)  # instantiate controllers / action spec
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
        return [{"episode_id": sp["episode_id"], "error": f"worker setup: {exc!r}"} for sp in specs]

    results = []
    for spec in specs:
        try:
            r = run_episode(env, explorer, encoder, demos, spec, cfg, dataset_root)
            logger.info("episode %s (%s): %d env steps, %d WM frames, success=%s, %.1fs",
                        r["episode_id"], r["split"], r["env_steps"], r["wm_frames"], r["success"], r["seconds"])
        except Exception as exc:  # keep the other episodes going
            logger.error("episode %s failed: %s\n%s", spec["episode_id"], exc, traceback.format_exc())
            r = {"episode_id": spec["episode_id"], "error": repr(exc)}
        results.append(r)
    try:
        explorer.close(dataset_root / "meta")
    finally:
        env.close()
    return results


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
    cfg["_git_commit"] = _git_commit()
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
    s = cfg["save"]
    n_wm = cfg["env"]["horizon"] // int(s["down_sample"]) + 1
    if n_wm < min_wm_frames_for_samples(int(s["num_history"]), int(s["num_frames"])):
        logger.warning("horizon %d gives %d WM frames per episode: too short for any training sample",
                       cfg["env"]["horizon"], n_wm)

    dataset_root = Path(s["output_root"]) / s["dataset_name"]
    info = {
        "simulator": cfg["env"]["simulator"],
        "task": cfg["env"]["task"],
        "camera_names": list(cfg["env"]["camera_names"]),
        "image_size": list(cfg["env"]["image_size"]),
        "down_sample_from_env": int(s["down_sample"]),
        "rotation_repr": s["rotation_repr"],
        "encode_latents": bool(s["encode_latents"]),
        "latent_size": list(s["latent_size"]) if s["encode_latents"] else None,
    }
    with dataset_lock(dataset_root):
        ensure_dataset_info(dataset_root, info, force=args.force)
        start_index = next_episode_index(dataset_root)
        specs = episode_specs(cfg, start_index, dataset_root, demos)
        n_workers = max(1, min(int(cfg["collection"]["num_workers"]), len(specs)))
        chunks = [specs[w::n_workers] for w in range(n_workers)]
        logger.info("collecting %d episodes into %s (ids %06d..%06d) with %d worker(s)",
                    len(specs), dataset_root, start_index, start_index + len(specs) - 1, n_workers)

        t0 = time.time()
        results = []
        for (wid, chunk, _), res, err in run_chunks(_worker, [(w, chunks[w], cfg) for w in range(n_workers)], n_workers):
            if err is not None:
                results += [{"episode_id": sp["episode_id"], "error": f"worker {wid} died: {err!r}"} for sp in chunk]
            else:
                results += res

        counts = rebuild_sample_lists(dataset_root, int(s["num_history"]), int(s["num_frames"]))
        ok = [r for r in results if "error" not in r]
        failed = [r for r in results if "error" in r]
        run_log = {
            "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "wall_seconds": round(time.time() - t0, 1),
            "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
            "git_commit": cfg["_git_commit"],
            "episodes": sorted(results, key=lambda r: r["episode_id"]),
            "sample_counts": counts,
        }
        meta_dir = dataset_root / "meta"
        meta_dir.mkdir(exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        with open(meta_dir / f"collection_{stamp}_{os.getpid()}.json", "w") as f:
            json.dump(run_log, f, indent=2, default=str)
    logger.info("done in %.1fs: %d ok, %d failed, %d successes; samples train=%d val=%d",
                time.time() - t0, len(ok), len(failed), sum(r["success"] for r in ok), counts["train"], counts["val"])
    if counts["val"] == 0:
        logger.warning("%s has no val samples: it is skipped for validation, and training needs at "
                       "least one mixed-in dataset with val samples", dataset_root.name)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
