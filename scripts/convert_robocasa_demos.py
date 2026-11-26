"""Convert RoboCasa365 demonstrations (LeRobot format) into the world-model
training format, so demos and exploration data can be mixed in one run.

    MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=7 python scripts/convert_robocasa_demos.py \\
        --task OpenDrawer --split target --source human \\
        --output_root data/robocasa_wm --dataset_name robocasa_OpenDrawer_demos \\
        --max_episodes 50 --num_workers 4

``--frames render`` (default) restores each recorded MuJoCo state every
``down_sample`` steps and re-renders the cameras, so demo frames go through the
same renderer (and are encoded from the same uncompressed images) as
``scripts/collect_sim_data.py``. ``--frames video`` decodes the dataset's h264
videos instead (faster, no assets needed, but lossy and not pixel-identical to
collected data). Proprioception comes from the simulator in render mode and from
the parquet in video mode; the script cross-checks the two in render mode.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from openworld.datasets.wm_writer import (  # noqa: E402
    assign_split,
    dataset_lock,
    ensure_dataset_info,
    existing_episode_ids,
    rebuild_sample_lists,
)
from openworld.utils.parallel import run_chunks  # noqa: E402

logger = logging.getLogger("convert_robocasa_demos")


def _convert(payload):
    worker_id, jobs, args = payload
    os.environ.setdefault("MUJOCO_GL", "egl")
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s [w{worker_id}] %(levelname)s: %(message)s")
    from openworld.datasets.wm_writer import SVDLatentEncoder, write_sim_episode
    from openworld.sim.robocasa_demos import RoboCasaDemoSet

    try:
        demos = RoboCasaDemoSet(args.dataset)
        dataset_root = Path(args.output_root) / args.dataset_name
        env = None
        if args.frames == "render":
            from openworld.sim.robocasa_env import RoboCasaEnv

            env = RoboCasaEnv(
                demos.env_meta["env_name"], camera_names=args.cameras,
                image_size=(args.image_size, args.image_size), env_meta=demos.env_meta,
            )
        encoder = None
        if not args.no_latents:
            encoder = SVDLatentEncoder(args.svd_path, device=args.device,
                                       target_h=args.latent_size, target_w=args.latent_size)
    except Exception as exc:
        logger.error("worker setup failed: %s\n%s", exc, traceback.format_exc())
        return [{"demo_episode": ep, "episode_id": eid, "error": f"worker setup: {exc!r}"} for ep, eid, _ in jobs]
    d = args.down_sample
    results = []
    for ep, episode_id, split in jobs:
        t0 = time.time()
        try:
            T = demos.length(ep)
            sim_states = demos.sim_states(ep)
            actions = demos.env_actions(ep)
            pq = demos.robot_states(ep)
            idx = list(range(0, T, d))
            max_state_err = None
            if env is not None:
                env.reset_to_scene(demos.model_xml(ep), demos.ep_meta(ep), sim_states[0])
                frames = {c: [] for c in args.cameras}
                states = []
                errs = []
                for t in idx:
                    obs = env.set_sim_state(sim_states[t])
                    for c in args.cameras:
                        frames[c].append(obs["images"][c])
                    states.append(obs["state"])
                    q_sim, q_pq = obs["state"]["eef_quat"], pq["eef_quat"][t]
                    errs.append(max(
                        float(np.abs(obs["state"]["eef_pos"] - pq["eef_pos"][t]).max()),
                        float(np.abs(obs["state"]["gripper_qpos"] - pq["gripper_qpos"][t]).max()),
                        float(min(np.abs(q_sim - q_pq).max(), np.abs(q_sim + q_pq).max())),  # q ~ -q
                    ))
                max_state_err = float(max(errs))
                if max_state_err > 1e-3:
                    logger.warning("episode %d: sim vs parquet proprio mismatch %.2e", ep, max_state_err)
            else:
                frames = {c: list(demos.video_frames(ep, c)[idx]) for c in args.cameras}
                states = [{k: v[t] for k, v in pq.items()} for t in idx]
            # Same convention as collect_sim_data: len(state) == len(actions) + 1 and
            # actions[t] takes state[t] to state[t + 1]. Demos record T states and the
            # T actions taken from them, so the last action (whose result is not
            # recorded) is dropped.
            traj = {f"state_{k}": v for k, v in pq.items()}
            traj.update(actions=actions[: T - 1].astype(np.float32), sim_states=sim_states,
                        wm_frame_env_steps=np.asarray(idx, dtype=np.int32))
            write_sim_episode(
                dataset_root=dataset_root,
                split=split,
                episode_id=episode_id,
                frames=frames,
                states=states,
                language=demos.language(ep),
                fps=int(round(demos.fps / d)),
                rotation_repr=args.rotation_repr,
                encoder=encoder,
                write_raw=not args.no_raw,
                extra_annotation={
                    "source": "robocasa_demo",
                    "simulator": "robocasa",
                    "env_name": demos.env_meta["env_name"],
                    "demo_dataset": str(demos.path),
                    "demo_episode": int(ep),
                    "frames_from": args.frames,
                    "env_control_freq": demos.fps,
                    "down_sample_from_env": d,
                    "episode_env_steps": int(T - 1),
                    "is_success": True,
                    "image_size": [args.image_size, args.image_size],
                    "sim_vs_parquet_max_err": max_state_err,
                },
                traj_arrays=traj,
                ep_meta=demos.ep_meta(ep),
            )
            results.append({"demo_episode": ep, "episode_id": episode_id, "split": split,
                            "wm_frames": len(idx), "seconds": round(time.time() - t0, 1),
                            "max_state_err": max_state_err})
            logger.info("demo %d -> %s (%s): %d WM frames, %.1fs", ep, episode_id, split, len(idx), time.time() - t0)
        except Exception as exc:
            logger.error("demo %d failed: %s\n%s", ep, exc, traceback.format_exc())
            results.append({"demo_episode": ep, "episode_id": episode_id, "error": repr(exc)})
    if env is not None:
        env.close()
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset", type=str, help="path to a RoboCasa LeRobot dataset dir (.../lerobot)")
    src.add_argument("--task", type=str, help="RoboCasa task name; resolved with --split/--source")
    ap.add_argument("--split", default="target", choices=["target", "pretrain"])
    ap.add_argument("--source", default="human", choices=["human", "mimicgen"])
    ap.add_argument("--output_root", default="data/robocasa_wm")
    ap.add_argument("--dataset_name", default=None)
    ap.add_argument("--episodes", type=int, nargs="*", default=None, help="demo episode indices (default: all)")
    ap.add_argument("--max_episodes", type=int, default=None)
    ap.add_argument("--frames", choices=["render", "video"], default="render")
    ap.add_argument("--cameras", nargs="+",
                    default=["robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right"])
    ap.add_argument("--image_size", type=int, default=256)
    ap.add_argument("--down_sample", type=int, default=4, help="20 Hz -> 5 Hz")
    ap.add_argument("--rotation_repr", default="axisangle_rel", choices=["axisangle_rel", "axisangle", "rot6d"])
    ap.add_argument("--val_fraction", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--svd_path", default="external/stable-video-diffusion-img2vid")
    ap.add_argument("--latent_size", type=int, default=320)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no_latents", action="store_true")
    ap.add_argument("--no_raw", action="store_true", help="skip raw mp4s")
    ap.add_argument("--num_workers", type=int, default=1)
    ap.add_argument("--num_history", type=int, default=6)
    ap.add_argument("--num_frames", type=int, default=5)
    ap.add_argument("--force", action="store_true", help="append even if settings differ from meta/dataset_info.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    from openworld.sim.robocasa_demos import RoboCasaDemoSet, resolve_dataset_path

    if args.task:
        args.dataset = str(resolve_dataset_path(args.task, args.split, args.source))
    demos = RoboCasaDemoSet(args.dataset)
    if args.dataset_name is None:
        tag = f"{args.split}_{args.source}_" if args.task else ""
        args.dataset_name = f"robocasa_{demos.env_meta['env_name']}_{tag}demos"
    dataset_root = Path(args.output_root) / args.dataset_name
    info = {
        "simulator": "robocasa",
        "task": demos.env_meta["env_name"],
        "demo_dataset": str(demos.path),
        "frames_from": args.frames,
        "camera_names": list(args.cameras),
        "image_size": [args.image_size, args.image_size],
        "down_sample_from_env": args.down_sample,
        "rotation_repr": args.rotation_repr,
        "encode_latents": not args.no_latents,
        "latent_size": None if args.no_latents else [args.latent_size, args.latent_size],
        "split_seed": args.seed,
        "val_fraction": args.val_fraction,
    }

    with dataset_lock(dataset_root):
        ensure_dataset_info(dataset_root, info, force=args.force)
        eps = args.episodes if args.episodes else demos.episode_indices()
        if args.max_episodes is not None:
            eps = eps[: args.max_episodes]
        # Episode ids follow the demo index so re-running is idempotent; skip done ones.
        # Splits follow assign_split(demo index) so demo-initialised exploration
        # (collect_sim_data.py, same val_fraction / seed) lands in the same split.
        done = set(existing_episode_ids(dataset_root))
        jobs = []
        for ep in eps:
            eid = f"{int(ep):06d}"
            if eid not in done:
                jobs.append((int(ep), eid, assign_split(int(ep), args.val_fraction, args.seed)))
        logger.info("%s: %d demos to convert (%d of the requested already on disk) -> %s",
                    demos.path, len(jobs), len(eps) - len(jobs), dataset_root)

        n = max(1, min(args.num_workers, len(jobs) or 1))
        results = []
        for (wid, chunk, _), res, err in run_chunks(_convert, [(w, jobs[w::n], args) for w in range(n)], n):
            if err is not None:
                results += [{"demo_episode": ep, "episode_id": eid, "error": f"worker {wid} died: {err!r}"}
                            for ep, eid, _ in chunk]
            else:
                results += res
        counts = rebuild_sample_lists(dataset_root, args.num_history, args.num_frames)
    failed = [r for r in results if "error" in r]
    errs = [r["max_state_err"] for r in results if r.get("max_state_err") is not None]
    logger.info("converted %d, failed %d; samples train=%d val=%d; max sim-vs-parquet proprio err %s",
                len(results) - len(failed), len(failed), counts["train"], counts["val"],
                f"{max(errs):.2e}" if errs else "n/a")
    if counts["val"] == 0:
        logger.warning("%s has no val samples (val_fraction=%s); it will be skipped for validation",
                       dataset_root.name, args.val_fraction)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
