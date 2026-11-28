# DexJoCo: notes for a second SimEnv backend

Survey of [DexJoCo](https://github.com/brave-eai/dexjoco) (MIT; arXiv 2605.16257) as the next backend for `openworld/sim` after RoboCasa (see [ROBOCASA.md](ROBOCASA.md)).

**Status.** `openworld/sim/dexjoco_env.py` (`make_env("dexjoco", ...)`) implements the six **single-arm** tasks with reset-based starts, in a `delta` (explorer) and a `native` action mode, with exact snapshot/restore. It runs in its own venv (section 11; API in section 12, measured behaviour in section 13). The collector, writer, checker, norm stats and world-model training handle it end to end (22-D conditioning, 2 cameras): **section 14 is the how-to**. Not implemented yet: bimanual tasks (`NotImplementedError`), the `abs_rotvec` mode, demo-started episodes and demo conversion.

Sections 1-10 are the survey. They come from the code at commit `8d23b0f` (2026-05, "Add LeRobot and Zarr data conversion toolkit") and from runs on a Linux H200 server: the env runs headless in its own uv venv; random-action rollouts were run for water_plant (single-arm) and bimanual_hanoi, and a reset-only sweep covered all 11 tasks. Exact snapshot/restore works, but needs a different method than `RoboCasaEnv` (section 5). The probe scripts used are not part of this repo.

## 1. What DexJoCo is (from code)
- **Robots.** Each arm is a Franka Panda (7-DoF, MJCF from mujoco_menagerie) carrying a Wonik **Allegro hand** (16-DoF). Bimanual tasks use two of these.
  - Arm control: torque-driven. A Python operational-space controller (`dexjoco/sim/controllers/opspace.py`) runs every physics substep. It drives the `attachment_site` toward a **mocap target**. Gains: kp_pos 400, kp_ori 200, damping ratio 4, null-space pull to the home joints. It uses `dm_robotics.transformations`, which pulls in jax.
  - Hand control: position servos with kp=2 (`gainprm=[2,0,0]`, `biasprm=[0,-2,0]`).
- **Timing.**
  - `physics_dt` is 0.002 s and `control_dt` is 0.02 s, so each `step()` runs 10 substeps: **50 Hz in sim time**.
  - Each `step()` also sleeps to a **wall-clock 1/hz**, and the TaskConfig passes `hz=30`.
  - Data and video are labelled **30 fps** (`timestamp = arange(T)/30`, LeRobot `fps: 30`). So one recorded frame is one env step, which is 0.02 s of sim time.
- **Structure.**
  - Each task has a `TaskConfig`: `dexjoco.tasks.mappings.CONFIG_MAPPING[name]()`.
  - `get_environment(policy_mode, render_mode, randomize, seed, randomize_dynamics, **kw)` builds the wrapper chain `DexjocoObsAdapter(SingleArmPolicyWrapper|DualArmPolicyWrapper(Panda*GymEnv))`.
  - The API is gymnasium-style: `reset() -> (obs, info)` and `step() -> (obs, r, terminated, truncated=False, info)`.
  - Success is `info["succeed"]`, and reward is 1.0 on success.

### The 11 tasks
Env step limits come from the env `step()`. Success criteria come from `_compute_success`. Prompts are in `configs/rand_obj/*.yaml`.

| task | setup | env step limit | success (all must hold) | LeRobot cameras |
|---|---|---|---|---|
| water_plant | single | 1000 | nozzle ref point inside a cylinder (r 0.2, half-height 0.2) around the plant while the trigger joint is >0.34, for 30 consecutive steps. Terminates as a **failure** if the trigger is pulled outside. | front, wrist |
| hammer_nail | single | 1000 | nail depth >= 0.04 m | front, wrist |
| click_mouse | single | 1200 | mouse on the pad and display turned blue (click), for 10 consecutive steps. The eval does a fixed 30-step pre-roll "to align with dataset". | ego_right, wrist |
| pick_bucket | single | 1200 | boxed food inside the bucket bbox, and bucket bottom lifted >= 0.15 m | front, wrist |
| pinch_tongs | single | 1000 | tongs lifted >= table + 0.10 m with >= 3 open-close pinches, held 30 steps | front, wrist |
| fold_glasses | single | 1200 | both temple joints > 1.1 rad and glasses inside the case, 50 consecutive steps | front, wrist |
| bimanual_assembly | dual | 1500 | peg in contact with the socket bottom, 30 consecutive steps | ego, wrist_left, wrist_right |
| bimanual_hanoi | dual | 1500 | stack large/medium/small on peg C (xy <= 4 cm, z <= 1.2 cm, static) for 20 steps. An illegal stack or a disk on the table for 10 steps terminates the episode, then **auto-resets after 3 s of wall clock** (`time.time()`). | same |
| bimanual_microwave_cook | dual | 1100 | hot dog inside, door closed (\|q\| < 0.01), start button in contact | same |
| bimanual_photograph | dual | 1000 | camera view within the target region around the logo, camera axis within the angle threshold, shutter pressed | same |
| bimanual_unlock_ipad | dual | 1200 | screen unlocked (password, default 123) for 10 steps. A wrong password terminates the episode. | same |

Demo length: water_plant averages 27,745 frames / 100 episodes, about 277 frames (about 9.2 s at the 30 fps label, about 5.5 s of sim time).

## 2. Action spaces (most important gotchas)
- **Actions are ABSOLUTE targets, not deltas.**
  - Per arm: TCP target `xyz` in the world frame (m) plus quaternion **wxyz**, written to the mocap body.
  - Per hand: 16 Allegro joint position targets (rad).
  - Hand ctrl ranges (same for ff/mf/rf):
    - j0: [-0.47, 0.47]
    - j1: [-0.196, 1.61]
    - j2: [-0.174, 1.709]
    - j3: [-0.227, 1.618]
  - Hand ctrl ranges for the thumb:
    - th0: [0.263, 1.396]
    - th1: [-0.105, 1.163]
    - th2: [-0.189, 1.644]
    - th3: [-0.162, 1.719]
- **Bounds are misleading.** The raw env declares `Box(-1,1,(23,))`, which is meaningless (z is about 1.5 m). The policy wrapper declares `Box(-inf,inf)`.
- **Special cases.**
  - A pose of exactly zero (xyz=0 and quat=0) means "keep the previous mocap target".
  - The hand-joint vector is always applied.
  - hammer_nail has a second mocap (the nail); use `raw._panda_mocap_id`, not index 0.
- **Home pose.**
  - Single-arm TCP: (-0.443, 0, 1.517).
  - Bimanual: right (-0.443, -0.4, 1.517), left (-0.443, +0.4, 1.517).
  - Quaternion wxyz (0, -1, 0, -0.0025), which is **exactly 180 deg about x**.
- **Holding still.** `tcp_pose` (flange sensor) sits at `attachment_site`, which is the mocap frame. Sending the current state as the action holds the arm still: 4e-7 m drift over 30 steps.

### Layouts
- **Env/policy-mode layout (`env.step`):**
  - Single (23): `[xyz3, quat_wxyz4, hand16]`.
  - Dual (46): `[r_xyz, r_quat, l_xyz, l_quat, r_hand16, l_hand16]`.
- **Recorded raw `action` (zarr):**
  - Dual (46): `[r_pose7, r_hand16, l_pose7, l_hand16]`, i.e. the raw env's `{right, left}` dict order. `replay_demos_zarr.py` bypasses the policy wrapper for this reason.
- **`action_rotvec` (zarr), which is the LeRobot `action` and the pi0.5 target:**
  - Single (22): `[xyz, rotvec, hand16]`.
  - Dual (44): `[r_xyz, r_rotvec, r_hand, l_xyz, l_rotvec, l_hand]`. This is **interleaved per arm**.
  - `DexJoCoOpenPIEnv._process_action` converts it to the env layout with scipy `as_quat(scalar_first=True)`.
- **State, i.e. the LeRobot `observation.state` (env `state[:23/46]`):**
  - Single: `[tcp_xyz, tcp_quat_wxyz, hand16]`.
  - Dual: `[r_tcp7, l_tcp7, r_hand16, l_hand16]`. Poses are grouped first, unlike `action_rotvec`.
- **Left-hand joint order is mirrored.** It is `[rf0-3, mf0-3, ff0-3, th0-3]`, versus `[ff, mf, rf, th]` for the right hand. Actions and observations use the same per-hand order, but you must permute if you share an embedding between hands.
- **Rotvec discontinuity (same problem as RoboCasa).** Home is at angle pi, so raw rotvec flips by about 2pi under tiny rotations. In a 300-step random walk there were 2 jumps > 1 rad (max 6.28). Measured relative to a 180-deg-about-x reference there were **0** (max 0.015 rad).
  - DexJoCo's own `action_rotvec` (the pi0.5 target) therefore contains these flips.
  - Quaternion w also changes sign (2 times in 300 steps). Canonicalise the hemisphere.
- **Hand tracking.** In free space the hand reaches its targets within about 15 steps (0.3 s). Steady-state error is about 0.01-0.03 rad, and larger in contact. So commanded and measured hand joints differ.

## 3. Observations and cameras
- `DexjocoObsAdapter` returns a flat dict. `obs["state"]` is float64 and made of `proprio_keys` concatenated. Images are **top-level keys**, not under `obs["images"]`.
- **The state includes privileged per-episode constants.** These are the initial object poses (`*_ori_pose`, 7 each), `hanoi_base_ori_pos` (3) and `table_delta_height` (1). Proprioception is only the first 23/46 dims.
- Full state dims:

| task | full state dim |
|---|---|
| water_plant, fold_glasses, hammer_nail, pick_bucket | 38 |
| click_mouse, pinch_tongs | 31 |
| hanoi | 50 |
| other bimanual tasks | 61 |

- `gripper_pose` is declared as (16,) but is actually (16,1); it is flattened anyway.
- **Images.** All cameras are **640x640x3 uint8 and already upright** (gymnasium's renderer flips them; I checked visually).
  - water_plant renders 2 cameras: wrist, front.
  - The other single-arm tasks render 4: front, ego_left, ego_right, wrist.
  - Bimanual tasks render 3: ego, wrist_left, wrist_right.
- Key → model camera mapping:

| obs key | MuJoCo camera |
|---|---|
| front | front |
| ego_left | left |
| ego_right | right |
| wrist | handcam_rgb |
| ego | back |
| wrist_left | handcam_rgb_left |
| wrist_right | handcam_rgb_right |

- Resolution is fixed by `GymRenderingSpec` (640). water_plant has no `render_spec` argument.
- My own `mujoco.Renderer(m, H, W)` on the same model/data gives **pixel-identical** frames at 640, so a backend can render any camera at any size itself.
- **Raw-data mismatch.** Raw demos have 4 videos for every single-arm task, water_plant included (ego_left, ego_right, front, wrist). But the current water_plant env renders only 2, so the code version differs from the data.
- **Language** is per task, from `configs/rand_obj/<task>.yaml:prompt`. There are also password-reasoning variants in `configs/ipad_reasoning`.

## 4. Randomisation regimes and resetting to a recorded state
- **rand_obj** (`randomize=False`, the default) is always on. Each reset draws object xy from uniform boxes, plus table height `delta_h ~ U(0, 0.05)` m.
- **rand_full** (`randomize=True`, `--rand-full`) adds three things:
  - a random third-person camera from a preset list (`replay_cameras.npy`, or `_2.npy` for bimanual) written into the `front`/`back` model camera, with the obs key renamed to **`random_camera`**;
  - light jitter;
  - one of 20 table materials.
- **Dynamics** (`randomize_dynamics=True`) randomises task-object physics. For water_plant: spray joint frictionloss U(0, 0.05), stiffness x U(0.75, 1.25), mass x U(0.75, 1.25).
- **RNG is global.**
  - The env constructor calls `np.random.seed(seed)` and `random.seed(seed)`.
  - `reset()` **ignores its seed argument** and draws from the global `np.random` and `random`.
  - Verified: `np.random.seed(s); random.seed(s); env.reset()` is deterministic, and a different seed gives a different scene (water_plant and hanoi).
- **Restoring a recorded initial state.** Call `dexjoco.tasks.state_restorers.restore_initial_state(env, task, cfg, state0)` after `reset()`. It splits `state[0]` by `proprio_keys` and patches the model and data (table height, legs, object poses), then runs `mj_forward`.
  - This needs the **full raw zarr `state`**. The LeRobot `observation.state` is sliced to 23/46, so LeRobot data alone cannot rebuild scenes.
  - The recorded state holds only *initial* object poses. Mid-episode states are not recoverable, only open-loop action replay from t=0 (`scripts/replay_demos_zarr.py`). I did not test this because I downloaded no raw episode.
  - rand_full visual parameters (camera preset index, lights, texture) are **not recorded anywhere**.

## 5. Save/restore of MuJoCo state (tested, 20 random steps after 40 warm-up steps)

| method | vs. the original continuation | branch vs. branch |
|---|---|---|
| A. full in-place copy of every same-shape MjData ndarray (164 arrays) from `copy.copy(d)`, plus `d.time` | **bit-exact**: qpos, qvel, ctrl, mocap, all images, info (water_plant and hanoi), 0.5-0.7 ms | exact |
| B. `mj_setState(mjSTATE_INTEGRATION)` + `mj_forward` (the first version of RoboCasaEnv.restore) | **not exact**: max diff 1.5e-3 (water_plant) / 2.1e-3 (hanoi), qpos 1e-6, pixels up to 111-136 | **bit-exact** |
| C. INTEGRATION without forward | worse: 2.8e-2 / 9.4e-2 | n/a |

- **Why B fails.** After `mj_step`, the derived quantities (`site_xpos`, `qM`, `qfrc_bias`, `sensordata`) belong to the *pre-integration* state. DexJoCo's Python opspace controller and the observation sensors read them directly. `mj_forward` after restore recomputes them at the post-integration state, which shifts the first substep. Measured shifts: site_xpos 5e-4, qfrc_bias 4e-2.
- Note that `mujoco.mj_copyData` is not exposed in the Python bindings (3.4.0).
- **Python-side episode state does not change physics** (case D: physics was exact without it), but it is needed for exact success/termination/visuals:
  - `env_step`, `_success_counter`/`_success_trigger_count`, `_trigger_pulled`, `_cone_alpha_counter`
  - hanoi `_illegal_*` and `_pending_illegal_*`
  - ipad `_unlock_failed`
- **Model arrays mutated during the episode.** water_plant sets the cone `geom_rgba` every step, and the photograph and ipad screen effects change the model too. The reset-time model edits (table, objects, camera, lights, materials, dynamics) are constant within an episode, but **must be saved for cross-episode restore**.

## 6. Install (no conda, no sudo) — exact commands that worked
```bash
cd ~/proj && git clone --depth 1 https://github.com/brave-eai/dexjoco.git dexjoco
cd ~/proj/dexjoco
~/.local/bin/uv venv --python 3.11 ~/proj/dexjoco/.venv      # CPython 3.11.18 (yaml asks 3.11)
source ~/proj/dexjoco/.venv/bin/activate
~/.local/bin/uv pip install -e ./dexjoco -e ./openpi/packages/openpi-client   # 45 pkgs, ~1 min
# runtime (IMPORTANT: see GPU note)
export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=1 MUJOCO_EGL_DEVICE_ID=7
```
- Installed versions: mujoco 3.4.0, gymnasium 1.0.0, numpy 1.26.4, scipy 1.17.1, zarr 2.18.6, opencv 4.11, av 18.1.
- jax/jaxlib 0.7.1 (326 MB) come in through `dm-robotics-transformations`.
- `openpi-client` is only needed for the OpenPI eval wrapper; `-e ./dexjoco` alone is enough for the env.
- **Disk:** about 1.4 GB in `~/proj/dexjoco` (repo + .git + 170 MB of XML assets is 294 MB; .venv is about 1.1 GB).
- **GPU gotcha.** `mujoco.egl` enumerates all EGL devices whatever `CUDA_VISIBLE_DEVICES` says. With `CUDA_VISIBLE_DEVICES=7`, only EGL device **7** maps to a CUDA device.
  - `MUJOCO_EGL_DEVICE_ID=0`, or leaving it unset, renders on **physical GPU 0**.
  - Use `MUJOCO_EGL_DEVICE_ID=7`. nvidia-smi then shows the process on GPU 7.
  - robosuite maps `CUDA_VISIBLE_DEVICES` itself, so RoboCasa is not affected.
- **Version conflict with the main venv.** The main venv has mujoco 3.3.1, numpy 2.2.5 and gymnasium 0.29.1. DexJoCo pins mujoco==3.4.0, numpy==1.26.4 and gymnasium==1.0.0, and its gymnasium-0.29 compatibility shim fails (`MujocoRenderer` gets an unexpected `width` keyword).
  - It does run in the main venv if each env module's `MujocoRenderer` is replaced with a stub and `dm_robotics`/jax are added on `PYTHONPATH`.
  - Physics then differs from mujoco 3.4.0 by 9e-13 after 1 step and about 2e-4 rad after 60 random steps.
  - For demo replay use 3.4.0 (the separate venv), and run SVD-VAE latent encoding in the main venv, or install torch later.

## 7. Speed (one process, H200 #7, `hz` throttle disabled)
- **Default env.** Every step renders all cameras at 640x640 with shadows.
  - water_plant: 2 cameras, **16.6 steps/s**.
  - hanoi: 3 cameras, **9.8 steps/s**.
  - With the default 30 Hz throttle, water_plant measured 21.9 steps/s over a 15-step sample.
- **No rendering.**
  - water_plant: 336-348 steps/s (`render_mode="none"`, or the stubbed renderer).
  - hanoi: 147 steps/s.
  - Cost is the Python opspace controller at 10 substeps per step. Pure `mj_step` alone runs 1734 (water_plant) / 513 (hanoi) env-steps/s.
- **Render cost per camera.**
  - Env renderer at 640: 20.5 ms.
  - `mujoco.Renderer` at 640: 16.5 ms; at 256: 12 ms. The scene has 415k mesh vertices.
  - With shadows and reflections off: 3.3 ms at 256, 5.5 ms at 640.
  - So rendering 2 cameras at 256 yourself should give roughly 35 steps/s with shadows and about 100 without. This is an estimate, not measured end to end.
- **Wall-clock dependencies.** Set `env.unwrapped.hz = float("inf")`, otherwise every step sleeps to 1/30 s. Also, hanoi's illegal-state auto-reset uses a wall-clock deadline: never call `step()` after `terminated`.

## 8. Datasets (HF API listing plus one `info.json`)
- **LeRobot data.** Format v3.0. Each task's folder (`dexjoco_lerobot_datasets[_rand_full]/<task>/`) holds `data/chunk-000/file-*.parquet`, `meta/{info,stats}.json`, `meta/episodes`, and `videos/observation.images.<cam>/chunk-000/file-*.mp4`.
  - fps is 30. Videos are **AV1 640x640 yuv420p**.
  - `action` is float32, 22 or 44 dims (`action_rotvec`). `observation.state` is float32, 23 or 46 dims.
  - **Every task and regime has 100 episodes.** This comes from the raw listing; for LeRobot it is verified only for water_plant (`total_episodes=100`, `total_frames=27,745`).
  - Total: 34.6 GB (rand_obj 15.2, rand_full 19.4).
  - rand_full cameras are `random_camera` + wrist(s).
- **Raw data** (`DexJoCo-Datasets-Raw`, 9.9 GB; rand_obj 5.1, rand_full 4.8). Each episode is `<task>/<demo_dir>/{replay.zarr/data/{action,action_rotvec,state,timestamp}, videos/*.mp4}`.
  - rand_obj single-arm demos have 4 videos (ego_left, ego_right, front, wrist). Bimanual demos have ego, wrist_left, wrist_right. rand_full demos have random_camera + wrist(s).
- **pi0.5 weights** (`DexJoCo/DexJoCo-Pi05`): 245 GB in total, about 9.6 GB per task checkpoint. Do not download.

LeRobot sizes per task (GB, rand_obj / rand_full). Frame counts other than water_plant are **estimates** from parquet size (about 270 B per frame single-arm, about 540 B per frame dual), so treat them as ±30%.

| task | GB (obj/full) | ~frames |
|---|---|---|
| water_plant | 0.63 / 0.78 | **27,745 (exact)** |
| hammer_nail | 0.52 / 0.64 | ~21k |
| click_mouse | 0.74 / 0.80 | ~33k |
| pinch_tongs | 0.87 / 1.20 | ~40k |
| pick_bucket | 1.34 / 1.58 | ~44k |
| fold_glasses | 1.30 / 1.52 | ~53k |
| bimanual_photograph | 1.02 / 1.56 | ~28k |
| bimanual_unlock_ipad | 1.44 / 1.87 | ~34k |
| bimanual_assembly | 1.60 / 2.18 | ~54k |
| bimanual_microwave_cook | 2.25 / 2.74 | ~68k |
| bimanual_hanoi | 3.47 / 4.57 | ~106k |

## 9. Mapping plan: `openworld/sim/dexjoco_env.py` (`DexJoCoEnv(SimEnv)`)
The original plan, kept for reference. What was built, and where it differs, is in sections 12-13 (single-arm only; delta leash and workspace added; `abs_rotvec` and demo starts not built yet).
- **Construction.**
  - Call `CONFIG_MAPPING[task]().get_environment(policy_mode=True, render_mode="rgb_array", randomize=(regime=="rand_full"), seed=seed, randomize_dynamics=dyn)`, then set `raw.hz = inf`.
  - Turn off the env's own rendering by replacing `MujocoRenderer` in **every** `dexjoco.sim.envs.panda_*` module with a no-op stub before construction. (`image_obs=False` / `render_mode="none"` is not enough: pick_bucket's `image_obs` guard is commented out and it keeps rendering 4 cameras at 640, and click_mouse, hammer_nail and pinch_tongs have no switch at all.)
  - Render `camera_names` yourself with one `mujoco.Renderer(m, H, W)`, using the model-camera map in section 3. Make shadows a flag.
  - Set `control_freq = 1/control_dt = 50.0` (true sim rate) and record `dataset_fps=30` in the metadata.
  - For world-model data, `down_sample=10` gives 5 Hz, i.e. 0.2 s of sim time per frame, the same spacing as RoboCasa at 20 Hz / 4. Use 5 if you want finer dexterous motion.
- **Cameras.** Defaults follow the LeRobot sets:
  - single-arm: (`front`, `wrist`); click_mouse: (`ego_right`, `wrist`);
  - dual: (`ego`, `wrist_left`, `wrist_right`);
  - rand_full: the same model camera, exported as `random_camera`.
  - Output: upright HxWx3 uint8.
- **`obs["state"]`** (float32, proprioception only):
  - `eef_pos` = tcp xyz (world frame; the base is fixed);
  - `eef_quat` = tcp quaternion **converted to xyzw** (the convention the writer and explorers use);
  - `hand_qpos` (16);
  - for dual: `left_eef_pos`, `left_eef_quat`, `left_hand_qpos`;
  - optional: `target_pos`/`target_quat` = the mocap target (the commanded pose).
  - The privileged tail (initial object poses, `table_delta_height`) goes **only into `episode_metadata`**.
- **`step()`.** Map `info["succeed"]` to `info["success"]`; `done = terminated` (this already includes the step limit and failure cases; truncated is always False).
- **`action_spec`.** Offer modes:
  - **`delta` (default, for explorers).** Matches RandomExplorer, which assumes [-1,1] delta arm slices and ±1 gripper toggles.
    - Single (22): `right=[0:6]` (dxyz scaled to about 2 cm/step, drotvec to about 0.1 rad/step, integrated on the *commanded* mocap target and clamped to a workspace box) and `right_hand=[6:22]` (in [-1,1], mapped linearly to ctrlrange).
    - Dual (44): add `left=[22:28]` and `left_hand=[28:44]`.
    - Explorers will need `right_hand`/`left_hand` part names.
  - **`abs_rotvec`** (22/44). Exactly the dataset/pi0.5 `action_rotvec` layout; for demo replay and pi0.5 rollouts. Convert to the env layout (rotvec → quat wxyz; reorder bimanual).
  - **`native`** (23/46). The env layout, raw.
- **`snapshot()`/`restore()`.**
  - Snapshot: `copy.copy(d)`, plus the plain-typed attributes of `env.unwrapped`, plus the episode-mutable model arrays (`geom_rgba`, `geom_matid`, `body_pos/quat`, `geom_pos/quat/size`, `cam_pos/quat`, `light_*`, `body_mass`, `dof_frictionloss`, `jnt_stiffness`).
  - Restore: copy every same-shape ndarray field back in place, plus `d.time`. Keep the same MjData object, because the renderer holds it. Bit-exact (section 5).
- **`get_sim_state()`/`set_sim_state()`.**
  - Use the flat `mjSTATE_INTEGRATION` vector (398-858 floats). It includes **mocap, i.e. the arm targets**, plus ctrl and warmstart.
  - `set_sim_state()`: `mj_setState` + `mj_forward`. Deterministic branch-to-branch; deviates about 1e-3 qvel from a never-restored continuation. When branching from flat states, restore before **every** branch, including the factual one.
- **`reset(seed)`.** Run `np.random.seed(seed); random.seed(seed); env.reset()`. The RNG is global, so this is not safe with several envs per process.
  - Optional `reset_to_initial_state(state0_full)` via `restore_initial_state` (raw zarr only).
- **`episode_metadata()`.** Record:
  - simulator `dexjoco`, git commit `8d23b0f`, mujoco version;
  - task, regime, dynamics flag, seed;
  - control_dt 0.02, dataset fps 30;
  - camera keys and model cameras, image size, shadows flag;
  - action mode and spec, proprio keys, the privileged initial state vector;
  - the rand_full visual parameters: front/back `cam_pos`/`cam_quat`, light pos/dir/diffuse and headlight, table `geom_matid`. The env does not store these anywhere.
- **World-model conditioning.**
  - Per arm: `[eef_pos(3), axisangle_rel(3) against the 180-deg-about-x reference (ROT_REF_QUAT_XYZW=(1,0,0,0), already the wm_writer default and valid for both arms), measured hand joints(16)]`. That gives **22 dims single-arm, 44 dual**, ordered right then left: `cartesian` is (T,6/12) and `gripper` is (T,16/32).
  - `LiberoLatentDataset` already concatenates a 2-D `gripper`. But `wm_writer.gripper_opening` would average the 16 joints, so the writer needs a hand-vector path. You also need `action_dim=22/44` in the config, a **freshly initialised `action_encoder`** (the pretrained Ctrl-World encoder is 7-D), and per-dimension p01/p99 norm stats.
  - Use measured state rather than commanded targets: they lag by up to 15 steps, and measured state is what the frames show. Store the raw 23/46 actions and `action_rotvec` in `extras/traj.npz`.
  - Never use DexJoCo's raw `action_rotvec` rotation as conditioning (it has 2pi flips).
  - A low-dim alternative is 3-D xyz + 3 rot + 1-3 hand-synergy PCA dims, keeping about 7-10 dims; it loses finger detail.

## 10. Other gotchas
- The `step()` sleep and the hanoi wall-clock deadline (section 7).
- The EGL device index (section 6).
- `__del__` prints `EGL_NOT_INITIALIZED` noise at interpreter exit. It is harmless; call `env.close()`.
- Hold actions: send the current target pose, not zeros. Zeros keep the pose but set every hand joint to 0.
- For a rand_full scene the `front` key disappears (it becomes `random_camera`); map it explicitly.

## 11. Setup: the DexJoCo venv
DexJoCo cannot live in the main venv: robocasa asserts `mujoco==3.3.1` and `numpy==2.2.5` at import, while DexJoCo pins `mujoco==3.4.0`, `numpy==1.26.4` and `gymnasium==1.0.0`. RoboCasa stays in `~/proj/venv`; DexJoCo collection, latent encoding and its tests run in a second venv that also has torch, so sim, renderer and SVD-VAE share one process.

```bash
git clone https://github.com/brave-eai/dexjoco ~/proj/dexjoco        # tested at 8d23b0f
bash scripts/setup_dexjoco_venv.sh                                    # -> /data/yc/venvs/dexjoco
# options (or env vars): --venv DIR  --dexjoco-src DIR (default ~/proj/dexjoco/dexjoco)
#                        --repo DIR (checkout installed editable)  --python 3.11
# UV_CACHE_DIR defaults to /data/yc/cache/uv: keep it on the venv's filesystem so uv hardlinks
```
- `requirements/dexjoco.txt` is a full freeze (146 packages, CPython 3.11, Linux x86_64): DexJoCo's pins plus torch 2.7.1 (PyPI's CUDA 12.6 build), torchvision 0.22.1, diffusers 0.34.0, transformers 4.53.2, huggingface-hub 0.36.2, pandas 2.3.3 and the other openworld runtime deps at the main-venv versions. No robosuite, robocasa or lerobot.
- The script syncs the venv to exactly that file (`uv pip sync`), then installs dexjoco and openworld editable with `--no-deps`, and checks versions and imports. Re-running it is safe. `uv pip check` reports one known problem, `decord was built for a different platform`, which the main venv has too.
- Measured (2026-11-28): build 48 s with a warm cache; 6.5 GB, all hardlinks into the 6.6 GB uv cache on `/data`. The freeze equals the earlier reference venv (`u3`) line for line. The same seeded 150-step DexJoCo rollouts (`spot_traj.py`, water_plant and pick_bucket, DexJoCo's own 640x640 renderer) are bit-identical to DexJoCo's reference venv `~/proj/dexjoco/.venv`: qpos equal at all 150 steps, max pixel diff 0 on every camera. `torch.cuda.is_available()` is True, and one SVD-VAE encode of two 256x256 frames gives `(2, 4, 40, 40)` fp16 latents (320x320 target) with 492 MB peak CUDA memory.
- Run with `MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=<i> MUJOCO_EGL_DEVICE_ID=<i>`. `DexJoCoEnv` refuses to render when `MUJOCO_EGL_DEVICE_ID` is unset or not in `CUDA_VISIBLE_DEVICES`, because plain `mujoco.egl` would render on physical GPU 0. When testing a copy of the code, put it first on `PYTHONPATH`: the venv's editable openworld points at the checkout.

## 12. `DexJoCoEnv` API (`openworld/sim/dexjoco_env.py`)
```python
from openworld.sim import make_env
env = make_env("dexjoco", task="water_plant")      # DexJoCoEnv(**kwargs); importing openworld.sim imports neither dexjoco nor mujoco
obs = env.reset(seed=0)
obs, reward, done, info = env.step(env.neutral_action())
```
**Constructor.** `DexJoCoEnv(task="water_plant", camera_names=None, image_size=(256, 256), seed=None, regime="rand_obj", randomize_dynamics=False, action_mode="delta", shadows=True, offsamples=0, continue_after_failure=True, pos_scale=None, rot_scale=None, leash=(0.15, 0.6), workspace=None, contact_leash=(0.02, 0.2), **extra)`.
- `task`: water_plant, hammer_nail, click_mouse, pick_bucket, pinch_tongs or fold_glasses. Bimanual tasks raise `NotImplementedError`.
- `camera_names`: `None` gives the LeRobot set, `("front", "wrist")`, or `("ego_right", "wrist")` for click_mouse. Keys map to model cameras as front→front, wrist→handcam_rgb, ego_left→left, ego_right→right, and random_camera→front (the camera rand_full moves). `()` disables rendering, so no GPU is needed.
- `seed` is the construction seed. DexJoCo seeds the global RNGs with it, and it also seeds the generator that draws a seed for every `reset()` called without one.
- `regime`: `rand_obj` (object poses and table height) or `rand_full` (adds a random front camera, lights and table texture). `randomize_dynamics` turns on DexJoCo's object-dynamics randomisation.
- `shadows` switches shadows **and** reflections, the two expensive render passes. `offsamples=0` (no MSAA) is set before the GL context is created, so a restored state re-renders bit-identical frames.
- `continue_after_failure=True`: physics keeps running after DexJoCo's terminations (success, task failure, step limit), and `done` is always False. With False, `done` is DexJoCo's `terminated`. The single-arm `step()` bodies have no early return after `terminated` (read in all six). For water_plant this was run: with the trigger pulled outside the plant region, physics stepped on for 55 more steps. The bimanual hanoi env does freeze and auto-reset (section 1), which is one reason bimanual is not enabled.
- `pos_scale`, `rot_scale`, `leash`, `contact_leash` and `workspace` apply to delta mode; see "Actions" and section 13. Only water_plant has a calibrated `workspace`; the other tasks get a generic box around home, which is not checked against their layouts (hammer_nail's hammer and nail lie mostly outside it), so the constructor warns. Pass `workspace=` before collecting them.
- `**extra` is forwarded to DexJoCo's `get_environment` (for example `control_dt`; `control_freq` is read back from the env).
- Attributes: `task`, `control_freq` (50.0), `camera_names`, `image_size`, `step_limit` (DexJoCo's episode length: 1000 or 1200), `language`, `object_bodies`.

**Observations.** `obs = {"images", "state", "language"}`.
- `images` is a lazy mapping. Reading a camera renders it (one `mujoco.Renderer` per env) and caches the frame. Each step, reset and `set_sim_state` gives the env a new state token; `snapshot()` stores the token and `restore()` reinstates it. A camera renders while the env is at the observation's state, so an observation stays readable after a probe that restored the snapshot of its state (or a no-op `restore(snapshot())`). Frames already read stay valid. Reading a camera for the first time while the env is at another state raises `RuntimeError`, because that frame would not match the rest of the observation. A camera that renders a single-valued frame 3 times in a row (all black from a failing EGL context) raises `RenderError`.
- `copy.deepcopy(obs)` and `pickle` turn `images` into a plain dict of frames (rendering the cameras not read yet), so observations can go into a buffer or to another process. Copying an observation whose unread cameras belong to a state the env has left raises `RuntimeError`.
- Frames are upright `(H, W, 3) uint8`. At 640x640 they are pixel-identical to DexJoCo's own renderer (max diff 0).
- `state` holds float32 arrays: `eef_pos` (3, TCP = flange = attachment_site, world frame); `eef_quat` (4, xyzw; the hemisphere is chosen at reset so that the dot product with (1,0,0,0) is ≥ 0, then kept sign-continuous); `hand_qpos` (16, measured, actuator order [ff0-3, mf0-3, rf0-3, th0-3]); `target_pos` / `target_quat` (the commanded mocap pose, same sign rule); `hand_target` (16, commanded rad, clipped to ctrlrange).
- Timing: the state comes from DexJoCo's sensors, which MuJoCo computes in the forward pass of the last physics substep; frames render the same kinematics. Both are therefore one 2 ms substep older than the integrated state `get_sim_state()` returns (measured on stored episodes: `set_sim_state(sim_states[t])` gives `eef_pos` within 0.5 mm median / 0.7 mm max and `hand_qpos` within 0.007 rad median / 0.04 rad max of the recorded `state_*[t]`).
- DexJoCo's privileged state tail (initial object poses, table height) appears only in `episode_metadata()`.
- `language` is the prompt from DexJoCo's `configs/rand_obj/<task>.yaml`.

**Actions.**
- `delta` mode: 22-D in [-1, 1], `layout={"right": (0, 6), "right_hand": (6, 22)}`, `kinds={"right": "arm_delta", "right_hand": "hand"}`.
  - `right` = [dx, dy, dz, drx, dry, drz] in the world frame, scaled by `pos_scale` (m) and `rot_scale` (rad) per step. It is added to the **commanded** mocap target, with the rotation left-multiplied. The target is then pulled back to within `leash` of the measured TCP and clamped to the `workspace` box.
  - **Contact leash.** While the robot touches a non-robot geom (task objects, table, plant, ...; the contacts of the current state), the target may lie at most `contact_leash[0]` (0.02 m) beyond the TCP along each contact normal, and at most `contact_leash[1]` (0.2 rad) from the TCP orientation. Motion along or away from the contact keeps the full leash. Without it, the 0.15 m leash pushed a blocked hand at 100-300 N and bent the Allegro fingers past their joint limits (section 13). `contact_leash=None` turns it off.
  - `right_hand` maps linearly onto each actuator's ctrlrange: absolute targets, not deltas.
- `native` mode: 23-D `[xyz, quat wxyz, hand 16 rad]`, DexJoCo's policy layout, with bounds ±inf and `kinds={"right": "abs_pose", "right_hand": "other"}`.
- At reset (delta mode) the commanded orientation is set to the measured TCP orientation. DexJoCo's own reset does that only for water_plant; the other five tasks kept the XML quaternion, 0.005 rad off, so holding rotated the hand by 0.004 rad.
- `neutral_action()` holds the arm where it is and keeps the commanded hand. In delta mode the arm part is the delta that moves the commanded target onto the measured TCP, clipped to [-1, 1] (at most `pos_scale` / `rot_scale` per step): a brake. From rest it is exactly zero. A zero delta is not a hold after a motion: the commanded target then leads the TCP by up to the leash, and the arm coasts on to it (measured 0.140 m and 0.32 rad, against 0.027 m and 0.040 rad with the brake). The hand part is the current hand target in action units (a hand value of 0 would mean mid-range, not hold). In native mode it is `[measured TCP xyz, quat wxyz, hand target]`.
- `hand_to_action()` / `action_to_hand()` convert between radians and action units.

**`step()` info.**
- `success` is DexJoCo's `succeed`.
- `failure` / `failure_reason`: among the single-arm tasks only water_plant has a failure, `"trigger_pulled_outside_plant"`. The step limit is not a failure: it is reported as `time_limit`.
- `native_action` is the 23-D float64 action actually sent. `terminated` is DexJoCo's raw flag, plus DexJoCo's own info keys.
- `hand_limit_excess`: how far (rad) the most violating measured hand joint (`hand_qpos`) lies outside its joint range, 0 inside.
- `hand_object_contacts` counts the MuJoCo contacts after the step between robot geoms and movable task-object geoms; `hand_static_contacts` counts those between robot geoms and static scenery.
  - Robot geoms belong to bodies whose root body is the root of `joint1`: the arm, the pedestal and the hand.
  - Movable geoms belong to non-robot bodies that own a joint or sit below one.
  - Static geoms are the other non-robot geoms except the world body's (the floor): table, plant, wooden board, open box, and mocap-driven bodies such as hammer_nail's nail (`env.static_bodies`; water_plant: plant, table).
  - Per task (`env.object_bodies`):
    - water_plant: the watering can (link_2 and its children);
    - hammer_nail: hammer_body;
    - click_mouse: the mouse (link_3, link_0-2) and the display (display_link_1, display_link_0), which has a free joint;
    - pick_bucket: bucket, bucket_link_0 and boxed_food_0;
    - pinch_tongs: link_1 and link_0;
    - fold_glasses: glass, link_0 and link_1.

**World-model conditioning.** `conditioning_spec()` returns `{"frame": "world", "arms": [{"name": "right", "pos": "eef_pos", "quat": "eef_quat", "gripper": "hand_qpos", "gripper_repr": "hand_joints"}]}`. Per frame the conditioning is `[eef_pos (3), rotation (3; axisangle_rel by default)]` plus the 16 hand joints, 22-D in total.

**Hand synergies.** `hand_synergies()["right_hand"]` returns `names=["closure", "spread", "thumb"]`, `basis` (3, 16) and `open` (16), all in action units. The action is `open + basis.T @ c` for `c ∈ [-1, 1]^3`.
- Each actuator belongs to one synergy, and |open| + |basis| ≤ 1 per actuator, so any `c` stays inside the joint limits without clipping.
- `closure`: flexion j1-j3 of ff/mf/rf plus th2-th3. At -1 every flexion joint is at its lower limit (fully open). At +1 the fingers are at 1.25 rad and the thumb joints at 1.0 rad.
- `spread`: +ff j0 and -rf j0 (±0.28 rad).
- `thumb`: opposition th0 / th1 (±0.51 rad) around mid-range.
- `open` is the origin `c = 0`, a relaxed open hand (finger flexion about 0.53 rad). The fully open hand is `open - basis[0]`.
- Measured after settling for 40 steps in free space:

| synergy value | mean fingertip-palm distance (m) | ff-rf tip distance (m) | thumb-ff tip distance (m) |
|---|---|---|---|
| closure -1 / 0 / +1 | 0.115 / 0.109 / 0.083 | | 0.212 / 0.142 / 0.073 |
| spread -1 / 0 / +1 | | 0.067 / 0.101 / 0.135 | |
| thumb -1 / 0 / +1 | | | thumb-mf tip distance 0.188 / 0.162 / 0.148 |

**State handling.**
- `snapshot()` / `restore(snap)` is exact. It copies, in place, every same-shape MjData array plus `time` (from `copy.copy(data)`), so the renderer keeps its MjData. It also saves the DexJoCo env's plain attributes (step counter, success counters, trigger latch, ...), its `RandomState`, the model arrays DexJoCo changes (cone colour, table height, object placement, dynamics, rand_full visuals, headlight), the backend's quaternion sign memory and episode bookkeeping, the contacts of the current state (MjData's contact list is not among the copied arrays, and the contact leash reads it) and the state token of the observation. `restore` returns the observation of snapshot time. Restoring across a `reset` also works. Tested for all six tasks, rand_obj and rand_full, with dynamics randomisation, within an episode, across a reset and with the hand pressed onto the table.
- `get_sim_state()` / `set_sim_state(state, env_step=None)` use the flat `mjSTATE_INTEGRATION` vector plus `mj_forward`. The physics is approximate, as section 5 explains. DexJoCo's Python-side episode state is not in the vector: `set_sim_state` resets it to its values at this episode's `reset()` (success and pinch counters 0, water_plant's trigger latch released, hammer_nail's impact-velocity buffer empty), sets the step counter (DexJoCo's time limit) to `env_step` (default 0), and recomputes hammer_nail's nail depth from the loaded nail position. Load states of the current episode's scene only.
- `reset(seed)` seeds `np.random` and `random`, then resets. Without a seed it draws one, and the seed used is recorded. DexJoCo's RNG is global, so run one env per process (the collector's spawned workers do). The scene is a function of the task, regime, dynamics flag and seed alone: with `randomize_dynamics` the dynamics arrays go back to their construction values before each reset, because pick_bucket multiplies the *current* bucket friction (it compounded over the episodes of a worker).

**`episode_metadata()`** is JSON-serialisable. It holds: simulator, DexJoCo commit, mujoco/numpy versions, task, regime, dynamics flag, seed, control_dt / control_freq / physics_dt, `dataset_fps_label` 30, step limit, `continue_after_failure`, language, camera names and camera map, image size, shadows/reflections, offsamples, the action mode with its spec, scales, leash, contact leash, workspace and where it came from (`workspace_source`: task, generic or user), the object and static bodies, proprio keys, the privileged initial state per key (sizes from the arrays DexJoCo returns: hammer_nail, click_mouse and pinch_tongs declare `gripper_pose` as (1,)) plus the full initial state vector, any extra kwargs, the rand_full visuals (front camera pose, lights, headlight, table material) and, with `randomize_dynamics`, the dynamics arrays.
- `resolved_settings(task, **kwargs)` (module function) returns the constructor arguments with every default filled in, `BACKEND_VERSION` and the DexJoCo commit, without building an env; the collector stores it in `meta/dataset_info.json`.

**Tests.** Run `openworld/sim/tests/test_dexjoco_env.py` with the DexJoCo venv. It is skipped where dexjoco is not installed, and its rendering test is skipped without `MUJOCO_EGL_DEVICE_ID`. The rest runs on the CPU in about 5 s.

## 13. Delta-mode calibration and measured behaviour (water_plant unless noted)
**Scales**, from the 100 LeRobot water_plant demos: 27,745 rows, where one row is one 50 Hz env step, giving 27,645 within-episode step pairs.

| quantity per env step | p50 | p90 | p99 | max |
|---|---|---|---|---|
| TCP displacement | 3.2 mm | 9.3 mm | 13.7 mm | 16.0 mm |
| TCP rotation | 0.006 rad | 0.029 rad | 0.039 rad | 0.047 rad |
| commanded-target displacement | 5.3 mm | 13.1 mm | 30.6 mm | 1.12 m (teleop jumps) |
| commanded target minus measured TCP | 7.2 cm | 19.1 cm | 28.4 cm | 1.13 m |

- `pos_scale` = 0.014 m and `rot_scale` = 0.04 rad, so `|a| = 1` is about the demo p99 per-step motion.
- Over 10 steps (one 5 Hz world-model frame) the TCP moves p50 3.2 cm, p90 9.3 cm and p99 13.5 cm.

**Leash.** The default is (0.15 m, 0.6 rad).
- The opspace controller (kp 400, damping ratio 4, so kd 160) lags a moving target by kd/kp = 0.4 s, which is 20 steps. The leash therefore caps the TCP speed at about leash / 0.4 s.
- Measured with a constant +x command at |a| = 1, without the box. The target moves 14.0 mm per step. The TCP accelerates at 0.48, 1.14, 1.77, 2.37 mm/step, ... and settles at:

| leash (m) | steady TCP speed | share of demo steps at or below that speed |
|---|---|---|
| 0.05 | 2.42 mm/step | 38% |
| 0.10 | 4.85 mm/step | 68% |
| 0.15 | 7.28 mm/step | 84% |
| 0.20 | 9.63 mm/step | 91% |
| none | still accelerating at 10.8 mm/step after 20-40 steps | |

- Rotation about z at |a| = 1 settles at 0.0098 rad/step with a 0.3 rad leash (69% of demo steps) and at 0.0195 rad/step with 0.6 rad (81%).
- A 0.05 m leash would keep the explorer slower than the median demo step. The demos themselves commanded targets 7-28 cm ahead of the TCP.
- The price of a longer leash is the push when the hand is blocked. Pushing the hand into the table with the box removed gave:
  - leash 0.10: 405 N at the worst single contact, 757 N total;
  - leash 0.15: 326 N single, 618 N total, 9.3 mm penetration;
  - leash 0.20: 366 N single, 712 N total. Joint 2's torque saturates in all three.
- Near the robot base, the elbow limit (joint 4 at -3.072) stops the TCP at z 1.06-1.10 before the hand reaches the table.

**Contact leash.** The Allegro joints are soft-limited (MuJoCo `solref` 0.02 on very light links) and driven by weak servos (kp 2 N·m/rad). A blocked hand pushed by the 0.15 m leash bent fingers past their joint range: measured `hand_qpos` more than 0.05 rad outside it in 1.9% of the steps of the first official dataset, by up to 0.60 rad, and that went into the 22-D conditioning. The commanded hand never left the range. The contact leash limits the push while anything touches the robot (default (0.02 m, 0.2 rad)). Measured with the collection YAML's explorer, 40 water_plant episodes x 500 steps, seeds 0-39, no rendering (the same seeds and explorer as the collector; the default row equals the official dataset's numbers exactly):

| contact leash | finger > 0.05 rad past its range (steps; episodes; max) | can contact (steps; episodes) | static contact steps | steps with total robot contact force > 50 / > 100 / > 200 N | max force | median force in contact |
|---|---|---|---|---|---|---|
| off | 1.90%; 19; 0.604 rad | 8.0%; 37 | 7.9% | 719 / 255 / 26 | 310 N | 21.6 N |
| (0.05, 0.3) | 0.51%; 13; 0.198 | 6.4%; 37 | 6.0% | 291 / 87 / 8 | 264 N | 13.5 N |
| (0.03, 0.3) | 0.37%; 7; 0.210 | 5.9%; 36 | 4.2% | 158 / 18 / 0 | 180 N | 10.2 N |
| (0.02, none) | 0.23%; 6; 0.276 | 5.0%; 37 | 4.1% | 117 / 23 / 0 | 185 N | 9.4 N |
| **(0.02, 0.2)** default | **0.11%; 4; 0.121** | **4.9%; 36** | **3.6%** | **93 / 10 / 0** | **173 N** | **8.0 N** |
| (0.01, 0.2) | 0.025%; 3; 0.115 | 4.4%; 36 | 3.0% | 48 / 8 / 0 | 186 N | 6.9 N |

- The price is fewer contact steps: the hand no longer presses into the can or table and lingers there. Nearly the same episodes still touch the can (36 vs 37 of 40). The TCP still reaches as low (z p01 1.06 vs 1.04).
- `contact_leash=None` (or `contact_leash: null` in `env.kwargs`) restores the old behaviour.

**Workspace.**
- water_plant: x [-0.531, -0.135], y [-0.409, 0.117], z [1.000, 1.596]. This is the demo TCP range (x [-0.481, -0.185], y [-0.359, 0.067], z [1.011, 1.546]) plus 5 cm, except at the bottom.
  - The table top is at z 0.920 + delta_h, with delta_h in [0, 0.05].
  - At the home orientation the hand touches the table when the TCP is 0.067-0.074 m above it.
  - With z_low 1.00 a target pressed into the highest table gave 11-45 N of total hand-table force (1.2-14 mm penetration). z_low 0.961, the full 5 cm margin, gave 181-234 N.
- The other single-arm tasks use home (-0.443, 0, 1.517) + dx [-0.10, +0.35], dy [-0.30, +0.30], dz [-0.50, +0.05], i.e. x [-0.543, -0.093], y [-0.30, 0.30], z [1.017, 1.567]. Their table and home TCP are the same as water_plant's.
- Pass `workspace=` to override the box.

**Behaviour checks** (server, 2026-11-28).
- **Hold.** 100 steps of `neutral_action()` from rest: TCP drift max 9.2e-6 m (1.2e-7 m at the end), orientation drift 0, target-TCP distance 1.2e-7 m.
- **Brake.** After 30 steps at -y |a| = 1 the target leads the TCP by 0.143 m. Then 80 steps of `neutral_action()`: the TCP moves 0.027 m more and stops (a zero delta: 0.140 m). After 10 steps of +z rotation at |a| = 1: 0.040 rad more (zero delta: 0.316 rad).
- **Workspace engages.** +x at |a| = 1 for 200 steps ends with the TCP at x -0.1355 (box edge -0.135).
- **Snapshot/restore**, 20 random steps after 40 warm-up steps, and a contact case with 54 and 182 hand-object contacts during the 20 steps. Restored and original continuations are bit-identical in qpos, qvel, ctrl, mocap, sensordata, the flat state, obs state, reward/done/success/contacts, and both camera images (max pixel diff 0). Branch vs branch is identical too. `snapshot` takes 0.66-1.15 ms and `restore` 0.23-0.24 ms. For comparison, `set_sim_state` deviates by 1.7e-6 to 0.175 in qpos over 20 steps, depending on contact.
- **Seeds.** The same seed gives the same scene, also in another env instance, and the same rollout. A different seed gives a different scene.
- **water_plant failure.** Forcing the trigger joint up while away from the plant flags `failure` at that step with `trigger_pulled_outside_plant`. With `continue_after_failure=True`, physics time keeps advancing (60 steps, 1.2 s) and `done` stays False. With False, `done` is True at the failure step.
- **Speed.** One process on a shared H200 (load average 42-64 on 224 cores), in steps/s including `get_sim_state()`, 2 cameras at 256x256:
  - no rendering: 339;
  - rendering every 10th step (5 Hz world-model frames): 158 with shadows, 201 without;
  - rendering every step: 73 with shadows, 145 without.
  - A render costs 5.2 ms per camera with shadows and 0.73 ms without.
- **All tasks.** All 6 single-arm tasks construct, reset and step 20 random delta actions with both default cameras rendered. Their home TCP is (-0.4429, 0, 1.517), and holding in native mode drifts < 1e-4 m. Bimanual tasks raise `NotImplementedError`. In delta mode the commanded pose equals the measured one at reset on every task, and 60 neutral steps drift < 1e-4 m and < 1e-4 rad (before the reset fix the five non-water_plant tasks turned 0.004 rad). The tests (`test_every_task_snapshot_metadata_and_reset_pose`) cover this plus exact snapshot/restore and the per-key privileged state on all six tasks.

## 14. How to collect and train (DexJoCo)
Single-arm tasks, reset-based random exploration. Run everything from the checkout (`~/proj/open-world-explore`). Collection runs in the DexJoCo venv; norm stats, checking and training run in the main venv.

**Where things live**
- Code: this repo. DexJoCo source: `~/proj/dexjoco` (commit `8d23b0f`).
- Venvs: DexJoCo `/data/yc/venvs/dexjoco` (section 11); main `~/proj/venv` (RoboCasa, training, checking).
- Data: `data/dexjoco_wm/` is a symlink to `/data/yc/open-world-explore/data/dexjoco_wm`. It holds one directory per dataset, e.g. `dexjoco_water_plant_random/`, and the pooled `stat.json` for the 22-D datasets. RoboCasa's 7-D data and stats stay in `data/robocasa_wm/`, and the two are never mixed. `data/` is git-ignored.
- Checkpoints: `train_wm` writes to `checkpoints/wm_libero/<tag>` under the checkout, on the nearly full home disk, so pass `--output_dir /data/yc/...`. A checkpoint is about 9 GB of weights plus 12.5 GB of optimizer state; `train_wm` refuses to start when they do not fit.

**Steps**
```bash
cd ~/proj/open-world-explore
export PATH="$HOME/.local/bin:$PATH"                     # uv, and the ffmpeg that mediapy needs
# 0. one time: the DexJoCo venv (section 11) and the data symlink
bash scripts/setup_dexjoco_venv.sh
mkdir -p /data/yc/open-world-explore/data/dexjoco_wm
ln -s /data/yc/open-world-explore/data/dexjoco_wm data/dexjoco_wm

# pick ONE GPU; EGL must render on the same one. Keep OMP_NUM_THREADS=4: DexJoCo's physics depends on
# numpy's BLAS thread count, so bit-exact replays of the data need the same value
G=$(python3 scripts/gpu_pick.py 20)
export CUDA_VISIBLE_DEVICES=$G MUJOCO_EGL_DEVICE_ID=$G MUJOCO_GL=egl OMP_NUM_THREADS=4 WANDB_MODE=disabled

# 1. collect (40 water_plant episodes, 4 workers; appends to an existing dataset with the same settings)
/data/yc/venvs/dexjoco/bin/python scripts/collect_sim_data.py --config configs/collection/dexjoco_random.yaml

# 2. pooled normalisation stats for every 22-D dataset you will mix
~/proj/venv/bin/python scripts/compute_libero_norm_stats.py --processed_root data/dexjoco_wm \
    --suite dexjoco_water_plant_random --output data/dexjoco_wm/stat.json --quantile 0.001 --min_range 0.05

# 3. check against the training config (+ VAE round trip of 2 episodes)
~/proj/venv/bin/python scripts/check_wm_dataset.py --config configs/training/dexjoco_wm.py \
    --decode --decode_episodes 2 --out_dir /data/yc/scratch_dexjoco/check

# 4. train: only on an idle GPU (gpu_pick.py 90 10); the smoke config runs 200 steps, the full one 100k
G=$(python3 scripts/gpu_pick.py 90 10); export CUDA_VISIBLE_DEVICES=$G
~/proj/venv/bin/accelerate launch --num_processes 1 --mixed_precision fp16 \
    -m openworld.training.world_model.train_wm --config configs/training/dexjoco_wm_smoke.py \
    --output_dir /data/yc/scratch_dexjoco/train_smoke
```

**Collection config** (`configs/collection/dexjoco_random.yaml`)
- `env.type: dexjoco` selects the backend (`env.simulator` is an older name for the same key). `env.kwargs` go to `DexJoCoEnv` (regime, action_mode, shadows, offsamples, leash, contact_leash, workspace, ...). Keys that only RoboCasa uses (`split`, `clutter_mode`) are rejected. RoboCasa YAMLs are unchanged, because the type defaults to robocasa.
- Defaults for dexjoco: horizon 500 env steps (10 s at 50 Hz); `save.down_sample` 10 (50 Hz to 5 Hz WM frames, so 51 frames per episode); output root `data/dexjoco_wm`; `camera_names: null`, which resolves to the task's LeRobot set (`front`, `wrist`); `start.mode` reset only (anything else is an error).
- Explorer: `random`, with OU arm noise pulled toward an anchor, hand synergies (closure / spread / thumb plus a per-joint residual), and a closure toggle between the levels -0.5 and 0.8 at `hand_switch_prob` 0.01 (about 4.8 toggles per episode). The anchor is the start TCP plus an offset drawn from `pos_anchor_box` every `pos_anchor_period` = 100 steps. The box `[[-0.05, -0.35, -0.48], [0.20, -0.05, -0.10]]` keeps the anchors over the can side of the table and away from the static plant. With the full-workspace box `[[-0.08, -0.40, -0.48], [0.30, 0.10, 0.0]]`, 40 episodes with the same seeds gave (measured before the contact leash existed, i.e. with it off; with the default contact leash the default box gives can contact in 4.9% of steps / 36 episodes and a finger past its limit in 0.11% of steps, section 13):

| anchor box | can contact (steps / episodes) | hand or arm on the plant (steps; >50 N) | steps with a finger > 0.05 rad past its joint limit |
|---|---|---|---|
| full workspace | 3.8% / 24 of 40 | 4.8%; 2.7% (up to 550 N) | 2.9% (plant 332, table 132, can 111, self 11) |
| `[[-0.08,-0.40,-0.48],[0.22,0.00,0.0]]` | 5.1% / 32 | 1.1%; 0.2% | 1.7% |
| **default** `[[-0.05,-0.35,-0.48],[0.20,-0.05,-0.10]]` | **8.2% / 37** | **0.2%; 0.04%** | **1.9% (plant 9, table 237, can 137, self 6)** |

- **Finger joints past their limits.** Without the contact leash the arm (opspace kp 400, leash 0.15 m) pushed a blocked hand into the table or the can at 100-300 N, and the soft-limited, weakly driven Allegro fingers gave way: measured `hand_qpos` exceeded the joint range by up to 0.60 rad (1.9% of steps) with the default box and up to 1.15 rad with the full-workspace box. With the default contact leash (section 13) a finger is more than 0.05 rad past its range in 22 of 20,000 steps (4 episodes, max 0.12 rad). The commanded `hand_target` always stays inside the range. Every episode records `hand_limit_excess` per step (traj.npz) and `hand_limit_excess_steps` / `_max` (annotation), so such frames can be filtered; the run log sums them up.
- `save.check_blank_frames: true` (default, RoboCasa too): a single-valued frame (failed EGL render) raises `BlankFrameError`. A renderer failure (`BlankFrameError`, `RenderError`, `mujoco.FatalError`, EGL/GL errors) closes the env, rebuilds it in the worker and retries the episode once. Building the env (EGL context creation, also when the worker starts) is tried up to 3 times, 2 s apart, on a renderer error; if a rebuild still fails, that episode fails and the next one tries to build again. When a worker dies (e.g. SIGABRT in `mjr_readPixels`), its running episode is retried once and its unstarted ones re-run in a new worker. If every worker dies before finishing a single episode in two rounds in a row (a setup crash: driver, EGL init, imports), the remaining episodes fail with a "setup crash" error instead of being blamed one per round. Workers are always spawned processes, for RoboCasa too and also with `num_workers: 1` or a single episode left to retry, so a renderer crash cannot kill the collector (which holds the dataset lock). An error a worker raises after its episodes (e.g. in `explorer.close`) keeps the finished episodes, is listed under `worker_errors` in the run log and makes the run exit 1. Workers exit within about 0.5 s when the collector dies.
- Explorers that probe with `snapshot`/`restore` (in `act` or `observe`) work with the lazy images: the collector reads the frames of each step right after `env.step`, before `explorer.observe`, and a restore brings an observation's images back.

**What a DexJoCo episode contains** (in addition to the layout in ROBOCASA.md section 4)
- Conditioning, 22-D per WM frame: `observation.state.cartesian_position` (T, 6) holds world-frame TCP xyz plus the axis-angle of `R_ref^-1 R`, with `R_ref` = 180° about x (DexJoCo's home orientation, so there are no 2π flips). `observation.state.gripper_position` (T, 16) holds the measured hand joints in rad. The annotation also records `gripper_repr: hand_joints`, `conditioning_layout` `[[right_pos, 3], [right_rot, 3], [right_hand, 16]]`, `conditioning_dim: 22`, `conditioning_spec` and `cartesian_frame: world`. Every raw state key is kept as `observation.state.raw_<key>`.
- `extras/<id>/traj.npz` at 50 Hz: `actions` (500, 22) float64, the explorer's delta-mode actions; `native_actions` (500, 23) float64, what was sent after the leash, contact leash and workspace clamp; `hand_object_contacts` and `hand_static_contacts` (500,) after each step; `hand_limit_excess` (500,) rad; `failure` (500,); `state_*` (501, .); `sim_states` (501, mjSTATE_INTEGRATION); `wm_frame_env_steps` [0, 10, ..., 500].
  - Replay: `reset(seed)` plus the stored `actions` in delta mode, or `native_actions` with `action_mode="native"`, reproduces every state bit for bit (all 40 episodes), **with the same BLAS thread count as the collection** (`OMP_NUM_THREADS=4` in the commands above; recorded per episode in `ep_meta.json` `blas_thread_env`). DexJoCo's controller inverts the full mass matrix with numpy every substep, and OpenBLAS results depend on the thread count: replaying with 1 or 2 threads made 11 of 40 episodes diverge after 66-489 steps (by up to 0.04 rad / 0.8 mm), rendering on or off made no difference. The first dataset stored `actions` as float32, RoboCasa's dtype; with 4 threads that rounding (about 3e-8) made 12 of 40 episodes diverge, 7 by more than 0.01 rad in `hand_qpos` (worst 1.33 rad, 12.6 mm TCP). RoboCasa keeps float32 so its datasets stay unchanged.
  - `sim_states[t]` is the integrated state after step t, while `state_*[t]` and the frame come from the forward pass of the last substep, 2 ms earlier (section 12, "Observations"). Loading `sim_states[t]` gives an observation close to, not equal to, `state_*[t]`.
  - With `continue_after_failure: false` an episode can end between WM frames: the last up to 9 env steps (which may hold the success or failure step) are in traj.npz but not in the WM frames. Compare `first_success_env_step` with `wm_frame_env_steps[-1]`. (No extra frame is appended: the world model assumes a fixed frame spacing.) The default config never ends early.
- `extras/<id>/ep_meta.json`: `DexJoCoEnv.episode_metadata()` (seed, privileged initial object poses, table height, action spec and scales, leash, contact leash, versions). There is no `model.xml.gz`, because the scene is rebuilt from task + seed.
- The annotation adds `hand_object_contact_steps`, `hand_static_contact_steps`, `hand_limit_excess_steps` / `hand_limit_excess_max`, and `git_dirty` / `git_diff_sha1`.
- `meta/dataset_info.json` adds `env_type`, `env_kwargs`, `mujoco_version`, `env_resolved` (`DexJoCoEnv` settings with every backend default filled in, `BACKEND_VERSION` and the DexJoCo commit) and `explorer` (name, module, options). An append is refused when any of these differ, so also when a backend default or the explorer changed (`--force` overrides).
- Provenance: `git_commit` alone is HEAD; the run log's `git_state` and the annotations' `git_dirty` / `git_diff_sha1` say whether uncommitted changes were in the tree (the collector warns). The current dataset was collected from an uncommitted tree; re-collect after committing for clean provenance (about a minute).

**Training config** (`configs/training/dexjoco_wm.py`, smoke: `dexjoco_wm_smoke.py`): `dataset_root_path` / `dataset_meta_info_path` `data/dexjoco_wm`, `action_dim` 22, `num_cams` 2, `camera_names` (front, wrist), 320x320 latents, `down_sample` 1 (the collector already strided 10x), SVD init with a fresh action encoder (`ckpt_path` None), batch 2 x accumulation 2.
- The loader raises a `ValueError` at construction when the data's `cartesian + gripper` dims, `action_dim` and the `stat.json` width disagree.
- To warm-start from a 7-D checkpoint, set `ckpt_path` and optionally `ckpt_action_map=(0, 1, 2, 3, 4, 5) + (-1,) * 16`. The action encoder's first layer may differ in its input width: it keeps its fresh init (with a warning), or gets the mapped columns. Any other shape mismatch (another architecture, `num_cams`, ...) raises, unless its key prefix is listed in `ckpt_allow_shape_mismatch`. An optimizer state whose only mismatch is that layer is skipped with a warning; any other mismatch raises.
- `train_wm` refuses to start when the planned checkpoints (`max_train_steps // checkpointing_steps` x weights + AdamW state) do not fit on `output_dir`'s disk (`checkpoint_disk_check`, default on). The full config's 20 checkpoints do not fit the home disk, so pass `--output_dir` under `/data`.

**Reference run** (2026-11-28, one H200 shared with other jobs, DexJoCo commit `8d23b0f`, `BACKEND_VERSION` 2, default contact leash)
- Collection: 40 episodes x 500 steps with 4 workers in 54 s (about 4.4 s per episode, latents included); 2,040 WM frames, 720 train / 80 val samples, 112 MB. No renderer failures or retries. Collecting twice gave bit-identical traj.npz arrays and annotations.
- Exploration: can contact in 4.9% of env steps (975 / 20,000), 36 of 40 episodes; table / plant contact in 3.6% (725 steps, 27 episodes). A finger more than 0.05 rad past its joint range in 22 steps (4 episodes, max 0.121 rad). TCP range x [-0.532, -0.154], y [-0.404, 0.086], z [1.029, 1.544] (p01-p99: x [-0.514, -0.177], y [-0.380, 0.022], z [1.060, 1.511]); 23% of steps have TCP z < 1.15 (the can is at z about 0.98). Every episode moves the mean finger flexion through at least 1.0 rad (median 1.4); 4.8 closure toggles per episode. No task successes and no trigger failures.
- `check_wm_dataset.py`: ok, no problems. 0 rotation jumps > 1 rad (max step 0.25 rad). VAE round trip PSNR front 29.5 / 29.4 dB, wrist 31.0 / 31.4 dB. Loader action std 0.17-0.61 per dim, saturation <= 1% per dim except the thumb dims 18-19 (th0, th1), which the checker warns about (22-25% of loader samples at the bound). That is the reset pose: every episode starts with th0 at its lower joint limit (0.263 rad) and th1 at 0.0, and with the contact leash nothing pushes the thumb below those any more, so the 0.1% quantile equals them; frame 0, which the loader also uses to pad the history of early samples, sits exactly at -1 (nothing is clipped). Harmless.
- Training smoke (`dexjoco_wm_smoke.py`, batch 2, no accumulation): 0.48 s/step, 128 s for 200 steps including model load and the step-5 validation video; mean loss 0.255 over steps 1-100 and 0.245 over steps 101-200 (earlier run on the first dataset: peak 68.1 GB allocated, 73.8 GB in nvidia-smi). The full config's checkpoints would need 430 GB (21.5 GB each), so `train_wm` refuses the default output_dir on the home disk.
