# DexJoCo: notes for a second SimEnv backend

Survey of [DexJoCo](https://github.com/brave-eai/dexjoco) (MIT; arXiv 2605.16257) as the next backend for `openworld/sim` after RoboCasa (see [ROBOCASA.md](ROBOCASA.md)). Status: **surveyed and run headless, no backend implemented yet**.

Everything below comes from the code at commit `8d23b0f` (2026-05, "Add LeRobot and Zarr data conversion toolkit") and from runs on a Linux H200 server: the env runs headless in its own uv venv; random-action rollouts were run for water_plant (single-arm) and bimanual_hanoi, and a reset-only sweep covered all 11 tasks. Exact snapshot/restore works, but needs a different method than `RoboCasaEnv` (section 5). The probe scripts used are not part of this repo.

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
- **Construction.**
  - Call `CONFIG_MAPPING[task]().get_environment(policy_mode=True, render_mode="rgb_array", randomize=(regime=="rand_full"), seed=seed, randomize_dynamics=dyn)`, then set `raw.hz = inf`.
  - Turn off the env's own rendering: `render_mode="none"` for water_plant, `image_obs=False` for the 7 envs that accept it, and stubbing `raw.render`/`MujocoRenderer` for click_mouse, hammer_nail and pinch_tongs.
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
