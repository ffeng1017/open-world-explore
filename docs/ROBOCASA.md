# RoboCasa + OpenWorld: simulation data for world-model training

This adds a simulation data path next to the LIBERO one: run an exploration
policy in RoboCasa, save the interaction data in the world-model training
format, mix it with converted RoboCasa demos, and train the SVD / Ctrl-World
world model on it. Exploration algorithms plug in through one small interface
(`openworld/exploration`), so the same collector serves random baselines and
new methods.

```
 RoboCasa365 demos ──► scripts/convert_robocasa_demos.py ─┐
 (LeRobot + MuJoCo states)                                 │   data/robocasa_wm/<dataset>/
                                                           ├─► annotation/ latent_videos/ raw_videos/ extras/
 RoboCasaEnv (openworld/sim) ◄─► Explorer ─► scripts/collect_sim_data.py ─┘   {train,val}_sample.json
        ▲ reset / step / snapshot / restore     (openworld/exploration)              │
        │                                                                             ▼
        └──────────── same scene, same renderer ─────────────  compute_libero_norm_stats.py → stat.json
                                                                 train_wm.py (configs/training/robocasa_wm.py)
```

## 1. Install (Linux + NVIDIA GPU, no conda/sudo needed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh          # uv in ~/.local/bin
mkdir -p ~/proj && cd ~/proj
git clone https://github.com/ARISE-Initiative/robosuite.git   # master branch (RoboCasa requires it)
git clone https://github.com/robocasa/robocasa.git
git clone <this repo> open-world-explore
uv venv --python 3.11 venv && source venv/bin/activate
uv pip install -e ./robosuite -e ./robocasa -e ./open-world-explore
# transformers 5.x breaks diffusers 0.34 imports; huggingface_hub>=1.0 breaks transformers 4.53
uv pip install "transformers==4.53.2" "huggingface_hub>=0.34.2,<1.0" "pandas==2.3.3"

python -m robocasa.scripts.setup_macros
python robosuite/robosuite/scripts/setup_macros.py
# train_wm.py saves validation videos with mediapy, which needs an `ffmpeg` on PATH.
# Without a system ffmpeg, link the one imageio-ffmpeg ships:
ln -sf "$(python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" ~/.local/bin/ffmpeg
yes y | python -m robocasa.scripts.download_kitchen_assets          # ~23 GB on disk (not 10 GB)
yes y | python -m robocasa.scripts.download_datasets --tasks OpenDrawer --split target --source human  # 0.46 GB
```

Tested versions: Python 3.11.18, torch 2.7.1+cu126, mujoco 3.3.1, numpy 2.2.5,
diffusers 0.34.0, transformers 4.53.2, lerobot 0.3.3, robosuite 1.5.2 @ `5ce6643`,
robocasa 1.0.1 @ `7bfc60c`.

World-model weights (only the files the trainer loads, 9 GB instead of the 33 GB
full SVD repo):

```bash
cd open-world-explore && python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("stabilityai/stable-video-diffusion-img2vid", local_dir="external/stable-video-diffusion-img2vid",
    allow_patterns=["model_index.json", "feature_extractor/*", "scheduler/*", "image_encoder/config.json",
                    "image_encoder/model.safetensors", "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
                    "vae/config.json", "vae/diffusion_pytorch_model.safetensors"])
snapshot_download("openai/clip-vit-base-patch32", local_dir="external/clip-vit-base-patch32",
    allow_patterns=["*.json", "merges.txt", "vocab.json", "pytorch_model.bin"])
PY
```

Every command below runs from `open-world-explore/` with
`export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=<gpu> MUJOCO_EGL_DEVICE_ID=<gpu> OMP_NUM_THREADS=1`.
robosuite renders on the first visible GPU; plain `mujoco.egl` (e.g. DexJoCo)
ignores `CUDA_VISIBLE_DEVICES` and needs `MUJOCO_EGL_DEVICE_ID`, so set both on
shared machines.

## 2. Build a dataset

```bash
# a) demos -> WM format (re-renders the recorded MuJoCo states; ~15 s/demo/worker)
python scripts/convert_robocasa_demos.py --task OpenDrawer --split target --source human \
    --output_root data/robocasa_wm --dataset_name robocasa_OpenDrawer_demos --max_episodes 50 --num_workers 4

# b) exploration data (explorer + start mode are set in the YAML)
python scripts/collect_sim_data.py --config configs/collection/robocasa_random.yaml        # from scene reset
python scripts/collect_sim_data.py --config configs/collection/robocasa_demo_random.yaml   # from random demo frames

# c) one normalisation file shared by every dataset you will mix. --quantile 0.001:
#    with the LIBERO default (p01/p99) the pooled bounds come mostly from the random data
#    and clip 5-9 % of demo / demo-init frames in the pose dims.
python scripts/compute_libero_norm_stats.py --processed_root data/robocasa_wm --quantile 0.001 \
    --suite robocasa_OpenDrawer_demos robocasa_OpenDrawer_random robocasa_OpenDrawer_demoinit_random \
    --output data/robocasa_wm/stat.json

# d) check the data against the training config (shapes, alignment, loader, VAE round trip)
python scripts/check_wm_dataset.py --config configs/training/robocasa_wm.py --decode --out_dir outputs/check

# e) train (batch 2 x 2 accumulation steps; 3 views at 320x320 need ~34 GB per sample)
WANDB_MODE=offline accelerate launch --num_processes 1 --mixed_precision fp16 \
    -m openworld.training.world_model.train_wm --config configs/training/robocasa_wm.py

# f) replay recorded trajectories through a trained checkpoint (views/sizes from the config)
python scripts/replay_libero_wm_traj.py --config configs/training/robocasa_wm.py \
    --checkpoint <ckpt.pt> --data_root data/robocasa_wm --stat_root data/robocasa_wm \
    --suites robocasa_OpenDrawer_demos --split val --num_episodes 4
```

`configs/collection/robocasa_replay.yaml` replays demo actions open-loop from
each demo's first frame. With `noise_std: 0` it is a pipeline check (5/5
OpenDrawer demos succeed; median end-effector error vs the recording
0.2–0.7 mm); with noise it is a perturbed-expert baseline.

### Reference run (OpenDrawer, one H200 + CPU workers)

| dataset | episodes | WM frames | disk | wall time |
|---|---|---|---|---|
| `robocasa_OpenDrawer_demos` (target human demos, re-rendered) | 50 | 3,464 | 204 MB | 2.9–9.6 min, 4–6 workers |
| `robocasa_OpenDrawer_random` (OU random, 750 steps) | 40 | 7,520 | 548 MB | 4.3–8.5 min, 4–8 workers |
| `robocasa_OpenDrawer_demoinit_random` (200 steps from random demo frames) | 20 | 1,020 | 66 MB | 2.0 min, 4 workers |

Wall times vary with load on the (shared) machine. Per 5 Hz frame and 3
cameras: ~37 KB of latents plus ~30 KB of mp4 (`write_raw: false` skips the
mp4s); `extras/` is <1 MB per episode.

Physics runs at ~25 env steps/s per process on an idle machine (rendering three
256×256 cameras is ~8 ms of the ~40 ms step). On these datasets
`check_wm_dataset.py` reports no problems: VAE round-trip PSNR 27–35 dB, at
most 1.3 % of any dataset's frames outside the pooled `--quantile 0.001`
bounds, 1 rotation jump >1 rad in 3,464 demo frames, and every
demo-started episode carries its demo's instruction. Training runs on one H200:
`robocasa_wm.py` (batch 2 × 2 accumulation) at 1.31 s per optimizer step,
peak 102.6 GB, and `robocasa_wm_smoke.py` for 300 steps (mean loss
0.217 → 0.202), both including the step-5 validation video.

Collection appends: a new run on an existing dataset gets new episode ids and
rebuilds `{train,val}_sample.json` over everything on disk. Each dataset
records its settings in `meta/dataset_info.json` (rotation representation,
rates, cameras, image / latent size; for demos also the source dataset), and a
run with different settings is refused (`--force` to override). A lock file
stops two runs writing the same dataset at once. A crashed worker only loses
its own episodes; the run still rebuilds the sample lists and exits non-zero.

Splits: exploration from scene reset is split by episode index
(`save.val_fraction`). Demo-converted and demo-initialised episodes are split by
*demo* index with the same function (`assign_split(demo, val_fraction, seed=0)`),
so exploration that starts in a validation demo's scene lands in val too. A
dataset with no val samples is skipped for validation by the loader; training
needs at least one mixed dataset with val samples.

## 3. Plugging in an exploration algorithm

```python
import numpy as np
from openworld.exploration import Explorer, register_explorer

@register_explorer("my_method")
class MyExplorer(Explorer):
    def __init__(self, horizon_k: int = 4, **kw):
        super().__init__(**kw)              # seed=..., rejects unknown options
        self.horizon_k = horizon_k

    def reset(self, env, obs, context=None):
        super().reset(env, obs, context)    # self.env, self.context, self.rng (per-episode seed)
        self.spec = env.action_spec         # dim, low, high, layout: name -> (start, end)

    def act(self, obs):
        # obs["images"][cam] (H, W, 3) uint8 upright; obs["state"][...] float32; obs["language"]
        # Toy counterfactual lookahead: try 8 arm actions from the same state, keep the one
        # that moves the end effector most. snapshot/restore is exact; restore before returning.
        snap = self.env.snapshot()
        arm = self.spec.slice("right")                 # RoboCasa arm part (OSC delta, 6-D)
        candidates = []
        for _ in range(8):
            a = self.env.neutral_action()              # gripper open, base still, arm mode
            a[arm] = self.rng.uniform(-1, 1, arm.stop - arm.start)
            candidates.append(a)
        scores = []
        for a in candidates:
            o, *_ = self.env.step(a)
            scores.append(np.linalg.norm(o["state"]["eef_pos"] - obs["state"]["eef_pos"]))
            self.env.restore(snap)
        return candidates[int(np.argmax(scores))]

    def observe(self, obs, action, next_obs, reward, done, info):
        pass                                 # online learning hook

    def episode_info(self):
        return {"explorer": self.name, "horizon_k": self.horizon_k}   # stamped into the annotation
```

Then point a collection YAML at it -- no change to this package needed:

```yaml
explorer:
  name: my_method
  module: my_pkg.my_explorer      # imported in the main process and in every worker
  kwargs: {horizon_k: 4}
```

Other hooks: `end_episode(summary)` after each written episode, `close(run_dir)`
once per worker (`run_dir` = `<dataset>/meta`, e.g. to save learned state).
Each worker process gets its own explorer instance; set the class attribute
`stateful = True` for explorers that learn across episodes and the collector
runs a single worker. `context["horizon"]` and `info["t"]` /
`info["last_step"]` tell an explorer where it is in the episode.

* `env.snapshot()` / `env.restore()` are exact: restoring and replaying the
  same actions reproduces the rollout bit-for-bit, with base motion and contacts
  too (tested). Besides MuJoCo's integration state this needs the constraint
  solver's warm start (which `mj_forward` would overwrite), the Panda gripper's
  integrated open/close command, controller goals, Python-side fixture / task
  state (e.g. microwave on/off) and robosuite's observation sampling timers;
  `snapshot()` saves all of them (~5 ms each way).
* `env.get_sim_state()` / `set_sim_state()` use robosuite's flat
  `[time, qpos, qvel]` (the format of RoboCasa's `states.npz`). They are for
  loading dataset states: `set_sim_state(state, action_history=demo_actions[:t])`
  re-anchors the arm controller at the loaded pose and rebuilds the gripper
  integrator from the past gripper commands. Never use them for branching.
* Snapshots are only valid within the current scene (until the next `reset` /
  `reset_to_scene`).
* `context` holds `seed`, `episode_id`, `horizon`, and for demo starts
  `actions` (the demo's env-rate actions), `start_index`, `demo_episode`.
* Demo-started episodes keep the demo's recorded instruction. (RoboCasa
  re-samples task attributes such as the drawer side during the reset that
  rebuilding a scene needs; the first version of this code took the
  instruction from the live env and mislabelled ~40 % of such episodes.)

## 4. Data format

Same layout as LIBERO (`LiberoLatentDataset` reads it unchanged), one directory
per dataset:

| path | content |
|---|---|
| `annotation/<split>/<id>.json` | 5 Hz arrays + metadata (below) |
| `latent_videos/<cam>/<id>.pt` | `(T, 4, 40, 40)` fp16 SVD-VAE latents (320×320 input) |
| `raw_videos/<cam>/<id>.mp4` | 5 Hz 256×256 videos for viewing |
| `extras/<id>/traj.npz` | 20 Hz: `actions (N,12)` with `actions[t]`: state t → t+1, `state_* (N+1,·)`, `sim_states (N+1,·)`, `rewards`, `success`, `wm_frame_env_steps` (collected data); demos: same, last demo action dropped |
| `extras/<id>/ep_meta.json`, `model.xml.gz` | scene metadata / exact MJCF to rebuild the scene |
| `{train,val}_sample.json` | sample index (one start every 2 frames) |
| `meta/dataset_info.json` | settings shared by all episodes (checked on append) |
| `meta/collection_<time>.json` | full config, git commit, per-episode results of each run |

Annotation fields the trainer reads: `observation.state.cartesian_position`
(T×6), `observation.state.gripper_position` (T), `latent_videos`, `texts`.
Also stored: every raw proprio key as `observation.state.raw_*` (base pose,
base-frame and world-frame eef pose, finger joints), `rotation_repr`,
`episode_env_steps`, `is_success`, `first_success_env_step`, `explorer_info`,
`start` (demo source), `action_layout`, `episode_seed`, `git_commit`.

### Conditioning signal (7-D, same width as the LIBERO/DROID configs)

* **Position**: end effector in the **robot-base frame**. RoboCasa's cameras are
  mounted on the mobile base, so this is what determines where the arm appears
  in the images. Base pose is stored separately (`raw_base_pos/quat`) for tasks
  where the base moves.
* **Rotation**: axis-angle of the base-frame orientation relative to a fixed
  reference (180° about x, the Panda's nominal pose), `rotation_repr:
  axisangle_rel`. The plain axis-angle used by the LIBERO path wraps around at
  180°, exactly where the Panda gripper sits: in the 514 OpenDrawer target demos
  it jumps by >1 rad between consecutive 5 Hz frames in 338 episodes, versus 6
  with the relative form. `rot6d` (continuous, 10-D → `action_dim=10`) is
  available but not compatible with 7-D checkpoints.
* **Gripper**: half the finger separation `(q0 − q1)/2` in metres. The two Panda
  finger joints mirror each other (`q1 = −q0`), so the mean of the joints — what
  `scripts/run_data_collection.py` / `preprocess_libero_for_wm.py` use for
  LIBERO — is ≈0 regardless of whether the gripper is open.

## 5. Open choices (defaults in brackets)

* Backbone: SVD / Ctrl-World (the only one with a LIBERO-style sim path) [SVD,
  trained from the SVD init; the DROID checkpoint `tennyyyin/open-world-checkpoints`
  can warm-start since it is also 3-view / 7-D].
* Views: [all three: `robot0_agentview_left`, `robot0_eye_in_hand`,
  `robot0_agentview_right`] at [320×320] latents.
* Scenes for exploration: [`target` split, the 10 kitchens the target demos use,
  with counter clutter on (`clutter_mode: 1`) like the RoboCasa365 recordings;
  RoboCasa's own default is no clutter]; `pretrain` gives many more kitchens.
* Tasks: [OpenDrawer, an atomic task with a stationary base]. Any RoboCasa env
  name works for collection; converted demos need that task's dataset. Tasks
  that move the base need base motion in the conditioning signal.
* Conditioning on achieved pose (current trainer) vs commanded action
  (stored in `traj.npz`, not used by the trainer yet).

## 6. Next backend

[DEXJOCO.md](DEXJOCO.md) surveys DexJoCo (dexterous hands, 11 tasks): tasks,
absolute 23/46-D action layouts, cameras, exact-restore method, install in a
separate venv (its mujoco / numpy / gymnasium pins conflict with RoboCasa's),
and a concrete mapping onto `SimEnv`.
