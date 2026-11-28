"""DexJoCo world-model training config (SVD / Ctrl-World backbone), single-arm tasks.

Data comes from ``scripts/collect_sim_data.py --config configs/collection/dexjoco_random.yaml``
(Franka + 16-DoF Allegro hand, reset-based random exploration); see docs/DEXJOCO.md.
Per frame the conditioning is 22-D: world-frame TCP xyz (3) + axis-angle
relative to the 180-deg-about-x home orientation (3) + the 16 measured hand
joints. The data root keeps its own pooled ``stat.json``, never mixed with
RoboCasa's 7-D stats::

    python scripts/compute_libero_norm_stats.py --processed_root data/dexjoco_wm \\
        --suite dexjoco_water_plant_random --output data/dexjoco_wm/stat.json --quantile 0.001 --min_range 0.05
    python scripts/check_wm_dataset.py --config configs/training/dexjoco_wm.py

    CUDA_VISIBLE_DEVICES=<gpu> WANDB_MODE=offline \\
    accelerate launch --num_processes 1 --mixed_precision fp16 \\
        -m openworld.training.world_model.train_wm --config configs/training/dexjoco_wm.py \\
        --output_dir /data/yc/<run dir>      # default checkpoints/wm_libero/<tag> is on the home disk

train_wm refuses to start when the 20 checkpoints of this config (weights + AdamW
state, 21.5 GB each, 430 GB in total) do not fit on output_dir's disk (checkpoint_disk_check).

See docs/DEXJOCO.md section 14 for the whole pipeline.

The action encoder starts fresh (its first layer is Linear(22, 1024)); the
UNet starts from SVD (ckpt_path None). To warm-start from a 7-D checkpoint,
set ckpt_path and ckpt_action_map=(0, 1, 2, 3, 4, 5) + (-1,) * 16.
"""

from openworld.training.world_model.config import LiberoWMArgs

DATASETS = [
    "dexjoco_water_plant_random",  # configs/collection/dexjoco_random.yaml
]


def get_args() -> LiberoWMArgs:
    return LiberoWMArgs(
        # ----- model paths -----
        svd_model_path="external/stable-video-diffusion-img2vid",
        clip_model_path="external/clip-vit-base-patch32",
        ckpt_path=None,
        ckpt_action_map=None,

        # ----- data -----
        dataset_root_path="data/dexjoco_wm",
        dataset_meta_info_path="data/dexjoco_wm",  # pooled stat.json for all DATASETS (22 dims)
        dataset_names="+".join(DATASETS),
        dataset_cfgs="+".join(DATASETS),
        prob=tuple(1.0 / len(DATASETS) for _ in DATASETS),
        num_workers=4,

        # ----- views / rates (must match the collected data) -----
        num_cams=2,
        camera_names=("front", "wrist"),
        height=320,            # save.latent_size used when encoding
        width=320,
        num_frames=5,
        num_history=6,
        action_dim=22,         # world-frame TCP xyz + axis-angle (rel. 180deg-x) + 16 hand joints
        down_sample=1,         # annotations / latents are already at 5 Hz (the collector strides 50 Hz by 10)

        # ----- optimisation -----
        # 2 views x 320x320 at batch 2: 68 GB peak allocated (74 GB in nvidia-smi), 0.48 s/step
        # on an H200 (dexjoco_wm_smoke.py, 2026-11-28); effective batch 4 by accumulation, as for RoboCasa.
        train_batch_size=2,
        gradient_accumulation_steps=2,
        mixed_precision="fp16",
        learning_rate=1e-5,
        max_train_steps=100_000,
        checkpointing_steps=5_000,
        validation_steps=2_500,
        video_num=4,

        flow_map_type="flow_matching",
        distance_conditioning=False,
        tag="dexjoco_water_plant_v0",
    )
