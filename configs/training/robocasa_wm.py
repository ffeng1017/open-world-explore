"""RoboCasa world-model training config (SVD / Ctrl-World backbone).

Data comes from ``scripts/convert_robocasa_demos.py`` (demos) and
``scripts/collect_sim_data.py`` (exploration); see docs/ROBOCASA.md. All
datasets mixed here must share one ``stat.json`` at ``dataset_meta_info_path``
(``scripts/compute_libero_norm_stats.py --suite <all names>``).

    CUDA_VISIBLE_DEVICES=7 WANDB_MODE=offline \\
    accelerate launch --num_processes 1 --mixed_precision fp16 \\
        -m openworld.training.world_model.train_wm --config configs/training/robocasa_wm.py
"""

from openworld.training.world_model.config import LiberoWMArgs

DATASETS = [
    "robocasa_OpenDrawer_demos",            # scripts/convert_robocasa_demos.py
    "robocasa_OpenDrawer_random",           # configs/collection/robocasa_random.yaml
    "robocasa_OpenDrawer_demoinit_random",  # configs/collection/robocasa_demo_random.yaml
]


def get_args() -> LiberoWMArgs:
    return LiberoWMArgs(
        # ----- model paths -----
        svd_model_path="external/stable-video-diffusion-img2vid",
        clip_model_path="external/clip-vit-base-patch32",
        ckpt_path=None,

        # ----- data -----
        dataset_root_path="data/robocasa_wm",
        dataset_meta_info_path="data/robocasa_wm",  # pooled stat.json for all DATASETS
        dataset_names="+".join(DATASETS),
        dataset_cfgs="+".join(DATASETS),
        prob=tuple(1.0 / len(DATASETS) for _ in DATASETS),
        num_workers=4,

        # ----- views / rates (must match the collected data) -----
        num_cams=3,
        camera_names=("robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right"),
        height=320,            # save.latent_size used when encoding
        width=320,
        num_frames=5,
        num_history=6,
        action_dim=7,          # base-frame eef xyz + axis-angle (rel. 180deg-x) + gripper opening
        down_sample=1,         # annotations / latents are already at 5 Hz

        # ----- optimisation -----
        # 3 views x 320x320 needs ~34 GB per sample (bs=2 peaks at ~91 GB on an H200,
        # bs=4 would need ~158 GB), so reach an effective batch of 4 by accumulation.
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
        tag="robocasa_opendrawer_v0",
    )
