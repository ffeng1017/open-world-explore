"""LIBERO world-model training config.

This is the LIBERO analog of ``Fast-Control-World/config_flow_map.py``.
Defaults mirror the DROID values from that file unless noted in
``docs/LIBERO.md``.

Override fields by writing a new file in ``configs/training/`` that
subclasses :class:`LiberoWMArgs` (or just instantiates it with overrides) and
points the training entrypoint at it via ``--config configs/training/foo.py``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import torch


@dataclass
class LiberoWMArgs:
    # ---------------- training infra ----------------
    learning_rate: float = 1e-5
    gradient_accumulation_steps: int = 1
    mixed_precision: str = "fp16"
    train_batch_size: int = 1
    shuffle: bool = True
    num_train_epochs: int = 100
    max_train_steps: int = 500_000
    checkpointing_steps: int = 20_000
    validation_steps: int = 2_500
    max_grad_norm: float = 1.0
    video_num: int = 10
    debug: bool = False

    # ---------------- model paths -------------------
    svd_model_path: str = "external/stable-video-diffusion-img2vid"
    clip_model_path: str = "external/clip-vit-base-patch32"
    ckpt_path: str | None = None  # initial WM weights, e.g. checkpoint-10000.pt
    # The action encoder's first layer of ckpt_path may have another input
    # width (e.g. a 7-D checkpoint in a 22-D model): it keeps its fresh init,
    # with a warning. Optionally copy columns of that first layer:
    # ckpt_action_map[j] = checkpoint input column for new input j, -1 = zero
    # (e.g. (0, 1, 2, 3, 4, 5) + (-1,) * 16 keeps the pose inputs of a 7-D model).
    ckpt_action_map: tuple[int, ...] | None = None
    # Any other tensor whose shape differs raises, unless its key starts with
    # one of these prefixes (then it keeps the fresh init, with a warning).
    ckpt_allow_shape_mismatch: tuple[str, ...] = ()
    # Refuse to start when the planned checkpoints (max_train_steps //
    # checkpointing_steps x weights + AdamW state) do not fit on output_dir's disk.
    checkpoint_disk_check: bool = True
    # Optional AdamW optimizer state saved by a previous run (see train_wm.py
    # `optimizer-<step>.pt`). Carries momentum/variance across orchestrated
    # FT cycles so each cycle isn't ~hundreds of steps of warm-up noise.
    optimizer_state_path: str | None = None

    # ---------------- dataset -----------------------
    dataset_root_path: str = "data/libero_processed"
    # Mix all 5 suites by default (equal probability). Override to specialize.
    dataset_names: str = "libero_spatial+libero_object+libero_goal+libero_10+libero_90"
    dataset_meta_info_path: str = "dataset_meta_info"
    # By default the per-suite normalization stat lives at
    # ``dataset_meta_info/<suite>/stat.json``. If a per-suite file is
    # missing, the loader falls back to ``dataset_meta_info/libero/stat.json``.
    dataset_cfgs: str = "libero_spatial+libero_object+libero_goal+libero_10+libero_90"
    prob: tuple[float, ...] = (0.2, 0.2, 0.2, 0.2, 0.2)
    annotation_name: str = "annotation"
    num_workers: int = 4
    # Preprocessed LIBERO data has T_state == T_latent (latents already at
    # 20 Hz, see scripts/preprocess_libero_for_wm.py), so the natural
    # pairing is down_sample=1: state_id = rgb_id, frame_len = T_state.
    # The historical default of 4 (from a DROID analog "5 Hz WM rate")
    # caused dataset.py to clip rgb_id to T_state//4 -- training only on
    # the first 25% of each trajectory, with state lookup at state[rgb_id*4]
    # which paired a latent at time t/20s with state at time t/5s.
    # Legacy LIBERO checkpoints (libero_0429/checkpoint-36000.pt) were
    # trained with the old default; FT'ing them under the new default will
    # show a transient loss bump as the model adapts to the corrected pairing.
    down_sample: int = 1
    skip_step: int = 1

    # ---------------- logging -----------------------
    tag: str = "libero_flow_matching"
    output_dir: str = field(init=False)
    wandb_project_name: str = "libero_world_model"
    wandb_run_name: str = field(init=False)

    # ---------------- model arch --------------------
    motion_bucket_id: int = 127
    fps: int = 7
    guidance_scale: float = 2.0
    num_inference_steps: int = 50
    test_num_inference_steps: tuple[int, ...] = ()
    decode_chunk_size: int = 7
    width: int = 320
    height: int = 320

    num_frames: int = 5  # future frames per WM rollout
    num_history: int = 6
    action_dim: int = 7  # 6 EEF (xyz + axis-angle) + 1 gripper
    num_cams: int = 2  # agentview + wrist
    # Optional: pick views by the "cam" name stored in each annotation's
    # latent_videos list (in this order). None => first num_cams entries.
    camera_names: tuple[str, ...] | None = None

    text_cond: bool = True
    frame_level_cond: bool = True
    his_cond_zero: bool = False
    dtype: torch.dtype = torch.bfloat16

    # ---------------- flow / shortcut ---------------
    SIGMA_MIN: float = 0.02
    SIGMA_MAX: float = 700.0
    flow_map_type: str = "flow_matching"  # one of {flow_matching, shortcut, flow_map}
    distance_conditioning: bool = False
    use_train_set_for_val: bool = False
    use_weights: bool = False

    flow_map_loss_type: str = "lsd"
    psd_sample_mode: str = "uniform"
    bias_prob: float = -1
    one_step_prob: float = 0.0
    one_step_sample: bool = False

    # ---------------- shortcut ----------------------
    bootstrap_bs: int = 1
    DENOISE_TIMESTEPS: int = 128
    single_bs_mode: bool = False

    def __post_init__(self) -> None:
        if self.camera_names is not None and len(self.camera_names) != self.num_cams:
            raise ValueError(f"camera_names has {len(self.camera_names)} entries but num_cams={self.num_cams}")
        self.output_dir = f"checkpoints/wm_libero/{self.tag}"
        self.wandb_run_name = self.tag
        # Per-camera latent shape after SVD VAE 8x downsample.
        self.latent_h_per_cam = self.height // 8
        self.latent_h_total = self.latent_h_per_cam * self.num_cams
        self.latent_w = self.width // 8
