"""Short end-to-end check of RoboCasa world-model training (one GPU, a few hundred steps).

Same data and model as ``robocasa_wm.py``; no checkpoints are written (a full
checkpoint is ~9 GB), and the step-5 validation renders one short video.

    CUDA_VISIBLE_DEVICES=7 WANDB_MODE=offline \\
    accelerate launch --num_processes 1 --mixed_precision fp16 \\
        -m openworld.training.world_model.train_wm --config configs/training/robocasa_wm_smoke.py
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("robocasa_wm", Path(__file__).with_name("robocasa_wm.py"))
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)


def get_args():
    args = _base.get_args()
    args.max_train_steps = 300
    args.checkpointing_steps = 10**9
    args.validation_steps = 10**9    # train_wm validates when step % validation_steps == 5 -> only at step 5
    args.video_num = 1
    args.num_inference_steps = 10
    args.train_batch_size = 2
    args.gradient_accumulation_steps = 1
    args.num_workers = 2
    args.tag = "robocasa_smoke"
    args.output_dir = f"checkpoints/wm_libero/{args.tag}"
    args.wandb_run_name = args.tag
    return args
