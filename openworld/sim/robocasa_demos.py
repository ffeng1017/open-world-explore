"""Read RoboCasa365 demonstration datasets (LeRobot v2.1 layout + RoboCasa extras).

A dataset directory looks like::

    <path>/meta/{info.json, episodes.jsonl, tasks.jsonl, modality.json, ...}
    <path>/data/chunk-000/episode_000000.parquet      # observation.state (16), action (12), ...
    <path>/videos/chunk-000/observation.images.<cam>/episode_000000.mp4
    <path>/extras/dataset_meta.json                   # env kwargs used to record
    <path>/extras/episode_000000/{states.npz, model.xml.gz, ep_meta.json}

Download one with ``python -m robocasa.scripts.download_datasets --tasks OpenDrawer
--split target --source human``; :func:`resolve_dataset_path` finds it.
"""

from __future__ import annotations

import gzip
import json
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

# observation.state layout in RoboCasa LeRobot datasets (PandaOmron_modality.json)
LEROBOT_STATE_SLICES = {
    "base_pos": (0, 3),
    "base_quat": (3, 7),
    "eef_pos": (7, 10),
    "eef_quat": (10, 14),
    "gripper_qpos": (14, 16),
}

# LeRobot action order -> env (HDF5 / robosuite composite controller) order
_LEROBOT_TO_ENV_ACTION = {
    "end_effector_position": (0, 3),
    "end_effector_rotation": (3, 6),
    "gripper_close": (6, 7),
    "base_motion": (7, 11),
    "control_mode": (11, 12),
}


def resolve_dataset_path(task: str, split: str = "target", source: str = "human") -> Path:
    """Local path of a downloaded RoboCasa dataset (``.../lerobot``)."""
    from robocasa.utils.dataset_registry import get_ds_meta

    meta = get_ds_meta(task=task, split=split, source="mg" if source == "mimicgen" else source)
    if meta is None or meta.get("path") is None:
        raise FileNotFoundError(f"RoboCasa has no {split}/{source} dataset for task {task!r}")
    path = Path(meta["path"])
    if not (path / "meta" / "info.json").exists():
        raise FileNotFoundError(
            f"{path} not downloaded; run: python -m robocasa.scripts.download_datasets "
            f"--tasks {task} --split {split} --source {source}"
        )
    return path


class RoboCasaDemoSet:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not (self.path / "meta" / "info.json").exists():
            raise FileNotFoundError(f"not a RoboCasa LeRobot dataset: {self.path}")

    # ---------------- dataset-level ----------------

    @cached_property
    def info(self) -> dict[str, Any]:
        return json.loads((self.path / "meta" / "info.json").read_text())

    @cached_property
    def env_meta(self) -> dict[str, Any]:
        """``env_args`` used to record the dataset (pass to ``RoboCasaEnv(env_meta=...)``)."""
        meta = json.loads((self.path / "extras" / "dataset_meta.json").read_text())
        return meta["env_args"]

    @cached_property
    def modality(self) -> dict[str, Any]:
        return json.loads((self.path / "meta" / "modality.json").read_text())

    @cached_property
    def _episodes_meta(self) -> dict[int, dict[str, Any]]:
        out = {}
        with open(self.path / "meta" / "episodes.jsonl") as f:
            for line in f:
                if line.strip():
                    e = json.loads(line)
                    out[int(e["episode_index"])] = e
        return out

    @property
    def fps(self) -> int:
        return int(self.info["fps"])

    def episode_indices(self) -> list[int]:
        return sorted(self._episodes_meta)

    def __len__(self) -> int:
        return len(self._episodes_meta)

    # ---------------- episode-level ----------------

    def _chunk(self, ep: int) -> int:
        return ep // int(self.info.get("chunks_size", 1000))

    def parquet(self, ep: int):
        import pandas as pd

        return pd.read_parquet(self.path / "data" / f"chunk-{self._chunk(ep):03d}" / f"episode_{ep:06d}.parquet")

    def language(self, ep: int) -> str:
        tasks = self._episodes_meta[ep].get("tasks") or [""]
        return str(tasks[0])

    def length(self, ep: int) -> int:
        return int(self._episodes_meta[ep]["length"])

    def sim_states(self, ep: int) -> np.ndarray:
        return np.load(self.path / "extras" / f"episode_{ep:06d}" / "states.npz")["states"]

    def model_xml(self, ep: int) -> str:
        with gzip.open(self.path / "extras" / f"episode_{ep:06d}" / "model.xml.gz", "rb") as f:
            return f.read().decode("utf-8")

    def ep_meta(self, ep: int) -> dict[str, Any]:
        return json.loads((self.path / "extras" / f"episode_{ep:06d}" / "ep_meta.json").read_text())

    def env_actions(self, ep: int) -> np.ndarray:
        """(T, 12) actions reordered to the env's native layout (replayable with ``RoboCasaEnv.step``)."""
        df = self.parquet(ep)
        lerobot = np.stack(df["action"].to_list()).astype(np.float64)
        out = np.zeros_like(lerobot)
        for key, info in self.modality["action"].items():
            a, b = _LEROBOT_TO_ENV_ACTION[key]
            out[:, a:b] = lerobot[:, info["start"] : info["end"]]
        return out

    def robot_states(self, ep: int) -> dict[str, np.ndarray]:
        """Per-frame proprioception from the parquet, keyed like ``RoboCasaEnv`` obs state."""
        st = np.stack(self.parquet(ep)["observation.state"].to_list()).astype(np.float32)
        return {k: st[:, a:b] for k, (a, b) in LEROBOT_STATE_SLICES.items()}

    def video_frames(self, ep: int, camera: str) -> np.ndarray:
        """Decode ``(T, H, W, 3) uint8`` frames of one camera (lossy h264)."""
        import av

        p = (
            self.path / "videos" / f"chunk-{self._chunk(ep):03d}"
            / f"observation.images.{camera}" / f"episode_{ep:06d}.mp4"
        )
        with av.open(str(p)) as container:
            frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
        return np.stack(frames)
