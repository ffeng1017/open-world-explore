"""Writer for the world-model training-data layout, for any simulator.

Produces exactly the layout ``LiberoLatentDataset``
(``openworld/training/world_model/dataset.py``) reads, generalised from
``scripts/preprocess_libero_for_wm.py`` to arbitrary camera sets plus
simulator-side extras::

    <dataset_root>/annotation/<split>/<episode_id>.json
    <dataset_root>/latent_videos/<cam>/<episode_id>.pt     # (T, 4, H/8, W/8) fp16 SVD-VAE latents
    <dataset_root>/raw_videos/<cam>/<episode_id>.mp4       # optional, for viewing
    <dataset_root>/extras/<episode_id>/traj.npz            # env-rate actions / states / sim states
    <dataset_root>/extras/<episode_id>/ep_meta.json        # scene metadata
    <dataset_root>/extras/<episode_id>/model.xml.gz        # optional, exact scene for replay
    <dataset_root>/{train,val}_sample.json

``<dataset_root>`` is ``<output_root>/<dataset_name>``; ``dataset_name`` is what
goes into ``dataset_names`` / ``dataset_cfgs`` of the training config.

Everything under ``annotation`` / ``latent_videos`` lives at the world-model
rate (the collector subsamples env steps by ``down_sample`` before writing), so
``down_sample: 1`` in the annotation and in the training config.
"""

from __future__ import annotations

import contextlib
import gzip
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation as R

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State conversions
# ---------------------------------------------------------------------------


def quat_to_axisangle(quat_xyzw: np.ndarray) -> np.ndarray:
    """robosuite (x, y, z, w) quaternion(s) -> rotation vector(s), |v| in [0, pi]."""
    q = np.asarray(quat_xyzw, dtype=np.float64)
    return R.from_quat(q.reshape(-1, 4)).as_rotvec().reshape(q.shape[:-1] + (3,)).astype(np.float32)


def gripper_opening(qpos: np.ndarray) -> np.ndarray:
    """Scalar gripper state from finger joint positions.

    For two-finger parallel grippers whose joints mirror each other
    (robosuite Panda: ``q[1] == -q[0]``) the mean of the joints is ~0 at all
    times, so we use half the finger separation ``(q[0] - q[1]) / 2``
    (0 = closed, ~0.04 m = fully open on the Panda). Other layouts fall back to
    the mean.
    """
    q = np.asarray(qpos, dtype=np.float32)
    if q.shape[-1] == 2:
        return (q[..., 0] - q[..., 1]) / 2.0
    return q.mean(axis=-1)


#: Reference orientation for ``axisangle_rel``: 180 deg about x, i.e. the
#: Panda gripper's nominal orientation in the RoboCasa base frame.
ROT_REF_QUAT_XYZW = (1.0, 0.0, 0.0, 0.0)

#: rotation representation -> number of dims it adds to the conditioning vector
ROTATION_DIMS = {"axisangle": 3, "axisangle_rel": 3, "rot6d": 6}


def rotation_features(eef_quat: np.ndarray, repr: str = "axisangle_rel") -> np.ndarray:
    """Orientation features for the conditioning vector.

    * ``axisangle``     -- rotation vector of the eef orientation (what the LIBERO
      path writes). Discontinuous where the rotation angle crosses 180 deg,
      which is where the Panda gripper sits: on RoboCasa ``OpenDrawer`` demos
      338/514 episodes contain at least one >1 rad jump between consecutive
      5 Hz frames.
    * ``axisangle_rel`` -- rotation vector of ``R_ref^-1 R`` with
      :data:`ROT_REF_QUAT_XYZW`; same 3 dims, jumps in 6/514 episodes.
    * ``rot6d``         -- first two columns of the rotation matrix
      (continuous everywhere, 6 dims -> ``action_dim`` 10).
    """
    q = np.asarray(eef_quat, dtype=np.float64).reshape(-1, 4)
    rot = R.from_quat(q)
    if repr == "axisangle":
        out = rot.as_rotvec()
    elif repr == "axisangle_rel":
        out = (R.from_quat(ROT_REF_QUAT_XYZW).inv() * rot).as_rotvec()
    elif repr == "rot6d":
        out = rot.as_matrix()[:, :, :2].transpose(0, 2, 1).reshape(-1, 6)
    else:
        raise ValueError(f"unknown rotation repr {repr!r}; choose from {sorted(ROTATION_DIMS)}")
    return out.reshape(np.shape(eef_quat)[:-1] + (out.shape[-1],)).astype(np.float32)


def wm_conditioning(
    eef_pos: np.ndarray,
    eef_quat: np.ndarray,
    gripper_qpos: np.ndarray,
    rotation_repr: str = "axisangle_rel",
):
    """(T,3), (T,4), (T,2) -> cartesian (T, 3+rot_dims), gripper (T,).

    ``cartesian`` is what the trainer reads as
    ``observation.state.cartesian_position``; with the default 3-D rotation it
    matches the 7-D ``action_dim`` of the existing LIBERO / DROID configs.
    """
    cart = np.concatenate(
        [np.asarray(eef_pos, dtype=np.float32), rotation_features(eef_quat, rotation_repr)], axis=-1
    )
    return cart, gripper_opening(gripper_qpos).astype(np.float32)


#: ``SimEnv.conditioning_spec()`` default: one arm, parallel gripper, robot-base frame (RoboCasa)
DEFAULT_CONDITIONING_SPEC: dict[str, Any] = {
    "frame": "base",
    "arms": [{"name": "right", "pos": "eef_pos", "quat": "eef_quat", "gripper": "gripper_qpos", "gripper_repr": "opening"}],
}
#: per-arm gripper features: ``opening`` -> 1 value per arm, ``hand_joints`` -> every hand joint
GRIPPER_REPRS = ("opening", "hand_joints")


def is_default_conditioning(spec: Mapping[str, Any] | None) -> bool:
    """True for ``None`` or the RoboCasa layout (7-D datasets keep their original annotations)."""
    return spec is None or json.loads(json.dumps(dict(spec), default=_json_default)) == DEFAULT_CONDITIONING_SPEC


def conditioning_from_states(
    st: Mapping[str, np.ndarray],
    conditioning_spec: Mapping[str, Any] | None = None,
    rotation_repr: str = "axisangle_rel",
):
    """Stacked states + ``SimEnv.conditioning_spec()`` -> ``cartesian, gripper, layout``.

    ``cartesian`` is ``concat over arms of [pos (3), rotation_features(quat)]``;
    ``gripper`` is ``concat over arms of`` the gripper feature: ``opening``
    (:func:`gripper_opening`, one value) or ``hand_joints`` (the measured
    joint vector, e.g. 16 for an Allegro hand). With one arm and an opening
    the gripper stays ``(T,)``, exactly what :func:`wm_conditioning` returns;
    otherwise it is ``(T, n)``. ``layout`` names the blocks of the vector the
    trainer builds (``concat([cartesian, gripper])``), e.g.
    ``[["right_pos", 3], ["right_rot", 3], ["right_hand", 16]]``.
    """
    spec = conditioning_spec or DEFAULT_CONDITIONING_SPEC
    arms = list(spec.get("arms") or [])
    if not arms:
        raise ValueError("conditioning_spec has no arms")
    carts, grips, lay_c, lay_g = [], [], [], []
    for i, arm in enumerate(arms):
        name = arm.get("name") or f"arm{i}"
        for field in ("pos", "quat", "gripper"):
            if arm.get(field) not in st:
                raise KeyError(f"conditioning_spec arm {name!r} needs state key {arm.get(field)!r}; "
                               f"the state has {sorted(st)}")
        pos = np.asarray(st[arm["pos"]], dtype=np.float32)
        rot = rotation_features(st[arm["quat"]], rotation_repr)
        carts += [pos, rot]
        lay_c += [[f"{name}_pos", int(pos.shape[-1])], [f"{name}_rot", int(rot.shape[-1])]]
        repr_ = arm.get("gripper_repr", "opening")
        if repr_ == "opening":
            g = gripper_opening(st[arm["gripper"]]).astype(np.float32)[..., None]
            lay_g.append([f"{name}_gripper", 1])
        elif repr_ == "hand_joints":
            g = np.asarray(st[arm["gripper"]], dtype=np.float32)
            g = g.reshape(g.shape[0], -1)
            lay_g.append([f"{name}_hand", int(g.shape[-1])])
        else:
            raise ValueError(f"unknown gripper_repr {repr_!r} for arm {name!r}; choose from {GRIPPER_REPRS}")
        grips.append(g)
    cart = np.concatenate(carts, axis=-1)
    grip = np.concatenate(grips, axis=-1)
    if len(arms) == 1 and arms[0].get("gripper_repr", "opening") == "opening":
        grip = grip[..., 0]
    return cart, grip, lay_c + lay_g


def stack_states(states: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """List of per-step ``obs["state"]`` dicts -> dict of (T, d) arrays."""
    keys = states[0].keys()
    return {k: np.stack([np.asarray(s[k], dtype=np.float32) for s in states]) for k in keys}


# ---------------------------------------------------------------------------
# Renderer-failure guard
# ---------------------------------------------------------------------------


class BlankFrameError(RuntimeError):
    """A rendered frame has a single pixel value (EGL failure on a busy GPU, not real data)."""


def is_blank_frame(frame: np.ndarray) -> bool:
    f = np.asarray(frame)
    return f.size > 0 and f.min() == f.max()


def assert_frames_not_blank(frames: Mapping[str, Sequence[np.ndarray]], where: str = "") -> None:
    """Raise :class:`BlankFrameError` if any frame of any camera is a single value."""
    for cam, seq in frames.items():
        arr = np.asarray(seq if not isinstance(seq, (list, tuple)) else np.stack(list(seq)))
        if arr.ndim < 3 or len(arr) == 0:
            continue
        flat = arr.reshape(len(arr), -1)
        bad = np.flatnonzero(flat.min(axis=1) == flat.max(axis=1))
        if len(bad):
            raise BlankFrameError(
                f"{where}camera {cam!r}: {len(bad)}/{len(arr)} frames are a single value "
                f"(first at frame {int(bad[0])}, value {int(flat[bad[0], 0])}); the renderer failed"
            )


# ---------------------------------------------------------------------------
# SVD-VAE latent encoding (same transform as scripts/preprocess_libero_for_wm.py)
# ---------------------------------------------------------------------------


@dataclass
class SVDLatentEncoder:
    """Encode uint8 frames to SVD-VAE latents.

    ``svd_path`` is a diffusers checkpoint directory (only its ``vae/``
    subfolder is read) or a Hugging Face repo id. Output is
    ``(T, 4, target_h // 8, target_w // 8)`` float16 on CPU, using the VAE
    posterior mean times the scaling factor -- identical to the LIBERO
    preprocessor so data from both paths can be mixed.
    """

    svd_path: str
    device: str = "cuda"
    target_h: int = 320
    target_w: int = 320
    chunk: int = 16

    def __post_init__(self) -> None:
        import torch
        from diffusers import AutoencoderKLTemporalDecoder

        self._torch = torch
        logger.info("Loading SVD VAE from %s", self.svd_path)
        self.vae = AutoencoderKLTemporalDecoder.from_pretrained(
            self.svd_path, subfolder="vae", torch_dtype=torch.float16
        ).to(self.device)
        self.vae.eval()
        self.scale = self.vae.config.scaling_factor

    def encode(self, frames_uint8: np.ndarray):
        torch = self._torch
        from PIL import Image

        frames_uint8 = np.asarray(frames_uint8)
        T = frames_uint8.shape[0]
        out = torch.empty((T, 4, self.target_h // 8, self.target_w // 8), dtype=torch.float16)
        with torch.no_grad():
            for start in range(0, T, self.chunk):
                end = min(T, start + self.chunk)
                tile = []
                for i in range(start, end):
                    img = Image.fromarray(frames_uint8[i])
                    if img.size != (self.target_w, self.target_h):
                        img = img.resize((self.target_w, self.target_h), Image.BICUBIC)
                    tile.append(np.asarray(img, dtype=np.float32) / 127.5 - 1.0)
                x = torch.tensor(np.stack(tile), dtype=torch.float16, device=self.device)
                x = x.permute(0, 3, 1, 2)
                out[start:end] = (self.vae.encode(x).latent_dist.mean * self.scale).cpu()
        return out

    def decode(self, latents) -> np.ndarray:
        """(T, 4, h, w) latents -> (T, H, W, 3) uint8 frames (for visual checks)."""
        torch = self._torch
        frames = []
        with torch.no_grad():
            for start in range(0, latents.shape[0], self.chunk):
                z = latents[start : start + self.chunk].to(self.device, torch.float16) / self.scale
                x = self.vae.decode(z, num_frames=z.shape[0]).sample
                x = ((x.float().clamp(-1, 1) + 1) * 127.5).round().byte()
                frames.append(x.permute(0, 2, 3, 1).cpu().numpy())
        return np.concatenate(frames, axis=0)


# ---------------------------------------------------------------------------
# File writers
# ---------------------------------------------------------------------------


def write_mp4(path: Path, frames_thwc_uint8: np.ndarray, fps: int) -> None:
    import imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(path), fps=int(max(1, fps)), codec="libx264", quality=8,
        macro_block_size=1, format="FFMPEG",
    )
    try:
        for frame in frames_thwc_uint8:
            writer.append_data(frame)
    finally:
        writer.close()


def _to_list(x: Any) -> Any:
    return np.asarray(x).tolist()


def write_wm_episode(
    *,
    dataset_root: Path,
    split: str,
    episode_id: str,
    frames: Mapping[str, np.ndarray],
    cartesian: np.ndarray,
    gripper: np.ndarray,
    language: str,
    fps: int,
    encoder: SVDLatentEncoder | None = None,
    write_raw: bool = True,
    extra_state: Mapping[str, np.ndarray] | None = None,
    extra_annotation: Mapping[str, Any] | None = None,
    traj_arrays: Mapping[str, np.ndarray] | None = None,
    ep_meta: Mapping[str, Any] | None = None,
    model_xml: str | None = None,
    check_blank_frames: bool = False,
) -> Path:
    """Write one episode. ``frames[cam]`` is ``(T, H, W, 3) uint8`` at the WM rate.

    ``cartesian`` (T, 6) and ``gripper`` (T,) -- or (T, n) for several arms or
    dexterous hands -- are the conditioning signal the trainer reads;
    ``extra_state`` adds more per-frame arrays as
    ``observation.state.<name>`` (ignored by the current trainer, kept for
    other conditioning choices). Camera order in ``frames`` is the order of
    ``latent_videos`` in the annotation, which is the order the trainer stacks
    views in (it takes the first ``num_cams`` unless ``camera_names`` is set).
    ``check_blank_frames`` raises :class:`BlankFrameError` before anything is
    written if a frame is a single value (a failed render).
    """
    dataset_root = Path(dataset_root)
    cams = list(frames.keys())
    T = int(len(cartesian))
    for cam in cams:
        if len(frames[cam]) != T:
            raise ValueError(f"camera {cam}: {len(frames[cam])} frames but {T} state rows")
    if len(gripper) != T:
        raise ValueError(f"gripper has {len(gripper)} rows but cartesian has {T}")
    if check_blank_frames:
        assert_frames_not_blank(frames, where=f"episode {episode_id}: ")

    latent_meta: list[dict[str, str]] = []
    if encoder is not None:
        import torch

        for cam in cams:
            rel = f"latent_videos/{cam}/{episode_id}.pt"
            (dataset_root / rel).parent.mkdir(parents=True, exist_ok=True)
            torch.save(encoder.encode(frames[cam]), dataset_root / rel)
            latent_meta.append({"latent_video_path": rel, "cam": cam})

    raw_meta: list[dict[str, str]] = []
    if write_raw:
        for cam in cams:
            rel = f"raw_videos/{cam}/{episode_id}.mp4"
            write_mp4(dataset_root / rel, np.asarray(frames[cam]), fps)
            raw_meta.append({"video_path": rel, "cam": cam})

    annotation: dict[str, Any] = {
        "texts": [language],
        "language_instruction": language,
        "fps": int(fps),
        "down_sample": 1,
        "num_frames_wm": T,
        "observation.state.cartesian_position": _to_list(cartesian),
        "observation.state.gripper_position": _to_list(gripper),
        "latent_videos": latent_meta,
        "raw_videos": raw_meta,
        "camera_names": cams,
    }
    for k, v in (extra_state or {}).items():
        annotation[f"observation.state.{k}"] = _to_list(v)
    if extra_annotation:
        annotation.update(json.loads(json.dumps(dict(extra_annotation), default=_json_default)))

    ann_dir = dataset_root / "annotation" / split
    ann_dir.mkdir(parents=True, exist_ok=True)

    if traj_arrays or ep_meta or model_xml:
        ex_dir = dataset_root / "extras" / episode_id
        ex_dir.mkdir(parents=True, exist_ok=True)
        if traj_arrays:
            np.savez_compressed(ex_dir / "traj.npz", **{k: np.asarray(v) for k, v in traj_arrays.items()})
        if ep_meta is not None:
            with open(ex_dir / "ep_meta.json", "w") as f:
                json.dump(ep_meta, f, default=_json_default)
        if model_xml is not None:
            with gzip.open(ex_dir / "model.xml.gz", "wb") as f:
                f.write(model_xml.encode("utf-8"))
        annotation["extras_dir"] = f"extras/{episode_id}"

    # Annotation last: an episode only counts once its JSON exists.
    tmp = ann_dir / f".{episode_id}.json.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(annotation, f)
    tmp.replace(ann_dir / f"{episode_id}.json")
    return ann_dir / f"{episode_id}.json"


def write_sim_episode(
    *,
    dataset_root: Path,
    split: str,
    episode_id: str,
    frames: Mapping[str, Sequence[np.ndarray]],
    states: Sequence[Mapping[str, np.ndarray]],
    language: str,
    fps: int,
    rotation_repr: str = "axisangle_rel",
    encoder: SVDLatentEncoder | None = None,
    write_raw: bool = True,
    extra_annotation: Mapping[str, Any] | None = None,
    traj_arrays: Mapping[str, np.ndarray] | None = None,
    ep_meta: Mapping[str, Any] | None = None,
    model_xml: str | None = None,
    conditioning_spec: Mapping[str, Any] | None = None,
    check_blank_frames: bool = False,
) -> Path:
    """Write a simulator episode given WM-rate frames and ``obs["state"]`` dicts.

    Builds the conditioning signal from the state keys named by
    ``conditioning_spec`` (``SimEnv.conditioning_spec()``; default: RoboCasa's
    ``eef_pos`` / ``eef_quat`` / ``gripper_qpos`` in the robot-base frame), see
    :func:`conditioning_from_states`, and keeps every raw state key as
    ``observation.state.raw_<key>`` for other conditioning choices. A
    non-default spec also records ``gripper_repr``, ``conditioning_layout``
    (blocks of ``concat([cartesian, gripper])``), ``conditioning_dim`` and the
    spec itself in the annotation.
    """
    st = stack_states(states)
    cart, grip, layout = conditioning_from_states(st, conditioning_spec, rotation_repr)
    ann = {
        "rotation_repr": rotation_repr,
        "rotation_ref_quat_xyzw": list(ROT_REF_QUAT_XYZW) if rotation_repr == "axisangle_rel" else None,
    }
    if is_default_conditioning(conditioning_spec):
        ann["cartesian_frame"] = "robot_base"
        ann["gripper_scalar"] = "half finger separation (q0 - q1) / 2 [m]"
    else:
        spec = json.loads(json.dumps(dict(conditioning_spec), default=_json_default))
        frame = spec.get("frame", "base")
        reprs = sorted({a.get("gripper_repr", "opening") for a in spec["arms"]})
        ann["cartesian_frame"] = "robot_base" if frame == "base" else frame
        ann["gripper_repr"] = reprs[0] if len(reprs) == 1 else "mixed"
        ann["conditioning_layout"] = layout
        ann["conditioning_dim"] = int(sum(d for _, d in layout))
        ann["conditioning_spec"] = spec
        if "opening" in reprs:
            ann["gripper_scalar"] = "half finger separation (q0 - q1) / 2 [m]"
        if "hand_joints" in reprs:
            ann["hand_joints_desc"] = "measured hand joint positions [rad], per arm, in actuator order"
    ann.update(extra_annotation or {})
    return write_wm_episode(
        dataset_root=dataset_root,
        split=split,
        episode_id=episode_id,
        frames={cam: np.stack(list(v)) for cam, v in frames.items()},
        cartesian=cart,
        gripper=grip,
        language=language,
        fps=fps,
        encoder=encoder,
        write_raw=write_raw,
        extra_state={f"raw_{k}": v for k, v in st.items()},
        extra_annotation=ann,
        traj_arrays=traj_arrays,
        ep_meta=ep_meta,
        model_xml=model_xml,
        check_blank_frames=check_blank_frames,
    )


def _json_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return str(o)


# ---------------------------------------------------------------------------
# Episode ids, splits and the sample index
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def dataset_lock(dataset_root: Path):
    """Exclusive write lock on a dataset directory (one writer at a time).

    Episode ids are allocated from what is on disk when a run starts, so two
    concurrent runs into the same dataset would overwrite each other.
    """
    import fcntl

    root = Path(dataset_root)
    root.mkdir(parents=True, exist_ok=True)
    fh = open(root / ".write.lock", "w")
    try:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(
                f"another run is writing to {root}; wait for it or use a different dataset_name"
            ) from None
        fh.write(str(os.getpid()))
        fh.flush()
        yield
    finally:
        try:
            fcntl.flock(fh, fcntl.LOCK_UN)
        finally:
            fh.close()


def ensure_dataset_info(dataset_root: Path, info: Mapping[str, Any], force: bool = False) -> dict[str, Any]:
    """Record (first run) or check (later runs) the settings every episode of a dataset shares.

    Appending episodes with a different rotation representation, rate,
    camera set, image or latent size would silently mix incompatible data.
    """
    path = Path(dataset_root) / "meta" / "dataset_info.json"
    info = json.loads(json.dumps(dict(info), default=_json_default))
    if path.exists():
        old = json.loads(path.read_text())
        diff = {k: {"on_disk": old.get(k), "this_run": v} for k, v in info.items() if old.get(k) != v}
        if diff and not force:
            raise ValueError(
                f"{dataset_root} was written with different settings: {json.dumps(diff)}; "
                "use a new dataset_name (or force=True if you know they are compatible)"
            )
        return old
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2))
    return info


def sample_counts(dataset_root: Path) -> dict[str, int]:
    """Number of samples in ``{train,val}_sample.json`` (0 if missing)."""
    counts = {}
    for split in ("train", "val"):
        p = Path(dataset_root) / f"{split}_sample.json"
        counts[split] = len(json.loads(p.read_text())) if p.exists() else 0
    return counts


def min_wm_frames_for_samples(num_history: int, num_frames: int) -> int:
    """Shortest episode (in WM frames) that yields at least one training sample."""
    return num_history + num_frames + 2


def existing_episode_ids(dataset_root: Path) -> list[str]:
    ids = []
    for split in ("train", "val"):
        d = Path(dataset_root) / "annotation" / split
        if d.is_dir():
            ids += [p.stem for p in d.glob("*.json") if p.stem.isdigit()]
    return sorted(ids)


def next_episode_index(dataset_root: Path) -> int:
    ids = existing_episode_ids(dataset_root)
    return (max(int(i) for i in ids) + 1) if ids else 0


def assign_split(episode_index: int, val_fraction: float, seed: int = 0) -> str:
    """Deterministic train/val assignment from the episode index."""
    if val_fraction <= 0:
        return "train"
    u = np.random.default_rng([int(seed), int(episode_index)]).random()
    return "val" if u < val_fraction else "train"


def rebuild_sample_lists(
    dataset_root: Path, num_history: int = 6, num_frames: int = 5, stride: int | None = None
) -> dict[str, int]:
    """Rebuild ``{train,val}_sample.json`` over every episode on disk.

    Same indexing as ``scripts/preprocess_libero_for_wm.py:write_sample_list``
    with ``down_sample=1``: one sample every ``num_frames // 2`` WM frames from
    ``num_history`` to ``T - num_frames - 1``. Always writes both files (an
    empty list when a split has no episodes) so the trainer can open them.
    """
    dataset_root = Path(dataset_root)
    stride = stride or max(1, num_frames // 2)
    counts = {}
    for split in ("train", "val"):
        samples = []
        d = dataset_root / "annotation" / split
        for p in sorted(d.glob("*.json")) if d.is_dir() else []:
            if not p.stem.isdigit():
                continue
            with open(p) as f:
                ann = json.load(f)
            T = len(ann["observation.state.cartesian_position"])
            max_start = max(1, T - num_frames - 1)
            for start in range(num_history, max_start, stride):
                samples.append({"episode_id": p.stem, "frame_ids": [start]})
        tmp = dataset_root / f".{split}_sample.json.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump(samples, f)
        tmp.replace(dataset_root / f"{split}_sample.json")
        counts[split] = len(samples)
    return counts
