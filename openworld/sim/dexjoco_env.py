"""DexJoCo backend for :class:`openworld.sim.base.SimEnv` (single-arm tasks).

`DexJoCo <https://github.com/brave-eai/dexjoco>`_ is a MuJoCo benchmark with a
Franka Panda carrying a 16-DoF Allegro hand. This backend wraps one task env
(``CONFIG_MAPPING[task]().get_environment(policy_mode=True, ...)``) and

* renders the requested cameras itself with one ``mujoco.Renderer`` (DexJoCo's
  own 640x640 renderers are stubbed out), lazily: ``obs["images"]`` renders a
  camera the first time it is read for the current step;
* removes DexJoCo's wall-clock throttle (``raw.hz = inf``);
* offers a ``delta`` action mode for explorers (integrated on the commanded
  mocap target, kept on a leash to the measured TCP -- a short one along the
  contact normals while the robot touches something -- and inside a
  workspace box) and the ``native`` DexJoCo policy layout;
* implements exact ``snapshot``/``restore`` (in-place MjData copy + Python-side
  episode state + episode-mutable model arrays).

Needs its own venv (MuJoCo 3.4.0, numpy 1.26.4): ``scripts/setup_dexjoco_venv.sh``.
RoboCasa stays in the main venv. See docs/DEXJOCO.md.

Action layout, ``action_mode="delta"`` (22-D, all in [-1, 1])::

    right       [0:6]   [dx, dy, dz, drx, dry, drz] world frame; x pos_scale m / x rot_scale rad
                        per env step, added to the COMMANDED target (rotation left-multiplied)
    right_hand  [6:22]  absolute Allegro joint targets, [-1, 1] -> each actuator's ctrlrange,
                        order [ff0-3, mf0-3, rf0-3, th0-3]

``action_mode="native"`` (23-D): ``[xyz (3), quat wxyz (4), hand (16, rad)]``,
DexJoCo's policy layout; a pose of exactly zero means "keep the target".

Observation state keys (float32)::

    eef_pos      (3)  TCP (flange / attachment_site) position, world frame
    eef_quat     (4)  TCP orientation (x, y, z, w), hemisphere chosen at reset
                      (dot with (1, 0, 0, 0) >= 0) and sign-continuous afterwards
    hand_qpos    (16) measured Allegro joints, actuator order
    target_pos   (3)  commanded mocap position
    target_quat  (4)  commanded mocap orientation (x, y, z, w), same sign rule
    hand_target  (16) commanded hand joint targets (rad, clipped to ctrlrange)

Timing: one ``step`` is DexJoCo's control step, 10 x 2 ms physics substeps, so
:attr:`control_freq` is 50 Hz of sim time. DexJoCo's datasets label each step
1/30 s (``dataset_fps_label`` in the episode metadata). The observation (and a
rendered frame) comes from DexJoCo's sensors, which MuJoCo computes in the
forward pass of the last substep, i.e. 2 ms before the integrated state that
:meth:`DexJoCoEnv.get_sim_state` returns.

``step`` info: ``success``, ``failure``, ``failure_reason``, ``native_action``,
``hand_object_contacts`` (robot vs movable task-object contacts),
``hand_static_contacts`` (robot vs static scenery: table, plant, board, nail,
...), ``hand_limit_excess`` (rad by which the most violating measured hand
joint is outside its range), ``terminated``, ``time_limit`` + DexJoCo's keys.
"""

from __future__ import annotations

import copy
import importlib
import itertools
import math
import os
import pkgutil
import random
import subprocess
import warnings
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator, Sequence

# mujoco picks its GL backend when it is first imported; headless default
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402

from openworld.sim.base import ActionSpec, SimEnv  # noqa: E402

SINGLE_ARM_TASKS = ("water_plant", "hammer_nail", "click_mouse", "pick_bucket", "pinch_tongs", "fold_glasses")
BIMANUAL_TASKS = (
    "bimanual_assembly",
    "bimanual_hanoi",
    "bimanual_microwave_cook",
    "bimanual_photograph",
    "bimanual_unlock_ipad",
)

#: obs camera key -> MuJoCo camera name (single-arm models). In ``rand_full``
#: DexJoCo moves the ``front`` camera to a random preset and calls it
#: ``random_camera``; both keys map to that model camera here.
CAMERA_MAP = {
    "front": "front",
    "random_camera": "front",
    "wrist": "handcam_rgb",
    "ego_left": "left",
    "ego_right": "right",
}
#: LeRobot camera sets of the DexJoCo datasets
DEFAULT_CAMERAS = {"click_mouse": ("ego_right", "wrist")}
DEFAULT_CAMERAS_OTHER = ("front", "wrist")

#: DexJoCo's per-task episode length (env steps); its env reports terminated=True from then on
STEP_LIMITS = {
    "water_plant": 1000,
    "hammer_nail": 1000,
    "click_mouse": 1200,
    "pick_bucket": 1200,
    "pinch_tongs": 1000,
    "fold_glasses": 1200,
}
DATASET_FPS_LABEL = 30
#: home TCP of every single-arm task after reset (world frame, m)
HOME_TCP = (-0.4429, 0.0, 1.517)

# ---------------------------------------------------------------------------
# delta-mode calibration (LeRobot water_plant demos, 100 episodes, 27,645 step
# pairs, one row = one 50 Hz env step; docs/DEXJOCO.md section 11):
#   TCP displacement per step  p50 3.2 mm, p90 9.3 mm, p99 13.7 mm, max 16.0 mm
#   TCP rotation per step      p50 0.006, p90 0.029, p99 0.039, max 0.047 rad
# so |a| = 1 commands about the demo p99 per-step motion.
# ---------------------------------------------------------------------------
DEFAULT_POS_SCALE = 0.014
DEFAULT_ROT_SCALE = 0.04
#: The opspace controller (kp 400, damping ratio 4) lags a moving target by kd/kp = 0.4 s, so the
#: leash caps the TCP speed at leash / 0.4 s: 0.05 m -> 2.4 mm/step (slower than 62% of demo steps),
#: 0.15 m -> 7.3 mm/step (84% of demo steps covered); 0.6 rad -> 0.0195 rad/step (81%). The demos
#: themselves commanded targets 7 / 19 / 28 cm (p50 / p90 / p99) ahead of the measured TCP.
DEFAULT_LEASH = (0.15, 0.6)
#: While the robot touches something (a non-robot geom: task objects, table, plant, ...), the target may
#: lie at most this far (m) beyond the TCP along each contact normal, and at most this angle (rad) from
#: the TCP orientation. Motion along or away from the contact keeps the full leash. Without it the
#: 0.15 m leash pushed the hand into the table / can at 100-300 N, which bends the soft-limited Allegro
#: fingers past their joint range (docs/DEXJOCO.md section 13, "Contact leash").
DEFAULT_CONTACT_LEASH = (0.02, 0.2)
#: water_plant: demo TCP range x [-0.481, -0.185], y [-0.359, 0.067], z [1.011, 1.546] plus 5 cm,
#: except at the bottom: the table top is at z 0.920 + delta_h (delta_h in [0, 0.05]) and, at the
#: home orientation, the hand touches it when the TCP is 0.067-0.074 m above it (TCP z 0.99-1.04).
#: z >= 1.00 keeps a target pressed into the table to 11-45 N of total contact force (0.961 gave
#: 180-235 N with the same leash).
TASK_WORKSPACES = {
    "water_plant": ((-0.531, -0.409, 1.000), (-0.135, 0.117, 1.596)),
}
#: other single-arm tasks: box around the home TCP (exploration-probe box). Not checked against their
#: layouts: hammer_nail's hammer (y down to -0.50) and nail (x up to 0.0) lie mostly outside it, so
#: DexJoCoEnv warns when a task without a TASK_WORKSPACES entry uses it in delta mode.
GENERIC_WORKSPACE_OFFSETS = ((-0.10, -0.30, -0.50), (0.35, 0.30, 0.05))
#: environment variables that set numpy's BLAS thread count. DexJoCo's operational-space controller
#: inverts the full mass matrix with numpy every substep, and OpenBLAS gives slightly different results
#: for different thread counts (water_plant: 11 of 40 episodes replayed with OMP_NUM_THREADS=1 or 2
#: instead of the collection's 4 diverged after 66-489 steps). Recorded in episode_metadata().
BLAS_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
#: model arrays DexJoCo's dynamics randomisation scales at reset; pick_bucket multiplies the CURRENT
#: bucket frictionloss, so the backend writes the construction-time values back before every reset
DYNAMICS_FIELDS = ("body_mass", "dof_frictionloss", "jnt_stiffness")

#: model arrays DexJoCo envs change in reset() or step(); saved by snapshot()
MODEL_FIELDS = (
    "geom_rgba",
    "geom_matid",
    "geom_group",
    "geom_size",
    "geom_pos",
    "geom_quat",
    "body_pos",
    "body_quat",
    "body_mass",
    "site_pos",
    "cam_pos",
    "cam_quat",
    "light_pos",
    "light_dir",
    "light_diffuse",
    "mat_rgba",
    "dof_frictionloss",
    "jnt_stiffness",
)
#: env attributes that are not episode state (or not copyable)
_SKIP_ATTRS = {
    "_model",
    "_data",
    "_viewer",
    "_mj_viewer",
    "_render_specs",
    "observation_space",
    "action_space",
    "spec",
    "_np_random",
    "_np_random_seed",
    "_camera_params",
    "_random",
}
_SCALARS = (bool, int, float, str, type(None), np.bool_, np.integer, np.floating)
_ROT_REF_XYZW = np.array([1.0, 0.0, 0.0, 0.0])  # 180 deg about x, DexJoCo's home orientation


class RenderError(RuntimeError):
    """EGL rendering produced unusable frames (e.g. all black on a contended GPU)."""


# ---------------------------------------------------------------------------
# DexJoCo plumbing
# ---------------------------------------------------------------------------


class _NullRenderer:
    """Stand-in for DexJoCo's gymnasium MujocoRenderer: no GL context, no 640x640 renders."""

    def __init__(self, *args, **kwargs):
        pass

    def render(self, *args, **kwargs):
        return None

    def close(self):
        pass


_RENDERERS_STUBBED = False


def _stub_dexjoco_renderers() -> int:
    """Replace ``MujocoRenderer`` in every ``dexjoco.sim.envs`` module (pick_bucket ignores image_obs)."""
    global _RENDERERS_STUBBED
    import dexjoco.sim.envs as envs_pkg

    n = 0
    for info in pkgutil.iter_modules(envs_pkg.__path__):
        mod = importlib.import_module(f"dexjoco.sim.envs.{info.name}")
        if hasattr(mod, "MujocoRenderer"):
            mod.MujocoRenderer = _NullRenderer
            n += 1
    _RENDERERS_STUBBED = True
    return n


@lru_cache(maxsize=1)
def _dexjoco_root() -> Path | None:
    try:
        import dexjoco

        return Path(dexjoco.__file__).resolve().parents[2]
    except Exception:  # pragma: no cover
        return None


@lru_cache(maxsize=1)
def dexjoco_commit() -> str | None:
    """Git commit of the DexJoCo checkout dexjoco is imported from (None if unknown)."""
    root = _dexjoco_root()
    if root is None:
        return None
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:  # pragma: no cover
        return None


def task_prompt(task: str) -> str:
    """Language instruction of ``task`` (DexJoCo ``configs/rand_obj/<task>.yaml:prompt``)."""
    root = _dexjoco_root()
    if root is None:
        return ""
    path = root / "configs" / "rand_obj" / f"{task}.yaml"
    try:
        import yaml

        return str(yaml.safe_load(path.read_text()).get("prompt", "") or "")
    except Exception:
        return ""


def check_egl_device() -> None:
    """Refuse EGL rendering that would land on someone else's GPU.

    mujoco's EGL backend enumerates every GPU regardless of
    ``CUDA_VISIBLE_DEVICES``; without ``MUJOCO_EGL_DEVICE_ID`` it renders on
    physical GPU 0.
    """
    if os.environ.get("MUJOCO_GL", "").lower() != "egl":
        return
    dev = os.environ.get("MUJOCO_EGL_DEVICE_ID")
    if dev is None or not dev.strip():
        raise RuntimeError(
            "MUJOCO_GL=egl but MUJOCO_EGL_DEVICE_ID is unset: mujoco's EGL backend ignores CUDA_VISIBLE_DEVICES "
            "and would render on physical GPU 0. Export MUJOCO_EGL_DEVICE_ID=<i> together with "
            "CUDA_VISIBLE_DEVICES=<i> for the GPU you were given."
        )
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is None or not cvd.strip():
        return
    visible = [x.strip() for x in cvd.split(",") if x.strip()]
    if all(x.isdigit() for x in visible) and dev.strip() not in visible:
        raise RuntimeError(
            f"MUJOCO_EGL_DEVICE_ID={dev} is not in CUDA_VISIBLE_DEVICES={cvd}: rendering would run on another GPU "
            "than the one you selected. Use the same (physical) index for both."
        )


# ---------------------------------------------------------------------------
# small math helpers (scipy-free, float64)
# ---------------------------------------------------------------------------


def _wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return np.array([q[1], q[2], q[3], q[0]])


def _quat_mul_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def _quat_conj_wxyz(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _rotvec_to_quat_wxyz(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    ang = float(np.linalg.norm(v))
    if ang < 1e-12:
        return np.array([1.0, 0.5 * v[0], 0.5 * v[1], 0.5 * v[2]]) / math.sqrt(1.0 + 0.25 * ang * ang)
    s = math.sin(0.5 * ang) / ang
    return np.array([math.cos(0.5 * ang), v[0] * s, v[1] * s, v[2] * s])


def _quat_wxyz_to_rotvec(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    if q[0] < 0:
        q = -q
    n = float(np.linalg.norm(q[1:]))
    if n < 1e-12:
        return 2.0 * q[1:]
    return q[1:] * (2.0 * math.atan2(n, q[0]) / n)


def _normalize(q: np.ndarray) -> np.ndarray:
    return q / np.linalg.norm(q)


class _LazyImages(Mapping):
    """``obs["images"]``: renders a camera on first access for the state it belongs to.

    Every step / reset / ``set_sim_state`` gives the env a new state token;
    ``snapshot()`` stores the token and ``restore()`` reinstates it. A camera
    renders as long as the env is at this observation's state, so reading
    after ``env.restore(env.snapshot())`` or after a probe that restored the
    state works. Frames already read stay available. Reading a camera for
    the first time while the env is at another state raises, because the frame
    would not match the rest of ``obs``.

    ``copy.deepcopy`` / ``pickle`` turn the mapping into a plain ``dict`` of
    frames (rendering the cameras not read yet, which needs the env to be at
    this state), so observations can be stored or sent to other processes.
    """

    def __init__(self, env: "DexJoCoEnv", token: int):
        self._env = env
        self._token = token
        self._cache: dict[str, np.ndarray] = {}

    def __getitem__(self, cam: str) -> np.ndarray:
        if cam in self._cache:
            return self._cache[cam]
        if cam not in self._env.camera_names:
            raise KeyError(cam)
        if self._env._state_token != self._token:
            raise RuntimeError(
                f"obs['images'][{cam!r}] read while the env is at another state (it stepped, reset or restored "
                "something else since this observation): the frame would not match this observation. Read the "
                "images you need before stepping, or restore the snapshot of this state first."
            )
        img = self._env._render_camera(cam)
        self._cache[cam] = img
        return img

    def materialize(self) -> dict[str, np.ndarray]:
        """All cameras as a plain dict (renders the ones not read yet)."""
        missing = [c for c in self._env.camera_names if c not in self._cache]
        if missing and self._env._state_token != self._token:
            raise RuntimeError(
                f"cannot copy obs['images']: cameras {missing} were not read before the env moved to another state. "
                "Read them (e.g. dict(obs['images'])) before stepping."
            )
        return {c: self[c] for c in self._env.camera_names}

    def __reduce__(self):
        # deepcopy / pickle: a plain dict of frames instead of a mapping that holds the env
        return (dict, (self.materialize(),))

    def __iter__(self) -> Iterator[str]:
        return iter(self._env.camera_names)

    def __len__(self) -> int:
        return len(self._env.camera_names)

    def __repr__(self) -> str:
        return f"_LazyImages(cameras={list(self._env.camera_names)}, rendered={list(self._cache)})"


# ---------------------------------------------------------------------------
# the backend
# ---------------------------------------------------------------------------


class DexJoCoEnv(SimEnv):
    """A single-arm DexJoCo task as a :class:`SimEnv`.

    Args:
        task: DexJoCo task name (``water_plant``, ``hammer_nail``, ``click_mouse``,
            ``pick_bucket``, ``pinch_tongs``, ``fold_glasses``). Bimanual tasks
            raise ``NotImplementedError``.
        camera_names: obs camera keys (``front``, ``wrist``, ``ego_left``,
            ``ego_right``; ``random_camera`` = the randomised ``front`` camera of
            rand_full). ``None`` = the task's LeRobot set (``front``, ``wrist``;
            click_mouse ``ego_right``, ``wrist``). An empty list disables rendering.
        image_size: ``(height, width)`` of rendered frames.
        seed: construction seed (DexJoCo seeds the global ``np.random`` /
            ``random`` with it) and seed of the generator that draws a seed for
            every ``reset()`` called without one.
        regime: ``"rand_obj"`` (object/table-height randomisation, DexJoCo
            default) or ``"rand_full"`` (+ random front camera, lights, table texture).
        randomize_dynamics: DexJoCo's task-object dynamics randomisation.
        action_mode: ``"delta"`` (explorers) or ``"native"``.
        shadows: render shadows and reflections (the two expensive passes;
            False is about 3x faster).
        offsamples: MSAA samples of the offscreen buffer. 0 (default) makes
            renders repeatable, so restored states reproduce frames bit for bit
            (MSAA renders were not repeatable on a busy GPU).
        continue_after_failure: keep stepping physics after DexJoCo's
            terminations (success, task failure, step limit); ``done`` is then
            always False. With False, ``done`` is DexJoCo's ``terminated``.
        pos_scale / rot_scale: metres / radians per env step at ``|a| = 1``
            (delta mode); ``None`` = the demo-calibrated defaults.
        leash: ``(max_distance_m, max_angle_rad)`` between the commanded
            target and the measured TCP (delta mode). The operational-space
            controller has no error limit, so without it a blocked hand would
            wind the target up and push with up to the 87 Nm torque limit.
            The leash also caps the TCP speed at about leash / 0.4 s (the
            controller's lag); the default (0.15, 0.6) allows 7.3 mm and
            0.0195 rad per step (see ``DEFAULT_LEASH``). ``None`` entries
            disable that part.
        contact_leash: ``(max_push_m, max_angle_rad)`` while the robot
            touches a non-robot geom (delta mode): the target may lie at most
            ``max_push_m`` beyond the TCP along each contact normal (motion
            along or away from the contact keeps the full leash), and the
            angle leash shrinks to ``max_angle_rad``. Limits the push when the
            hand is blocked (see ``DEFAULT_CONTACT_LEASH``). ``None`` (or
            ``None`` entries) disables it.
        workspace: ``(low_xyz, high_xyz)`` world-frame box for the commanded
            target (delta mode); ``None`` = the task default (water_plant: the
            demo range; other tasks: a generic box around home, with a warning).
        **extra: forwarded to DexJoCo's ``get_environment``.
    """

    def __init__(
        self,
        task: str = "water_plant",
        camera_names: Sequence[str] | None = None,
        image_size: tuple[int, int] = (256, 256),
        seed: int | None = None,
        regime: str = "rand_obj",
        randomize_dynamics: bool = False,
        action_mode: str = "delta",
        shadows: bool = True,
        offsamples: int | None = 0,
        continue_after_failure: bool = True,
        pos_scale: float | None = None,
        rot_scale: float | None = None,
        leash: tuple[float | None, float | None] | None = DEFAULT_LEASH,
        workspace: Sequence[Sequence[float]] | None = None,
        contact_leash: tuple[float | None, float | None] | None = DEFAULT_CONTACT_LEASH,
        **extra: Any,
    ) -> None:
        if task in BIMANUAL_TASKS:
            raise NotImplementedError(f"bimanual DexJoCo task {task!r} is not supported yet (single-arm only)")
        if task not in SINGLE_ARM_TASKS:
            raise ValueError(f"unknown DexJoCo task {task!r}; expected one of {SINGLE_ARM_TASKS}")
        if regime not in ("rand_obj", "rand_full"):
            raise ValueError(f"regime must be 'rand_obj' or 'rand_full', got {regime!r}")
        if action_mode not in ("delta", "native"):
            raise ValueError(f"action_mode must be 'delta' or 'native', got {action_mode!r}")

        self.task = task
        self.regime = regime
        self.randomize_dynamics = bool(randomize_dynamics)
        self.action_mode = action_mode
        self.continue_after_failure = bool(continue_after_failure)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.shadows = bool(shadows)
        self.camera_names = tuple(DEFAULT_CAMERAS.get(task, DEFAULT_CAMERAS_OTHER) if camera_names is None else camera_names)
        for cam in self.camera_names:
            if cam not in CAMERA_MAP:
                raise ValueError(f"unknown camera {cam!r}; expected one of {sorted(CAMERA_MAP)}")
        self.pos_scale = float(DEFAULT_POS_SCALE if pos_scale is None else pos_scale)
        self.rot_scale = float(DEFAULT_ROT_SCALE if rot_scale is None else rot_scale)
        lp, lr = (None, None) if leash is None else leash
        self.leash = (None if lp is None else float(lp), None if lr is None else float(lr))
        cp, cr = (None, None) if contact_leash is None else contact_leash
        self.contact_leash = (None if cp is None else float(cp), None if cr is None else float(cr))
        self.workspace_source = "user"
        if workspace is None:
            workspace = TASK_WORKSPACES.get(task)
            self.workspace_source = "task"
            if workspace is None:
                lo_off, hi_off = GENERIC_WORKSPACE_OFFSETS
                workspace = (np.add(HOME_TCP, lo_off), np.add(HOME_TCP, hi_off))
                self.workspace_source = "generic"
                if action_mode == "delta":
                    warnings.warn(
                        f"DexJoCo task {task!r} has no calibrated workspace; the delta-mode target is clamped to a "
                        f"generic box around home ({GENERIC_WORKSPACE_OFFSETS}), which may not reach every task "
                        "object (hammer_nail's hammer and nail are mostly outside it). Pass workspace=... (e.g. the "
                        "demo TCP range plus a margin) before collecting this task.",
                        stacklevel=2,
                    )
        ws = np.asarray(workspace, dtype=np.float64)
        if ws.shape != (2, 3) or np.any(ws[0] > ws[1]):
            raise ValueError(f"workspace must be (low_xyz, high_xyz) with low <= high, got {workspace!r}")
        self.workspace = (ws[0].copy(), ws[1].copy())
        self.step_limit = STEP_LIMITS[task]
        self.language = task_prompt(task)
        self._construct_seed = None if seed is None else int(seed)
        self._seed_rng = np.random.default_rng(seed)

        # --- build the DexJoCo env (renderers stubbed, no throttle) ---
        import mujoco

        self._mujoco = mujoco
        if not _RENDERERS_STUBBED:
            _stub_dexjoco_renderers()
        from dexjoco.tasks.mappings import CONFIG_MAPPING

        self.env = CONFIG_MAPPING[task]().get_environment(
            policy_mode=True,
            render_mode="rgb_array",
            randomize=(regime == "rand_full"),
            seed=0 if seed is None else int(seed) % (2**32),
            randomize_dynamics=self.randomize_dynamics,
            **extra,
        )
        self._extra = dict(extra)
        raw = self.env.unwrapped
        self.raw = raw
        raw.hz = float("inf")  # step() sleeps to 1/hz of wall clock otherwise
        if not isinstance(getattr(raw, "_viewer", None), _NullRenderer):
            raw._viewer = _NullRenderer()  # MujocoGymEnv.render() would open a 640x640 GL context
        self._m, self._d = raw._model, raw._data
        m = self._m
        self.control_freq = 1.0 / float(raw.control_dt)
        self.proprio_keys = list(self.env.proprio_keys)

        self._mocap_id = int(m.body("target").mocapid[0])
        self._hand_ids = np.asarray(raw._allegro_ctrl_ids, dtype=int)
        self._hand_lo = m.actuator_ctrlrange[self._hand_ids, 0].astype(np.float64).copy()
        self._hand_hi = m.actuator_ctrlrange[self._hand_ids, 1].astype(np.float64).copy()
        hand_jnt = [int(m.actuator_trnid[a, 0]) for a in self._hand_ids]
        self._hand_jnt_lo = m.jnt_range[hand_jnt, 0].astype(np.float64).copy()
        self._hand_jnt_hi = m.jnt_range[hand_jnt, 1].astype(np.float64).copy()
        # construction-time dynamics arrays (DexJoCo has not reset yet), written back before every reset
        self._dyn_baseline = {f: getattr(m, f).copy() for f in DYNAMICS_FIELDS} if self.randomize_dynamics else None
        self._init_task_probes()
        self._init_contact_masks()
        self._data_fields: list[str] | None = None
        self._proprio_sizes: list[int] | None = None

        # --- rendering ---
        self._renderer = None
        self._cam_ids = {cam: int(m.camera(CAMERA_MAP[cam]).id) for cam in self.camera_names}
        if offsamples is not None:
            m.vis.quality.offsamples = int(offsamples)  # before the GL context is created
        self.offsamples = int(m.vis.quality.offsamples)
        if self.camera_names:
            check_egl_device()
            h, w = self.image_size
            m.vis.global_.offheight = max(int(m.vis.global_.offheight), h)
            m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), w)
            self._renderer = mujoco.Renderer(m, height=h, width=w)
            self._renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = int(self.shadows)
            self._renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = int(self.shadows)

        # --- episode state (set by reset) ---
        self._action_spec = self._build_action_spec()
        self._tokens = itertools.count(1)
        self._state_token = 0
        self._seed: int | None = None
        self._episode_t = 0
        self._last_flat: np.ndarray | None = None
        self._last_state: dict[str, np.ndarray] | None = None
        # contacts of the current state: (robot-object, robot-static, (k, 3) normals robot -> touched geom).
        # Cached because restore() does not bring back MjData's contact list.
        self._contacts: tuple[int, int, np.ndarray] = (0, 0, np.zeros((0, 3)))
        self._quat_mem: dict[str, np.ndarray] = {}
        self._initial_flat: np.ndarray | None = None
        self._episode_start_attrs: dict[str, Any] | None = None

    # ------------------------------------------------------------------
    # spec
    # ------------------------------------------------------------------

    def _build_action_spec(self) -> ActionSpec:
        if self.action_mode == "native":
            return ActionSpec(
                dim=23,
                low=np.full(23, -np.inf),
                high=np.full(23, np.inf),
                layout={"right": (0, 7), "right_hand": (7, 23)},
                kinds={"right": "abs_pose", "right_hand": "other"},
            )
        return ActionSpec(
            dim=22,
            low=-np.ones(22),
            high=np.ones(22),
            layout={"right": (0, 6), "right_hand": (6, 22)},
            kinds={"right": "arm_delta", "right_hand": "hand"},
        )

    @property
    def action_spec(self) -> ActionSpec:
        return self._action_spec

    def conditioning_spec(self) -> dict[str, Any]:
        return {
            "frame": "world",
            "arms": [
                {"name": "right", "pos": "eef_pos", "quat": "eef_quat", "gripper": "hand_qpos", "gripper_repr": "hand_joints"}
            ],
        }

    def hand_to_action(self, hand_rad: np.ndarray) -> np.ndarray:
        """Hand joint targets (rad) -> delta-mode hand action units in [-1, 1]."""
        u = 2.0 * (np.asarray(hand_rad, dtype=np.float64) - self._hand_lo) / (self._hand_hi - self._hand_lo) - 1.0
        return np.clip(u, -1.0, 1.0)

    def action_to_hand(self, u: np.ndarray) -> np.ndarray:
        """Delta-mode hand action units -> joint targets (rad), linear onto each actuator's ctrlrange."""
        u = np.clip(np.asarray(u, dtype=np.float64), -1.0, 1.0)
        return self._hand_lo + (u + 1.0) * 0.5 * (self._hand_hi - self._hand_lo)

    def hand_synergies(self) -> dict[str, dict[str, Any]]:
        """Hand-designed Allegro synergies in action units (order [ff0-3, mf0-3, rf0-3, th0-3]).

        * ``closure``: flexion j1-j3 of ff/mf/rf plus thumb th2-th3.
          -1 = every flexion joint at its lower limit (fully open, fingers
          straight), +1 = fingers at 1.25 rad and thumb joints at 1.0 rad (a
          firm curl).
        * ``spread``: j0 of ff and rf in opposite directions (+1 = fingers
          apart, +-0.28 rad); mf j0 stays at 0.
        * ``thumb``: opposition th0 (+-0.51 rad) and th1 (+-0.51 rad) around
          mid-range; +1 swings the thumb under the palm toward the fingers.

        ``open`` is the synergy origin (``c = 0``): a relaxed open hand
        (finger flexion about 0.5 rad, fingers together, thumb at mid-range).
        The fully open hand is ``open - basis[0]``. Every actuator belongs to
        one synergy and ``|open| + |basis|`` stays within 1 per actuator, so
        ``open + basis.T @ c`` respects the joint limits for any ``c`` in
        ``[-1, 1]^3`` without clipping.
        """
        lo, hi = self._hand_lo, self._hand_hi
        span = hi - lo
        rad_open = np.zeros(16)  # radians at c = -1 / c = +1 for closure joints
        rad_closed = np.zeros(16)
        flex = [1, 2, 3, 5, 6, 7, 9, 10, 11]
        thumb_flex = [14, 15]
        rad_open[flex + thumb_flex] = lo[flex + thumb_flex]
        rad_closed[flex] = 1.25
        rad_closed[thumb_flex] = 1.0
        origin_rad = 0.5 * (lo + hi)  # spread / thumb joints: mid-range
        origin_rad[flex + thumb_flex] = 0.5 * (rad_open + rad_closed)[flex + thumb_flex]
        origin_rad[[0, 4, 8]] = 0.0
        open_u = 2.0 * (origin_rad - lo) / span - 1.0
        basis = np.zeros((3, 16))
        basis[0, flex + thumb_flex] = (rad_closed - rad_open)[flex + thumb_flex] / span[flex + thumb_flex]
        # spread: +ff j0 / -rf j0 move the two fingers apart (measured: ff-rf tip distance 0.067 / 0.101 /
        # 0.135 m at spread -1 / 0 / +1); 0.6 action units = 0.28 rad
        basis[1, 0] = 0.6
        basis[1, 8] = -0.6
        # thumb opposition: th0, th1 increase together, 0.9 / 0.8 action units
        basis[2, 12] = 0.9
        basis[2, 13] = 0.8
        assert np.all(np.abs(open_u) + np.abs(basis).sum(0) <= 1.0 + 1e-9)
        return {"right_hand": {"names": ["closure", "spread", "thumb"], "basis": basis, "open": open_u}}

    # ------------------------------------------------------------------
    # task probes: failure reasons, robot / object geoms
    # ------------------------------------------------------------------

    def _init_task_probes(self) -> None:
        m = self._m
        self._wp_ids = None
        if self.task == "water_plant":
            self._wp_ids = (int(m.site("ref_point").id), int(m.body("plant").id))

    def _task_failure(self) -> str | None:
        """DexJoCo's failure terminations (only water_plant has one among the single-arm tasks)."""
        if self._wp_ids is not None and bool(getattr(self.raw, "_trigger_pulled", False)):
            site, plant = self._wp_ids
            dx, dy, dz = self._d.site_xpos[site] - self._d.xpos[plant]
            inside = (dx * dx + dy * dy <= 0.2**2) and (-0.2 <= dz <= 0.2)  # panda_water_plant_env._compute_success
            if not inside:
                return "trigger_pulled_outside_plant"
        return None

    def _init_contact_masks(self) -> None:
        """Robot geoms = bodies under the arm's root body; object geoms = non-robot bodies that move by a joint.

        A body is movable if it or one of its ancestors owns a joint (free
        joints of task objects, hinges/slides of their parts) and it is not
        part of the robot. Static geoms are the other non-robot geoms except
        the world body's (the floor): table, plant, wooden board, open box,
        and kinematic mocap bodies such as hammer_nail's nail.
        """
        m = self._m
        robot_root = int(m.body_rootid[m.jnt_bodyid[m.joint("joint1").id]])
        robot = np.asarray(m.body_rootid) == robot_root
        robot[0] = False
        has_joint = np.zeros(m.nbody, dtype=bool)
        has_joint[np.asarray(m.jnt_bodyid)] = True
        movable = np.zeros(m.nbody, dtype=bool)
        for b in range(1, m.nbody):  # parents have smaller ids than children
            movable[b] = (not robot[b]) and (has_joint[b] or movable[int(m.body_parentid[b])])
        static = ~robot & ~movable
        static[0] = False  # world body: the floor
        gb = np.asarray(m.geom_bodyid)
        self._geom_robot = robot[gb]
        self._geom_object = movable[gb]
        self._geom_static = static[gb]
        names = [self._mujoco.mj_id2name(m, self._mujoco.mjtObj.mjOBJ_BODY, b) or str(b) for b in range(m.nbody)]
        self.object_bodies = [names[b] for b in range(m.nbody) if movable[b]]
        collidable = (np.asarray(m.geom_contype) != 0) | (np.asarray(m.geom_conaffinity) != 0)
        self.static_bodies = sorted({names[int(gb[g])] for g in range(m.ngeom) if self._geom_static[g] and collidable[g]})

    def _scan_contacts(self) -> tuple[int, int, np.ndarray]:
        """Contacts of the current MjData: (robot-object count, robot-static count, normals).

        ``normals`` is (k, 3): for every contact between a robot geom and a
        non-robot geom (floor included), the unit normal pointing from the
        robot into what it touches.
        """
        d = self._d
        n = int(d.ncon)
        if n == 0:
            return 0, 0, np.zeros((0, 3))
        con = d.contact
        g = np.asarray(con.geom)[:n]
        g1, g2 = g[:, 0], g[:, 1]
        r1, r2 = self._geom_robot[g1], self._geom_robot[g2]
        other = np.where(r1, g2, g1)
        touch = r1 != r2
        n_obj = int((touch & self._geom_object[other]).sum())
        n_static = int((touch & self._geom_static[other]).sum())
        frame = np.asarray(con.frame, dtype=np.float64)[:n, :3]  # MuJoCo: normal from geom1 to geom2
        normals = np.where(r1[:, None], frame, -frame)[touch]
        return n_obj, n_static, normals

    def _hand_limit_excess(self, hand_qpos: np.ndarray) -> float:
        """How far (rad) the most violating measured hand joint lies outside its joint range (0 inside)."""
        q = np.asarray(hand_qpos, dtype=np.float64)
        return float(max(0.0, (self._hand_jnt_lo - q).max(), (q - self._hand_jnt_hi).max()))

    # ------------------------------------------------------------------
    # actions
    # ------------------------------------------------------------------

    def _to_native(self, action: np.ndarray) -> np.ndarray:
        if self.action_mode == "native":
            return np.asarray(action, dtype=np.float64).copy()
        a = np.clip(action, -1.0, 1.0)
        d = self._d
        mid = self._mocap_id
        tp = d.mocap_pos[mid] + self.pos_scale * a[0:3]
        tq = _normalize(_quat_mul_wxyz(_rotvec_to_quat_wxyz(self.rot_scale * a[3:6]), d.mocap_quat[mid]))
        tcp_p = self._last_flat[0:3]
        tcp_q = self._last_flat[3:7]
        lp, lr = self.leash
        normals = self._contacts[2]
        cp, cr = self.contact_leash
        if len(normals) and cr is not None:
            lr = cr if lr is None else min(lr, cr)
        if lp is not None:
            off = tp - tcp_p
            n = float(np.linalg.norm(off))
            if n > lp:
                tp = tcp_p + off * (lp / n)
        if len(normals) and cp is not None:
            # in contact: do not command the target deeper than cp beyond the TCP into what the robot touches
            off = tp - tcp_p
            for _ in range(2):
                for nrm in normals:
                    s = float(off @ nrm)
                    if s > cp:
                        off = off - (s - cp) * nrm
            tp = tcp_p + off
        if lr is not None:
            err = _quat_wxyz_to_rotvec(_quat_mul_wxyz(tq, _quat_conj_wxyz(tcp_q)))  # world frame, target vs measured
            ang = float(np.linalg.norm(err))
            if ang > lr:
                tq = _normalize(_quat_mul_wxyz(_rotvec_to_quat_wxyz(err * (lr / ang)), tcp_q))
        tp = np.clip(tp, self.workspace[0], self.workspace[1])
        return np.concatenate([tp, tq, self.action_to_hand(a[6:22])])

    def _current_hand_target(self) -> np.ndarray:
        return np.clip(self._d.ctrl[self._hand_ids].astype(np.float64), self._hand_lo, self._hand_hi)

    def neutral_action(self) -> np.ndarray:
        """Hold the arm where it is and keep the commanded hand.

        The arm part commands the measured TCP pose. In delta mode that is the
        delta moving the commanded target onto the measured TCP, clipped to
        ``[-1, 1]`` (at most ``pos_scale`` m / ``rot_scale`` rad per step): a
        brake. A zero delta would keep the *commanded* target, which right
        after a motion lies up to the leash ahead of the TCP, so the arm would
        coast on (up to 0.15 m). From rest the delta is zero. The hand part is
        the current hand target (in delta mode in action units: a hand value
        of 0 means mid-range, not hold). Native mode: ``[measured TCP xyz,
        quat wxyz, hand target]``.
        """
        if self._last_flat is None:
            raise RuntimeError("call reset() before neutral_action()")
        d, mid = self._d, self._mocap_id
        tcp_p, tcp_q = self._last_flat[0:3], self._last_flat[3:7]
        if self.action_mode == "native":
            return np.concatenate([tcp_p, tcp_q, self._current_hand_target()])
        a = np.zeros(22)
        a[0:3] = np.clip((tcp_p - d.mocap_pos[mid]) / self.pos_scale, -1.0, 1.0)
        if not np.array_equal(tcp_q, d.mocap_quat[mid]):  # (equal at rest: keep an exact zero)
            rot = _quat_wxyz_to_rotvec(_quat_mul_wxyz(tcp_q, _quat_conj_wxyz(d.mocap_quat[mid])))  # world frame
            a[3:6] = np.clip(rot / self.rot_scale, -1.0, 1.0)
        a[6:22] = self.hand_to_action(self._current_hand_target())
        return a

    # ------------------------------------------------------------------
    # observations
    # ------------------------------------------------------------------

    def _continuous_quat(self, key: str, q_xyzw: np.ndarray) -> np.ndarray:
        prev = self._quat_mem.get(key)
        ref = _ROT_REF_XYZW if prev is None else prev
        if float(np.dot(q_xyzw, ref)) < 0.0:
            q_xyzw = -q_xyzw
        self._quat_mem[key] = q_xyzw
        return q_xyzw

    def _format_obs(self, flat: np.ndarray) -> dict[str, Any]:
        """Observation of the current MjData (after step / reset / set_sim_state): a new state token."""
        flat = np.asarray(flat, dtype=np.float64).copy()
        d = self._d
        mid = self._mocap_id
        state = {
            "eef_pos": flat[0:3].astype(np.float32),
            "eef_quat": self._continuous_quat("eef", _wxyz_to_xyzw(flat[3:7])).astype(np.float32),
            "hand_qpos": flat[7:23].astype(np.float32),
            "target_pos": np.asarray(d.mocap_pos[mid], dtype=np.float32).copy(),
            "target_quat": self._continuous_quat("target", _wxyz_to_xyzw(d.mocap_quat[mid])).astype(np.float32),
            "hand_target": self._current_hand_target().astype(np.float32),
        }
        self._last_flat = flat
        self._last_state = state
        self._contacts = self._scan_contacts()
        self._state_token = next(self._tokens)
        return self._make_obs(state)

    def _make_obs(self, state: dict[str, np.ndarray]) -> dict[str, Any]:
        return {
            "images": _LazyImages(self, self._state_token),
            "state": {k: v.copy() for k, v in state.items()},
            "language": self.language,
        }

    def _render_camera(self, cam: str) -> np.ndarray:
        if self._renderer is None:
            raise RuntimeError("rendering is disabled (camera_names=())")
        r = self._renderer
        for _ in range(3):
            r.update_scene(self._d, camera=self._cam_ids[cam])
            img = r.render()
            if img.max() != img.min():  # all-black / constant frames come from a failing EGL context
                return img
        raise RenderError(
            f"camera {cam!r} rendered a constant frame 3 times (value {int(img.flat[0])}); EGL on a busy GPU "
            "does this. Retry on a quieter GPU."
        )

    def _observe_flat(self) -> np.ndarray:
        raw_obs = self.raw._compute_observation()
        return np.concatenate([np.asarray(raw_obs["state"][k], dtype=np.float64).ravel() for k in self.proprio_keys])

    # ------------------------------------------------------------------
    # SimEnv API
    # ------------------------------------------------------------------

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        """New episode. DexJoCo samples scenes from the global RNGs, so both are seeded here.

        Without ``seed`` one is drawn from the construction seed's generator;
        the seed used is recorded in :meth:`episode_metadata`. The global RNG
        makes several envs in one process unsafe; run one env per process.

        The scene is a function of ``(task, regime, randomize_dynamics, seed)``
        alone: with ``randomize_dynamics`` the dynamics arrays are reset to
        their construction values first (pick_bucket scales the current bucket
        friction, which would otherwise compound over episodes). In delta mode
        the commanded orientation starts at the measured TCP orientation (only
        water_plant's own reset does that; the other tasks keep the XML
        quaternion, 0.005 rad off, so holding would rotate the hand slightly).
        """
        if seed is None:
            seed = int(self._seed_rng.integers(0, 2**31 - 1))
        seed = int(seed)
        if self._dyn_baseline is not None:
            for f, v in self._dyn_baseline.items():
                getattr(self._m, f)[...] = v
        np.random.seed(seed % (2**32))
        random.seed(seed)
        obs, _ = self.env.reset()
        self._seed = seed
        self._episode_t = 0
        self._quat_mem = {}
        flat = np.asarray(obs["state"], dtype=np.float64)
        d, mid = self._d, self._mocap_id
        if self.action_mode == "delta" and not np.array_equal(d.mocap_quat[mid], flat[3:7]):
            d.mocap_quat[mid] = flat[3:7]
            self._mujoco.mj_forward(self._m, d)
        if self._proprio_sizes is None:
            st = self.raw._compute_observation()["state"]
            self._proprio_sizes = [int(np.asarray(st[k]).size) for k in self.proprio_keys]
        self._initial_flat = flat.copy()
        self._episode_start_attrs = self._raw_plain_attrs()
        return self._format_obs(flat)

    def _raw_plain_attrs(self) -> dict[str, Any]:
        """Deep copy of the DexJoCo env's plain attributes (step counter, success counters, trigger latch, ...)."""
        return {k: copy.deepcopy(v) for k, v in vars(self.raw).items() if k not in _SKIP_ATTRS and _is_plain(v)}

    def step(self, action: np.ndarray):
        if self._last_flat is None:
            raise RuntimeError("call reset() before step()")
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (self._action_spec.dim,):
            raise ValueError(f"expected action of shape ({self._action_spec.dim},), got {action.shape}")
        if not np.all(np.isfinite(action)):
            raise ValueError("action contains NaN or inf")
        native = self._to_native(action)
        obs, reward, terminated, _truncated, info = self.env.step(native)
        self._episode_t += 1
        success = bool(info.get("succeed", False))
        reason = self._task_failure()
        time_limit = int(getattr(self.raw, "env_step", self._episode_t)) >= self.step_limit
        new_obs = self._format_obs(obs["state"])
        n_obj, n_static, _ = self._contacts
        out_info = {
            "success": success,
            "failure": reason is not None,
            "failure_reason": reason,
            "native_action": native,
            "hand_object_contacts": n_obj,
            "hand_static_contacts": n_static,
            "hand_limit_excess": self._hand_limit_excess(self._last_flat[7:23]),
            "terminated": bool(terminated),
            "time_limit": bool(time_limit),
        }
        for k, v in info.items():
            if k not in ("succeed",) and k not in out_info:
                out_info[k] = v
        done = bool(terminated) and not self.continue_after_failure
        return new_obs, float(reward), done, out_info

    def get_sim_state(self) -> np.ndarray:
        """Flat ``mjSTATE_INTEGRATION`` state (qpos, qvel, act, ctrl, mocap, warm start, ...)."""
        mj = self._mujoco
        spec = mj.mjtState.mjSTATE_INTEGRATION
        out = np.empty(mj.mj_stateSize(self._m, spec))
        mj.mj_getState(self._m, self._d, out, spec)
        return out

    def set_sim_state(self, state: np.ndarray, env_step: int | None = None) -> dict[str, Any]:
        """Load a :meth:`get_sim_state` vector of the current episode's scene + ``mj_forward``. Approximate.

        Physics: after ``mj_step`` DexJoCo's controller and sensors read
        derived quantities of the pre-integration state (one 2 ms substep
        earlier than the stored state); ``mj_forward`` recomputes them at the
        loaded state, so the observation differs slightly from the one
        recorded with that state and the next step deviates (about 1e-3) from
        a never restored continuation. Use :meth:`snapshot` for exact branching.

        Episode bookkeeping: DexJoCo's Python-side episode state is not in the
        vector. It is reset to its values at this episode's ``reset()``
        (success / pinch counters 0, water_plant's trigger latch released,
        hammer_nail's impact-velocity buffer empty), then the step counter is
        set to ``env_step`` (default 0; it decides DexJoCo's time limit).
        hammer_nail's nail depth is recomputed from the loaded nail position.
        The quaternion sign memory restarts as at reset.
        """
        mj = self._mujoco
        m, d = self._m, self._d
        mj.mj_setState(m, d, np.asarray(state, dtype=np.float64), mj.mjtState.mjSTATE_INTEGRATION)
        mj.mj_forward(m, d)
        raw = self.raw
        if self._episode_start_attrs is not None:
            for k, v in self._episode_start_attrs.items():
                setattr(raw, k, copy.deepcopy(v))
        step = 0 if env_step is None else int(env_step)
        if hasattr(raw, "env_step"):
            raw.env_step = step
        self._episode_t = step
        if all(hasattr(raw, k) for k in ("_nail_depth", "_nail_init_pos", "_nail_mocap_id", "_nail_max_depth")):
            depth = float(raw._nail_init_pos[2] - d.mocap_pos[int(raw._nail_mocap_id)][2])
            raw._nail_depth = float(np.clip(depth, 0.0, float(raw._nail_max_depth)))
        self._quat_mem = {}
        return self._format_obs(self._observe_flat())

    def _array_fields(self) -> list[str]:
        if self._data_fields is None:
            names = []
            for name in dir(self._d):
                if name.startswith("_"):
                    continue
                try:
                    v = getattr(self._d, name)
                except Exception:
                    continue
                if isinstance(v, np.ndarray):
                    names.append(name)
            self._data_fields = names
        return self._data_fields

    def snapshot(self) -> dict[str, Any]:
        """Exact copy of everything a step depends on.

        * every MjData array (via ``copy.copy``, i.e. ``mj_copyData``) + time --
          ``mj_setState`` + ``mj_forward`` is not exact because DexJoCo's
          Python controller reads derived quantities of the pre-integration state;
        * the DexJoCo env's plain attributes (step counter, success counters,
          trigger latch, ...) and its RandomState;
        * model arrays the env changes (cone colour, table height, object
          placement, dynamics randomisation, rand_full visuals);
        * this backend's target sign memory, episode bookkeeping and the
          current observation.

        Restoring also works across a ``reset`` (scene included). The state
        token comes back too, so images of observations taken at snapshot time
        can be read again after ``restore``.
        """
        raw = self.raw
        if self._last_flat is None:
            raise RuntimeError("call reset() before snapshot()")
        m = self._m
        n_obj, n_static, normals = self._contacts
        return {
            "data": copy.copy(self._d),
            "model": {f: getattr(m, f).copy() for f in MODEL_FIELDS},
            "headlight": (m.vis.headlight.ambient.copy(), m.vis.headlight.diffuse.copy()),
            "raw_attrs": self._raw_plain_attrs(),
            "raw_random": raw._random.get_state() if hasattr(raw, "_random") else None,
            "backend": {
                "quat_mem": {k: v.copy() for k, v in self._quat_mem.items()},
                "seed": self._seed,
                "episode_t": self._episode_t,
                "initial_flat": None if self._initial_flat is None else self._initial_flat.copy(),
                "episode_start_attrs": copy.deepcopy(self._episode_start_attrs),
                "last_flat": self._last_flat.copy(),
                "last_state": {k: v.copy() for k, v in self._last_state.items()},
                "contacts": (n_obj, n_static, normals.copy()),
                "token": self._state_token,
            },
        }

    def restore(self, snap: dict[str, Any]) -> dict[str, Any]:
        """Restore a :meth:`snapshot` in place (the renderer keeps its MjData) and return the obs of that time."""
        src, dst = snap["data"], self._d
        for name in self._array_fields():
            a = getattr(src, name)
            b = getattr(dst, name)
            if a.shape == b.shape and b.flags.writeable:
                b[...] = a
        dst.time = src.time
        m = self._m
        for f, v in snap["model"].items():
            getattr(m, f)[...] = v
        m.vis.headlight.ambient[:] = snap["headlight"][0]
        m.vis.headlight.diffuse[:] = snap["headlight"][1]
        for k, v in snap["raw_attrs"].items():
            setattr(self.raw, k, copy.deepcopy(v))
        if snap["raw_random"] is not None:
            self.raw._random.set_state(snap["raw_random"])
        b = snap["backend"]
        self._quat_mem = {k: v.copy() for k, v in b["quat_mem"].items()}
        self._seed = b["seed"]
        self._episode_t = b["episode_t"]
        self._initial_flat = None if b["initial_flat"] is None else b["initial_flat"].copy()
        self._episode_start_attrs = copy.deepcopy(b["episode_start_attrs"])
        self._last_flat = b["last_flat"].copy()
        self._last_state = {k: v.copy() for k, v in b["last_state"].items()}
        n_obj, n_static, normals = b["contacts"]
        self._contacts = (n_obj, n_static, normals.copy())  # MjData's contact list itself is not restored
        self._state_token = b["token"]
        return self._make_obs(self._last_state)

    def episode_metadata(self) -> dict[str, Any]:
        mj = self._mujoco
        m = self._m
        priv: dict[str, Any] = {}
        if self._initial_flat is not None:
            # sizes of the arrays DexJoCo actually returns (hammer_nail, click_mouse and pinch_tongs declare
            # gripper_pose as (1,) in their observation_space although it has 16 values)
            sizes = self._proprio_sizes or []
            if sum(sizes) == self._initial_flat.size:
                off = 0
                for k, n in zip(self.proprio_keys, sizes):
                    if k not in ("tcp_pose", "gripper_pose"):
                        priv[k] = self._initial_flat[off:off + n].tolist()
                    off += n
            else:  # pragma: no cover - unexpected layout: keep the tail as one vector
                priv["state_tail"] = self._initial_flat[23:].tolist()
        meta: dict[str, Any] = {
            "simulator": "dexjoco",
            "dexjoco_commit": dexjoco_commit(),
            "mujoco_version": mj.__version__,
            "numpy_version": np.__version__,
            "env_name": self.task,
            "task": self.task,
            "regime": self.regime,
            "randomize_dynamics": self.randomize_dynamics,
            "seed": self._seed,
            "construct_seed": self._construct_seed,
            "control_dt": float(self.raw.control_dt),
            "control_freq": self.control_freq,
            "physics_dt": float(m.opt.timestep),
            "dataset_fps_label": DATASET_FPS_LABEL,
            "step_limit": self.step_limit,
            "continue_after_failure": self.continue_after_failure,
            "language": self.language,
            "camera_names": list(self.camera_names),
            "camera_map": {c: CAMERA_MAP[c] for c in self.camera_names},
            "image_size": list(self.image_size),
            "shadows": self.shadows,
            "reflections": self.shadows,
            "offsamples": self.offsamples,
            "action_mode": self.action_mode,
            "action_spec": self.action_spec.to_json(),
            "pos_scale": self.pos_scale,
            "rot_scale": self.rot_scale,
            "leash": list(self.leash),
            "contact_leash": list(self.contact_leash),
            "workspace": [self.workspace[0].tolist(), self.workspace[1].tolist()],
            "workspace_source": self.workspace_source,
            "object_bodies": list(self.object_bodies),
            "static_bodies": list(self.static_bodies),
            "proprio_keys": self.proprio_keys,
            "initial_state_privileged": priv,
            "initial_state_full": None if self._initial_flat is None else self._initial_flat.tolist(),
            "extra_env_kwargs": {k: _jsonable(v) for k, v in self._extra.items()},
            # DexJoCo's controller inverts the mass matrix with numpy (OpenBLAS), whose results depend on
            # the BLAS thread count: bit-exact replay needs the same setting as the collection
            "blas_thread_env": {k: os.environ.get(k) for k in BLAS_THREAD_VARS},
        }
        if self.regime == "rand_full":
            cam = int(m.camera("front").id)
            tgeom = getattr(self.raw, "_table_geom_id", None)
            meta["rand_full_visuals"] = {
                "front_cam_pos": m.cam_pos[cam].tolist(),
                "front_cam_quat": m.cam_quat[cam].tolist(),
                "light_pos": m.light_pos.tolist(),
                "light_dir": m.light_dir.tolist(),
                "light_diffuse": m.light_diffuse.tolist(),
                "headlight_ambient": m.vis.headlight.ambient.tolist(),
                "headlight_diffuse": m.vis.headlight.diffuse.tolist(),
                "table_matid": None if tgeom is None else int(m.geom_matid[int(tgeom)]),
            }
        if self.randomize_dynamics:
            meta["dynamics"] = {
                "body_mass": m.body_mass.tolist(),
                "dof_frictionloss": m.dof_frictionloss.tolist(),
                "jnt_stiffness": m.jnt_stiffness.tolist(),
            }
        return meta

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
        try:
            self.env.close()
        except Exception:
            pass


#: Version of this backend's data-relevant behaviour (action mapping, leash, synergies, observation
#: layout). Bump it when a change makes newly collected episodes differ from older ones; collectors record
#: it in meta/dataset_info.json so appending to a dataset collected with another version is refused.
BACKEND_VERSION = 2


def default_camera_names(task: str) -> tuple[str, ...]:
    """The task's LeRobot camera set (what ``camera_names=None`` resolves to)."""
    return tuple(DEFAULT_CAMERAS.get(task, DEFAULT_CAMERAS_OTHER))


def resolved_settings(task: str = "water_plant", **kwargs: Any) -> dict[str, Any]:
    """Constructor arguments with every backend default filled in, without building the env.

    JSON-serialisable; for ``meta/dataset_info.json``, so that an append is
    refused when a backend default (scales, leash, contact leash, workspace)
    or :data:`BACKEND_VERSION` / the DexJoCo commit changed since the dataset
    was started, not only when the YAML differs.
    """
    import inspect

    params = inspect.signature(DexJoCoEnv.__init__).parameters
    known = {k: p.default for k, p in params.items() if k not in ("self", "extra")}
    out = dict(known)
    out.update({k: v for k, v in kwargs.items() if k in known})
    out["task"] = task
    if out["camera_names"] is None:
        out["camera_names"] = default_camera_names(task)
    out["pos_scale"] = float(DEFAULT_POS_SCALE if out["pos_scale"] is None else out["pos_scale"])
    out["rot_scale"] = float(DEFAULT_ROT_SCALE if out["rot_scale"] is None else out["rot_scale"])
    if out["workspace"] is None:
        ws = TASK_WORKSPACES.get(task)
        if ws is None:
            lo_off, hi_off = GENERIC_WORKSPACE_OFFSETS
            ws = (np.add(HOME_TCP, lo_off), np.add(HOME_TCP, hi_off))
        out["workspace"] = ws
    out = {k: _jsonable(v) for k, v in out.items()}
    out["extra"] = {k: _jsonable(v) for k, v in kwargs.items() if k not in known and k != "task"}
    out["backend_version"] = BACKEND_VERSION
    out["dexjoco_commit"] = dexjoco_commit()
    return out


def _is_plain(v: Any, depth: int = 0) -> bool:
    if isinstance(v, _SCALARS):
        return True
    if isinstance(v, np.ndarray):
        return v.dtype != object
    if depth < 4 and isinstance(v, (list, tuple)):
        return all(_is_plain(x, depth + 1) for x in v)
    if depth < 4 and isinstance(v, dict):
        return all(isinstance(k, _SCALARS) and _is_plain(x, depth + 1) for k, x in v.items())
    return False


def _jsonable(v: Any) -> Any:
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, _SCALARS):
        return v
    return str(v)
