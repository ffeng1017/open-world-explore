"""RoboCasa backend for :class:`openworld.sim.base.SimEnv`.

Wraps the *raw* robosuite/RoboCasa environment (not the gym wrapper) so that

* actions use the native composite-controller layout, which is also the order
  RoboCasa's own playback tools return demo actions in
  (``robocasa.utils.lerobot_utils.get_episode_actions``), so recorded demos can
  be replayed action-for-action;
* the full MuJoCo state can be saved / restored for counterfactual branching.

Action layout for the default ``PandaOmron`` robot (12-D, all in [-1, 1])::

    right        [0:6]   OSC delta: eef xyz (3) + axis-angle (3), base frame
    right_gripper[6:7]   -1 open ... +1 close
    base         [7:10]  mobile base velocity (x, y, yaw)
    torso        [10:11] torso lift
    base_mode    [11:12] < 0 => arm mode, > 0 => base mode

The layout is read from the controller at runtime, so other robots also work;
:attr:`RoboCasaEnv.action_spec` is the source of truth.

Observation state keys (float32)::

    eef_pos        robot0_base_to_eef_pos   (3)  eef position in the robot-base frame
    eef_quat       robot0_base_to_eef_quat  (4)  eef orientation in the base frame (x, y, z, w)
    gripper_qpos   robot0_gripper_qpos      (2)  Panda finger joints, q[1] == -q[0]
    base_pos       robot0_base_pos          (3)  base position in the world frame
    base_quat      robot0_base_quat         (4)  base orientation in the world frame (x, y, z, w)
    eef_pos_world  robot0_eef_pos           (3)
    eef_quat_world robot0_eef_quat          (4)

The cameras are mounted on the mobile base, so the base-frame eef pose is what
determines how the arm looks in the images; it is the default conditioning
signal written by the collectors.

Rendering is headless (EGL). Set ``MUJOCO_GL=egl`` and pick the GPU with
``CUDA_VISIBLE_DEVICES`` (robosuite then renders on the first visible device).
"""

from __future__ import annotations

import copy
import json
import os
from typing import Any, Sequence

import numpy as np

from openworld.sim.base import ActionSpec, SimEnv

DEFAULT_CAMERAS = (
    "robot0_agentview_left",
    "robot0_agentview_right",
    "robot0_eye_in_hand",
)

# obs key in robosuite -> key in obs["state"]
STATE_KEYS = {
    "eef_pos": "robot0_base_to_eef_pos",
    "eef_quat": "robot0_base_to_eef_quat",
    "gripper_qpos": "robot0_gripper_qpos",
    "base_pos": "robot0_base_pos",
    "base_quat": "robot0_base_quat",
    "eef_pos_world": "robot0_eef_pos",
    "eef_quat_world": "robot0_eef_quat",
}


def _import_robocasa():
    os.environ.setdefault("MUJOCO_GL", "egl")
    import robocasa  # noqa: F401  (registers kitchen environments with robosuite)
    import robosuite

    return robosuite


def task_horizon(task: str) -> int | None:
    """Episode horizon RoboCasa uses for ``task`` (env steps at 20 Hz)."""
    from robocasa.utils.dataset_registry import (
        ATOMIC_TASK_DATASETS,
        COMPOSITE_TASK_DATASETS,
    )

    for reg in (ATOMIC_TASK_DATASETS, COMPOSITE_TASK_DATASETS):
        if task in reg:
            return int(reg[task]["horizon"])
    return None


class RoboCasaEnv(SimEnv):
    """RoboCasa kitchen task as a :class:`SimEnv`.

    Args:
        task: RoboCasa environment name, e.g. ``"OpenDrawer"``.
        camera_names: cameras returned in ``obs["images"]`` (order preserved).
        image_size: ``(height, width)`` of rendered frames.
        split: RoboCasa scene split: ``"pretrain"``, ``"target"``, ``"all"`` or
            ``None`` (RoboCasa default). Controls kitchen layouts / object instances.
        seed: seed for the scene sampler.
        env_meta: ``env_args`` from a RoboCasa dataset
            (``robocasa.utils.lerobot_utils.get_env_metadata``). When given, the
            env is built with exactly the dataset's kwargs (controller config,
            robot, ...), which is required for action-for-action replay.
        robots: robot name when ``env_meta`` is not given.
        clutter_mode: RoboCasa counter-clutter setting when ``env_meta`` is not
            given. RoboCasa365 datasets were recorded with ``1`` (the env's own
            default is ``0`` = no clutter), so ``1`` keeps freshly sampled
            scenes looking like the demo scenes. With ``env_meta`` the
            dataset's value is used.
        extra_kwargs: forwarded to ``robosuite.make``.
    """

    def __init__(
        self,
        task: str,
        camera_names: Sequence[str] = DEFAULT_CAMERAS,
        image_size: tuple[int, int] = (256, 256),
        split: str | None = "pretrain",
        seed: int | None = None,
        env_meta: dict[str, Any] | None = None,
        robots: str = "PandaOmron",
        clutter_mode: int | None = 1,
        extra_kwargs: dict[str, Any] | None = None,
    ) -> None:
        robosuite = _import_robocasa()
        self.task = task
        self.camera_names = tuple(camera_names)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.split = split
        self._language = ""
        self._scene_ep_meta: dict[str, Any] | None = None
        h, w = self.image_size

        if env_meta is not None:
            kwargs = copy.deepcopy(env_meta["env_kwargs"])
            env_name = env_meta.get("env_name", task)
            kwargs.update(
                env_name=env_name,
                camera_names=list(self.camera_names),
                camera_heights=h,
                camera_widths=w,
                has_renderer=False,
                has_offscreen_renderer=True,
                use_camera_obs=True,
                ignore_done=True,
            )
            kwargs.pop("camera_depths", None)
            if seed is not None:
                kwargs["seed"] = seed
            kwargs.update(extra_kwargs or {})
            self.env = robosuite.make(**kwargs)
            self.task = env_name
            self.clutter_mode = kwargs.get("clutter_mode")
        else:
            from robocasa.utils.env_utils import create_env

            extra = dict(extra_kwargs or {})
            if clutter_mode is not None:
                extra.setdefault("clutter_mode", clutter_mode)
            self.env = create_env(
                env_name=task,
                robots=robots,
                camera_names=list(self.camera_names),
                camera_widths=w,
                camera_heights=h,
                seed=seed,
                split=split,
                **extra,
            )
            self.clutter_mode = extra.get("clutter_mode")

        self.control_freq = float(self.env.control_freq)
        # robosuite only instantiates robots/controllers on the first reset.
        self._action_spec: ActionSpec | None = None
        self._last_raw_obs: dict[str, Any] | None = None

    # ------------------------------------------------------------------
    # spec
    # ------------------------------------------------------------------

    def _build_action_spec(self) -> ActionSpec:
        low, high = self.env.action_spec
        low = np.asarray(low, dtype=np.float64)
        high = np.asarray(high, dtype=np.float64)
        layout: dict[str, tuple[int, int]] = {}
        offset = 0
        for robot in self.env.robots:
            cc = robot.composite_controller
            for part, (a, b) in cc._action_split_indexes.items():
                layout[f"{part}"] = (offset + int(a), offset + int(b))
            n = int(cc.action_limits[0].shape[0])
            # HybridMobileBase appends a base_mode flag as the last entry.
            if not any(b == n for (_, b) in cc._action_split_indexes.values()):
                layout["base_mode"] = (offset + n - 1, offset + n)
            offset += n
        if offset != low.shape[0]:
            raise RuntimeError(
                f"action layout covers {offset} dims but env action_spec has {low.shape[0]}"
            )
        return ActionSpec(dim=int(low.shape[0]), low=low, high=high, layout=layout)

    @property
    def action_spec(self) -> ActionSpec:
        if self._action_spec is None:
            if not getattr(self.env, "robots", None) or self.env.robots[0].composite_controller is None:
                raise RuntimeError("action_spec is available after the first reset()")
            self._action_spec = self._build_action_spec()
        return self._action_spec

    def neutral_action(self) -> np.ndarray:
        """Hold the arm still, gripper open, base still, arm mode."""
        spec = self.action_spec
        a = spec.zeros()
        for name in spec.layout:
            if "gripper" in name:
                a[spec.slice(name)] = -1.0
        if "base_mode" in spec.layout:
            a[spec.slice("base_mode")] = -1.0
        return a

    # ------------------------------------------------------------------
    # observations
    # ------------------------------------------------------------------

    def _format_obs(self, raw: dict[str, Any]) -> dict[str, Any]:
        self._last_raw_obs = raw
        _ = self.action_spec  # built lazily once robosuite has created the controllers
        images = {}
        for cam in self.camera_names:
            img = raw[f"{cam}_image"]
            images[cam] = np.ascontiguousarray(img[::-1])  # MuJoCo renders bottom-up
        state = {}
        for key, raw_key in STATE_KEYS.items():
            if raw_key in raw:
                state[key] = np.asarray(raw[raw_key], dtype=np.float32).copy()
        return {"images": images, "state": state, "language": self._language}

    def _observe(self) -> dict[str, Any]:
        return self._format_obs(self.env._get_observations(force_update=True))

    @staticmethod
    def _lang_from(ep_meta: dict[str, Any]) -> str:
        try:
            from robocasa.scripts.dataset_scripts.playback_utils import (
                resolve_instruction_from_ep_meta,
            )

            return resolve_instruction_from_ep_meta(ep_meta) or ""
        except Exception:  # pragma: no cover - older robocasa
            return ep_meta.get("lang", "") or ""

    def language(self) -> str:
        """Instruction of the current episode.

        For scenes rebuilt with :meth:`reset_to_scene` this is the *recorded*
        instruction: RoboCasa re-samples task attributes such as the drawer
        side during the reset that ``reset_to_scene`` needs, so the live env's
        own ``get_ep_meta()["lang"]`` can describe a different target than the
        recorded scene (and the success check) uses.
        """
        return self._language

    # ------------------------------------------------------------------
    # SimEnv API
    # ------------------------------------------------------------------

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        if seed is not None:
            # Same mechanism RoboCasa's gym wrapper uses.
            self.env.rng = np.random.default_rng(seed)
        raw = self.env.reset()
        self._scene_ep_meta = None
        self._language = self._lang_from(self.env.get_ep_meta())
        return self._format_obs(raw)

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (self.action_spec.dim,):
            raise ValueError(f"expected action of shape ({self.action_spec.dim},), got {action.shape}")
        raw, reward, done, info = self.env.step(action)
        success = bool(self.env._check_success())
        info = dict(info or {})
        info["success"] = success
        return self._format_obs(raw), float(reward), bool(done), info

    def get_sim_state(self) -> np.ndarray:
        """robosuite flat state ``[time, qpos, qvel]`` -- same format as RoboCasa's ``states.npz``."""
        return np.array(self.env.sim.get_state().flatten())

    def set_sim_state(self, state: np.ndarray, action_history: np.ndarray | None = None) -> dict[str, Any]:
        """Load a flat ``[time, qpos, qvel]`` state, e.g. a demo frame (approximate, see below).

        Two pieces of controller state are re-derived so the next step starts
        cleanly from the loaded pose:

        * arm OSC goals are cleared, so they re-initialise from the loaded
          pose (otherwise base-mode actions, which update the *previous* goal,
          snap the arm back toward the reset pose);
        * each gripper model's integrated open/close command -- not part of
          the MuJoCo state -- is rebuilt from ``action_history``, the env-layout
          actions executed since the episode started (``(t, dim)``; e.g. a
          demo's ``actions[:t]``). Without it the previous value is kept and
          the fingers may move on the next step.

        This is for loading dataset states. For exact branching inside an
        explorer use :meth:`snapshot` / :meth:`restore`.
        """
        self.env.sim.set_state_from_flattened(np.asarray(state))
        self.env.sim.forward()
        self._reanchor_arm_goals()
        if action_history is not None:
            self.set_gripper_history(action_history)
        if hasattr(self.env, "update_state"):
            self.env.update_state()
        return self._observe()

    def _reanchor_arm_goals(self) -> None:
        for robot in self.env.robots:
            for c in robot.composite_controller.part_controllers.values():
                if hasattr(c, "goal_pos") and hasattr(c, "goal_ori"):
                    c.goal_pos = None
                    c.goal_ori = None

    def set_gripper_history(self, action_history: np.ndarray) -> None:
        """Rebuild every gripper's command integrator by replaying past gripper actions.

        robosuite resets the integrator to zero on ``reset()`` and calls
        ``format_action`` once per env step, so replaying the gripper slice of
        each past action reproduces it exactly.
        """
        hist = np.asarray(action_history, dtype=np.float64).reshape(-1, self.action_spec.dim)
        for robot in self.env.robots:
            for arm, grip in robot.gripper.items():
                if not hasattr(grip, "current_action"):
                    continue
                name = f"{arm}_gripper"
                grip.current_action = np.zeros_like(np.asarray(grip.current_action, dtype=np.float64))
                if name not in self.action_spec.layout:
                    continue
                sl = self.action_spec.slice(name)
                for a in hist:
                    grip.format_action(a[sl])

    def snapshot(self) -> dict[str, Any]:
        """Exact copy of everything a ``step`` depends on, for the current scene.

        robosuite / RoboCasa keep state in four places besides MuJoCo's
        integration state, and all four are saved here:

        * the gripper models' integrated open/close command (``current_action``);
        * controller goals / filters (plain attributes of the composite and
          part controllers);
        * Python-side fixture and task state (e.g. microwave on/off, kettle
          timers, the env's step counter) -- plain attributes of the env and of
          every fixture;
        * observable sampling timers and cached values, which decide at which
          physics substep each observation is read.
        """
        import mujoco

        m, d = self.env.sim.model._model, self.env.sim.data._data
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        mj = np.empty(mujoco.mj_stateSize(m, spec))
        mujoco.mj_getState(m, d, mj, spec)
        robots = []
        for robot in self.env.robots:
            cc = robot.composite_controller
            robots.append({
                "grippers": {k: np.array(g.current_action, copy=True) for k, g in robot.gripper.items()
                             if hasattr(g, "current_action")},
                "composite": _plain_attrs(cc),
                "parts": {name: _plain_attrs(c) for name, c in cc.part_controllers.items()},
            })
        fixtures = {name: _plain_attrs(f) for name, f in getattr(self.env, "fixtures", {}).items()}
        observables = {
            name: (o._time_since_last_sample, o._current_delay, copy.deepcopy(o._current_observed_value), o._sampled)
            for name, o in self.env._observables.items()
        }
        return {"mj": mj, "robots": robots, "env": _plain_attrs(self.env), "fixtures": fixtures,
                "observables": observables}

    def restore(self, snap: dict[str, Any]) -> dict[str, Any]:
        """Restore a :meth:`snapshot` and return the observation that was current at snapshot time."""
        import mujoco

        m, d = self.env.sim.model._model, self.env.sim.data._data
        mujoco.mj_setState(m, d, np.asarray(snap["mj"]), mujoco.mjtState.mjSTATE_INTEGRATION)
        # mj_forward recomputes derived quantities but also overwrites the
        # constraint-solver warm start that mj_setState just restored; with
        # lite_physics (RoboCasa's default) the next solve starts from it, so
        # put it back or contact-rich / base-moving rollouts diverge.
        warmstart = d.qacc_warmstart.copy()
        mujoco.mj_forward(m, d)
        d.qacc_warmstart[:] = warmstart
        for robot, saved in zip(self.env.robots, snap["robots"]):
            cc = robot.composite_controller
            for k, v in saved["grippers"].items():
                robot.gripper[k].current_action = np.array(v, copy=True)
            _set_attrs(cc, saved["composite"])
            for name, attrs in saved["parts"].items():
                _set_attrs(cc.part_controllers[name], attrs)
        _set_attrs(self.env, snap["env"])
        for name, attrs in snap["fixtures"].items():
            _set_attrs(self.env.fixtures[name], attrs)
        for name, (t, delay, value, sampled) in snap["observables"].items():
            o = self.env._observables[name]
            o._time_since_last_sample, o._current_delay, o._sampled = t, delay, sampled
            o._current_observed_value = copy.deepcopy(value)
        # Cached observations, not a forced re-sample: re-sampling would reset the
        # observable timers and shift every later observation by a substep.
        return self._format_obs(self.env._get_observations(force_update=False))

    def reset_to_scene(
        self,
        model_xml: str,
        ep_meta: dict[str, Any] | str | None,
        state: np.ndarray | None = None,
        action_history: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Rebuild a recorded scene (e.g. a demo's kitchen) and optionally load a state.

        Mirrors ``robocasa/scripts/dataset_scripts/playback_dataset.py:reset_to``.
        The recorded ``ep_meta["lang"]`` becomes the episode instruction (see
        :meth:`language`). ``state`` / ``action_history`` are passed to
        :meth:`set_sim_state`.
        """
        if isinstance(ep_meta, str):
            ep_meta = json.loads(ep_meta)
        ep_meta = dict(ep_meta or {})
        self.env.set_ep_meta(ep_meta)
        self.env.reset()
        xml = self.env.edit_model_xml(model_xml)
        self.env.reset_from_xml_string(xml)
        self.env.sim.reset()
        self._scene_ep_meta = ep_meta
        self._language = self._lang_from(ep_meta) if ep_meta.get("lang") else self._lang_from(self.env.get_ep_meta())
        if state is not None:
            return self.set_sim_state(state, action_history=action_history)
        if hasattr(self.env, "update_state"):
            self.env.update_state()
        return self._observe()

    def get_model_xml(self) -> str:
        return self.env.sim.model.get_xml()

    def episode_metadata(self) -> dict[str, Any]:
        ep_meta = self.env.get_ep_meta()
        if self._scene_ep_meta is not None:
            # task attributes re-sampled by the reset inside reset_to_scene must
            # not leak into the stored metadata; the recorded scene wins
            ep_meta["lang"] = self._scene_ep_meta.get("lang", ep_meta.get("lang"))
            ep_meta["recorded_ep_meta_restored"] = True
        return {
            "simulator": "robocasa",
            "env_name": self.task,
            "split": self.split,
            "clutter_mode": self.clutter_mode,
            "language": self._language,
            "control_freq": self.control_freq,
            "camera_names": list(self.camera_names),
            "image_size": list(self.image_size),
            "action_spec": self.action_spec.to_json(),
            "ep_meta": json.loads(json.dumps(ep_meta, default=_json_default)),
        }

    def check_success(self) -> bool:
        return bool(self.env._check_success())

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:
            pass


_SCALARS = (bool, int, float, str, type(None), np.bool_, np.integer, np.floating)


def _is_plain(v: Any, depth: int = 0) -> bool:
    """Numbers, strings, numpy arrays and small containers of those."""
    if isinstance(v, _SCALARS):
        return True
    if isinstance(v, np.ndarray):
        return v.dtype != object
    if depth < 3 and isinstance(v, (list, tuple)):
        return len(v) <= 1000 and all(_is_plain(x, depth + 1) for x in v)
    if depth < 3 and isinstance(v, dict):
        return len(v) <= 1000 and all(isinstance(k, _SCALARS) and _is_plain(x, depth + 1) for k, x in v.items())
    return False


def _plain_attrs(obj: Any) -> dict[str, Any]:
    return {k: copy.deepcopy(v) for k, v in vars(obj).items() if _is_plain(v)}


def _set_attrs(obj: Any, attrs: dict[str, Any]) -> None:
    for k, v in attrs.items():
        setattr(obj, k, copy.deepcopy(v))


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)
