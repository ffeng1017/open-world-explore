"""Baseline explorers.

* ``random``  -- temporally-correlated (Ornstein-Uhlenbeck) or i.i.d. random
  arm motion with an optional pull back toward the start pose, plus random
  gripper toggles. Simple undirected-exploration baseline.
* ``replay``  -- replays a recorded action sequence (a demo), optionally with
  Gaussian noise on chosen action parts. With ``noise_std=0`` it reproduces
  the demo (used to validate the pipeline); with noise it is a
  "perturbed expert" baseline.

Both are action-space agnostic: they read slices from ``env.action_spec.layout``
(RoboCasa part names: ``right``, ``right_gripper``, ``base``, ``torso``,
``base_mode``).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.spatial.transform import Rotation as R

from openworld.exploration.base import Explorer, register_explorer

ARM_PARTS = ("right", "left")
GRIPPER_PARTS = ("right_gripper", "left_gripper")
BASE_PARTS = ("base", "torso")


def _parts(layout: dict[str, tuple[int, int]], names: Sequence[str]) -> list[slice]:
    return [slice(*layout[n]) for n in names if n in layout]


@register_explorer("random")
class RandomExplorer(Explorer):
    """Random arm motion.

    Args:
        noise: ``"ou"`` (smooth, Ornstein-Uhlenbeck) or ``"uniform"`` (i.i.d. per step).
        scale: overall magnitude of the arm action, in action units (actions are in [-1, 1]).
        ou_theta: OU mean-reversion rate per step.
        ou_sigma: OU noise std per step.
        pos_gain: pull toward the episode's initial eef position, in action
            units per metre of displacement. The pull balances the OU noise
            (std ~0.66 action units) at roughly ``0.66 / pos_gain`` metres, so
            the default 5 keeps the gripper mostly within ~13 cm of its start;
            raise it for tighter, lower it for wider exploration. 0 disables it.
        rot_gain: same for orientation, in action units per radian (default 2
            -> mostly within ~0.3 rad). Both keep random motion in the
            workspace instead of drifting into joint limits.
        gripper_switch_prob: per-step probability of toggling open/close. The
            gripper starts in the state commanded by the demo's last action
            for demo-initialised episodes (so a grasp is not released on step
            one), open otherwise.
        move_base: if False the base / torso parts are held at zero and
            ``base_mode`` is fixed to arm mode.
        action_repeat: hold each sampled action for this many steps.
    """

    def __init__(
        self,
        noise: str = "ou",
        scale: float = 1.0,
        ou_theta: float = 0.15,
        ou_sigma: float = 0.35,
        pos_gain: float = 5.0,
        rot_gain: float = 2.0,
        gripper_switch_prob: float = 0.03,
        move_base: bool = False,
        action_repeat: int = 1,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if noise not in ("ou", "uniform"):
            raise ValueError(f"noise must be 'ou' or 'uniform', got {noise!r}")
        self.noise = noise
        self.scale = float(scale)
        self.ou_theta = float(ou_theta)
        self.ou_sigma = float(ou_sigma)
        self.pos_gain = float(pos_gain)
        self.rot_gain = float(rot_gain)
        self.gripper_switch_prob = float(gripper_switch_prob)
        self.move_base = bool(move_base)
        self.action_repeat = max(1, int(action_repeat))

    def reset(self, env, obs, context=None):
        super().reset(env, obs, context)
        spec = env.action_spec
        self._spec = spec
        self._arm = _parts(spec.layout, ARM_PARTS)
        self._grip = _parts(spec.layout, GRIPPER_PARTS)
        self._base = _parts(spec.layout, BASE_PARTS)
        self._ou = np.zeros(spec.dim)
        self._grip_state = -1.0  # start open
        actions, start = self.context.get("actions"), int(self.context.get("start_index", 0))
        if actions is not None and start > 0 and self._grip:
            # continue whatever the demo was commanding (e.g. holding a handle)
            self._grip_state = 1.0 if float(np.asarray(actions)[start - 1][self._grip[0]][0]) > 0 else -1.0
        self._held: np.ndarray | None = None
        self._t = 0
        st = obs["state"]
        self._p0 = st.get("eef_pos")
        self._q0 = st.get("eef_quat")

    def _noise(self) -> np.ndarray:
        if self.noise == "uniform":
            return self.rng.uniform(-1.0, 1.0, size=self._spec.dim)
        self._ou += -self.ou_theta * self._ou + self.ou_sigma * self.rng.standard_normal(self._spec.dim)
        return self._ou

    def act(self, obs):
        if self._held is not None and self._t % self.action_repeat != 0:
            self._t += 1
            return self._held.copy()
        a = self._spec.zeros()
        n = self.scale * self._noise()
        for s in self._arm:
            a[s] = n[s]
            if self._p0 is not None and (s.stop - s.start) >= 6:
                st = obs["state"]
                if self.pos_gain > 0:
                    a[s.start : s.start + 3] -= self.pos_gain * (st["eef_pos"] - self._p0)
                if self.rot_gain > 0 and self._q0 is not None:
                    # rotation (base frame, left-multiplied like the OSC delta) back to the start pose
                    err = (R.from_quat(self._q0) * R.from_quat(st["eef_quat"]).inv()).as_rotvec()
                    a[s.start + 3 : s.start + 6] += self.rot_gain * err
        if self.rng.random() < self.gripper_switch_prob:
            self._grip_state = -self._grip_state
        for s in self._grip:
            a[s] = self._grip_state
        if self.move_base:
            for s in self._base:
                a[s] = n[s]
        if "base_mode" in self._spec.layout:
            a[self._spec.slice("base_mode")] = 1.0 if self.move_base else -1.0
        a = self._spec.clip(a)
        self._held = a
        self._t += 1
        return a.copy()

    def episode_info(self):
        return {
            "explorer": self.name,
            "noise": self.noise,
            "scale": self.scale,
            "ou_theta": self.ou_theta,
            "ou_sigma": self.ou_sigma,
            "pos_gain": self.pos_gain,
            "rot_gain": self.rot_gain,
            "gripper_switch_prob": self.gripper_switch_prob,
            "move_base": self.move_base,
            "action_repeat": self.action_repeat,
        }


@register_explorer("replay")
class ReplayExplorer(Explorer):
    """Replay ``context["actions"]`` (env-rate, native layout) from ``context["start_index"]``.

    Args:
        noise_std: std of Gaussian noise added to the parts in ``noise_parts``.
        noise_parts: action parts to perturb (default: the arm).
        clip: clip perturbed actions to the action bounds.
    """

    def __init__(
        self,
        noise_std: float = 0.0,
        noise_parts: Sequence[str] = ("right",),
        clip: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.noise_std = float(noise_std)
        self.noise_parts = tuple(noise_parts)
        self.clip = bool(clip)

    def reset(self, env, obs, context=None):
        super().reset(env, obs, context)
        if "actions" not in self.context:
            raise ValueError("replay explorer needs context['actions'] (start episodes from demos)")
        self._actions = np.asarray(self.context["actions"], dtype=np.float64)
        self._i = int(self.context.get("start_index", 0))
        self._spec = env.action_spec
        self._noisy = _parts(self._spec.layout, self.noise_parts)

    def act(self, obs):
        a = self._actions[min(self._i, len(self._actions) - 1)].copy()
        self._i += 1
        if self.noise_std > 0:
            for s in self._noisy:
                a[s] += self.noise_std * self.rng.standard_normal(s.stop - s.start)
        return self._spec.clip(a) if self.clip else a

    def should_stop(self) -> bool:
        return self._i >= len(self._actions)

    def episode_info(self):
        return {
            "explorer": self.name,
            "noise_std": self.noise_std,
            "noise_parts": list(self.noise_parts),
            "demo_start_index": int(self.context.get("start_index", 0)),
        }
