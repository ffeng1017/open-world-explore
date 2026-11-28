"""Baseline explorers.

* ``random``  -- temporally-correlated (Ornstein-Uhlenbeck) or i.i.d. random
  arm motion with an optional pull back toward the start pose, plus random
  gripper toggles and, for dexterous hands, random hand synergies. Simple
  undirected-exploration baseline.
* ``replay``  -- replays a recorded action sequence (a demo), optionally with
  Gaussian noise on chosen action parts. With ``noise_std=0`` it reproduces
  the demo (used to validate the pipeline); with noise it is a
  "perturbed expert" baseline.

Both are action-space agnostic. ``random`` dispatches on the part *kinds* of
``env.action_spec`` (:data:`openworld.sim.base.PART_KINDS`), not on part names:
``arm_delta`` parts get OU noise plus a pull toward the start pose (the state
keys per arm come from ``env.conditioning_spec()``), ``gripper`` parts get
+-1 toggles, ``hand`` parts get synergy noise (``env.hand_synergies()``),
``base`` / ``torso`` / ``mode`` parts follow ``move_base``. RoboCasa part
names (``right``, ``right_gripper``, ``base``, ``torso``, ``base_mode``) map to
those kinds by default.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.spatial.transform import Rotation as R

from openworld.exploration.base import Explorer, register_explorer
from openworld.sim.base import SimEnv

# RoboCasa part names (kept for code that imports them; RandomExplorer uses kinds)
ARM_PARTS = ("right", "left")
GRIPPER_PARTS = ("right_gripper", "left_gripper")
BASE_PARTS = ("base", "torso")

HAND_MODES = ("synergy", "joint", "hold")


def _parts(layout: dict[str, tuple[int, int]], names: Sequence[str]) -> list[slice]:
    return [slice(*layout[n]) for n in names if n in layout]


def _kind_slices(spec, *kinds: str) -> list[slice]:
    """Slices of every part whose kind is in ``kinds``, in layout order."""
    return [spec.slice(n) for n in spec.layout if spec.kind(n) in kinds]


def _arm_state_keys(env, arm_names: Sequence[str]) -> dict[str, tuple[str | None, str | None]]:
    """Part name -> (position key, quaternion key) in ``obs["state"]``, from ``env.conditioning_spec()``."""
    fn = getattr(env, "conditioning_spec", None)
    cond = fn() if callable(fn) else SimEnv.conditioning_spec(env)
    arms = list(cond.get("arms") or [])
    by_name = {a.get("name"): a for a in arms}
    out = {}
    for name in arm_names:
        a = by_name.get(name)
        if a is None and len(arms) == 1 and len(arm_names) == 1:
            a = arms[0]  # one arm on both sides: names need not agree
        out[name] = (a.get("pos"), a.get("quat")) if a is not None else (None, None)
    return out


@dataclass
class _HandState:
    """Per hand part: the target it started from and the noise processes driving it."""

    sl: slice
    mode: str  # synergy | joint | hold
    h0: np.ndarray  # starting target (action units)
    basis: np.ndarray | None = None  # (k, n) synergy directions
    open: np.ndarray | None = None  # (n,) open-hand action
    closure: int = 0  # index of the closure synergy
    mean: np.ndarray | None = None  # (k,) coefficient means (closure snaps between levels)
    c: np.ndarray | None = None  # (k,) OU deviation of the coefficients
    r: np.ndarray | None = None  # (n,) per-joint OU (residual in synergy mode)
    closed: bool = False
    toggles: int = 0


@register_explorer("random")
class RandomExplorer(Explorer):
    """Random arm motion.

    Args:
        noise: ``"ou"`` (smooth, Ornstein-Uhlenbeck) or ``"uniform"`` (i.i.d. per step).
        scale: overall magnitude of the arm action, in action units (actions are in [-1, 1]).
        ou_theta: OU mean-reversion rate per step (arm and hand processes).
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
        pos_anchor_box: ``[[dx, dy, dz]_low, [dx, dy, dz]_high]`` in metres
            (frame of the arm's position key) or None. When set, the position
            pull aims at ``start + offset`` with an offset drawn uniformly from
            the box at reset and every ``pos_anchor_period`` steps, so the arm
            visits several regions per episode (e.g. down to a table) instead
            of hovering around its start. None (default) pulls to the start.
        pos_anchor_period: steps between anchor re-draws.
        hand_mode: dexterous-hand parts (kind ``hand``, values in [-1, 1] per
            actuator): ``"synergy"`` -- OU on the backend's synergy
            coefficients (``env.hand_synergies()``, e.g. closure / spread /
            thumb) plus a small per-joint OU residual, with closure toggles;
            falls back to ``"joint"`` for a hand without synergies.
            ``"joint"`` -- independent per-joint OU around the starting
            target. ``"hold"`` -- keep the starting target. Hands start from
            the env's current hand target (``env.neutral_action()``), or from
            the demo's last action for demo-initialised episodes. Hand noise is
            always OU, whatever ``noise`` says, and is not scaled by ``scale``.
        hand_switch_prob: per-step probability of toggling the closure synergy
            between its open and closed level (``hand_closure_levels``); the
            hand then snaps toward the new shape, like the gripper toggle.
        hand_closure_levels: ``(open, closed)`` means of the closure
            coefficient (``[-1, 1]``; with DexJoCo's basis -1 is a flat hand,
            0 relaxed, +1 a firm curl). The OU noise moves around them.
        synergy_sigma: OU noise std per step of the synergy coefficients
            (stationary std ~ ``synergy_sigma / 0.53`` at ``ou_theta`` 0.15).
        residual_sigma: OU noise std per step of the per-joint residual in
            synergy mode.
        joint_sigma: OU noise std per step of each joint in joint mode.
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
        pos_anchor_box: Sequence[Sequence[float]] | None = None,
        pos_anchor_period: int = 100,
        hand_mode: str = "synergy",
        hand_switch_prob: float = 0.01,
        synergy_sigma: float = 0.2,
        residual_sigma: float = 0.05,
        joint_sigma: float = 0.3,
        hand_closure_levels: Sequence[float] = (-0.5, 0.8),
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if noise not in ("ou", "uniform"):
            raise ValueError(f"noise must be 'ou' or 'uniform', got {noise!r}")
        if hand_mode not in HAND_MODES:
            raise ValueError(f"hand_mode must be one of {HAND_MODES}, got {hand_mode!r}")
        if not 0.0 <= float(hand_switch_prob) <= 1.0:
            raise ValueError(f"hand_switch_prob must be in [0, 1], got {hand_switch_prob!r}")
        for nm, v in (("synergy_sigma", synergy_sigma), ("residual_sigma", residual_sigma), ("joint_sigma", joint_sigma)):
            if float(v) < 0:
                raise ValueError(f"{nm} must be >= 0, got {v!r}")
        levels = tuple(float(v) for v in hand_closure_levels)
        if len(levels) != 2 or not -1.0 <= levels[0] < levels[1] <= 1.0:
            raise ValueError(f"hand_closure_levels must be (open, closed) with -1 <= open < closed <= 1, got {hand_closure_levels!r}")
        if int(pos_anchor_period) < 1:
            raise ValueError(f"pos_anchor_period must be >= 1, got {pos_anchor_period!r}")
        self.noise = noise
        self.scale = float(scale)
        self.ou_theta = float(ou_theta)
        self.ou_sigma = float(ou_sigma)
        self.pos_gain = float(pos_gain)
        self.rot_gain = float(rot_gain)
        self.gripper_switch_prob = float(gripper_switch_prob)
        self.move_base = bool(move_base)
        self.action_repeat = max(1, int(action_repeat))
        self.pos_anchor_box = None
        if pos_anchor_box is not None:
            box = np.asarray(pos_anchor_box, dtype=np.float64)
            if box.shape != (2, 3) or not np.all(box[0] <= box[1]):
                raise ValueError(f"pos_anchor_box must be [[3 lows], [3 highs]] with low <= high, got {pos_anchor_box!r}")
            self.pos_anchor_box = box
        self.pos_anchor_period = int(pos_anchor_period)
        self.hand_mode = hand_mode
        self.hand_switch_prob = float(hand_switch_prob)
        self.synergy_sigma = float(synergy_sigma)
        self.residual_sigma = float(residual_sigma)
        self.joint_sigma = float(joint_sigma)
        self.hand_closure_levels = levels
        self._hands: list[_HandState] = []

    # ------------------------------------------------------------------
    # episode setup
    # ------------------------------------------------------------------

    def reset(self, env, obs, context=None):
        super().reset(env, obs, context)
        spec = env.action_spec
        self._spec = spec
        arm_names = spec.parts_of_kind("arm_delta")
        kinds = {n: spec.kind(n) for n in spec.layout}
        if not arm_names:
            raise ValueError(
                f"the random explorer needs an 'arm_delta' action part (end-effector deltas in [-1, 1]); "
                f"this action spec has part kinds {kinds} (use the backend's delta action mode)"
            )
        if spec.parts_of_kind("abs_pose"):
            raise ValueError(f"the random explorer cannot drive absolute-pose parts; part kinds are {kinds}")
        keys = _arm_state_keys(env, arm_names)
        st = obs["state"]
        # (slice, pos key, quat key, start pos, start quat) per arm
        self._arms = []
        for name in arm_names:
            pk, qk = keys[name]
            self._arms.append((spec.slice(name), pk, qk, st.get(pk) if pk else None, st.get(qk) if qk else None))
        self._grip = _kind_slices(spec, "gripper")
        self._base = _kind_slices(spec, "base", "torso")
        self._modes = _kind_slices(spec, "mode")
        self._ou = np.zeros(spec.dim)
        self._grip_state = -1.0  # start open
        actions, start = self.context.get("actions"), int(self.context.get("start_index", 0))
        if actions is not None and start > 0 and self._grip:
            # continue whatever the demo was commanding (e.g. holding a handle)
            self._grip_state = 1.0 if float(np.asarray(actions)[start - 1][self._grip[0]][0]) > 0 else -1.0
        self._held: np.ndarray | None = None
        self._t = 0
        # Everything below draws random numbers only for specs / options that use it,
        # so a spec without hands and without an anchor box sees the original stream.
        self._anchors: list[np.ndarray | None] = [None] * len(self._arms)
        self._next_anchor_t = 0
        if self.pos_anchor_box is not None:
            self._draw_anchors()
        self._hands = self._init_hands(env, spec, actions, start)

    def _draw_anchors(self) -> None:
        lo, hi = self.pos_anchor_box
        self._anchors = [
            (np.asarray(p0, np.float64) + self.rng.uniform(lo, hi)) if p0 is not None else None
            for (_, _, _, p0, _) in self._arms
        ]
        self._next_anchor_t = self._t + self.pos_anchor_period

    def _init_hands(self, env, spec, actions, start) -> list[_HandState]:
        names = spec.parts_of_kind("hand")
        if not names:
            return []
        fn = getattr(env, "hand_synergies", None)
        synergies = (fn() if callable(fn) else {}) or {}
        neutral = np.asarray(env.neutral_action(), dtype=np.float64)
        hands = []
        for name in names:
            sl = spec.slice(name)
            n = sl.stop - sl.start
            h0 = neutral[sl].copy()
            if actions is not None and start > 0:
                h0 = np.asarray(actions, dtype=np.float64)[start - 1][sl].copy()
            h0 = np.clip(h0, np.asarray(spec.low, np.float64)[sl], np.asarray(spec.high, np.float64)[sl])
            mode = self.hand_mode
            syn = synergies.get(name) if mode == "synergy" else None
            if mode == "synergy" and not syn:
                mode = "joint"  # no synergies for this hand: independent per-joint OU
            h = _HandState(sl=sl, mode=mode, h0=h0, r=np.zeros(n))
            if mode == "synergy":
                basis = np.asarray(syn["basis"], dtype=np.float64)
                opn = np.asarray(syn["open"], dtype=np.float64).reshape(-1)
                if basis.ndim != 2 or basis.shape[1] != n or opn.shape != (n,):
                    raise ValueError(
                        f"hand_synergies()[{name!r}] must have basis (k, {n}) and open ({n},); "
                        f"got {basis.shape} and {opn.shape}"
                    )
                syn_names = list(syn.get("names") or [])
                h.basis, h.open = basis, opn
                h.closure = syn_names.index("closure") if "closure" in syn_names else 0
                # coefficients that best explain the starting target; the residual
                # makes the first command reproduce it, then decays (OU)
                c_fit = np.clip(np.linalg.lstsq(basis.T, h0 - opn, rcond=None)[0], -1.0, 1.0)
                lo_level, hi_level = self.hand_closure_levels
                h.closed = bool(c_fit[h.closure] > 0.5 * (lo_level + hi_level))
                h.mean = np.zeros(basis.shape[0])
                h.mean[h.closure] = hi_level if h.closed else lo_level
                h.c = c_fit - h.mean
                h.r = h0 - (opn + basis.T @ np.clip(h.mean + h.c, -1.0, 1.0))
            hands.append(h)
        return hands

    # ------------------------------------------------------------------
    # acting
    # ------------------------------------------------------------------

    def _noise(self) -> np.ndarray:
        if self.noise == "uniform":
            return self.rng.uniform(-1.0, 1.0, size=self._spec.dim)
        self._ou += -self.ou_theta * self._ou + self.ou_sigma * self.rng.standard_normal(self._spec.dim)
        return self._ou

    def _hand_action(self, h: _HandState) -> np.ndarray:
        if h.mode == "hold":
            return h.h0
        th = self.ou_theta
        if h.mode == "joint":
            h.r += -th * h.r + self.joint_sigma * self.rng.standard_normal(h.r.shape[0])
            return h.h0 + h.r
        if self.rng.random() < self.hand_switch_prob:
            h.closed = not h.closed
            h.toggles += 1
            h.mean[h.closure] = self.hand_closure_levels[1 if h.closed else 0]
        h.c += -th * h.c + self.synergy_sigma * self.rng.standard_normal(h.c.shape[0])
        h.r += -th * h.r + self.residual_sigma * self.rng.standard_normal(h.r.shape[0])
        return h.open + h.basis.T @ np.clip(h.mean + h.c, -1.0, 1.0) + h.r

    def act(self, obs):
        if self._held is not None and self._t % self.action_repeat != 0:
            self._t += 1
            return self._held.copy()
        a = self._spec.zeros()
        n = self.scale * self._noise()
        if self.pos_anchor_box is not None and self._t >= self._next_anchor_t:
            self._draw_anchors()
        for (s, pk, qk, p0, q0), anchor in zip(self._arms, self._anchors):
            a[s] = n[s]
            if p0 is not None and (s.stop - s.start) >= 6:
                st = obs["state"]
                if self.pos_gain > 0:
                    if anchor is None:
                        a[s.start : s.start + 3] -= self.pos_gain * (st[pk] - p0)
                    else:
                        a[s.start : s.start + 3] -= self.pos_gain * (np.asarray(st[pk], np.float64) - anchor)
                if self.rot_gain > 0 and q0 is not None:
                    # rotation (left-multiplied like the OSC / mocap delta) back to the start pose
                    err = (R.from_quat(q0) * R.from_quat(st[qk]).inv()).as_rotvec()
                    a[s.start + 3 : s.start + 6] += self.rot_gain * err
        if self.rng.random() < self.gripper_switch_prob:
            self._grip_state = -self._grip_state
        for s in self._grip:
            a[s] = self._grip_state
        if self.move_base:
            for s in self._base:
                a[s] = n[s]
        for s in self._modes:
            a[s] = 1.0 if self.move_base else -1.0
        for h in self._hands:
            a[h.sl] = self._hand_action(h)
        a = self._spec.clip(a)
        self._held = a
        self._t += 1
        return a.copy()

    def episode_info(self):
        info = {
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
        # only for the settings that were used, so 7-D datasets keep their old annotations
        if self.pos_anchor_box is not None:
            info.update(pos_anchor_box=self.pos_anchor_box.tolist(), pos_anchor_period=self.pos_anchor_period)
        if self._hands:
            info.update(
                hand_mode=self.hand_mode,
                hand_modes_used=[h.mode for h in self._hands],
                hand_switch_prob=self.hand_switch_prob,
                hand_closure_levels=list(self.hand_closure_levels),
                synergy_sigma=self.synergy_sigma,
                residual_sigma=self.residual_sigma,
                joint_sigma=self.joint_sigma,
                hand_closure_toggles=[int(h.toggles) for h in self._hands],
            )
        return info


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
