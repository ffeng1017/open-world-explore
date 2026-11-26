"""Simulator-agnostic interface used by the exploration / data-collection stack.

Every simulator backend (RoboCasa today, DexJoCo next) implements
:class:`SimEnv`. Exploration algorithms (:mod:`openworld.exploration`) only talk
to this interface, so a new explorer works on every backend and a new backend
works with every explorer.

Conventions shared by all backends
----------------------------------
* ``obs["images"][cam]`` is an upright ``(H, W, 3) uint8`` frame (MuJoCo's
  bottom-up offscreen render is already flipped).
* ``obs["state"]`` is a flat dict of float32 numpy arrays (robot proprioception
  only -- no privileged object state).
* ``obs["language"]`` is the task instruction for the current episode.
* Actions are flat float vectors in the backend's *native* controller layout,
  described by :attr:`SimEnv.action_spec`.
* ``snapshot`` / ``restore`` are the exact branching API ("same state,
  different action"): restoring and replaying the same actions reproduces the
  rollout bit-for-bit. Use them for counterfactual probing inside an explorer.
* ``get_sim_state`` / ``set_sim_state`` read and load the flat physics state
  that datasets store. They do not carry controller / gripper / fixture
  internals, so a rollout from a loaded state is only approximately the
  original one.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ActionSpec:
    """Shape, bounds and named slices of a backend's action vector."""

    dim: int
    low: np.ndarray
    high: np.ndarray
    # name -> (start, end) slice into the flat action vector
    layout: dict[str, tuple[int, int]] = field(default_factory=dict)

    def slice(self, name: str) -> slice:
        start, end = self.layout[name]
        return slice(start, end)

    def zeros(self) -> np.ndarray:
        return np.zeros(self.dim, dtype=np.float64)

    def clip(self, action: np.ndarray) -> np.ndarray:
        return np.clip(action, self.low, self.high)

    def to_json(self) -> dict[str, Any]:
        return {
            "dim": int(self.dim),
            "low": np.asarray(self.low).tolist(),
            "high": np.asarray(self.high).tolist(),
            "layout": {k: [int(a), int(b)] for k, (a, b) in self.layout.items()},
        }


class SimEnv(abc.ABC):
    """Minimal simulator API that explorers and collectors rely on."""

    #: physics/control steps per second of :meth:`step`
    control_freq: float
    #: camera names returned in ``obs["images"]`` (ordered)
    camera_names: tuple[str, ...]

    @property
    @abc.abstractmethod
    def action_spec(self) -> ActionSpec: ...

    @abc.abstractmethod
    def reset(self, seed: int | None = None) -> dict[str, Any]:
        """Start a new episode and return the first observation."""

    @abc.abstractmethod
    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        """Apply one action. Returns ``(obs, reward, done, info)``.

        ``info["success"]`` must be a bool.
        """

    @abc.abstractmethod
    def get_sim_state(self) -> np.ndarray:
        """Flat physics state of the current scene (the format datasets store).

        Restoring it with :meth:`set_sim_state` reproduces positions and
        velocities but not controller internals, so a rollout from it can
        drift slightly from the original. Use :meth:`snapshot` for exact
        branching.
        """

    @abc.abstractmethod
    def set_sim_state(self, state: np.ndarray) -> dict[str, Any]:
        """Restore a state from :meth:`get_sim_state` (same scene) and return its observation."""

    def snapshot(self) -> Any:
        """Opaque, *exact* copy of the simulator + controller state (same scene).

        ``restore(snapshot())`` followed by the same actions reproduces the
        original rollout bit-for-bit. Snapshots are valid until the next
        ``reset`` / scene rebuild. Backends must implement this explicitly; a
        flat-state fallback would silently break exactness.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support exact snapshots")

    def restore(self, snap: Any) -> dict[str, Any]:
        """Restore a :meth:`snapshot` and return the observation current at snapshot time."""
        raise NotImplementedError(f"{type(self).__name__} does not support exact snapshots")

    @abc.abstractmethod
    def episode_metadata(self) -> dict[str, Any]:
        """JSON-serialisable info needed to rebuild the current scene."""

    def neutral_action(self) -> np.ndarray:
        """An action that holds the robot still. Backends override this when zero is not neutral."""
        return self.action_spec.zeros()

    def close(self) -> None:  # pragma: no cover - default no-op
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
