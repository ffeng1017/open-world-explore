"""Exploration-policy interface.

An :class:`Explorer` decides which action to send to a :class:`~openworld.sim.base.SimEnv`
at every control step. The data collector (``scripts/collect_sim_data.py``)
owns the loop::

    obs = env.reset(seed)                       # or a demo start state
    explorer.reset(env, obs, context)           # context: seed, horizon, demo actions, ...
    for t in range(horizon):
        action = explorer.act(obs)
        next_obs, reward, done, info = env.step(action)   # info["t"], info["last_step"]
        explorer.observe(obs, action, next_obs, reward, done, info)
        obs = next_obs
        if explorer.should_stop(): break
    meta = explorer.episode_info()              # stamped into the annotation
    explorer.end_episode(summary)               # per-episode learning / logging
    ...
    explorer.close(run_dir)                     # once per worker, e.g. save learned state

Implementing a new exploration algorithm means subclassing :class:`Explorer`
(``act`` is the only required method) and registering it with
:func:`register_explorer`. The collector imports the modules listed under
``explorer.module`` in the collection YAML, so explorers can live outside this
package.

Counterfactual probing (e.g. trying several actions from the same state to
measure their influence) must use ``snap = env.snapshot()`` ...
``env.restore(snap)``, and must restore before returning from ``act`` (or
``observe``) so the recorded trajectory continues from the real state.
``env.get_sim_state()`` / ``env.set_sim_state()`` only load dataset states and
are not exact. ``env.neutral_action()`` is the "do nothing" baseline: it holds
the arm where it is (on DexJoCo it brakes a moving arm) and keeps the hand.

Observation images may be rendered lazily (DexJoCo): ``obs["images"][cam]``
renders while the env is at that observation's state, which includes after
``env.restore`` of a snapshot taken at it; a probe's own observations become
unreadable once it is restored away. The collector reads the frames it records
right after ``env.step``, before ``observe``. To keep observations (a replay
buffer, another process), ``copy.deepcopy`` / ``pickle`` them while they are
current: that turns the images into a plain dict of frames.

Parallel collection runs one explorer instance per worker process. Explorers
that learn across episodes should set ``stateful = True``; the collector then
runs a single worker so every episode sees the same learner.
"""

from __future__ import annotations

import abc
from pathlib import Path
from typing import Any, Callable

import numpy as np

from openworld.sim.base import SimEnv


class Explorer(abc.ABC):
    """Base class for exploration / data-collection policies."""

    #: registry name, filled in by :func:`register_explorer`
    name: str = "explorer"
    #: True if the explorer learns across episodes (forces a single collection worker)
    stateful: bool = False

    def __init__(self, seed: int | None = None, **kwargs: Any) -> None:
        if kwargs:
            raise TypeError(f"{type(self).__name__} got unknown options: {sorted(kwargs)}")
        self.rng = np.random.default_rng(seed)
        self.env: SimEnv | None = None
        self.context: dict[str, Any] = {}

    def reset(self, env: SimEnv, obs: dict[str, Any], context: dict[str, Any] | None = None) -> None:
        """Called once at the start of every episode.

        ``context`` keys set by the collector: ``seed`` (per-episode; the RNG
        is re-seeded from it so an episode does not depend on which worker
        ran it), ``episode_id``, ``horizon`` (max env steps), and for demo
        starts ``actions`` (the demo's env-rate actions), ``start_index`` and
        ``demo_episode``.
        """
        self.env = env
        self.context = dict(context or {})
        if self.context.get("seed") is not None:
            self.rng = np.random.default_rng(int(self.context["seed"]) + 1_000_003)

    @abc.abstractmethod
    def act(self, obs: dict[str, Any]) -> np.ndarray:
        """Return the next action (flat vector matching ``env.action_spec``)."""

    def observe(
        self,
        obs: dict[str, Any],
        action: np.ndarray,
        next_obs: dict[str, Any],
        reward: float,
        done: bool,
        info: dict[str, Any],
    ) -> None:
        """Called after every env step. ``info`` has ``success``, ``t`` (step index) and
        ``last_step`` (True on the final step of the episode, e.g. the horizon). Default: no-op."""

    def should_stop(self) -> bool:
        """Return True to end the episode early. Default: never."""
        return False

    def episode_info(self) -> dict[str, Any]:
        """JSON-serialisable description of how this episode's data was generated."""
        return {"explorer": self.name}

    def end_episode(self, summary: dict[str, Any]) -> None:
        """Called after an episode is written (``summary``: id, split, env steps, success). Default: no-op."""

    def close(self, run_dir: Path | None = None) -> None:
        """Called once when a worker finishes; ``run_dir`` is ``<dataset>/meta`` (e.g. to save state)."""


_REGISTRY: dict[str, type[Explorer]] = {}


def register_explorer(name: str) -> Callable[[type[Explorer]], type[Explorer]]:
    def deco(cls: type[Explorer]) -> type[Explorer]:
        if name in _REGISTRY and _REGISTRY[name] is not cls:
            raise ValueError(f"explorer {name!r} already registered")
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return deco


def make_explorer(name: str, **kwargs: Any) -> Explorer:
    if name not in _REGISTRY:
        raise KeyError(f"unknown explorer {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name](**kwargs)


def get_explorer_class(name: str) -> type[Explorer]:
    if name not in _REGISTRY:
        raise KeyError(f"unknown explorer {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def registered_explorers() -> list[str]:
    return sorted(_REGISTRY)
