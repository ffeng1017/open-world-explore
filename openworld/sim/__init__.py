"""Simulator backends for autonomous data collection.

Backends are imported lazily so that importing :mod:`openworld.sim` does not
require every simulator to be installed.
"""

from openworld.sim.base import ActionSpec, SimEnv


def make_env(simulator: str, **kwargs) -> SimEnv:
    """Build a simulator backend by name (``"robocasa"``)."""
    if simulator == "robocasa":
        from openworld.sim.robocasa_env import RoboCasaEnv

        return RoboCasaEnv(**kwargs)
    raise ValueError(f"unknown simulator {simulator!r}")


__all__ = ["ActionSpec", "SimEnv", "make_env"]
