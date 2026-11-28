"""Simulator backends for autonomous data collection.

Backends are imported lazily so that importing :mod:`openworld.sim` does not
require every simulator to be installed.
"""

from openworld.sim.base import ActionSpec, SimEnv


SIMULATORS = ("robocasa", "dexjoco")


def make_env(simulator: str, **kwargs) -> SimEnv:
    """Build a simulator backend by name (``"robocasa"`` or ``"dexjoco"``).

    Each backend is imported only when requested: RoboCasa needs the main venv
    (mujoco 3.3.1), DexJoCo its own venv (mujoco 3.4.0, see
    ``scripts/setup_dexjoco_venv.sh``).
    """
    if simulator == "robocasa":
        from openworld.sim.robocasa_env import RoboCasaEnv

        return RoboCasaEnv(**kwargs)
    if simulator == "dexjoco":
        from openworld.sim.dexjoco_env import DexJoCoEnv

        return DexJoCoEnv(**kwargs)
    raise ValueError(f"unknown simulator {simulator!r}; expected one of {SIMULATORS}")


__all__ = ["ActionSpec", "SimEnv", "SIMULATORS", "make_env"]
