"""Tests for the simulation data path.

    pytest openworld/sim/tests -q                          # CPU-only parts
    MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 pytest openworld/sim/tests -q   # + RoboCasa tests

The RoboCasa tests are skipped when robocasa (or its assets) is not installed.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation as R

from openworld.datasets.wm_writer import (
    ROT_REF_QUAT_XYZW,
    dataset_lock,
    ensure_dataset_info,
    gripper_opening,
    rebuild_sample_lists,
    rotation_features,
    write_sim_episode,
)
from openworld.exploration import make_explorer
from openworld.sim.base import ActionSpec, SimEnv

# ---------------------------------------------------------------------------
# conversions
# ---------------------------------------------------------------------------


def test_gripper_opening_mirrored_fingers():
    q = np.array([[0.04, -0.04], [0.0, 0.0], [0.02, -0.0199]])
    np.testing.assert_allclose(gripper_opening(q), [0.04, 0.0, 0.01995], atol=1e-6)
    assert abs(q.mean(-1)).max() < 1e-3  # the mean would be ~0 for every row


def test_rotation_features():
    ref = np.array(ROT_REF_QUAT_XYZW)
    np.testing.assert_allclose(rotation_features(ref[None], "axisangle_rel"), np.zeros((1, 3)), atol=1e-6)
    # small rotations around the reference stay small and continuous
    qs = (R.from_quat(ref) * R.from_rotvec(np.linspace([-0.2, 0, 0], [0.2, 0, 0], 21))).as_quat()
    rel = rotation_features(qs, "axisangle_rel")
    assert np.abs(np.diff(rel, axis=0)).max() < 0.05
    raw = rotation_features(qs, "axisangle")
    assert np.abs(np.diff(raw, axis=0)).max() > 1.0  # plain axis-angle wraps at 180 deg
    r6 = rotation_features(qs, "rot6d")
    assert r6.shape == (21, 6)
    np.testing.assert_allclose(r6[:, :3], R.from_quat(qs).as_matrix()[:, :, 0], atol=1e-6)
    np.testing.assert_allclose(r6[:, 3:], R.from_quat(qs).as_matrix()[:, :, 1], atol=1e-6)


# ---------------------------------------------------------------------------
# writer -> trainer loader round trip (no simulator, fake encoder)
# ---------------------------------------------------------------------------


class _FakeEncoder:
    def __init__(self, h=64, w=64):
        self.h, self.w = h, w

    def encode(self, frames):
        # encode the mean intensity so frame/latent pairing can be checked
        m = torch.tensor(np.asarray(frames).reshape(len(frames), -1).mean(1), dtype=torch.float16)
        return m[:, None, None, None].expand(len(frames), 4, self.h // 8, self.w // 8).clone()


def _states(T):
    rng = np.random.default_rng(0)
    out = []
    for t in range(T):
        q = (R.from_quat(ROT_REF_QUAT_XYZW) * R.from_rotvec(rng.normal(0, 0.1, 3))).as_quat()
        out.append({
            "eef_pos": np.array([0.3 + 0.01 * t, 0.0, 0.6], np.float32),
            "eef_quat": q.astype(np.float32),
            "gripper_qpos": np.array([0.02 + 0.001 * (t % 3), -(0.02 + 0.001 * (t % 3))], np.float32),
            "base_pos": np.zeros(3, np.float32),
            "base_quat": np.array([0, 0, 0, 1], np.float32),
        })
    return out


def test_writer_loader_roundtrip(tmp_path: Path):
    from openworld.training.world_model.config import LiberoWMArgs
    from openworld.training.world_model.dataset import LiberoLatentDataset

    cams = ["cam_a", "cam_wrist", "cam_b"]
    root = tmp_path / "ds"
    for i, split in enumerate(["train", "train", "val"]):
        T = 20 + i
        frames = {c: [np.full((32, 32, 3), (t + 10 * k) % 255, np.uint8) for t in range(T)] for k, c in enumerate(cams)}
        write_sim_episode(
            dataset_root=root, split=split, episode_id=f"{i:06d}", frames=frames, states=_states(T),
            language="open the drawer", fps=5, encoder=_FakeEncoder(), write_raw=False,
            traj_arrays={"actions": np.zeros((4 * (T - 1), 12), np.float32)},
        )
    counts = rebuild_sample_lists(root, num_history=6, num_frames=5)
    assert counts["train"] > 0 and counts["val"] > 0
    stat = {"state_01": [-1.0] * 7, "state_99": [1.0] * 7}
    (tmp_path / "stat.json").write_text(json.dumps(stat))

    args = LiberoWMArgs(
        dataset_root_path=str(tmp_path), dataset_meta_info_path=str(tmp_path),
        dataset_names="ds", dataset_cfgs="ds", prob=(1.0,), num_cams=2,
        camera_names=("cam_wrist", "cam_a"), height=64, width=64, action_dim=7, down_sample=1,
    )
    ds = LiberoLatentDataset(args, mode="train")
    item = ds[0]
    assert item["latent"].shape == (11, 4, 2 * 8, 8)
    assert item["action"].shape == (11, 7)
    assert item["text"] == "open the drawer"
    # camera_names order respected: first stacked view is cam_wrist (offset 10 in the fake frames)
    top, bottom = item["latent"][:, 0, 0, 0], item["latent"][:, 0, 8, 0]
    assert torch.all(top - bottom == 10)
    ann = json.loads((root / "annotation" / "train" / "000000.json").read_text())
    assert ann["rotation_repr"] == "axisangle_rel" and len(ann["observation.state.cartesian_position"][0]) == 6
    assert ann["camera_names"] == cams

    # a second dataset with no val samples is skipped for val, but must have train samples
    empty = tmp_path / "ds_noval"
    write_sim_episode(dataset_root=empty, split="train", episode_id="000000",
                      frames={c: [np.zeros((32, 32, 3), np.uint8)] * 20 for c in cams}, states=_states(20),
                      language="x", fps=5, encoder=_FakeEncoder(), write_raw=False)
    rebuild_sample_lists(empty, 6, 5)
    args2 = LiberoWMArgs(
        dataset_root_path=str(tmp_path), dataset_meta_info_path=str(tmp_path),
        dataset_names="ds+ds_noval", dataset_cfgs="ds+ds_noval", prob=(0.5, 0.5), num_cams=2,
        camera_names=("cam_wrist", "cam_a"), height=64, width=64, action_dim=7, down_sample=1,
    )
    val = LiberoLatentDataset(args2, mode="val")
    assert len(val.samples_all) == 1 and val.prob == [1.0]
    with pytest.raises(ValueError):
        LiberoWMArgs(num_cams=3, camera_names=("a", "b"))


def test_dataset_info_and_lock(tmp_path: Path):
    info = {"rotation_repr": "axisangle_rel", "fps": 5}
    ensure_dataset_info(tmp_path, info)
    ensure_dataset_info(tmp_path, info)  # same settings: fine
    with pytest.raises(ValueError):
        ensure_dataset_info(tmp_path, {**info, "rotation_repr": "rot6d"})
    with dataset_lock(tmp_path):
        with pytest.raises(RuntimeError):
            with dataset_lock(tmp_path):
                pass
    with dataset_lock(tmp_path):  # released again
        pass


# ---------------------------------------------------------------------------
# explorers against a fake env
# ---------------------------------------------------------------------------


class _FakeEnv(SimEnv):
    control_freq = 20.0
    camera_names = ("cam",)

    def __init__(self):
        lay = {"right": (0, 6), "right_gripper": (6, 7), "base": (7, 10), "torso": (10, 11), "base_mode": (11, 12)}
        self._spec = ActionSpec(12, -np.ones(12), np.ones(12), lay)
        self.p = np.zeros(3)

    @property
    def action_spec(self):
        return self._spec

    def _obs(self):
        return {"images": {"cam": np.zeros((8, 8, 3), np.uint8)},
                "state": {"eef_pos": self.p.astype(np.float32), "eef_quat": np.array(ROT_REF_QUAT_XYZW, np.float32)},
                "language": ""}

    def reset(self, seed=None):
        self.p = np.zeros(3)
        return self._obs()

    def step(self, action):
        self.p = self.p + 0.01 * np.asarray(action[:3])
        return self._obs(), 0.0, False, {"success": False}

    def get_sim_state(self):
        return self.p.copy()

    def set_sim_state(self, state):
        self.p = np.asarray(state).copy()
        return self._obs()

    def episode_metadata(self):
        return {}


def test_random_explorer_bounds_and_determinism():
    env = _FakeEnv()

    def rollout(seed):
        ex = make_explorer("random", seed=0)
        obs = env.reset()
        ex.reset(env, obs, {"seed": seed})
        acts = []
        for _ in range(50):
            a = ex.act(obs)
            obs = env.step(a)[0]
            acts.append(a)
        return np.array(acts)

    a1, a2, a3 = rollout(1), rollout(1), rollout(2)
    np.testing.assert_array_equal(a1, a2)
    assert not np.array_equal(a1, a3)
    assert np.abs(a1).max() <= 1.0
    assert np.all(a1[:, 7:11] == 0) and np.all(a1[:, 11] == -1)  # base still, arm mode
    assert set(np.unique(a1[:, 6])) <= {-1.0, 1.0}


def test_random_explorer_continues_demo_gripper():
    env = _FakeEnv()
    demo = np.zeros((10, 12))
    demo[:, 6] = 1.0  # demo was closing the gripper
    ex = make_explorer("random", gripper_switch_prob=0.0)
    obs = env.reset()
    ex.reset(env, obs, {"seed": 0, "actions": demo, "start_index": 5})
    assert ex.act(obs)[6] == 1.0
    ex.reset(env, obs, {"seed": 0})
    assert ex.act(obs)[6] == -1.0


def test_replay_explorer_stops():
    env = _FakeEnv()
    acts = np.random.default_rng(0).uniform(-1, 1, (10, 12))
    ex = make_explorer("replay")
    obs = env.reset()
    ex.reset(env, obs, {"actions": acts, "start_index": 4})
    out = []
    while not ex.should_stop():
        out.append(ex.act(obs))
    np.testing.assert_allclose(np.array(out), acts[4:])


def test_unknown_explorer_option_rejected():
    with pytest.raises(TypeError):
        make_explorer("random", not_an_option=1)


# ---------------------------------------------------------------------------
# RoboCasa (needs robocasa + assets + a GL backend)
# ---------------------------------------------------------------------------

_HAS_ROBOCASA = importlib.util.find_spec("robocasa") is not None


@pytest.fixture(scope="module")
def robocasa_env():
    if not _HAS_ROBOCASA:
        pytest.skip("robocasa not installed")
    from openworld.sim.robocasa_env import RoboCasaEnv

    try:
        env = RoboCasaEnv("OpenDrawer", split="target", seed=0, image_size=(64, 64))
        env.reset(seed=0)
    except Exception as exc:  # missing assets / no GL
        pytest.skip(f"RoboCasa env unavailable: {exc}")
    yield env
    env.close()


def test_robocasa_action_spec(robocasa_env):
    spec = robocasa_env.action_spec
    assert spec.dim == 12
    assert spec.layout["right"] == (0, 6) and spec.layout["right_gripper"] == (6, 7)
    assert spec.layout["base_mode"] == (11, 12)


@pytest.mark.parametrize("move_base", [False, True])
def test_robocasa_snapshot_is_exact(robocasa_env, move_base):
    env = robocasa_env
    env.reset(seed=1)
    rng = np.random.default_rng(0)
    n = 40
    acts = env.neutral_action()[None].repeat(n, 0)
    acts[:, :6] = rng.uniform(-1, 1, (n, 6))
    acts[:, 6] = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    if move_base:  # base motion + mode switches: the case that needs the solver warm start restored
        acts[:, 7:10] = rng.uniform(-0.5, 0.5, (n, 3))
        acts[:, 11] = np.where(np.arange(n) % 10 < 5, -1.0, 1.0)
    for a in acts[:5]:
        obs_at_snap = env.step(a)[0]
    snap = env.snapshot()

    def run():
        return [env.step(a)[0] for a in acts[5:]]

    ref = run()
    restored = env.restore(snap)
    for k in obs_at_snap["state"]:
        np.testing.assert_array_equal(restored["state"][k], obs_at_snap["state"][k])
    rep = run()
    for o1, o2 in zip(ref, rep):
        for k in o1["state"]:
            np.testing.assert_array_equal(o1["state"][k], o2["state"][k])
        for cam in o1["images"]:
            np.testing.assert_array_equal(o1["images"][cam], o2["images"][cam])
    # a second branch from the same snapshot is identical too
    env.restore(snap)
    rep2 = run()
    np.testing.assert_array_equal(ref[-1]["state"]["eef_pos"], rep2[-1]["state"]["eef_pos"])


def _opendrawer_demos():
    try:
        from openworld.sim.robocasa_demos import RoboCasaDemoSet, resolve_dataset_path

        return RoboCasaDemoSet(resolve_dataset_path("OpenDrawer", "target", "human"))
    except Exception as exc:
        pytest.skip(f"OpenDrawer target demos not available: {exc}")


def test_robocasa_demo_scene_keeps_recorded_instruction():
    if not _HAS_ROBOCASA:
        pytest.skip("robocasa not installed")
    from openworld.sim.robocasa_env import RoboCasaEnv

    demos = _opendrawer_demos()
    env = RoboCasaEnv("OpenDrawer", image_size=(64, 64), env_meta=demos.env_meta)
    try:
        # first call on a fresh env, with an (empty) action history, as collect_sim_data does
        env.reset_to_scene(demos.model_xml(0), demos.ep_meta(0), demos.sim_states(0)[0],
                           action_history=demos.env_actions(0)[:0])
        for ep in range(4):  # RoboCasa re-samples the drawer side on reset; ~half would mismatch
            obs = env.reset_to_scene(demos.model_xml(ep), demos.ep_meta(ep), demos.sim_states(ep)[0])
            assert obs["language"] == demos.language(ep)
            assert env.episode_metadata()["ep_meta"]["lang"] == demos.ep_meta(ep)["lang"]
        # mid-demo start: gripper integrator rebuilt from the demo's actions, arm goal re-anchored
        acts = demos.env_actions(0)
        t0 = len(acts) // 2
        obs = env.reset_to_scene(demos.model_xml(0), demos.ep_meta(0), demos.sim_states(0)[t0],
                                 action_history=acts[:t0])
        hold = env.neutral_action()
        hold[6] = 1.0 if acts[t0 - 1][6] > 0 else -1.0
        hold[11] = 1.0  # base mode: updates the previous OSC goal, which must be the loaded pose
        p0 = obs["state"]["eef_pos"].copy()
        for _ in range(5):
            obs = env.step(hold)[0]
        assert np.abs(obs["state"]["eef_pos"] - p0).max() < 0.01
    finally:
        env.close()
