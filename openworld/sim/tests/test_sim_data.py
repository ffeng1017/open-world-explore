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


# ===========================================================================
# DexJoCo-era shared layer: RoboCasa bit-identity against a7054d6, dexterous
# hands, crash handling. Everything below runs without a simulator.
# ===========================================================================

import gzip  # noqa: E402
import os  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import textwrap  # noqa: E402
import time  # noqa: E402
from argparse import Namespace  # noqa: E402
from collections.abc import Mapping  # noqa: E402

_REPO = Path(__file__).resolve().parents[3]
_FIXTURES = Path(__file__).with_name("fixtures")


def _load_file(name: str, path: Path):
    """Import a file as a fresh module (fixtures of a7054d6, scripts/)."""
    import openworld.exploration.base as exploration_base

    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    saved = exploration_base._REGISTRY
    exploration_base._REGISTRY = {}  # the old explorers module registers 'random' / 'replay' again
    sys.modules[name] = mod  # dataclasses look their module up while the file executes
    try:
        spec.loader.exec_module(mod)
    finally:
        exploration_base._REGISTRY = saved
        sys.modules.pop(name, None)
    return mod


def _collector():
    return _load_file("collect_sim_data_new", _REPO / "scripts" / "collect_sim_data.py")


# ---------------------------------------------------------------------------
# fake RoboCasa-style env whose orientation responds to the actions
# ---------------------------------------------------------------------------

_ROBOCASA_LAYOUTS = {
    "pandaomron": {"right": (0, 6), "right_gripper": (6, 7), "base": (7, 10), "torso": (10, 11), "base_mode": (11, 12)},
    "panda": {"right": (0, 6), "right_gripper": (6, 7)},
}


class _FakeRoboCasaEnv(SimEnv):
    control_freq = 20.0
    camera_names = ("cam",)

    def __init__(self, layout="pandaomron"):
        lay = _ROBOCASA_LAYOUTS[layout]
        dim = max(b for _, b in lay.values())
        self._spec = ActionSpec(dim, -np.ones(dim), np.ones(dim), lay)

    @property
    def action_spec(self):
        return self._spec

    def _obs(self):
        g = 0.02 + 0.01 * np.tanh(self.g)
        return {"images": {"cam": np.zeros((8, 8, 3), np.uint8)},
                "state": {"eef_pos": self.p.astype(np.float32), "eef_quat": self.q.as_quat().astype(np.float32),
                          "gripper_qpos": np.array([g, -g], np.float32)},
                "language": "open the drawer"}

    def reset(self, seed=None):
        self.p, self.q, self.g = np.array([0.5, 0.0, 0.8]), R.from_quat(ROT_REF_QUAT_XYZW), 0.0
        return self._obs()

    def step(self, action):
        a = np.asarray(action)
        self.p = self.p + 0.02 * a[:3]
        self.q = R.from_rotvec(0.05 * a[3:6]) * self.q
        self.g += 0.1 * a[6]
        return self._obs(), 0.0, False, {"success": False}

    def get_sim_state(self):
        return np.concatenate([self.p, self.q.as_quat()])

    def set_sim_state(self, state):
        return self._obs()

    def episode_metadata(self):
        return {}


_HEAD_OPTIONS = [
    {},
    {"noise": "uniform"},
    {"move_base": True, "scale": 0.6},
    {"action_repeat": 3, "gripper_switch_prob": 0.2},
    {"pos_gain": 0.0, "rot_gain": 0.0},
    {"ou_theta": 0.3, "ou_sigma": 0.5, "pos_gain": 10.0, "rot_gain": 4.0},
]


@pytest.mark.parametrize("layout", sorted(_ROBOCASA_LAYOUTS))
@pytest.mark.parametrize("opts", _HEAD_OPTIONS, ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()) or "default")
def test_random_explorer_bit_identical_to_a7054d6(layout, opts):
    head = _load_file("explorers_a7054d6", _FIXTURES / "explorers_a7054d6.py")
    demo = np.zeros((10, 12))
    demo[:, 6] = 1.0
    for seed in (0, 1, 7):
        for ctx in ({"seed": seed}, {"seed": seed, "actions": demo, "start_index": 5}, {}):
            env_new, env_old = _FakeRoboCasaEnv(layout), _FakeRoboCasaEnv(layout)
            new = make_explorer("random", seed=3, **opts)
            old = head.RandomExplorer(seed=3, **opts)
            o_new, o_old = env_new.reset(), env_old.reset()
            new.reset(env_new, o_new, dict(ctx))
            old.reset(env_old, o_old, dict(ctx))
            for t in range(300):
                a_new, a_old = new.act(o_new), old.act(o_old)
                assert a_new.dtype == a_old.dtype and np.array_equal(a_new, a_old), (seed, ctx.keys(), t)
                o_new, o_old = env_new.step(a_new)[0], env_old.step(a_old)[0]
            # same number of random draws, same annotation
            assert new.rng.bit_generator.state == old.rng.bit_generator.state
            assert new.episode_info() == old.episode_info()


def test_writer_bit_identical_to_a7054d6(tmp_path: Path):
    from openworld.datasets import wm_writer as new

    head = _load_file("wm_writer_a7054d6", _FIXTURES / "wm_writer_a7054d6.py")
    cams = ["robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right"]
    info = {"simulator": "robocasa", "task": "OpenDrawer", "camera_names": cams, "image_size": [32, 32],
            "down_sample_from_env": 4, "rotation_repr": "axisangle_rel", "encode_latents": True,
            "latent_size": [64, 64]}
    variants = {"head": (head, {}), "new": (new, {}),
                "new_spec": (new, {"conditioning_spec": SimEnv.conditioning_spec(None), "check_blank_frames": True})}
    for name, (mod, kw) in variants.items():
        root = tmp_path / name / "ds"
        for i, split in enumerate(["train", "train", "val", "train"]):
            T = 20 + 3 * i
            ep_rng = np.random.default_rng(i)
            frames = {c: [ep_rng.integers(0, 255, (32, 32, 3), dtype=np.uint8) for _ in range(T)] for c in cams}
            mod.write_sim_episode(
                dataset_root=root, split=split, episode_id=f"{i:06d}", frames=frames, states=_states(T),
                language="open the drawer", fps=5, encoder=_FakeEncoder(), write_raw=False,
                extra_annotation={"source": "sim_exploration", "explorer_info": {"explorer": "random", "scale": 1.0},
                                  "episode_seed": i, "action_layout": {"right": [0, 6]}},
                traj_arrays={"actions": ep_rng.standard_normal((4 * (T - 1), 12)).astype(np.float32),
                             "sim_states": np.arange(T * 5, dtype=np.float64).reshape(T, 5)},
                ep_meta={"lang": "open the drawer", "layout_id": i}, model_xml="<mujoco model='k'/>", **kw)
        mod.rebuild_sample_lists(root, 6, 5)
        mod.ensure_dataset_info(root, info)
        mod.ensure_dataset_info(root, info)  # append check passes

    def tree(name):
        root = tmp_path / name / "ds"
        return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p.name != ".write.lock")

    assert tree("head") == tree("new") == tree("new_spec")
    for rel in tree("head"):
        a = tmp_path / "head" / "ds" / rel
        for other in ("new", "new_spec"):
            b = tmp_path / other / "ds" / rel
            if rel.endswith(".npz"):
                za, zb = np.load(a), np.load(b)
                assert sorted(za.files) == sorted(zb.files)
                for k in za.files:
                    assert za[k].dtype == zb[k].dtype and np.array_equal(za[k], zb[k]), (rel, k)
            elif rel.endswith(".pt"):
                assert torch.equal(torch.load(a), torch.load(b)), rel
            elif rel.endswith(".gz"):  # gzip headers carry a timestamp
                assert gzip.decompress(a.read_bytes()) == gzip.decompress(b.read_bytes()), rel
            else:  # annotation JSON, sample lists, ep_meta, dataset_info: byte for byte
                assert a.read_bytes() == b.read_bytes(), rel


def test_norm_stats_default_bit_identical(tmp_path: Path, monkeypatch, capsys):
    root = tmp_path / "ds"
    for i in range(3):
        write_sim_episode(dataset_root=root, split="train", episode_id=f"{i:06d}",
                          frames={"c": [np.random.default_rng(t).integers(0, 255, (8, 8, 3), np.uint8)
                                        for t in range(20)]},
                          states=_states(20), language="x", fps=5, write_raw=False)
    rows = []
    for p in sorted((root / "annotation" / "train").glob("*.json")):
        ann = json.loads(p.read_text())
        rows.append(np.concatenate([np.asarray(ann["observation.state.cartesian_position"], np.float32),
                                    np.asarray(ann["observation.state.gripper_position"], np.float32)[:, None]], -1))
    data = np.concatenate(rows)
    want = json.dumps({"state_01": np.quantile(data, 0.01, axis=0).tolist(),
                       "state_99": np.quantile(data, 0.99, axis=0).tolist(), "quantile": 0.01}, indent=2)
    mod = _load_file("norm_stats", _REPO / "scripts" / "compute_libero_norm_stats.py")
    out = tmp_path / "stat.json"
    monkeypatch.setattr(sys, "argv", ["x", "--processed_root", str(tmp_path), "--suite", "ds", "--output", str(out)])
    mod.main()
    assert out.read_text() == want
    # --min_range widens only near-constant dims (the gripper opening, range ~0.002, and constant y / z)
    monkeypatch.setattr(sys, "argv", ["x", "--processed_root", str(tmp_path), "--suite", "ds", "--output", str(out),
                                      "--min_range", "0.01"])
    mod.main()
    st = json.loads(out.read_text())
    ref = json.loads(want)
    narrow = [i for i in range(7) if ref["state_99"][i] - ref["state_01"][i] < 0.01]
    assert 6 in narrow and st["widened_dims"] == narrow and st["min_range"] == 0.01
    for i in range(7):
        if i in narrow:
            assert abs((st["state_99"][i] - st["state_01"][i]) - 0.01) < 1e-6  # float32 data
        else:
            assert st["state_01"][i] == ref["state_01"][i] and st["state_99"][i] == ref["state_99"][i]


def _collector_args(**kw):
    base = dict(num_episodes=None, num_workers=None, seed=None, output_root=None, dataset_name=None,
                horizon=None, no_latents=False)
    base.update(kw)
    return Namespace(**base)


@pytest.mark.parametrize("config", [None, "robocasa_random.yaml", "robocasa_demo_random.yaml", "robocasa_replay.yaml"])
def test_collector_robocasa_config_unchanged(config):
    head = _load_file("collect_sim_data_a7054d6", _FIXTURES / "collect_sim_data_a7054d6.py")
    col = _collector()
    path = str(_REPO / "configs" / "collection" / config) if config else None
    old = head.load_config(path, _collector_args())
    new = col.load_config(path, _collector_args())
    # new keys only; everything a7054d6 resolved is unchanged
    assert new["env"].pop("type") == "robocasa" and new["env"].pop("kwargs") == {}
    assert new["save"].pop("check_blank_frames") is True
    assert new == old
    new["env"]["type"], new["env"]["kwargs"] = "robocasa", {}
    new["env"]["camera_names"] = col.resolve_camera_names(new)
    s = old["save"]
    head_info = {  # what a7054d6's main() wrote to meta/dataset_info.json
        "simulator": old["env"]["simulator"], "task": old["env"]["task"],
        "camera_names": list(old["env"]["camera_names"]), "image_size": list(old["env"]["image_size"]),
        "down_sample_from_env": int(s["down_sample"]), "rotation_repr": s["rotation_repr"],
        "encode_latents": bool(s["encode_latents"]), "latent_size": list(s["latent_size"]) if s["encode_latents"] else None,
    }
    assert col.dataset_info(new) == head_info


def test_collector_dexjoco_config(tmp_path: Path):
    col = _collector()
    path = _REPO / "configs" / "collection" / "dexjoco_random.yaml"
    cfg = col.load_config(str(path), _collector_args())
    e, s = cfg["env"], cfg["save"]
    assert e["type"] == e["simulator"] == "dexjoco" and e["task"] == "water_plant"
    assert e["horizon"] == 500 and e["split"] is None and e["clutter_mode"] is None
    assert s["down_sample"] == 10 and s["output_root"] == "data/dexjoco_wm"
    assert s["dataset_name"] == "dexjoco_water_plant_random"
    assert cfg["collection"]["num_episodes"] == 40 and cfg["collection"]["num_workers"] == 4
    assert e["kwargs"]["action_mode"] == "delta" and e["kwargs"]["regime"] == "rand_obj"
    assert col._tuplify({"leash": [0.05, 0.3]})["leash"] == (0.05, 0.3)
    e["camera_names"] = col.resolve_camera_names(cfg)
    assert e["camera_names"] == ["front", "wrist"]
    info = col.dataset_info(cfg)
    assert info["simulator"] == info["env_type"] == "dexjoco" and info["env_kwargs"]["regime"] == "rand_obj"
    # backend defaults resolved (the YAML leaves pos_scale / workspace null and leash unset) + explorer options,
    # so an append after a backend default or explorer change is refused
    from openworld.sim import dexjoco_env as dj

    res = info["env_resolved"]
    assert res["pos_scale"] == dj.DEFAULT_POS_SCALE and res["leash"] == list(dj.DEFAULT_LEASH)
    assert res["contact_leash"] == list(dj.DEFAULT_CONTACT_LEASH) and res["backend_version"] == dj.BACKEND_VERSION
    assert res["workspace"] == [list(v) for v in dj.TASK_WORKSPACES["water_plant"]]
    assert res["camera_names"] == ["front", "wrist"] and res["image_size"] == [256, 256]
    assert info["explorer"]["name"] == "random" and info["explorer"]["kwargs"]["pos_anchor_period"] == 100
    json.dumps(info)
    # explorer options in the YAML are valid
    make_explorer(cfg["explorer"]["name"], **cfg["explorer"]["kwargs"])
    raw = yaml_load(path)
    for bad, match in [({"start": {"mode": "demo_random"}}, "supports start.mode reset"),
                       ({"env": {"split": "target"}}, "env.split is not used"),
                       ({"env": {"simulator": "robocasa"}}, "disagree"),
                       ({"env": {"type": "isaac"}}, "unknown env.type")]:
        cfg_bad = _deep_update(raw, bad)
        p = tmp_path / "bad.yaml"
        p.write_text(json.dumps(cfg_bad))
        with pytest.raises(ValueError, match=match):
            col.load_config(str(p), _collector_args())
    # defaults by type: horizon 500, cameras by task
    p = tmp_path / "min.yaml"
    p.write_text(json.dumps({"env": {"type": "dexjoco", "task": "click_mouse"}}))
    cfg = col.load_config(str(p), _collector_args())
    assert cfg["env"]["horizon"] == 500 and cfg["save"]["down_sample"] == 10
    assert col.resolve_camera_names(cfg) in (["ego_right", "wrist"],)


def yaml_load(path):
    import yaml

    return yaml.safe_load(Path(path).read_text())


def _deep_update(base: dict, over: dict) -> dict:
    out = json.loads(json.dumps(base))
    for k, v in over.items():
        out[k] = _deep_update(out.get(k) or {}, v) if isinstance(v, dict) else v
    return out


# ---------------------------------------------------------------------------
# fake DexJoCo env following the shared contract (22-D delta spec with kinds,
# hand_qpos state, lazy images, conditioning_spec, hand_synergies)
# ---------------------------------------------------------------------------

_HAND_LO = np.array([-0.47, -0.196, -0.174, -0.227] * 3 + [0.263, -0.105, -0.189, -0.162])
_HAND_HI = np.array([0.47, 1.61, 1.709, 1.618] * 3 + [1.396, 1.163, 1.644, 1.719])
_HOME = np.array([-0.443, 0.0, 1.517])


def _to_units(rad):
    return 2.0 * (np.asarray(rad) - _HAND_LO) / (_HAND_HI - _HAND_LO) - 1.0


def _to_rad(units):
    return _HAND_LO + (np.asarray(units) + 1.0) / 2.0 * (_HAND_HI - _HAND_LO)


class _LazyImages(Mapping):
    def __init__(self, env, step):
        self._env, self._step, self._cache = env, step, {}

    def __getitem__(self, cam):
        if self._env._steps != self._step:
            raise RuntimeError("stale images: the env has stepped since this observation")
        if cam not in self._env.camera_names:
            raise KeyError(cam)
        if cam not in self._cache:
            self._cache[cam] = self._env._render(cam)
        return self._cache[cam]

    def __iter__(self):
        return iter(self._env.camera_names)

    def __len__(self):
        return len(self._env.camera_names)


class _FakeDexEnv(SimEnv):
    control_freq = 50.0

    def __init__(self, task="water_plant", camera_names=None, image_size=(32, 32), seed=None, *, blank_at=None,
                 done_at=None, synergies=True, native=False, freeze_joint=None, fail_at=None, **extra):
        self.task = task
        self.camera_names = tuple(camera_names or ("front", "wrist"))
        self.image_size = tuple(image_size)
        self.blank_at, self.done_at, self.fail_at = blank_at, done_at, fail_at
        self._syn, self.freeze_joint = synergies, freeze_joint
        if native:
            self._spec = ActionSpec(23, np.full(23, -np.inf), np.full(23, np.inf),
                                    {"right": (0, 7), "right_hand": (7, 23)},
                                    kinds={"right": "abs_pose", "right_hand": "other"})
        else:
            self._spec = ActionSpec(22, -np.ones(22), np.ones(22), {"right": (0, 6), "right_hand": (6, 22)},
                                    kinds={"right": "arm_delta", "right_hand": "hand"})
        self._steps = 0

    @property
    def action_spec(self):
        return self._spec

    def _obs(self):
        return {"images": _LazyImages(self, self._steps),
                "state": {"eef_pos": self.p.astype(np.float32), "eef_quat": self.q.as_quat().astype(np.float32),
                          "hand_qpos": self.hand_q.astype(np.float32), "target_pos": self.tp.astype(np.float32),
                          "target_quat": self.q.as_quat().astype(np.float32),
                          "hand_target": self.hand_t.astype(np.float32)},
                "language": "water the plant"}

    def _render(self, cam):
        h, w = self.image_size
        if self.blank_at is not None and self._steps >= self.blank_at:
            return np.zeros((h, w, 3), np.uint8)
        base = np.add.outer(np.arange(h), np.arange(w)).astype(np.float64)
        v = (base * 3 + 40 * self.p[2] + 10 * self.hand_q.sum() + (0 if cam == self.camera_names[0] else 100)) % 255
        return np.repeat(v[:, :, None], 3, axis=2).astype(np.uint8)

    def reset(self, seed=None):
        rng = np.random.default_rng(seed)
        self.p = _HOME + rng.uniform(-0.01, 0.01, 3)
        self.tp = self.p.copy()
        self.q = R.from_quat(ROT_REF_QUAT_XYZW)
        self.hand_t = _to_rad(np.full(16, -0.6))
        self.hand_q = self.hand_t.copy()
        if self.freeze_joint is not None:
            self.hand_q[self.freeze_joint] = 0.1
        self._steps = 0
        return self._obs()

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        if self.fail_at is not None and self._steps >= self.fail_at:
            raise ValueError("a real bug in the backend")
        self.tp = self.tp + 0.01 * a[:3]
        self.p = self.p + 0.5 * (self.tp - self.p)
        self.q = R.from_rotvec(0.05 * a[3:6]) * self.q
        self.hand_t = _to_rad(a[6:22])
        self.hand_q = self.hand_q + 0.3 * (self.hand_t - self.hand_q)
        if self.freeze_joint is not None:
            self.hand_q[self.freeze_joint] = 0.1
        self._steps += 1
        done = self.done_at is not None and self._steps >= self.done_at
        q = self.q.as_quat()
        info = {"success": False, "failure": bool(done), "failure_reason": "trigger" if done else None,
                "native_action": np.concatenate([self.tp, [q[3], q[0], q[1], q[2]], self.hand_t]),
                "hand_object_contacts": int(self.p[2] < 1.45), "hand_static_contacts": int(self.p[2] < 1.40),
                "hand_limit_excess": float(max(0.0, (self.hand_q - _HAND_HI).max(), (_HAND_LO - self.hand_q).max()))}
        return self._obs(), 0.0, bool(done), info

    def neutral_action(self):
        a = self._spec.zeros()
        a[6:22] = _to_units(self.hand_t)
        return a

    def conditioning_spec(self):
        return {"frame": "world", "arms": [{"name": "right", "pos": "eef_pos", "quat": "eef_quat",
                                            "gripper": "hand_qpos", "gripper_repr": "hand_joints"}]}

    def hand_synergies(self):
        if not self._syn:
            return {}
        basis = np.zeros((3, 16))
        for f in range(3):
            basis[0, 4 * f + 1: 4 * f + 4] = 1.4   # closure: flex j1-j3 of ff / mf / rf
            basis[1, 4 * f] = (1, 0, -1)[f] * 0.6  # spread
        basis[0, 14:16] = 1.2                       # thumb flexion closes too
        basis[2, 12:14] = 0.9                       # thumb opposition
        return {"right_hand": {"names": ["closure", "spread", "thumb"], "basis": basis,
                               "open": _to_units(_to_rad(np.full(16, -0.6)))}}

    def get_sim_state(self):
        return np.concatenate([self.p, self.q.as_quat(), self.hand_q])

    def set_sim_state(self, state):
        return self._obs()

    def episode_metadata(self):
        return {"simulator": "fake_dexjoco", "task": self.task}


def _hand_rollout(env, seed=0, steps=200, **opts):
    ex = make_explorer("random", **opts)
    obs = env.reset(seed=seed)
    ex.reset(env, obs, {"seed": seed})
    acts = []
    for _ in range(steps):
        a = ex.act(obs)
        obs = env.step(a)[0]
        acts.append(a)
    return np.array(acts), ex


def test_random_explorer_hand_synergies():
    env = _FakeDexEnv()
    a1, ex = _hand_rollout(env, seed=1, steps=500, hand_switch_prob=0.05)
    a2, _ = _hand_rollout(env, seed=1, steps=500, hand_switch_prob=0.05)
    a3, _ = _hand_rollout(env, seed=2, steps=500, hand_switch_prob=0.05)
    np.testing.assert_array_equal(a1, a2)
    assert not np.array_equal(a1, a3)
    assert a1.shape == (500, 22) and np.abs(a1).max() <= 1.0
    info = ex.episode_info()
    assert info["hand_modes_used"] == ["synergy"] and info["hand_closure_toggles"][0] >= 10
    # the commanded hand moves along the closure synergy in both directions (open and closed phases)
    syn = env.hand_synergies()["right_hand"]
    coef = np.linalg.lstsq(syn["basis"].T, (a1[:, 6:] - syn["open"]).T, rcond=None)[0].T
    closed = coef[:, 0] > np.mean(ex.hand_closure_levels)
    assert 0.1 < closed.mean() < 0.9
    assert a1[:, 6:].std(0).min() > 0.02  # every joint moves (residual noise)


def test_random_explorer_hand_starts_from_env_target_and_modes():
    env = _FakeDexEnv()
    obs = env.reset(seed=0)
    neutral = env.neutral_action()[6:]
    # no noise: the hand stays exactly at the env's current target
    a, _ = _hand_rollout(env, steps=20, ou_theta=0.0, synergy_sigma=0.0, residual_sigma=0.0, hand_switch_prob=0.0)
    np.testing.assert_allclose(a[:, 6:], np.repeat(neutral[None], 20, 0), atol=1e-9)
    a, ex = _hand_rollout(env, steps=50, hand_mode="hold")
    assert np.all(a[:, 6:] == neutral) and ex.episode_info()["hand_modes_used"] == ["hold"]
    # no synergies from the backend: independent per-joint OU around the start
    a, ex = _hand_rollout(_FakeDexEnv(synergies=False), steps=300)
    assert ex.episode_info()["hand_modes_used"] == ["joint"]
    c = np.corrcoef(a[:, 6:].T)
    assert np.abs(c[np.triu_indices(16, 1)]).mean() < 0.3 and a[:, 6:].std(0).min() > 0.05
    assert obs["state"]["hand_qpos"].shape == (16,)


def test_random_explorer_refuses_specs_without_arm_delta():
    env = _FakeDexEnv(native=True)
    obs = env.reset(seed=0)
    with pytest.raises(ValueError, match="arm_delta"):
        make_explorer("random").reset(env, obs, {"seed": 0})
    for bad in ({"hand_mode": "grasp"}, {"hand_switch_prob": 2.0}, {"synergy_sigma": -1},
                {"pos_anchor_box": [[0, 0], [1, 1]]}, {"pos_anchor_box": [[1, 0, 0], [0, 0, 0]]},
                {"hand_closure_levels": (0.5, 0.2)}):
        with pytest.raises(ValueError):
            make_explorer("random", **bad)


def test_random_explorer_anchor_box_moves_the_pull_target():
    env = _FakeDexEnv()
    box = [[0.0, 0.0, -0.3], [0.0, 0.0, -0.3]]
    _, ex = _hand_rollout(env, steps=300, scale=0.0, pos_anchor_box=box, rot_gain=0.0, hand_mode="hold")
    assert abs(env.p[2] - (_HOME[2] - 0.3)) < 0.02
    assert ex.episode_info()["pos_anchor_box"] == box


# ---------------------------------------------------------------------------
# hand data: writer -> loader -> checker
# ---------------------------------------------------------------------------


def _write_hand_dataset(root: Path, n_eps=4, T_steps=60, d=5, **env_kw):
    env = _FakeDexEnv(**env_kw)
    for i in range(n_eps):
        obs = env.reset(seed=i)
        ex = make_explorer("random", hand_switch_prob=0.05)
        frames = {c: [obs["images"][c]] for c in env.camera_names}
        ex.reset(env, obs, {"seed": i})
        states = [obs["state"]]
        for t in range(T_steps):
            obs = env.step(ex.act(obs))[0]
            if (t + 1) % d == 0:
                for c in env.camera_names:
                    frames[c].append(obs["images"][c])
                states.append(obs["state"])
        write_sim_episode(dataset_root=root, split="val" if i == n_eps - 1 else "train", episode_id=f"{i:06d}",
                          frames=frames, states=states, language="water the plant", fps=10, encoder=_FakeEncoder(),
                          write_raw=False, conditioning_spec=env.conditioning_spec(), check_blank_frames=True)
    rebuild_sample_lists(root, 6, 5)


def _pooled_stat(root: Path, out: Path, min_range=0.0):
    rows = []
    for p in sorted(root.glob("annotation/*/*.json")):
        ann = json.loads(p.read_text())
        rows.append(np.concatenate([np.asarray(ann["observation.state.cartesian_position"], np.float32),
                                    np.asarray(ann["observation.state.gripper_position"], np.float32)], -1))
    data = np.concatenate(rows)
    lo, hi = np.quantile(data, 0.01, 0), np.quantile(data, 0.99, 0)
    narrow = (hi - lo) < min_range
    lo, hi = np.where(narrow, (lo + hi - min_range) / 2, lo), np.where(narrow, (lo + hi + min_range) / 2, hi)
    out.write_text(json.dumps({"state_01": lo.tolist(), "state_99": hi.tolist()}))


def _hand_args(tmp_path, **kw):
    from openworld.training.world_model.config import LiberoWMArgs

    base = dict(dataset_root_path=str(tmp_path), dataset_meta_info_path=str(tmp_path), dataset_names="dex",
                dataset_cfgs="dex", prob=(1.0,), num_cams=2, camera_names=("front", "wrist"), height=64, width=64,
                action_dim=22, down_sample=1)
    base.update(kw)
    return LiberoWMArgs(**base)


def test_hand_writer_loader_roundtrip(tmp_path: Path):
    from openworld.training.world_model.dataset import LiberoLatentDataset

    root = tmp_path / "dex"
    _write_hand_dataset(root)
    ann = json.loads((root / "annotation" / "train" / "000000.json").read_text())
    assert ann["conditioning_layout"] == [["right_pos", 3], ["right_rot", 3], ["right_hand", 16]]
    assert ann["gripper_repr"] == "hand_joints" and ann["cartesian_frame"] == "world"
    assert ann["conditioning_dim"] == 22 and "gripper_scalar" not in ann
    grip = np.asarray(ann["observation.state.gripper_position"], np.float32)
    assert grip.shape == (13, 16)
    np.testing.assert_array_equal(grip, np.asarray(ann["observation.state.raw_hand_qpos"], np.float32))
    cart = np.asarray(ann["observation.state.cartesian_position"], np.float32)
    np.testing.assert_array_equal(cart[:, :3], np.asarray(ann["observation.state.raw_eef_pos"], np.float32))
    assert np.abs(cart[:, 3:]).max() < 1.5  # axisangle_rel: no 2pi flips around the 180-deg-x home pose
    _pooled_stat(root, tmp_path / "stat.json")

    ds = LiberoLatentDataset(_hand_args(tmp_path), mode="train")
    item = ds[0]
    assert item["latent"].shape == (11, 4, 16, 8) and item["action"].shape == (11, 22)
    assert item["text"] == "water the plant" and float(item["action"].abs().max()) <= 1.0
    # the loader's hand block is the normalised measured joints (frames sampled with skip, so compare sets)
    st = json.loads((tmp_path / "stat.json").read_text())
    lo, hi = np.asarray(st["state_01"], np.float32), np.asarray(st["state_99"], np.float32)
    full = np.clip(2 * (np.concatenate([cart, grip], -1) - lo) / (hi - lo + 1e-8) - 1, -1, 1)
    ep0 = [i for i, s in enumerate(ds.samples_all[0]) if s["episode_id"] == "000000"][0]
    a = ds[ep0]["action"].numpy()
    assert all(np.abs(full - row).max(1).min() < 1e-5 for row in a)

    # dims that disagree fail at construction with a clear message
    with pytest.raises(ValueError, match="22 dims .* action_dim=7"):
        LiberoLatentDataset(_hand_args(tmp_path, action_dim=7), mode="train")
    (tmp_path / "stat.json").write_text(json.dumps({"state_01": [-1.0] * 7, "state_99": [1.0] * 7}))
    with pytest.raises(ValueError, match="stat.json has 7"):
        LiberoLatentDataset(_hand_args(tmp_path), mode="train")


def test_check_wm_dataset_hand_data(tmp_path: Path):
    chk = _load_file("check_wm_dataset", _REPO / "scripts" / "check_wm_dataset.py")
    root = tmp_path / "dex"
    _write_hand_dataset(root)
    _pooled_stat(root, tmp_path / "stat.json")
    args = _hand_args(tmp_path)
    problems, warnings = [], []
    rep = chk.check_episodes(root, args, problems, warnings, chk._load_stat(args))
    assert problems == [], problems
    assert rep["episodes"] == 4 and rep["rotation_jumps_gt_1rad"] == 0
    assert rep["rotation_jumps_per_arm"]["right"]["jumps_gt_1rad"] == 0
    assert rep["episodes_with_right_hand_motion"] == 4 and "episodes_with_gripper_motion" not in rep
    assert rep["hand"]["dims"] == [6, 22] and len(rep["hand"]["span_p01_p99_rad"]) == 16
    assert rep["shared_settings"]["gripper_repr"] == "hand_joints"
    loader = chk.check_loader(args, problems, 16, warnings, list(range(6, 22)))
    assert problems == [], problems
    assert len(loader["train_action_std_per_dim"]) == 22

    # a config with the 7-D action_dim is a hard problem
    problems = []
    chk.check_episodes(root, _hand_args(tmp_path, action_dim=7), problems, [], chk._load_stat(args))
    assert any("conditioning dim 22 != config action_dim 7" in p for p in problems)

    # a hand joint that never moves: warnings (stat range, no motion, constant in the loader), not failures
    root2 = tmp_path / "frozen" / "dex"
    _write_hand_dataset(root2, freeze_joint=0)
    _pooled_stat(root2, tmp_path / "frozen" / "stat.json", min_range=0.05)
    args2 = _hand_args(tmp_path / "frozen")
    problems, warnings = [], []
    chk.check_episodes(root2, args2, problems, warnings, chk._load_stat(args2))
    chk.check_loader(args2, problems, 16, warnings, list(range(6, 22)))
    assert problems == [], problems
    assert any("barely move" in w and "[6]" in w for w in warnings)
    assert any("constant hand dims [6]" in w for w in warnings)


def test_blank_frame_guard(tmp_path: Path):
    from openworld.datasets.wm_writer import BlankFrameError, assert_frames_not_blank

    good = [np.random.default_rng(0).integers(0, 255, (8, 8, 3), np.uint8) for _ in range(3)]
    assert_frames_not_blank({"c": good})
    with pytest.raises(BlankFrameError, match="1/4 frames"):
        assert_frames_not_blank({"c": good + [np.full((8, 8, 3), 7, np.uint8)]})
    with pytest.raises(BlankFrameError):
        write_sim_episode(dataset_root=tmp_path, split="train", episode_id="000000",
                          frames={"c": [np.zeros((8, 8, 3), np.uint8)] * 20}, states=_states(20), language="x",
                          fps=5, write_raw=False, check_blank_frames=True)
    assert not (tmp_path / "annotation").exists()  # nothing written


# ---------------------------------------------------------------------------
# collector with the fake hand env (no simulator, no GPU)
# ---------------------------------------------------------------------------


def _dex_cfg(col, tmp_path, **save):
    cfg = col.load_config(str(_REPO / "configs" / "collection" / "dexjoco_random.yaml"),
                          _collector_args(output_root=str(tmp_path), horizon=60))
    cfg["save"].update(encode_latents=False, write_raw=False, **save)
    cfg["env"]["camera_names"] = col.resolve_camera_names(cfg)
    return cfg


def test_run_episode_with_hand_env(tmp_path: Path):
    col = _collector()
    cfg = _dex_cfg(col, tmp_path)
    root = tmp_path / cfg["save"]["dataset_name"]
    spec = {"episode_id": "000000", "seed": 5, "split": "train"}
    env = _FakeDexEnv()
    ex = make_explorer("random", **cfg["explorer"]["kwargs"])
    cfg["_git_state"] = {"commit": "abc", "dirty": True, "diff_sha1": "f00", "changed_files": 3}
    r = col.run_episode(env, ex, None, None, spec, cfg, root)
    assert r["env_steps"] == 60 and r["wm_frames"] == 7 and 0.0 <= r["contact_step_frac"] <= 1.0
    assert r["hand_limit_excess_steps"] == 0 and r["hand_limit_excess_max"] == 0.0
    z = np.load(root / "extras" / "000000" / "traj.npz")
    assert z["hand_object_contacts"].shape == (60,) and z["native_actions"].shape == (60, 23)
    assert z["actions"].shape == (60, 22) and z["state_hand_qpos"].shape == (61, 16) and z["failure"].shape == (60,)
    assert z["hand_static_contacts"].shape == (60,) and z["hand_limit_excess"].dtype == np.float32
    # the explorer's float64 actions, unrounded (DexJoCo replays them exactly; float32 rounding diverges)
    assert z["actions"].dtype == np.float64
    np.testing.assert_array_equal(z["wm_frame_env_steps"], np.arange(0, 61, 10))
    ann = json.loads((root / "annotation" / "train" / "000000.json").read_text())
    assert ann["fps"] == 5 and ann["simulator"] == "dexjoco" and ann["conditioning_dim"] == 22
    assert ann["action_kinds"] == {"right": "arm_delta", "right_hand": "hand"}
    assert ann["env_kwargs"]["regime"] == "rand_obj" and "hand_object_contact_step_frac" in ann
    assert ann["explorer_info"]["hand_modes_used"] == ["synergy"] and ann["camera_names"] == ["front", "wrist"]
    assert "env_done_step" not in ann and ann["hand_limit_excess_steps"] == 0 and "hand_static_contact_steps" in ann
    assert ann["git_dirty"] is True and ann["git_diff_sha1"] == "f00"
    cfg.pop("_git_state")

    # an explorer that changes the env state in observe() (e.g. a probe it undoes in the next act): the
    # collector has already read the lazily rendered frames of that step
    class ProbeInObserve(type(ex)):
        def observe(self, obs, action, next_obs, reward, done, info):
            self.env._steps += 1000

        def act(self, obs):
            if self.env._steps >= 1000:
                self.env._steps -= 1000
            return super().act(obs)

    probe = ProbeInObserve(**cfg["explorer"]["kwargs"])
    r = col.run_episode(_FakeDexEnv(), probe, None, None, {"episode_id": "000003", "seed": 8, "split": "train"},
                        cfg, root)
    assert r["wm_frames"] == 7

    # done ends the episode (DexJoCo terminations with continue_after_failure=False)
    spec2 = {"episode_id": "000001", "seed": 6, "split": "train"}
    r = col.run_episode(_FakeDexEnv(done_at=25), ex, None, None, spec2, cfg, root)
    assert r["env_steps"] == 25 and r["done_env_step"] == 25 and r["failure_env_step"] == 25
    ann = json.loads((root / "annotation" / "train" / "000001.json").read_text())
    assert ann["env_done_step"] == 25 and ann["failure_reason"] == "trigger"

    # a blank render aborts the episode before anything is written
    spec3 = {"episode_id": "000002", "seed": 7, "split": "train"}
    with pytest.raises(BlankFrameErrorType()):
        col.run_episode(_FakeDexEnv(blank_at=20), ex, None, None, spec3, cfg, root)
    assert not (root / "annotation" / "train" / "000002.json").exists()


def test_run_episode_robocasa_traj_unchanged(tmp_path: Path):
    """RoboCasa episodes keep float32 actions and get none of the hand / git keys (existing datasets match)."""
    col = _collector()
    cfg = col.load_config(None, _collector_args(output_root=str(tmp_path), horizon=12, no_latents=True))
    cfg["save"].update(write_raw=False, check_blank_frames=False, save_model_xml=False)
    cfg["_git_state"] = {"commit": "abc", "dirty": True, "diff_sha1": "f00", "changed_files": 1}
    root = tmp_path / cfg["save"]["dataset_name"]
    ex = make_explorer("random")
    r = col.run_episode(_FakeRoboCasaEnv("panda"), ex, None, None, {"episode_id": "000000", "seed": 1, "split": "train"},
                        cfg, root)
    assert r["env_steps"] == 12 and "hand_limit_excess_steps" not in r
    z = np.load(root / "extras" / "000000" / "traj.npz")
    assert z["actions"].dtype == np.float32
    assert sorted(z.files) == ["actions", "rewards", "sim_states", "state_eef_pos", "state_eef_quat",
                               "state_gripper_qpos", "success", "wm_frame_env_steps"]
    ann = json.loads((root / "annotation" / "train" / "000000.json").read_text())
    assert not {"git_dirty", "git_diff_sha1", "hand_limit_excess_steps", "env_kwargs", "action_kinds"} & set(ann)


def BlankFrameErrorType():
    from openworld.datasets.wm_writer import BlankFrameError

    return BlankFrameError


def test_worker_retries_renderer_failures_once(tmp_path: Path, monkeypatch):
    col = _collector()
    cfg = _dex_cfg(col, tmp_path)
    specs = [{"index": i, "episode_id": f"{i:06d}", "seed": i, "split": "train"} for i in range(2)]
    builds = []

    def fake_build(kind):
        def build(cfg_, demos):
            builds.append(kind[min(len(builds), len(kind) - 1)])
            return _FakeDexEnv(**builds[-1])
        return build

    # first env renders black frames, the rebuilt one is fine
    monkeypatch.setattr(col, "_build_env", fake_build([{"blank_at": 20}, {}]))
    res = col._worker((0, specs, cfg))
    assert [("error" in r) for r in res] == [False, False] and res[0]["attempts"] == 2 and "attempts" not in res[1]
    assert len(builds) == 2
    # always black: one retry, then the episode fails (and the next one still runs)
    builds.clear()
    monkeypatch.setattr(col, "_build_env", fake_build([{"blank_at": 20}]))
    res = col._worker((0, [dict(specs[0], episode_id="000010")], cfg))
    assert "BlankFrameError" in res[0]["error"] and res[0]["attempts"] == 2 and len(builds) == 2
    # a real bug is not retried
    builds.clear()
    monkeypatch.setattr(col, "_build_env", fake_build([{"fail_at": 3}]))
    res = col._worker((0, [dict(specs[0], episode_id="000011")], cfg))
    assert "a real bug" in res[0]["error"] and "attempts" not in res[0] and len(builds) == 1


def test_worker_retries_renderer_failures_while_building(tmp_path: Path, monkeypatch):
    col = _collector()
    cfg = _dex_cfg(col, tmp_path)
    monkeypatch.setattr(col, "ENV_BUILD_RETRY_S", 0.0)
    specs = [{"index": i, "episode_id": f"{i:06d}", "seed": i, "split": "train"} for i in range(4)]
    egl = RuntimeError("Failed to make the EGL context current (eglMakeCurrent: EGL_BAD_ACCESS)")
    plan, builds = [], []

    def build(cfg_, demos):
        kind = plan.pop(0) if plan else {}
        builds.append(kind)
        if kind == "egl":
            raise egl
        if kind == "bug":
            raise ValueError("bad config")
        return _FakeDexEnv(**kind)

    monkeypatch.setattr(col, "_build_env", build)
    # EGL error when the worker starts: built again, every episode runs
    plan[:] = ["egl"]
    res = col._worker((0, specs[:2], cfg))
    assert all("error" not in r for r in res) and len(builds) == 2
    # a blank render, then the rebuild hits an EGL error once: the next build try works, nothing is lost
    builds.clear()
    plan[:] = [{"blank_at": 20}, "egl", {}]
    res = col._worker((0, specs, cfg))
    assert all("error" not in r for r in res) and res[0]["attempts"] == 2 and len(builds) == 3
    # rebuilds failing for good: that episode fails, the next episode tries to build again
    builds.clear()
    plan[:] = [{"blank_at": 20}] + ["egl"] * col.ENV_BUILD_TRIES + [{}]
    res = col._worker((0, specs[:2], cfg))
    assert "env build failed" in res[0]["error"] and "error" not in res[1]
    assert len(builds) == 2 + col.ENV_BUILD_TRIES
    # a build error that is not a renderer failure is not retried
    builds.clear()
    plan[:] = ["bug"]
    res = col._worker((0, specs[:2], cfg))
    assert all("worker setup" in r["error"] for r in res) and len(builds) == 1


def test_collect_reruns_episodes_of_a_dead_worker(tmp_path: Path, monkeypatch):
    from openworld.utils.parallel import WorkerDied

    col = _collector()
    cfg = _dex_cfg(col, tmp_path)
    specs = [{"index": i, "episode_id": f"{i:06d}", "seed": i, "split": "train"} for i in range(6)]
    calls = []

    def fake_run_chunks(fn, payloads, n, in_process=None):
        assert in_process is False  # always spawned workers, also for retry rounds with one episode
        calls.append([[(sp["episode_id"], sp.get("attempt", 1)) for sp in p[1]] for p in payloads])
        out = []
        for p in payloads:
            chunk = p[1]
            die = [sp for sp in chunk if sp["episode_id"] in crash_on and sp.get("attempt", 1) <= crash_on[sp["episode_id"]]]
            if die:
                k = chunk.index(die[0])
                done = [{"episode_id": sp["episode_id"], "env_steps": 1, "success": False} for sp in chunk[:k]]
                out.append((p, None, WorkerDied("died (signal SIGABRT)", -6, done)))
            else:
                out.append((p, [{"episode_id": sp["episode_id"], "env_steps": 1, "success": False} for sp in chunk], None))
        return out

    monkeypatch.setattr(col, "run_chunks", fake_run_chunks)
    crash_on = {"000002": 1}  # dies once on episode 2 (worker 0 runs 0, 2, 4)
    res = col.collect(specs, cfg, 2)
    assert [r["episode_id"] for r in res] == [sp["episode_id"] for sp in specs] and all("error" not in r for r in res)
    assert calls[1] == [[("000002", 2)], [("000004", 1)]]  # crashed one retried, the unstarted one runs first time
    calls.clear()
    crash_on = {"000002": 2}  # dies on both attempts
    res = col.collect(specs, cfg, 2)
    assert "worker died" in res[2]["error"] and res[2]["attempts"] == 2
    assert all("error" not in r for i, r in enumerate(res) if i != 2)


# a picklable stand-in for collect_sim_data._worker, run by the real run_chunks in spawned processes
_WORKER_HELPER = textwrap.dedent("""
    import json, os, signal
    from pathlib import Path
    from openworld.utils.parallel import report_progress

    def worker(payload):
        wid, specs, cfg = payload
        log = Path(cfg["_test"]["log"])
        mode = cfg["_test"]["mode"]
        if mode == "setup_crash":
            with open(log, "a") as f:
                f.write(json.dumps({"spawn": os.getpid()}) + "\\n")
            os.kill(os.getpid(), signal.SIGKILL)
        out = []
        for sp in specs:
            with open(log, "a") as f:
                f.write(json.dumps({"ep": sp["episode_id"], "attempt": sp.get("attempt", 1), "pid": os.getpid()}) + "\\n")
            if sp["episode_id"] in cfg["_test"].get("crash_first", []) and sp.get("attempt", 1) == 1:
                os.kill(os.getpid(), signal.SIGKILL)  # e.g. SIGABRT in mjr_readPixels
            r = {"episode_id": sp["episode_id"], "env_steps": 1, "success": False}
            out.append(r)
            report_progress(r)
        if mode == "close_raises":
            raise RuntimeError("explorer.close failed")
        return out
""")


def _helper_worker(tmp_path, monkeypatch):
    (tmp_path / "collect_worker_helper.py").write_text(_WORKER_HELPER)
    monkeypatch.syspath_prepend(str(tmp_path))
    import collect_worker_helper

    return collect_worker_helper.worker


def _runs(log: Path):
    return [json.loads(x) for x in log.read_text().splitlines()]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="spawned workers + SIGKILL")
def test_collect_with_real_run_chunks(tmp_path: Path, monkeypatch):
    col = _collector()
    monkeypatch.setattr(col, "_worker", _helper_worker(tmp_path, monkeypatch))
    cfg = col.load_config(None, _collector_args(output_root=str(tmp_path)))  # RoboCasa type
    specs = [{"index": i, "episode_id": f"{i:06d}", "seed": i, "split": "train"} for i in range(4)]

    # the last episode of a chunk crashes its worker: the retry round has one episode and runs in a child
    log = tmp_path / "a.jsonl"
    cfg["_test"] = {"log": str(log), "mode": "ok", "crash_first": ["000003"]}
    res = col.collect(specs, cfg, 2)
    assert all("error" not in r for r in res)
    runs = [r for r in _runs(log) if r["ep"] == "000003"]
    assert [r["attempt"] for r in runs] == [1, 2] and all(r["pid"] != os.getpid() for r in runs)
    # one worker: still a child process (a7054d6 ran it in the collector itself)
    log = tmp_path / "b.jsonl"
    cfg["_test"] = {"log": str(log), "mode": "ok"}
    res = col.collect(specs, cfg, 1)
    assert all("error" not in r for r in res) and {r["pid"] for r in _runs(log)} != {os.getpid()}

    # an error after the episode loop (explorer.close): each episode runs once, results kept, error recorded
    log = tmp_path / "c.jsonl"
    cfg["_test"] = {"log": str(log), "mode": "close_raises"}
    errors = []
    res = col.collect(specs, cfg, 1, errors)
    assert all("error" not in r for r in res) and len(_runs(log)) == 4
    assert len(errors) == 1 and "explorer.close failed" in errors[0]["error"]

    # every worker dies before finishing anything (setup crash): give up after 2 rounds, not ~2N/n rounds
    log = tmp_path / "d.jsonl"
    cfg["_test"] = {"log": str(log), "mode": "setup_crash"}
    many = [{"index": i, "episode_id": f"{i:06d}", "seed": i, "split": "train"} for i in range(8)]
    res = col.collect(many, cfg, 2)
    assert all("error" in r for r in res) and len(_runs(log)) == 2 * col.MAX_EMPTY_CRASH_ROUNDS
    assert sum("setup crash" in r["error"] for r in res) >= 6


def test_run_chunks_in_process_attaches_progress():
    from openworld.utils.parallel import report_progress, run_chunks

    def chunk(p):
        for i in range(p):
            report_progress(i)
        raise RuntimeError("after the loop")

    ((_, res, err),) = run_chunks(chunk, [3], 1, in_process=True)
    assert res is None and isinstance(err, RuntimeError) and err.progress == [0, 1, 2]
    ((_, res, err),) = run_chunks(lambda p: p * 2, [4], 1, in_process=True)
    assert res == 8 and err is None
    report_progress("outside a chunk")  # a no-op


# ---------------------------------------------------------------------------
# training: shape-tolerant checkpoint / optimizer loading
# ---------------------------------------------------------------------------


def _train_wm():
    try:
        from openworld.training.world_model import train_wm
    except Exception as exc:  # accelerate / diffusers missing in this venv
        pytest.skip(f"train_wm not importable: {exc}")
    return train_wm


class _TinyWM(torch.nn.Module):
    def __init__(self, action_dim):
        super().__init__()
        self.action_encoder = torch.nn.Module()
        self.action_encoder.action_encode = torch.nn.Sequential(
            torch.nn.Linear(action_dim, 8), torch.nn.SiLU(), torch.nn.Linear(8, 8))
        self.unet = torch.nn.Linear(4, 4)


def test_load_pretrained_tolerates_action_dim(capsys):
    tw = _train_wm()
    torch.manual_seed(0)
    src = _TinyWM(7)
    sd = src.state_dict()
    dst = _TinyWM(22)
    init0 = dst.action_encoder.action_encode[0].weight.detach().clone()
    info = tw.load_pretrained(dst, sd)
    assert tw.ACTION_IN_KEY in info["skipped_shape_mismatch"] and "WARNING" in capsys.readouterr().out
    assert torch.equal(dst.action_encoder.action_encode[0].weight, init0)  # fresh init kept
    assert torch.equal(dst.action_encoder.action_encode[0].bias, src.action_encoder.action_encode[0].bias)
    assert torch.equal(dst.action_encoder.action_encode[2].weight, src.action_encoder.action_encode[2].weight)
    assert torch.equal(dst.unet.weight, src.unet.weight)
    # copy the pose columns, zero the new hand columns
    dst2 = _TinyWM(22)
    tw.load_pretrained(dst2, sd, action_map=tuple(range(6)) + (-1,) * 16)
    w = dst2.action_encoder.action_encode[0].weight
    assert torch.equal(w[:, :6], src.action_encoder.action_encode[0].weight[:, :6]) and torch.all(w[:, 6:] == 0)
    with pytest.raises(ValueError):
        tw.load_pretrained(_TinyWM(22), sd, action_map=(0,) * 5)
    with pytest.raises(ValueError):
        tw.load_pretrained(_TinyWM(7), sd, action_map=tuple(range(7)))
    # same shapes: plain load
    same = _TinyWM(7)
    assert tw.load_pretrained(same, sd)["skipped_shape_mismatch"] == {}
    assert all(torch.equal(v, same.state_dict()[k]) for k, v in sd.items())
    # optimizer state of the 7-D model does not fit the 22-D one: only the action input layer -> fresh state
    opt7 = torch.optim.AdamW(src.parameters())
    src.action_encoder.action_encode(torch.zeros(2, 7)).sum().backward()
    src.unet(torch.zeros(1, 4)).sum().backward()
    opt7.step()
    m22 = _TinyWM(22)
    names22 = [n for n, _ in m22.named_parameters()]
    why = tw.optimizer_state_mismatch(torch.optim.AdamW(m22.parameters()), opt7.state_dict(), names22)
    assert why is not None and "(8, 22)" in why and tw.ACTION_IN_KEY in why
    assert tw.optimizer_state_mismatch(torch.optim.AdamW(_TinyWM(7).parameters()), opt7.state_dict()) is None
    with pytest.raises(ValueError, match="does not fit"):  # without names nothing can be told apart
        tw.optimizer_state_mismatch(torch.optim.AdamW(m22.parameters()), opt7.state_dict())


class _WideWM(_TinyWM):
    def __init__(self, action_dim, unet_in=4, hidden=8):
        super().__init__(action_dim)
        self.action_encoder.action_encode = torch.nn.Sequential(
            torch.nn.Linear(action_dim, hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, 8))
        self.unet = torch.nn.Linear(unet_in, 4)


def test_load_pretrained_refuses_other_mismatches():
    """Only the action input width may differ; a checkpoint of another architecture raises (it used to load
    silently with partly fresh weights)."""
    tw = _train_wm()
    sd = _WideWM(7).state_dict()
    with pytest.raises(ValueError, match="unet.weight"):
        tw.load_pretrained(_WideWM(7, unet_in=6), sd)
    with pytest.raises(ValueError, match=tw.ACTION_IN_KEY.replace(".", r"\.")):  # hidden size differs: not action_dim
        tw.load_pretrained(_WideWM(7, hidden=16), sd)
    # an explicit opt-in keeps the fresh init for the listed prefixes
    dst = _WideWM(22, unet_in=6)
    info = tw.load_pretrained(dst, sd, allow_mismatch=("unet.",))
    assert set(info["skipped_shape_mismatch"]) == {"unet.weight", tw.ACTION_IN_KEY}
    # optimizer: a state of another architecture raises instead of being dropped silently
    src = _WideWM(7)
    opt = torch.optim.AdamW(src.parameters())
    src.action_encoder.action_encode(torch.zeros(2, 7)).sum().backward()
    src.unet(torch.zeros(1, 4)).sum().backward()
    opt.step()
    other = _WideWM(7, unet_in=6)
    with pytest.raises(ValueError, match="unet.weight"):
        tw.optimizer_state_mismatch(torch.optim.AdamW(other.parameters()), opt.state_dict(),
                                    [n for n, _ in other.named_parameters()])
    with pytest.raises(ValueError, match="parameters in the saved state"):
        tw.optimizer_state_mismatch(torch.optim.AdamW(list(other.parameters())[:-1]), opt.state_dict())


def test_checkpoint_disk_check():
    tw = _train_wm()
    from types import SimpleNamespace

    model = _TinyWM(22)
    per_ckpt = sum(t.numel() * t.element_size() for t in model.state_dict().values()) \
        + sum(8 * p.numel() for p in model.parameters())
    args = SimpleNamespace(max_train_steps=100, checkpointing_steps=10, output_dir="/nonexistent/x/y",
                           checkpoint_disk_check=True)
    assert tw.checkpoint_disk_need(model, args) == 10 * per_ckpt
    with pytest.raises(RuntimeError, match="--output_dir"):
        tw.check_checkpoint_disk(model, args, free_bytes=10 * per_ckpt)
    tw.check_checkpoint_disk(model, args, free_bytes=100 * per_ckpt)
    tw.check_checkpoint_disk(model, SimpleNamespace(**{**vars(args), "checkpoint_disk_check": False}), free_bytes=0)
    tw.check_checkpoint_disk(model, SimpleNamespace(**{**vars(args), "checkpointing_steps": 1000}), free_bytes=0)
    tw.check_checkpoint_disk(model, args)  # the real disk of the nearest existing parent ("/")


def test_dexjoco_training_configs():
    for name in ("dexjoco_wm.py", "dexjoco_wm_smoke.py"):
        spec = importlib.util.spec_from_file_location(name[:-3], _REPO / "configs" / "training" / name)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        a = mod.get_args()
        assert a.action_dim == 22 and a.num_cams == 2 and a.camera_names == ("front", "wrist")
        assert (a.height, a.width) == (320, 320) and a.down_sample == 1 and a.ckpt_path is None
        assert a.dataset_root_path == a.dataset_meta_info_path == "data/dexjoco_wm"
        assert a.train_batch_size == 2
        if name == "dexjoco_wm.py":
            assert a.gradient_accumulation_steps == 2
        else:
            assert a.max_train_steps <= 300 and a.checkpointing_steps > a.max_train_steps


# ---------------------------------------------------------------------------
# run_chunks: crash isolation and parent-death cleanup (Linux)
# ---------------------------------------------------------------------------

_CHUNK_HELPER = textwrap.dedent("""
    import os, signal, time
    from openworld.utils.parallel import report_progress

    def chunk(p):
        kind, arg = p
        if kind == "ok":
            return arg * 10
        if kind == "die":
            report_progress("started")
            os.kill(os.getpid(), signal.SIGKILL)
        if kind == "raise":
            raise ValueError("boom")
        if kind == "sleep":
            with open(arg, "w") as f:
                f.write(str(os.getpid()))
            time.sleep(120)
""")


def _alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"
    except FileNotFoundError:
        return False


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="uses /proc")
def test_run_chunks_isolates_crashes(tmp_path: Path, monkeypatch):
    from openworld.utils.parallel import ChunkError, WorkerDied, run_chunks

    (tmp_path / "chunk_helper.py").write_text(_CHUNK_HELPER)
    monkeypatch.syspath_prepend(str(tmp_path))
    import chunk_helper

    payloads = [("ok", 1), ("die", None), ("raise", None), ("ok", 3)]
    out = {p: (r, e) for p, r, e in run_chunks(chunk_helper.chunk, payloads, 2, in_process=False)}
    assert out[("ok", 1)] == (10, None) and out[("ok", 3)] == (30, None)
    r, e = out[("die", None)]
    assert r is None and isinstance(e, WorkerDied) and e.exitcode == -signal.SIGKILL and e.progress == ["started"]
    r, e = out[("raise", None)]
    assert isinstance(e, ChunkError) and "boom" in str(e)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="uses /proc")
def test_run_chunks_workers_exit_when_parent_dies(tmp_path: Path):
    (tmp_path / "chunk_helper.py").write_text(_CHUNK_HELPER)
    pid_files = [tmp_path / f"w{i}.pid" for i in range(2)]
    script = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(tmp_path)!r})
        from chunk_helper import chunk
        from openworld.utils.parallel import run_chunks
        run_chunks(chunk, [("sleep", {str(pid_files[0])!r}), ("sleep", {str(pid_files[1])!r})], 2)
    """)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(_REPO)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))
    parent = subprocess.Popen([sys.executable, "-c", script], env=env)
    try:
        deadline = time.time() + 60
        while time.time() < deadline and not all(p.exists() and p.read_text() for p in pid_files):
            time.sleep(0.1)
        pids = [int(p.read_text()) for p in pid_files]
        assert all(_alive(p) for p in pids)
        parent.send_signal(signal.SIGKILL)
        parent.wait()
        t0 = time.time()
        while time.time() - t0 < 10 and any(_alive(p) for p in pids):
            time.sleep(0.05)
        gone_after = time.time() - t0
        assert not any(_alive(p) for p in pids), f"workers {pids} still alive 10 s after the parent was killed"
        assert gone_after < 5.0
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait()
        for p in pid_files:  # never leave sleepers behind, even if the test failed
            if p.exists() and p.read_text() and _alive(int(p.read_text())):
                os.kill(int(p.read_text()), signal.SIGKILL)
