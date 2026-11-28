"""Tests for the DexJoCo backend (skipped unless dexjoco is installed, i.e. in the DexJoCo venv).

    # physics-only tests (CPU)
    /data/yc/venvs/dexjoco/bin/python -m pytest openworld/sim/tests/test_dexjoco_env.py -q
    # + rendering tests: pick one GPU, the EGL device must match it
    CUDA_VISIBLE_DEVICES=3 MUJOCO_EGL_DEVICE_ID=3 MUJOCO_GL=egl /data/yc/venvs/dexjoco/bin/python -m pytest ...
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import pickle
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("dexjoco")

from openworld.sim import make_env  # noqa: E402
from openworld.sim import dexjoco_env as dj  # noqa: E402

# DexJoCo's own code converts 1-element arrays with float()/int() (numpy >= 1.25 warns)
pytestmark = pytest.mark.filterwarnings("ignore:Conversion of an array with ndim > 0:DeprecationWarning")

HAS_GPU_RENDER =os.environ.get("MUJOCO_GL", "egl").lower() == "egl" and bool(os.environ.get("MUJOCO_EGL_DEVICE_ID"))
needs_render = pytest.mark.skipif(not HAS_GPU_RENDER, reason="set CUDA_VISIBLE_DEVICES / MUJOCO_EGL_DEVICE_ID for rendering tests")


@pytest.fixture(scope="module")
def env():
    e = make_env("dexjoco", task="water_plant", camera_names=(), seed=0)
    yield e
    e.close()


def _tip_palm(e):
    m, d = e._m, e._d
    palm = d.xpos[m.body("allegro_palm").id]
    return float(np.mean([np.linalg.norm(d.xpos[m.body(n).id] - palm) for n in ("ff_tip", "mf_tip", "rf_tip")]))


# ---------------------------------------------------------------------------
# spec / registry
# ---------------------------------------------------------------------------


def test_action_spec_and_kinds(env):
    spec = env.action_spec
    assert spec.dim == 22 and spec.layout == {"right": (0, 6), "right_hand": (6, 22)}
    assert spec.kind("right") == "arm_delta" and spec.kind("right_hand") == "hand"
    assert spec.parts_of_kind("hand") == ["right_hand"]
    np.testing.assert_array_equal(spec.low, -np.ones(22))
    np.testing.assert_array_equal(spec.high, np.ones(22))
    assert spec.to_json()["kinds"] == {"right": "arm_delta", "right_hand": "hand"}
    native = make_env("dexjoco", camera_names=(), seed=0, action_mode="native")
    try:
        ns = native.action_spec
        assert ns.dim == 23 and ns.layout == {"right": (0, 7), "right_hand": (7, 23)}
        assert ns.kinds == {"right": "abs_pose", "right_hand": "other"}
        assert np.all(np.isinf(ns.low)) and np.all(np.isinf(ns.high))
        o = native.reset(seed=1)
        o2, _, _, info = native.step(native.neutral_action())
        assert info["native_action"].shape == (23,)
        assert np.linalg.norm(o2["state"]["eef_pos"] - o["state"]["eef_pos"]) < 1e-4
    finally:
        native.close()


def test_registry_and_lazy_import():
    with pytest.raises(NotImplementedError):
        make_env("dexjoco", task="bimanual_hanoi", camera_names=())
    with pytest.raises(ValueError):
        make_env("dexjoco", task="no_such_task", camera_names=())
    with pytest.raises(ValueError):
        make_env("no_such_simulator")
    code = "import sys, openworld.sim; assert not {'dexjoco', 'robosuite', 'robocasa', 'mujoco'} & set(sys.modules), sorted(sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True, env={**os.environ})


def test_egl_device_check(monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.delenv("MUJOCO_EGL_DEVICE_ID", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    with pytest.raises(RuntimeError, match="MUJOCO_EGL_DEVICE_ID is unset"):
        dj.check_egl_device()
    monkeypatch.setenv("MUJOCO_EGL_DEVICE_ID", "0")
    with pytest.raises(RuntimeError, match="not in CUDA_VISIBLE_DEVICES"):
        dj.check_egl_device()
    monkeypatch.setenv("MUJOCO_EGL_DEVICE_ID", "3")
    dj.check_egl_device()
    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    monkeypatch.delenv("MUJOCO_EGL_DEVICE_ID")
    dj.check_egl_device()  # only EGL is checked


# ---------------------------------------------------------------------------
# observations / conditioning
# ---------------------------------------------------------------------------


def test_state_keys_and_conditioning(env):
    o = env.reset(seed=1)
    dims = {"eef_pos": 3, "eef_quat": 4, "hand_qpos": 16, "target_pos": 3, "target_quat": 4, "hand_target": 16}
    assert {k: v.shape[0] for k, v in o["state"].items()} == dims
    assert all(v.dtype == np.float32 for v in o["state"].values())
    assert o["language"] == "Grasp the watering can and apply water to the plant."
    spec = env.conditioning_spec()
    assert spec["frame"] == "world"
    (arm,) = spec["arms"]
    assert arm["gripper_repr"] == "hand_joints"
    # cartesian = pos (3) + rotation (3), gripper = 16 hand joints -> 22-D conditioning
    assert o["state"][arm["pos"]].shape[0] + 3 + o["state"][arm["gripper"]].shape[0] == 22
    q = o["state"]["eef_quat"]
    assert abs(np.linalg.norm(q) - 1) < 1e-5 and q[0] >= 0  # reset picks the (1, 0, 0, 0) hemisphere
    np.testing.assert_allclose(o["state"]["eef_pos"], dj.HOME_TCP, atol=2e-3)
    # sign-continuous over a random walk
    prev = q.astype(np.float64)
    rng = np.random.default_rng(0)
    for _ in range(30):
        o, *_ = env.step(rng.uniform(-1, 1, 22))
        cur = o["state"]["eef_quat"].astype(np.float64)
        assert np.dot(cur, prev) > 0
        prev = cur
    meta = env.episode_metadata()
    json.dumps(meta)
    assert meta["simulator"] == "dexjoco" and meta["seed"] == 1 and meta["dataset_fps_label"] == 30
    assert set(meta["initial_state_privileged"]) == {"spray_ori_pose", "plant_ori_pose", "table_delta_height"}
    assert set(meta["blas_thread_env"]) == set(dj.BLAS_THREAD_VARS)  # exact replay needs the same BLAS threads
    assert meta["contact_leash"] == list(env.contact_leash) and meta["static_bodies"] == ["plant", "table"]


def test_lazy_images_mapping_logic(env):
    """The lazy image mapping without a GPU: a fake renderer stands in for mujoco.Renderer."""
    calls = []

    class FakeRenderer:
        def __init__(self, frames):
            self.frames = list(frames)

        def update_scene(self, data, camera):
            calls.append(camera)

        def render(self):
            return self.frames.pop(0) if len(self.frames) > 1 else self.frames[0]

    ok = np.random.default_rng(0).integers(0, 255, (8, 8, 3), dtype=np.uint8)
    saved = env.camera_names, env._renderer, env._cam_ids
    try:
        env.camera_names, env._cam_ids = ("front", "wrist"), {"front": 0, "wrist": 5}
        env._renderer = FakeRenderer([np.zeros((8, 8, 3), np.uint8), ok])  # one black frame, then a good one
        o0 = env.reset(seed=1)
        assert list(o0["images"]) == ["front", "wrist"] and len(o0["images"]) == 2
        assert not calls  # nothing rendered until read
        f0 = o0["images"]["front"]
        np.testing.assert_array_equal(f0, ok)  # the black frame was re-rendered
        assert calls == [0, 0]
        env.step(env.neutral_action())
        assert o0["images"]["front"] is f0  # frames read before the step stay valid
        with pytest.raises(RuntimeError, match="another state"):
            o0["images"]["wrist"]  # would show a later state
        with pytest.raises(KeyError):
            o0["images"]["ego_left"]
        with pytest.raises(RuntimeError, match="were not read"):
            copy.deepcopy(o0)  # wrist was never rendered for o0's state

        # snapshot/restore keeps an observation readable: probing and restoring returns to its state
        env._renderer = FakeRenderer([ok])
        o1 = env.step(env.neutral_action())[0]
        snap = env.snapshot()
        branch = env.step(env.action_spec.zeros())[0]  # a probe
        env.restore(snap)
        np.testing.assert_array_equal(o1["images"]["front"], ok)  # o1's state again
        with pytest.raises(RuntimeError, match="another state"):
            branch["images"]["front"]  # the probe's state is gone
        env.restore(env.snapshot())  # a no-op restore keeps it valid too
        o1["images"]["wrist"]
        # deepcopy / pickle give plain dicts of frames (no env inside)
        for o in (copy.deepcopy(o1), pickle.loads(pickle.dumps(o1))):
            assert type(o["images"]) is dict and sorted(o["images"]) == ["front", "wrist"]
            np.testing.assert_array_equal(o["images"]["front"], ok)
            np.testing.assert_array_equal(o["state"]["eef_pos"], o1["state"]["eef_pos"])

        env._renderer = FakeRenderer([np.zeros((8, 8, 3), np.uint8)])
        o2 = env.step(env.neutral_action())[0]
        with pytest.raises(dj.RenderError):
            o2["images"]["front"]  # constant frames 3 times -> environmental failure, not silent black data
    finally:
        env.camera_names, env._renderer, env._cam_ids = saved


# ---------------------------------------------------------------------------
# actions
# ---------------------------------------------------------------------------


def test_neutral_action_holds(env):
    o = env.reset(seed=2)
    p0 = o["state"]["eef_pos"].astype(np.float64)
    a = env.neutral_action()
    assert np.all(a[:6] == 0) and np.all(np.abs(a[6:]) <= 1)  # at rest the target is the TCP
    np.testing.assert_allclose(env.action_to_hand(a[6:]), o["state"]["hand_target"], atol=1e-6)
    for _ in range(50):
        o, *_ = env.step(env.neutral_action())
    assert np.linalg.norm(o["state"]["eef_pos"] - p0) < 1e-4


def test_neutral_action_brakes_after_motion(env):
    """After a motion the commanded target leads the TCP by up to the leash; neutral pulls it back
    (a zero delta would let the arm coast on to the old target: measured 0.140 m and 0.32 rad)."""
    def coast(arm_idx, n_move, zero_delta):
        o = env.reset(seed=1)
        a = env.neutral_action()
        a[arm_idx] = -1.0
        for _ in range(n_move):
            o, *_ = env.step(a)
        lead = float(np.linalg.norm(o["state"]["target_pos"] - o["state"]["eef_pos"]))
        p0, q0 = o["state"]["eef_pos"].astype(np.float64), o["state"]["eef_quat"].astype(np.float64)
        for _ in range(80):
            n = env.neutral_action()
            if zero_delta:
                n[:6] = 0.0
            o, *_ = env.step(n)
        q = o["state"]["eef_quat"].astype(np.float64)
        return lead, float(np.linalg.norm(o["state"]["eef_pos"] - p0)), float(2 * np.arccos(min(1.0, abs(q @ q0))))

    lead, moved, _ = coast(1, 30, zero_delta=False)
    assert lead > 0.1 and moved < 0.04  # measured lead 0.143 m, coast 0.027 m
    _, moved_zero, _ = coast(1, 30, zero_delta=True)
    assert moved_zero > 0.1
    _, _, turned = coast(5, 10, zero_delta=False)
    _, _, turned_zero = coast(5, 10, zero_delta=True)
    assert turned < 0.08 and turned_zero > 0.2  # measured 0.040 vs 0.316 rad
    # the hand part is the commanded hand target in both cases
    np.testing.assert_allclose(env.action_to_hand(env.neutral_action()[6:]), env._last_state["hand_target"], atol=1e-6)


def test_delta_motion_leash_and_workspace(env):
    o = env.reset(seed=1)
    a = env.neutral_action()
    a[0] = 1.0
    xs, tx = [float(o["state"]["eef_pos"][0])], [float(o["state"]["target_pos"][0])]
    for _ in range(40):
        o, _, _, info = env.step(a)
        xs.append(float(o["state"]["eef_pos"][0]))
        tx.append(float(o["state"]["target_pos"][0]))
    # the commanded target moves pos_scale per step until the leash engages
    np.testing.assert_allclose(np.diff(tx)[:5], env.pos_scale, atol=1e-6)
    assert np.all(np.diff(xs) > 0)
    assert tx[-1] - xs[-1] <= env.leash[0] + 1e-6
    np.testing.assert_allclose(info["native_action"][:3], o["state"]["target_pos"], atol=1e-6)
    # rotation: +drx / +dry / +drz rotate the target by rot_scale about world +x / +y / +z (left-multiplied).
    # At home the hand points down (local z = -world z), so a local-frame implementation would turn the
    # other way about z and fail here.
    for i in range(3):
        o = env.reset(seed=1)
        a = env.neutral_action()
        a[3 + i] = 1.0
        q0 = o["state"]["target_quat"].astype(np.float64)  # xyzw
        o, *_ = env.step(a)
        q1 = o["state"]["target_quat"].astype(np.float64)
        w0, w1 = np.r_[q0[3], q0[:3]], np.r_[q1[3], q1[:3]]
        rel = dj._quat_mul_wxyz(w1, dj._quat_conj_wxyz(w0))  # R1 R0^T: the rotation in the world frame
        rv = dj._quat_wxyz_to_rotvec(rel)
        np.testing.assert_allclose(rv, env.rot_scale * np.eye(3)[i], atol=1e-6)
    # workspace box clamps the target
    o = env.reset(seed=1)
    a = env.neutral_action()
    a[0], a[2] = 1.0, -1.0
    for _ in range(150):
        o, *_ = env.step(a)
    assert float(o["state"]["target_pos"][0]) <= env.workspace[1][0] + 1e-6
    assert float(o["state"]["target_pos"][2]) >= env.workspace[0][2] - 1e-6


def test_hand_mapping(env):
    lo, hi = env._hand_lo, env._hand_hi
    np.testing.assert_allclose(env.action_to_hand(-np.ones(16)), lo)
    np.testing.assert_allclose(env.action_to_hand(np.ones(16)), hi)
    np.testing.assert_allclose(env.hand_to_action(env.action_to_hand(np.linspace(-1, 1, 16))), np.linspace(-1, 1, 16), atol=1e-12)


def test_hand_synergies_direction(env):
    syn = env.hand_synergies()["right_hand"]
    assert syn["names"] == ["closure", "spread", "thumb"]
    assert syn["basis"].shape == (3, 16) and syn["open"].shape == (16,)
    for c in ([1, 1, 1], [-1, -1, -1], [1, -1, 1], [-1, 1, -1]):
        u = syn["open"] + syn["basis"].T @ np.asarray(c, float)
        assert np.all(np.abs(u) <= 1 + 1e-9)  # joint limits respected without clipping

    def settle(c):
        env.reset(seed=1)
        a = np.zeros(22)
        a[6:] = syn["open"] + syn["basis"].T @ np.asarray(c, float)
        for _ in range(30):
            env.step(a)
        m, d = env._m, env._d
        ff_rf = float(np.linalg.norm(d.xpos[m.body("ff_tip").id] - d.xpos[m.body("rf_tip").id]))
        return _tip_palm(env), ff_rf

    closed, _ = settle([1, 0, 0])
    opened, _ = settle([-1, 0, 0])
    assert closed < opened - 0.02  # measured 0.083 vs 0.115 m
    _, apart = settle([0, 1, 0])
    _, together = settle([0, -1, 0])
    assert apart > together + 0.03  # measured 0.135 vs 0.067 m


# ---------------------------------------------------------------------------
# state handling
# ---------------------------------------------------------------------------


def test_snapshot_restore_bit_exact(env):
    env.reset(seed=3)
    rng = np.random.default_rng(0)
    for _ in range(20):
        env.step(rng.uniform(-1, 1, 22))
    snap = env.snapshot()
    snap_state = {k: v.copy() for k, v in env._last_state.items()}
    acts = rng.uniform(-1, 1, (15, 22))

    def roll():
        out = []
        for a in acts:
            o, r, d, info = env.step(a)
            out.append((env._d.qpos.copy(), env._d.qvel.copy(), env.get_sim_state(), o["state"], r, d,
                        info["success"], info["hand_object_contacts"], info["native_action"]))
        return out

    a1 = roll()
    o = env.restore(snap)
    for k in snap_state:
        np.testing.assert_array_equal(o["state"][k], snap_state[k])
    a2 = roll()
    for x, y in zip(a1, a2):
        for i in (0, 1, 2, 8):
            np.testing.assert_array_equal(x[i], y[i])
        for k in x[3]:
            np.testing.assert_array_equal(x[3][k], y[3][k])
        assert x[4:8] == y[4:8]


def test_set_sim_state_roundtrip(env):
    env.reset(seed=3)
    rng = np.random.default_rng(1)
    for _ in range(5):
        env.step(rng.uniform(-1, 1, 22))
    s = env.get_sim_state()
    q, mp = env._d.qpos.copy(), env._d.mocap_pos.copy()
    eef = env._last_state["eef_pos"].copy()
    for _ in range(5):
        env.step(rng.uniform(-1, 1, 22))
    o = env.set_sim_state(s)
    np.testing.assert_array_equal(env._d.qpos, q)
    np.testing.assert_array_equal(env._d.mocap_pos, mp)
    # the flange sensor is recomputed by mj_forward at the loaded (post-integration) state
    assert np.abs(o["state"]["eef_pos"] - eef).max() < 1e-3


def test_set_sim_state_resets_episode_bookkeeping(env):
    env.reset(seed=2)
    s0 = env.get_sim_state()
    rng = np.random.default_rng(3)
    for _ in range(30):
        env.step(rng.uniform(-1, 1, 22))
    s30 = env.get_sim_state()
    env.raw._trigger_pulled, env.raw._success_counter = True, 7  # stale task flags of a later state
    env.set_sim_state(s0)
    assert env.raw.env_step == 0 and env._episode_t == 0
    assert env.raw._trigger_pulled is False and env.raw._success_counter == 0
    env.set_sim_state(s30, env_step=30)
    assert env.raw.env_step == 30 and env._episode_t == 30
    env.step(env.neutral_action())
    assert env.raw.env_step == 31


def test_set_sim_state_recomputes_hammer_nail_depth():
    e = make_env("dexjoco", task="hammer_nail", camera_names=(), seed=0,
                 workspace=((-0.6, -0.6, 1.0), (0.1, 0.4, 1.6)))
    try:
        e.reset(seed=1)
        e.raw.set_nail_depth(0.012)  # DexJoCo's own setter: moves the nail mocap down and records the depth
        s = e.get_sim_state()
        e.raw.set_nail_depth(0.0)
        assert e.raw._nail_depth == 0.0
        e.set_sim_state(s)
        assert abs(e.raw._nail_depth - 0.012) < 1e-9
    finally:
        e.close()


def _roll(e, acts):
    out = []
    for a in acts:
        o, r, d, info = e.step(a)
        out.append((e._d.qpos.copy(), e._d.qvel.copy(), e.get_sim_state(), o["state"], r, d, info["success"],
                    info["hand_object_contacts"], info["hand_static_contacts"], info["native_action"]))
    return out


def _assert_same_rollout(a1, a2):
    for x, y in zip(a1, a2):
        for i in (0, 1, 2, 9):
            np.testing.assert_array_equal(x[i], y[i])
        for k in x[3]:
            np.testing.assert_array_equal(x[3][k], y[3][k])
        assert x[4:9] == y[4:9]


@pytest.mark.parametrize("task,regime", [(t, "rand_obj") for t in dj.SINGLE_ARM_TASKS]
                         + [("water_plant", "rand_full"), ("pick_bucket", "rand_full")])
def test_every_task_snapshot_metadata_and_reset_pose(task, regime):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # generic workspace of the non-water_plant tasks
        e = make_env("dexjoco", task=task, camera_names=(), seed=0, regime=regime, randomize_dynamics=True)
    try:
        o = e.reset(seed=4)
        # the commanded orientation starts at the TCP's (DexJoCo's own reset does this for water_plant only)
        np.testing.assert_array_equal(o["state"]["target_quat"], o["state"]["eef_quat"])
        np.testing.assert_array_equal(o["state"]["target_pos"], o["state"]["eef_pos"])
        q0, p0 = o["state"]["eef_quat"].astype(np.float64), o["state"]["eef_pos"].astype(np.float64)
        for _ in range(60):
            o, *_ = e.step(e.neutral_action())
        q = o["state"]["eef_quat"].astype(np.float64)
        assert 2 * np.arccos(min(1.0, abs(q @ q0))) < 1e-4 and np.linalg.norm(o["state"]["eef_pos"] - p0) < 1e-4
        # privileged initial state split per key (hammer_nail, click_mouse and pinch_tongs mis-declare gripper_pose)
        meta = e.episode_metadata()
        json.dumps(meta)
        assert set(meta["initial_state_privileged"]) == set(e.proprio_keys) - {"tcp_pose", "gripper_pose"}
        assert "table_delta_height" in meta["initial_state_privileged"]
        # snapshot: exact within the episode and across a reset (scene, dynamics and visuals included)
        rng = np.random.default_rng(0)
        for _ in range(15):
            e.step(rng.uniform(-1, 1, 22))
        snap = e.snapshot()
        acts = rng.uniform(-1, 1, (20, 22))
        r1 = _roll(e, acts)
        e.restore(snap)
        _assert_same_rollout(r1, _roll(e, acts))
        e.reset(seed=9)
        e.step(rng.uniform(-1, 1, 22))
        e.restore(snap)
        _assert_same_rollout(r1, _roll(e, acts))
    finally:
        e.close()


def test_dynamics_randomisation_is_a_function_of_the_seed():
    """pick_bucket scales the CURRENT bucket frictionloss at reset; the backend restores the baseline first."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # generic workspace
        e = make_env("dexjoco", task="pick_bucket", camera_names=(), seed=0, randomize_dynamics=True)
    try:
        e.reset(seed=7)
        first = {f: getattr(e._m, f).copy() for f in dj.DYNAMICS_FIELDS}
        for s in (1, 2, 3):
            e.reset(seed=s)
        e.reset(seed=7)
        for f in dj.DYNAMICS_FIELDS:
            np.testing.assert_array_equal(getattr(e._m, f), first[f])
    finally:
        e.close()


def test_contact_leash_and_static_contacts():
    """Pushing the hand onto the table: the target stays within contact_leash beyond the TCP along the contact
    normals (the 0.15 m leash alone lets it sink 0.15 m in), static contacts are reported, and snapshot/restore
    stays exact in contact (the contact normals are part of the snapshot)."""
    lo, hi = dj.TASK_WORKSPACES["water_plant"]
    e = make_env("dexjoco", task="water_plant", camera_names=(), seed=0,
                 workspace=(lo[:2] + (0.85,), hi))  # floor below the table top: the hand must hit the table
    try:
        o = e.reset(seed=3)
        goal = np.array([-0.25, 0.0, 0.85])  # between the can (-y) and the plant (+x +y): onto the table top
        info = {}
        for _ in range(400):
            a = e.neutral_action()
            a[:3] = np.clip((goal - o["state"]["eef_pos"]) / 0.05, -1, 1)
            o, _, _, info = e.step(a)
            if len(e._contacts[2]) and (e._contacts[2][:, 2] < -0.7).any():  # pressing down onto something
                break
        assert info["hand_static_contacts"] > 0 and e._last_flat[2] < 1.06, "the hand never reached the table"
        normals, cp = e._contacts[2], e.contact_leash[0]
        push = e.neutral_action()
        push[2] = -1.0
        off = e._to_native(push)[:3] - e._last_flat[:3]
        assert (normals @ off).max() <= cp + 1e-9
        saved = e.contact_leash
        try:
            e.contact_leash = (None, None)
            off_free = e._to_native(push)[:3] - e._last_flat[:3]
        finally:
            e.contact_leash = saved
        assert (normals @ off_free).max() > 3 * cp  # without it the target sinks into the table
        # exact restore in contact
        snap = e.snapshot()
        rng = np.random.default_rng(1)
        acts = np.clip(push + rng.normal(0, 0.3, (20, 22)), -1, 1)
        r1 = _roll(e, acts)
        assert sum(x[8] for x in r1) > 0  # contact during the window
        e.restore(snap)
        _assert_same_rollout(r1, _roll(e, acts))
    finally:
        e.close()


def test_float64_actions_replay_exactly(env):
    """Delta actions are integrated on the backend's commanded target: the explorer's float64 actions (what the
    collector stores for DexJoCo) replay the episode bit for bit."""
    import yaml

    from openworld.exploration import make_explorer

    cfg = yaml.safe_load(_YAML.read_text())
    ex = make_explorer("random", **cfg["explorer"]["kwargs"])
    obs = env.reset(seed=5)
    ex.reset(env, obs, {"seed": 5})
    acts, states = [], []
    for _ in range(200):
        a = ex.act(obs)
        acts.append(a)
        obs = env.step(a)[0]
        states.append(obs["state"])
    env.reset(seed=5)
    for a, s in zip(acts, states):
        o = env.step(a)[0]
        for k in s:
            np.testing.assert_array_equal(o["state"][k], s[k])


def test_generic_workspace_warns_and_resolved_settings():
    with pytest.warns(UserWarning, match="no calibrated workspace"):
        make_env("dexjoco", task="hammer_nail", camera_names=()).close()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        e = make_env("dexjoco", task="water_plant", camera_names=())
        assert e.workspace_source == "task"
        e.close()
    assert not [w for w in rec if "calibrated workspace" in str(w.message)]
    r = dj.resolved_settings("water_plant", action_mode="delta", leash=(0.1, 0.5), pos_scale=None)
    json.dumps(r)
    assert r["pos_scale"] == dj.DEFAULT_POS_SCALE and r["rot_scale"] == dj.DEFAULT_ROT_SCALE
    assert r["leash"] == [0.1, 0.5] and r["contact_leash"] == list(dj.DEFAULT_CONTACT_LEASH)
    assert r["workspace"] == [list(dj.TASK_WORKSPACES["water_plant"][0]), list(dj.TASK_WORKSPACES["water_plant"][1])]
    assert r["camera_names"] == ["front", "wrist"] and r["backend_version"] == dj.BACKEND_VERSION
    assert r["dexjoco_commit"] == dj.dexjoco_commit()


def test_seeded_reset_determinism(env):
    def scene(seed):
        env.reset(seed=seed)
        return env._initial_flat[23:].copy(), env._d.qpos.copy()

    a1, q1 = scene(11)
    a2, _ = scene(12)
    a3, q3 = scene(11)
    np.testing.assert_array_equal(a1, a3)
    np.testing.assert_array_equal(q1, q3)
    assert not np.array_equal(a1, a2)
    env.reset()
    assert isinstance(env.episode_metadata()["seed"], int)


def test_failure_and_continue(env):
    """water_plant: pulling the trigger away from the plant is DexJoCo's failure; physics keeps going."""
    o = env.reset(seed=2)
    m, d = env._m, env._d
    jid = m.joint("joint_0").id
    adr = m.jnt_qposadr[jid]
    t_prev, failed = d.time, []
    for t in range(15):
        if t >= 3:
            d.qpos[adr] = m.jnt_range[jid][1]  # hold the trigger pulled
        o, r, done, info = env.step(env.neutral_action())
        assert not done and d.time > t_prev
        t_prev = d.time
        failed.append(info["failure"])
    assert failed[3] and info["failure_reason"] == "trigger_pulled_outside_plant" and info["terminated"]
    strict = make_env("dexjoco", camera_names=(), seed=0, continue_after_failure=False)
    try:
        strict.reset(seed=2)
        sm, sd = strict._m, strict._d
        for t in range(6):
            if t >= 3:
                sd.qpos[sm.jnt_qposadr[jid]] = sm.jnt_range[jid][1]
            _, _, done, info = strict.step(strict.neutral_action())
        assert done and info["failure"]
    finally:
        strict.close()


def test_contact_masks(env):
    assert set(env.object_bodies) == {"link_2", "cone_vis", "link_1_helper", "link_1", "link_0"}  # the watering can
    assert env.static_bodies == ["plant", "table"]  # the floor (world body) is neither
    env.reset(seed=1)
    o, _, _, info = env.step(env.neutral_action())
    assert isinstance(info["hand_object_contacts"], int) and info["hand_object_contacts"] >= 0
    assert isinstance(info["hand_static_contacts"], int) and info["hand_limit_excess"] == 0.0


# ---------------------------------------------------------------------------
# integration with the explorer / writer / collector (the real backend, not a fake)
# ---------------------------------------------------------------------------

_REPO = Path(__file__).resolve().parents[3]
_YAML = _REPO / "configs" / "collection" / "dexjoco_random.yaml"


def _load_collector():
    """scripts/collect_sim_data.py as a module (it is a script, not a package module)."""
    spec = importlib.util.spec_from_file_location("collect_sim_data_dex", _REPO / "scripts" / "collect_sim_data.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)
    return mod


def test_random_explorer_on_real_env(env):
    """The collection YAML's random explorer drives the real backend: bounded actions, the arm leaves
    home toward the objects, the hand moves, and the states give 22-D conditioning."""
    import yaml

    from openworld.datasets.wm_writer import conditioning_from_states, stack_states
    from openworld.exploration import make_explorer

    cfg = yaml.safe_load(_YAML.read_text())
    ex = make_explorer("random", **cfg["explorer"]["kwargs"])
    obs = env.reset(seed=7)
    ex.reset(env, obs, {"seed": 7})
    states, acts = [obs["state"]], []
    for _ in range(300):
        a = ex.act(obs)
        acts.append(a)
        obs, _, done, info = env.step(a)
        assert not done and info["native_action"].shape == (23,)
        states.append(obs["state"])
    acts = np.asarray(acts)
    assert acts.shape == (300, 22) and np.abs(acts).max() <= 1.0
    st = stack_states(states)
    z = st["eef_pos"][:, 2]
    assert z.min() < dj.HOME_TCP[2] - 0.1  # the anchor box pulls the hand down from the home pose
    lo, hi = env.workspace
    assert np.all(st["target_pos"] >= lo - 1e-5) and np.all(st["target_pos"] <= hi + 1e-5)
    assert np.ptp(st["hand_qpos"], axis=0).max() > 0.3  # the synergies really move the joints (rad)
    cart, grip, layout = conditioning_from_states(st, env.conditioning_spec(), "axisangle_rel")
    assert cart.shape == (301, 6) and grip.shape == (301, 16)
    assert layout == [["right_pos", 3], ["right_rot", 3], ["right_hand", 16]]
    # world-frame axis-angle relative to the home orientation: no 2pi flips between steps
    assert np.abs(np.diff(cart[:, 3:6], axis=0)).max() < 0.2
    info = ex.episode_info()
    assert info["hand_modes_used"] == ["synergy"] and "pos_anchor_box" in info


@needs_render
def test_collector_run_episode_on_real_env(tmp_path):
    """One short episode through the collector's run_episode with the real backend and renderer."""
    from argparse import Namespace

    from openworld.exploration import make_explorer

    col = _load_collector()
    args = Namespace(num_episodes=None, num_workers=None, seed=None, output_root=str(tmp_path), dataset_name=None,
                     horizon=40, no_latents=True)
    cfg = col.load_config(str(_YAML), args)
    cfg["save"]["write_raw"] = False
    cfg["env"]["camera_names"] = col.resolve_camera_names(cfg)
    root = tmp_path / cfg["save"]["dataset_name"]
    env_ = col._build_env(cfg, None)
    try:
        ex = make_explorer("random", **cfg["explorer"]["kwargs"])
        r = col.run_episode(env_, ex, None, None, {"episode_id": "000000", "seed": 3, "split": "train"}, cfg, root)
    finally:
        env_.close()
    assert r["env_steps"] == 40 and r["wm_frames"] == 5
    ann = json.loads((root / "annotation" / "train" / "000000.json").read_text())
    assert ann["conditioning_dim"] == 22 and ann["gripper_repr"] == "hand_joints" and ann["fps"] == 5
    assert ann["camera_names"] == ["front", "wrist"] and ann["cartesian_frame"] == "world"
    assert np.asarray(ann["observation.state.gripper_position"]).shape == (5, 16)
    z = np.load(root / "extras" / "000000" / "traj.npz")
    assert z["actions"].shape == (40, 22) and z["native_actions"].shape == (40, 23)
    assert z["actions"].dtype == np.float64  # exact replay (float32 rounding grows in contact)
    assert z["hand_object_contacts"].shape == (40,) and z["state_hand_qpos"].shape == (41, 16)
    assert z["hand_static_contacts"].shape == (40,) and z["hand_limit_excess"].shape == (40,)
    assert "hand_limit_excess_steps" in ann and "hand_static_contact_steps" in ann
    np.testing.assert_array_equal(z["wm_frame_env_steps"], [0, 10, 20, 30, 40])
    meta = json.loads((root / "extras" / "000000" / "ep_meta.json").read_text())
    assert meta["simulator"] == "dexjoco" and meta["seed"] == 3 and meta["camera_map"]["wrist"] == "handcam_rgb"


# ---------------------------------------------------------------------------
# rendering (GPU)
# ---------------------------------------------------------------------------


@needs_render
def test_render_snapshot_images_exact():
    e = make_env("dexjoco", task="water_plant", seed=0)
    try:
        assert e.camera_names == ("front", "wrist") and e.offsamples == 0
        o = e.reset(seed=3)
        img = o["images"]["front"]
        assert img.shape == (256, 256, 3) and img.dtype == np.uint8 and img.std() > 5
        rng = np.random.default_rng(0)
        for _ in range(10):
            e.step(rng.uniform(-1, 1, 22))
        snap = e.snapshot()
        acts = rng.uniform(-1, 1, (5, 22))
        first = []
        for a in acts:
            o = e.step(a)[0]
            first.append({c: o["images"][c] for c in e.camera_names})
        e.restore(snap)
        for a, ref in zip(acts, first):
            o = e.step(a)[0]
            for c in e.camera_names:
                np.testing.assert_array_equal(o["images"][c], ref[c])
    finally:
        e.close()
