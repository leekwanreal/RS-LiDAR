"""CPU tests for rl.d4rl_eval with a fake planner host and fake gym/d4rl modules (no MuJoCo needed)."""
import json
import subprocess
import sys
import types

import numpy as np
import pytest
import torch


class FakeEnv:
    def __init__(self):
        self.t, self.s = 0, 0

    def seed(self, s):
        self.s = s

    def reset(self):
        self.t = 0
        return np.full(3, float(self.s % 7), dtype=np.float32)

    def step(self, act):
        self.t += 1
        rew = 1.0 if (self.t == 2 and float(act.sum()) >= 0) else 0.0
        return np.full(3, float(self.t), dtype=np.float32), rew, self.t >= 3, {}

    def get_normalized_score(self, r):
        return r / 4.0


class FakeHost:
    def __init__(self):
        self.cfg = dict(env_name="fake-v0", max_path_length=5, stride=2, horizon=4, family="kitchen",
                        planner_sampling_steps=6)
        self.obs_dim, self.device = 3, "cpu"
        self.lo, self.hi = -torch.ones(4, 3) * 9, torch.ones(4, 3) * 9
        self.free_mask = torch.ones(4, 3)
        self.free_mask[0] = 0
        self.smooth_mask = self.free_mask.clone()

    def normalize(self, obs):
        return torch.tensor(np.asarray(obs), dtype=torch.float32)

    def plan(self, obs, n, generator=None, steps=None, solver="ddim", lidar=None, smc=None, chunk_envs=None):
        B = obs.shape[0]
        x = torch.randn((B, n, 4, 3), generator=generator)
        x[:, :, 0] = obs[:, None]
        return x

    def critic_score(self, x, which=0):
        return x[:, 1:].sum(dim=(1, 2))

    def act(self, obs, nxt):
        return nxt[:, :2].sum(-1, keepdim=True).repeat(1, 2).numpy()


@pytest.fixture
def fake_gym(monkeypatch):
    gym = types.ModuleType("gym")
    gym.make = lambda name: FakeEnv()
    monkeypatch.setitem(sys.modules, "gym", gym)
    monkeypatch.setitem(sys.modules, "d4rl", types.ModuleType("d4rl"))


def test_resume_no_duplicates_and_reproducible(tmp_path, fake_gym):
    from rl.d4rl_eval import Arm, run_arm
    host, arm = FakeHost(), Arm(host="mcss", score="raw", N=4)
    out = str(tmp_path / "a.jsonl")
    r1 = run_arm(host, arm, out, list(range(6)), block=3, base_seed=1)
    r2 = run_arm(host, arm, out, list(range(6)), block=3, base_seed=1)   # resume: nothing new
    assert len(r1) == len(r2) == 6
    out2 = str(tmp_path / "b.jsonl")
    r3 = run_arm(host, arm, out2, list(range(6)), block=3, base_seed=1)
    assert [r["ret"] for r in r1] == [r["ret"] for r in r3]


def test_rs_sigma_zero_equals_raw_and_crn(tmp_path, fake_gym):
    from rl.d4rl_eval import Arm, run_arm
    host = FakeHost()
    raw = run_arm(host, Arm(score="raw", N=4), str(tmp_path / "r.jsonl"), list(range(4)), 4, 3)
    rs0 = run_arm(host, Arm(score="rs", N=4, sigma=0.0), str(tmp_path / "s.jsonl"), list(range(4)), 4, 3)
    assert [r["ret"] for r in raw] == [r["ret"] for r in rs0]
    assert [r["mean_selected_value"] for r in raw] == [r["mean_selected_value"] for r in rs0]


def test_smooth_noise_arm_tag_and_run(tmp_path, fake_gym):
    from rl.d4rl_eval import Arm, run_arm
    assert Arm(score="rs", N=4, sigma=0.2).tag() == "mcss_rs_N4_s0.2_M4"            # i.i.d. tag unchanged
    arm = Arm(score="rs", N=4, sigma=0.2, corr_len=3.0)
    assert arm.tag() == "mcss_rs_N4_s0.2_M4_c3"
    recs = run_arm(FakeHost(), arm, str(tmp_path / "c.jsonl"), list(range(4)), 4, 3)
    assert len(recs) == 4 and all(r["arm_config"]["corr_len"] == 3.0 for r in recs)


def test_reward_masked_after_done(tmp_path, fake_gym):
    from rl.d4rl_eval import Arm, run_block
    recs = run_block(FakeHost(), Arm(N=2), [0, 1], 0)
    assert all(r["length"] == 3 for r in recs)        # stops at done although max_path_length = 5
    assert all(0.0 <= r["score"] <= 100.0 for r in recs)


@pytest.mark.parametrize("mod", ["rl_train_dv", "rl_eval", "rl_state_bank", "rl_analyze"])
def test_help(mod):
    r = subprocess.run([sys.executable, "-m", f"experiments.{mod}", "--help"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_analyze_pairs(tmp_path):
    for seed in (0, 1):
        d = tmp_path / f"s{seed}"
        d.mkdir()
        for tag, base in (("mcss_raw_N500", 50.0), ("mcss_rs_N500_s0.2_M4", 60.0)):
            with open(d / f"{tag}.jsonl", "w") as f:
                for e in range(3):
                    f.write(json.dumps(dict(episode=e, score=base + e + seed, success=True, mean_selected_value=0.1,
                                            mean_exec_dev=0.2)) + "\n")
    out = str(tmp_path / "agg")
    r = subprocess.run([sys.executable, "-m", "experiments.rl_analyze", "--eval_dirs",
                        f"{tmp_path / 's0'},{tmp_path / 's1'}", "--pairs", "mcss_raw_N500:mcss_rs_N500_s0.2_M4",
                        "--out", out], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    res = json.load(open(out + ".json"))
    assert res["pairs"]["mcss_raw_N500:mcss_rs_N500_s0.2_M4"]["seeds_b_better"] == 2
    assert res["pairs"]["mcss_raw_N500:mcss_rs_N500_s0.2_M4"]["diff_seeds"] == ["s0", "s1"]
    assert [s["seed"] for s in res["arms"]["mcss_raw_N500"]["per_seed"]] == ["s0", "s1"]
