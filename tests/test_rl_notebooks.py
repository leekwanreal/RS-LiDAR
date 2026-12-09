"""Generated RL notebooks R3/R4: execute their own code cells (after the shared setup) with a fake `run` on a fake
Drive tree, so the arm split between R4 parts, the noise-critic match and the R3 resume rule are checked on the
notebook text that is shipped (CPU, no D4RL)."""
import glob
import json
import os
import re

import pytest

NB_DIR = os.path.join(os.path.dirname(__file__), "..", "notebooks_temp", "extra_experiments", "R_rl_planning")
STRIDE = {"kitchen-partial-v0": 4, "kitchen-mixed-v0": 4}
TEST_EPISODES = {"kitchen-partial-v0": 100, "kitchen-mixed-v0": 100}


def _cells(name):
    nb = json.load(open(os.path.join(NB_DIR, f"{name}.ipynb"), encoding="utf-8"))
    src = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    i = next(k for k, s in enumerate(src) if s.lstrip().startswith("TASK"))
    j = next(k for k, s in enumerate(src) if "ext_report" in s)
    return src[i:j]


def _exec(name, root, subs, on_run=None):
    cmds = []
    ns = dict(os=os, glob=glob, json=json, EXP=root, RUNS=f"{root}/runs", EVAL=f"{root}/eval", STRIDE=STRIDE,
              TEST_EPISODES=TEST_EPISODES, DEV_START=900000)

    def run(cmd, env="rl"):
        cmds.append(cmd)
        if on_run:
            on_run(cmd, ns)
    ns["run"] = run
    for s in _cells(name):
        for a, b in subs:
            s = s.replace(a, b)
        exec(s, ns)
    return cmds, ns


def _setup(root, noise_files=("critic_s9_noise0.05_ckpt_200000.pt",), extra=True):
    run = f"{root}/runs/kitchen-partial-v0/stride1/seed100"
    os.makedirs(run)
    names = ["planner_ckpt_1000000.pt", "critic_ckpt_200000.pt"] + list(noise_files)
    names += [f"critic_s{i}_ckpt_200000.pt" for i in (1, 2, 3, 4)] if extra else []
    for f in names:
        open(os.path.join(run, f), "w").close()
    with open(f"{root}/pilot_choice_kitchen-partial-v0_stride1.json", "w") as f:
        json.dump(dict(sigma_star=0.05, corr_len_star=0.0, lam_lidar=1000, scale_lidar=1.0, lam_fk=100), f)


def _fake_dev(cmd, ns):
    m = re.search(r"--kappa (\S+)", cmd)
    if "--episode_start 900000" in cmd and m:
        p = f"{ns['OUT']}/dev/mcss_lcb_N500_k{float(m.group(1)):g}.summary.json"
        os.makedirs(os.path.dirname(p), exist_ok=True)
        json.dump({"mean_score": {"0.5": 60.0, "1": 70.0, "2": 65.0}[f"{float(m.group(1)):g}"]}, open(p, "w"))


def _arms(cmds):
    return [re.sub(r"\s+", " ", c.split("--out_dir", 1)[1]) for c in cmds if "--episode_start 0 " in c]


def _r4(root, part):
    return _exec("R4_FullEval_Colab", root, [('STRIDE_OVERRIDE = None', 'STRIDE_OVERRIDE = 1'),
                                             ('PART = "all"', f'PART = "{part}"')], _fake_dev)


def test_r4_parts_split_all_arms_without_overlap(tmp_path):
    root = str(tmp_path)
    _setup(root)
    a, ns = _r4(root, "A")
    b, _ = _r4(root, "B")
    full, _ = _r4(root, "all")
    A, B, F = _arms(a), _arms(b), _arms(full)
    assert len(A) == 12 and len(B) == 7 and len(F) == 19
    assert not set(A) & set(B) and sorted(A + B) == sorted(F)
    assert ns["OUT"].endswith("eval/kitchen-partial-v0/stride1/seed100")
    assert all("--stride 1 " in c for c in a + b)
    assert not any("--kappa" in c for c in a)                                 # κ on dev belongs to part B
    assert any("--score lcb --N 500 --kappa 1.0 " in c for c in b if "--episode_start 0 " in c)   # dev winner κ = 1
    assert any("critic_s9_noise0.05_ckpt_200000.pt" in c for c in B)
    assert any("--sigma 0.05 --M 4" in c for c in A) and any("--lam 1000 --scale 1" in c for c in B)


def test_r4_refuses_noise_critic_trained_at_another_sigma(tmp_path):
    root = str(tmp_path)
    _setup(root, noise_files=("critic_s9_noise0.2_ckpt_200000.pt",))
    with pytest.raises(AssertionError, match="không khớp σ"):
        _r4(root, "B")


def test_r4_part_a_runs_before_extra_critics_exist(tmp_path):
    root = str(tmp_path)
    _setup(root, noise_files=(), extra=False)
    a, _ = _r4(root, "A")
    b, _ = _r4(root, "B")
    assert len(_arms(a)) == 12 and len(_arms(b)) == 4                       # B: only LiDAR and SMC without critics


def test_r4_core_runs_the_six_main_arms_for_a_new_seed(tmp_path):
    root = str(tmp_path)
    _setup(root)                                                             # seed 100: every critic
    full, _ = _r4(root, "all")
    core, ns = _exec("R4_FullEval_Colab", root, [('STRIDE_OVERRIDE = None', 'STRIDE_OVERRIDE = 1'),
                                                 ('TASK, SEED = "kitchen-partial-v0", 100', 'TASK, SEED = "kitchen-partial-v0", 50'),
                                                 ('PART = "all"', 'PART = "core"')], _fake_dev)
    C = _arms(core)
    assert ns["OUT"].endswith("eval/kitchen-partial-v0/stride1/seed50") and len(C) == 6
    assert not any("--episode_start 900000" in c for c in core)              # no κ on dev, no extra critics needed
    same = [a.replace("/seed100", "/seed50") for a in _arms(full)]
    assert set(C) <= set(same)
    assert sum("--host mcss --score raw --N 500" in c for c in C) == 1
    assert sum("--host mcss --score rs --N 500 --sigma 0.05 --M 4" in c for c in C) == 1
    assert sum("--host lidar" in c for c in C) == 2 and sum("--host smc" in c for c in C) == 2


ROOT_NB = os.path.join(os.path.dirname(__file__), "..", "..")


@pytest.mark.parametrize("seed", [50, 150])
def test_root_presets_for_new_seeds(seed):
    """RS-LiDAR/ copies (outside the repo; skipped when absent): only the form values and the title differ."""
    def code(name):
        p = os.path.join(ROOT_NB, f"{name}.ipynb")
        if not os.path.exists(p):
            pytest.skip("root notebooks not present")
        nb = json.load(open(p, encoding="utf-8"))
        return ["".join(c["source"]) for c in nb["cells"]]
    r1, r1s = code("R1_TrainDV_Colab"), code(f"R1_TrainDV_Seed{seed}_Colab")
    r4, r4s = code("R4_FullEval_Colab"), code(f"R4_Core_Seed{seed}_Colab")
    assert len(r1) == len(r1s) and len(r4) == len(r4s)
    d1 = [(a, b) for a, b in zip(r1, r1s) if a != b]
    d4 = [(a, b) for a, b in zip(r4, r4s) if a != b]
    assert len(d1) == 2 and len(d4) == 2                                      # title cell + form cell
    assert f"SEED = {seed} " in d1[1][1] and "TRAIN_EXTRA_CRITICS = False" in d1[1][1]
    assert f'TASK, SEED = "kitchen-partial-v0", {seed}' in d4[1][1] and 'PART = "core"' in d4[1][1]


def test_r3_collects_once_then_only_analyzes(tmp_path):
    root = str(tmp_path)
    _setup(root)
    subs = [('STRIDE_OVERRIDE = None', 'STRIDE_OVERRIDE = 1')]

    def fake_bank(cmd, ns):
        os.makedirs(ns["BANK"], exist_ok=True)
        json.dump({}, open(f"{ns['BANK']}/bank_summary.json", "w"))
        if "--collect" in cmd:
            open(f"{ns['BANK']}/bank.npy", "w").close()
    c1, ns = _exec("R3_StateBank_Colab", root, subs, fake_bank)
    c2, _ = _exec("R3_StateBank_Colab", root, subs, fake_bank)
    assert ns["BANK"].endswith("bank/kitchen-partial-v0/stride1/seed100")
    assert "--collect" in c1[0] and "--collect" not in c2[0] and "--analyze" in c2[0]
    assert "--sigma_ref 0.05" in c1[0] and "critic_s1_ckpt_200000.pt" in c1[0]
