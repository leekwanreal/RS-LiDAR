"""CPU tests for the SeeSR scheduler hooks (fake scheduler / VAE) and the SR analysis script."""
import json
import os
import subprocess
import sys
import types

import numpy as np
import pytest
import torch

from lidar_guidance_core import lidar_delta_eps
from sr.seesr_host import HookedScheduler, SRLidarHook, SRSMCHook


class FakeInner:
    def __init__(self):
        self.alphas_cumprod = torch.linspace(0.999, 0.01, 1000)
        self.timesteps = torch.tensor([981, 501, 21])
        self.seen = []

    def set_timesteps(self, n, device=None):
        pass

    def step(self, model_output, timestep, sample, generator=None, return_dict=True):
        self.seen.append((model_output.clone(), sample.clone(), generator))
        return (sample - 0.1 * model_output,)


class FakeVAE:
    config = types.SimpleNamespace(scaling_factor=1.0)
    dtype = torch.float32

    def decode(self, z, return_dict=False):
        return (z[:, :3],)


def test_lidar_scale_zero_identity_and_formula():
    inner = FakeInner()
    x = torch.randn(2, 4, 8, 8)
    eps = torch.randn(2, 4, 8, 8)
    cands, sc = torch.randn(5, 4, 8, 8), torch.rand(5)
    HookedScheduler(inner, FakeVAE(), lidar=SRLidarHook(cands, sc, 5000.0, 0.0)).step(eps, 981, x, generator="g")
    assert torch.equal(inner.seen[-1][0], eps) and inner.seen[-1][2] == "g"
    HookedScheduler(inner, FakeVAE(), lidar=SRLidarHook(cands, sc, 50.0, 0.7)).step(eps, 981, x)
    abar = float(inner.alphas_cumprod[981])
    ref = eps - 0.7 * lidar_delta_eps(x, cands, sc, 50.0, abar ** 0.5, (1 - abar) ** 0.5)
    assert torch.allclose(inner.seen[-1][0], ref, atol=1e-5)
    HookedScheduler(inner, FakeVAE(), lidar=SRLidarHook(cands, sc, 50.0, 0.7, t_end=200)).step(eps, 21, x)
    assert torch.equal(inner.seen[-1][0], eps)  # t <= t_end: no guidance


def test_smc_resamples_consistently_and_forwards_attributes():
    inner = FakeInner()
    x = torch.randn(4, 4, 8, 8)
    eps = torch.zeros(4, 4, 8, 8)
    hook = SRSMCHook(score_fn=lambda img, j: torch.tensor([0.0, 0.0, 50.0, 0.0]), lam=1.0, resample_idx=[0],
                     generator=torch.Generator().manual_seed(0))
    sch = HookedScheduler(inner, FakeVAE(), smc=hook)
    assert torch.equal(sch.timesteps, inner.timesteps)
    sch.step(eps, 981, x)
    out_sample = inner.seen[-1][1]
    assert all(torch.equal(out_sample[k], x[2]) for k in range(4))  # all mass on particle 2
    assert hook.n_resamples == 1 and torch.all(hook.r_prev == 50.0)


@pytest.mark.parametrize("mod", ["sr_generate", "sr_score", "sr_analyze", "sr_noise_response", "sr_dev_set"])
def test_help(mod):
    r = subprocess.run([sys.executable, "-m", f"experiments.{mod}", "--help"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_sr_analyze_on_synthetic_pool(tmp_path):
    from PIL import Image
    rng = np.random.default_rng(0)
    (tmp_path / "pool_scores").mkdir()
    pm = {}
    for n in ("img0", "img1", "img2"):
        d = tmp_path / "pool" / n
        d.mkdir(parents=True)
        files = []
        for k in range(4):
            Image.fromarray((rng.random((16, 16, 3)) * 255).astype(np.uint8)).save(d / f"{k:02d}.png")
            files.append(f"{k:02d}.png")
        raw = rng.random(4).tolist()
        rec = {"files": files, "raw": raw, "tta": raw, "blur": raw, "musiq": rng.random(4).tolist(),
               "maniqa": rng.random(4).tolist()}
        for s in ("0.008", "0.016", "0.031"):
            rec[f"rs_{s}"] = rng.random(4).tolist()
            rec[f"rs2_{s}"] = rng.random(4).tolist()
        json.dump(rec, open(tmp_path / "pool_scores" / f"{n}.json", "w"))
        pm[n] = {m: rng.random(4).tolist() for m in ("qalign_4bit", "maniqa", "topiq_nr", "musiq", "niqe",
                                                     "clipiqa", "psnry", "ssim", "lpips", "dists", "lr_psnr")}
    json.dump(pm, open(tmp_path / "pool_metrics.json", "w"))
    r = subprocess.run([sys.executable, "-m", "experiments.sr_analyze", "--root", str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    res = json.load(open(tmp_path / "sr_analysis.json"))
    assert res["best_of_n"]["raw"]["n"] == 3 and "rs_0.016" in res["best_of_n"]


def test_sr_score_heldout_variants_and_incremental(tmp_path, monkeypatch):
    """psnry_ycbcr/ssim_ycbcr map to pyiqa psnry/ssim with color_space='ycbcr'; a re-run with new metrics only
    computes the missing ones and keeps the cached values."""
    import json
    import sys
    import types

    import numpy as np
    from PIL import Image

    calls = []

    def create_metric(name, device=None, as_loss=False, **opts):
        calls.append((name, opts))
        val = 25.3 if opts.get("color_space") == "ycbcr" else {"psnry": 24.0, "maniqa": 0.5}.get(name, 0.7)
        return lambda x, *ref: __import__("torch").full((x.shape[0],), val)

    monkeypatch.setitem(sys.modules, "pyiqa", types.SimpleNamespace(create_metric=create_metric))
    from experiments import sr_score
    for sub, size in (("LR", 8), ("HR", 32), ("out", 32)):
        (tmp_path / sub).mkdir()
        for n in ("a", "b"):
            Image.fromarray(np.full((size, size, 3), 128, np.uint8)).save(tmp_path / sub / f"{n}.png")
    base = ["--mode", "heldout", "--img_dirs", str(tmp_path / "out"), "--hr_dir", str(tmp_path / "HR"),
            "--lr_dir", str(tmp_path / "LR"), "--device", "cpu"]
    sr_score.main(base + ["--metrics", "psnry,maniqa"])
    first = json.load(open(tmp_path / "out_metrics.json"))
    calls.clear()
    sr_score.main(base + ["--metrics", "psnry,maniqa,psnry_ycbcr"])
    res = json.load(open(tmp_path / "out_metrics.json"))
    assert ("psnry", {"color_space": "ycbcr"}) in calls
    assert res["a"]["psnry"] == first["a"]["psnry"] == 24.0 and abs(res["a"]["psnry_ycbcr"] - 25.3) < 1e-5
    summ = json.load(open(tmp_path / "out_summary.json"))
    assert summ["n"] == 2 and abs(summ["psnry_ycbcr"] - 25.3) < 1e-5 and "lr_psnr" in summ


def _png(path, size, val=128):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((size, size, 3), val, np.uint8)).save(path)


def _fake_pyiqa(monkeypatch, batch1=(), fail=()):
    """pyiqa stand-in: metrics in `batch1` reject batches > 1 (like Q-Align), metrics in `fail` cannot be created."""
    def create_metric(name, device=None, as_loss=False, **opts):
        if name in fail:
            raise RuntimeError(f"cannot load {name}")

        def m(x, *ref):
            assert not (name in batch1 and x.shape[0] != 1), "Currently, only support batch size 1."
            return torch.full((x.shape[0],), 0.5) + x.mean(dim=(1, 2, 3))
        return m
    monkeypatch.setitem(sys.modules, "pyiqa", types.SimpleNamespace(create_metric=create_metric))


def test_sr_dev_set_picks_lq_gt_by_size_and_quarantines_wrong_set(tmp_path):
    from experiments import sr_dev_set
    src = tmp_path / "DIV2K_V2_val"
    for img in ("0801", "0802", "0803", "0804"):
        for k in range(1, 4):
            n = f"{img}_pch_{k:05d}.png"
            _png(src / "gt" / n, 32, 10 * k)
            _png(src / "lq" / n, 8, 10 * k)
    out = tmp_path / "dev"
    for n in ("0803_pch_00001.png", "0803_pch_00002.png"):   # the old bug: HR images copied as LR
        _png(out / "LR" / n, 32)
        _png(out / "HR" / n, 32)
    sr_dev_set.main(["--src", str(src), "--out", str(out), "--count", "2"])
    info = json.load(open(out / "dev_set.json"))
    assert info["names"] == ["0801_pch_00002.png", "0803_pch_00002.png"]      # 2 different sources, middle patch
    assert info["lr_size"] == [8, 8] and info["hr_size"] == [32, 32]
    assert sorted(os.listdir(out / "LR")) == sorted(os.listdir(out / "HR")) == info["names"]
    bad = [d for d in os.listdir(tmp_path) if d.startswith("dev_bad_")]
    assert len(bad) == 1 and len(os.listdir(tmp_path / bad[0] / "LR")) == 2      # moved aside, not deleted
    sr_dev_set.main(["--src", str(src), "--out", str(out), "--count", "2"])     # correct set is kept as is
    assert len([d for d in os.listdir(tmp_path) if d.startswith("dev_bad_")]) == 1


def test_sr_dev_set_rejects_folders_without_x4_pair(tmp_path):
    from experiments import sr_dev_set
    _png(tmp_path / "a" / "x.png", 32)
    _png(tmp_path / "b" / "x.png", 32)
    with pytest.raises(SystemExit):
        sr_dev_set.main(["--src", str(tmp_path), "--out", str(tmp_path / "dev"), "--count", "1"])


def test_sr_generate_stops_on_hr_sized_lr_before_loading_models(tmp_path):
    from experiments import sr_generate
    _png(tmp_path / "LR" / "a.png", 300)
    with pytest.raises(SystemExit, match="larger than 256"):
        sr_generate.main(["--mode", "pool", "--lr_dir", str(tmp_path / "LR"), "--out_dir", str(tmp_path / "o")])
    with pytest.raises(SystemExit, match="no LR images"):
        sr_generate.main(["--mode", "pool", "--lr_dir", str(tmp_path / "none"), "--out_dir", str(tmp_path / "o")])


def test_sr_score_pool_scores_one_image_at_a_time(tmp_path, monkeypatch):
    _fake_pyiqa(monkeypatch, batch1=("qalign_4bit",))
    from experiments import sr_score
    for n in ("a", "b"):
        _png(tmp_path / "LR" / f"{n}.png", 8)
        _png(tmp_path / "HR" / f"{n}.png", 32)
        for k in range(3):
            _png(tmp_path / "pool" / n / f"{k:02d}.png", 32, 40 * k)
    sr_score.main(["--mode", "heldout", "--pool_root", str(tmp_path), "--hr_dir", str(tmp_path / "HR"),
                   "--lr_dir", str(tmp_path / "LR"), "--metrics", "qalign_4bit,psnry", "--device", "cpu"])
    pm = json.load(open(tmp_path / "pool_metrics.json"))
    assert len(pm["a"]["qalign_4bit"]) == 3 and len(pm["b"]["psnry"]) == 3 and len(pm["a"]["lr_psnr"]) == 3
    assert pm["a"]["qalign_4bit"][0] < pm["a"]["qalign_4bit"][2]     # per-candidate values, in file order


def test_sr_score_guide_scores_one_image_at_a_time_with_unchanged_noise(tmp_path, monkeypatch):
    """Guide mode on 10 candidates (chunks of 8 and 2): every metric gets one image per call (MANIQA on 8 images ran
    out of memory on an L4), and the smoothed scores equal the batched computation with the same per-chunk noise."""
    _fake_pyiqa(monkeypatch, batch1=("clipiqa", "musiq", "maniqa"))
    from PIL import Image
    from experiments import sr_score
    from rs_box_smoothing import box_smoothed_scores
    rng = np.random.default_rng(0)
    d = tmp_path / "pool" / "img"
    d.mkdir(parents=True)
    for k in range(10):
        Image.fromarray(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)).save(d / f"{k:02d}.png")
    sr_score.main(["--mode", "guide", "--root", str(tmp_path), "--what", "pool", "--sigmas", "0.016,0.031",
                   "--M", "4", "--device", "cpu"])
    res = json.load(open(tmp_path / "pool_scores" / "img.json"))
    assert all(len(res[k]) == 10 for k in ("raw", "tta", "blur", "musiq", "maniqa", "rs_0.016", "rs2_0.031"))
    paths = sorted(str(p) for p in d.glob("*.png"))
    R = lambda x: torch.full((x.shape[0],), 0.5) + ((x + 1) / 2).clamp(0, 1).mean(dim=(1, 2, 3))   # batched
    want = []
    for c in range(0, 10, 8):
        x = sr_score.load_pm1(paths[c:c + 8], "cpu")
        gen = torch.Generator().manual_seed((100 * 1_000_003 + sr_score._stable_hash("img") * 7 + c * 13 + 1) % (2 ** 62))
        want += box_smoothed_scores(x, R, 0.016, 4, -1.0, 1.0, None, gen)[0].tolist()
    assert np.allclose(res["rs_0.016"], want, atol=1e-6)


def test_sr_smoke_scoring_chain_on_one_image(tmp_path, monkeypatch):
    """The scoring/analysis commands of the S1 smoke cell on one image with 4 candidates (generation replaced by
    random PNGs): guide (pool, lookahead), held-out (pool, image folders of base/LiDAR/SMC) and the analysis."""
    _fake_pyiqa(monkeypatch, batch1=("qalign_4bit", "maniqa", "maniqa-pipal", "topiq_nr", "musiq", "niqe", "clipiqa"))
    from PIL import Image
    from experiments import sr_analyze, sr_score
    rng = np.random.default_rng(1)
    root = tmp_path / "dev30"
    rand = lambda p, s: (p.parent.mkdir(parents=True, exist_ok=True),
                         Image.fromarray(rng.integers(0, 256, (s, s, 3), dtype=np.uint8)).save(p))
    rand(root / "LR" / "0801_pch_00015.png", 8)
    rand(root / "HR" / "0801_pch_00015.png", 32)
    for what in ("pool", "lookahead"):
        for k in range(4):
            rand(root / what / "0801_pch_00015" / f"{k:02d}.png", 32)
    for d in ("base/seed100", "lidar_rs_0.016_sc3_seed100", "smc_rs_0.016_lfk10_seed100"):
        rand(root / d / "0801_pch_00015.png", 32)
    io = ["--hr_dir", str(root / "HR"), "--lr_dir", str(root / "LR"), "--device", "cpu"]
    for what in ("pool", "lookahead"):
        sr_score.main(["--mode", "guide", "--root", str(root), "--what", what, "--sigmas", "0.016", "--M", "2",
                       "--device", "cpu"])
    sr_score.main(["--mode", "heldout", "--pool_root", str(root)] + io)
    sr_analyze.main(["--root", str(root), "--sigmas", "0.016", "--sigma_ref", "0.016"])
    dirs = [str(root / d) for d in ("base/seed100", "lidar_rs_0.016_sc3_seed100", "smc_rs_0.016_lfk10_seed100")]
    sr_score.main(["--mode", "heldout", "--img_dirs", ",".join(dirs)] + io)
    sr_analyze.main(["--root", str(root), "--sigmas", "0.016", "--sigma_ref", "0.016"])
    an = json.load(open(root / "sr_analysis.json"))
    assert len(json.load(open(root / "lookahead_scores" / "0801_pch_00015.json"))["rs_0.016"]) == 4
    assert "sigma_star" in an["sigma_star_rule"] and len(an["arms"]) == 3
    rule = an["sigma_star_rule"]                       # S1 cell 9, then the report cell of every S notebook
    json.dump(dict(sigma_star=rule["sigma_star"], sigma_rule=rule, scales="0,3,6,12.5,25",
                   mechanism=an.get("mechanism", {}), bon=an.get("best_of_n")), open(tmp_path / "sr_pilot_choice.json", "w"))
    from experiments import ext_report
    ext_report.main(["--exp", "sr", "--root", str(tmp_path)])
    assert "sr_pilot_choice.json" in open(tmp_path / "BAO_CAO_SR.md", encoding="utf-8").read()


def test_sr_score_pairs_lr_hr_by_name_or_equal_count():
    from experiments.sr_score import pair_lr_hr
    assert pair_lr_hr(["L/b.png", "L/a.png"], ["H/a.png", "H/b.png"]) == {"a": "H/a.png", "b": "H/b.png"}
    assert pair_lr_hr(["L/x1.png", "L/x2.png"], ["H/y1.png", "H/y2.png"]) == {"x1": "H/y1.png", "x2": "H/y2.png"}
    assert pair_lr_hr(["L/a.png"], []) == {}
    with pytest.raises(SystemExit):
        pair_lr_hr(["L/x1.png", "L/x2.png"], ["H/y1.png"])


def test_sr_score_check_mode_reports_every_failing_metric(tmp_path, monkeypatch, capsys):
    from experiments import sr_score
    for n in ("a", "b"):
        _png(tmp_path / "LR" / f"{n}.png", 8)
        _png(tmp_path / "HR" / f"{n}.png", 32, 100)
    args = ["--mode", "check", "--hr_dir", str(tmp_path / "HR"), "--lr_dir", str(tmp_path / "LR"), "--device", "cpu"]
    _fake_pyiqa(monkeypatch, batch1=("qalign_4bit",), fail=("topiq_nr", "dists"))
    with pytest.raises(SystemExit, match="topiq_nr,dists"):
        sr_score.main(args)
    assert "OK   qalign_4bit" in capsys.readouterr().out
    _fake_pyiqa(monkeypatch, batch1=("qalign_4bit",))
    sr_score.main(args)
    assert "all 13 metrics OK" in capsys.readouterr().out


def test_choose_sigma_star_follows_preregistered_rule():
    from experiments.sr_analyze import choose_sigma_star
    sig = [0.008, 0.016, 0.031]
    mech = {"kendall_raw_rs": {"rs_0.008": 0.9, "rs_0.016": 0.7, "rs_0.031": 0.6},
            "hf_bias_spearman": {"rs_0.008": 0.1, "rs_0.016": -0.2, "rs_0.031": 0.4}}
    r = choose_sigma_star(mech, sig)
    assert r["sigma_star"] == 0.016 and r["g3_pass"] and not r["per_sigma"]["rs_0.031"]["passes"]
    mech["kendall_raw_rs"] = {k: 0.3 for k in mech["kendall_raw_rs"]}
    r = choose_sigma_star(mech, sig)
    assert r["sigma_star"] == 0.016 and not r["g3_pass"]


def test_sr_analyze_hf_bias_for_every_sigma(tmp_path):
    test_sr_analyze_on_synthetic_pool(tmp_path)
    res = json.load(open(tmp_path / "sr_analysis.json"))
    assert set(res["mechanism"]["hf_bias_spearman"]) == {"rs_0.008", "rs_0.016", "rs_0.031"}
    assert res["sigma_star_rule"]["sigma_star"] in (0.008, 0.016, 0.031)
