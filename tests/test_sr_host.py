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


@pytest.mark.parametrize("mod", ["sr_generate", "sr_score", "sr_analyze", "sr_noise_response"])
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
