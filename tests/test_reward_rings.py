"""CPU tests for experiments/reward_rings.py (no model download)."""
import subprocess
import sys

import numpy as np
import torch

from experiments import reward_rings as rr


def _centres():
    g = torch.Generator().manual_seed(0)
    return (torch.rand((2, 3, 8, 8), generator=g) * 2 - 1).float()


def test_parse_floats():
    assert rr.parse_floats("0, 0.25,1") == [0.0, 0.25, 1.0]


def test_perturb_shares_noise_and_clamps():
    x = _centres()
    y = rr.perturb(x, 1.0, torch.Generator().manual_seed(3))
    assert y.shape == x.shape and y.min() >= -1 and y.max() <= 1
    u = torch.randn((1, 3, 8, 8), generator=torch.Generator().manual_seed(3))
    assert torch.allclose(y, (x + u).clamp(-1, 1))          # one u for both centres
    assert torch.equal(rr.perturb(x, 0.0, torch.Generator().manual_seed(3)), x)


def test_rings_sigma0_single_draw_and_reproducible():
    x = _centres()
    score = lambda b: b.flatten(1).mean(1).numpy()            # stand-in reward: mean pixel
    out = rr.rings(x, ("A", "B"), [0.0, 0.5], 5, 7, score, batch=2)
    assert out["A"]["0"]["n"] == 1 and out["A"]["0"]["dist_mean"] == 0.0
    assert np.isclose(out["A"]["0"]["mean"], float(x[0].mean()))
    assert out["B"]["0.5"]["n"] == 5 and len(out["B"]["0.5"]["dists"]) == 5
    again = rr.rings(x, ("A", "B"), [0.0, 0.5], 5, 7, score, batch=3)  # batch size must not matter
    assert np.allclose(out["A"]["0.5"]["scores"], again["A"]["0.5"]["scores"])


def test_summarize():
    s = rr.summarize([1.0, 2.0, 3.0], [10.0, 10.0, 10.0])
    assert s["n"] == 3 and s["mean"] == 2.0 and s["median"] == 2.0 and s["dist_mean"] == 10.0


def test_help_runs():
    r = subprocess.run([sys.executable, "-m", "experiments.reward_rings", "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "--ring_seed" in r.stdout
