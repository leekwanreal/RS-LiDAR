"""CPU tests for rs_box_smoothing (generic randomized smoothing and selectors) and lidar_guidance_core."""
import types

import pytest
import torch

from rs_box_smoothing import (annealed_sigma, box_smoothed_scores, ensemble_lcb, ensemble_mean,
                              select_argmax, select_softmax)
from lidar_guidance_core import lidar_delta_eps


def _score(x):
    return x.reshape(x.shape[0], -1).sum(-1)


def test_sigma_zero_is_identity_and_no_clamp():
    x = torch.randn(5, 3, 4) * 3.0  # values outside [-1, 1] must not be clamped at sigma = 0
    mean, allm = box_smoothed_scores(x, _score, sigma=0.0, M=4, lo=-1.0, hi=1.0)
    assert torch.equal(mean, _score(x).float()) and allm.shape == (1, 5)


def test_mask_coordinates_never_perturbed_and_clip_only_free():
    x = torch.randn(6, 4, 3) * 2.0
    mask = torch.ones(4, 3)
    mask[0] = 0.0  # first state fixed
    seen = []

    def score(y):
        seen.append(y.clone())
        return _score(y)

    box_smoothed_scores(x, score, sigma=0.5, M=3, lo=-1.0, hi=1.0, mask=mask,
                        generator=torch.Generator().manual_seed(0))
    for y in seen:
        assert torch.equal(y[:, 0], x[:, 0])                    # untouched, even outside [lo, hi]
        assert y[:, 1:].min() >= -1.0 and y[:, 1:].max() <= 1.0  # clipped where perturbed


def test_global_rng_untouched_and_generator_reproducible():
    x = torch.randn(4, 8)
    torch.manual_seed(123)
    state = torch.get_rng_state()
    a, _ = box_smoothed_scores(x, _score, 0.3, 4, generator=torch.Generator().manual_seed(7))
    assert torch.equal(state, torch.get_rng_state())
    b, _ = box_smoothed_scores(x, _score, 0.3, 4, generator=torch.Generator().manual_seed(7))
    assert torch.equal(a, b)


def test_matches_mc_rewards_loop_on_unit_box():
    """Same noise draws -> same smoothed score as the image-domain mc_rewards_loop (independent_iid)."""
    from lookahead_sampling import mc_rewards_loop
    x = torch.rand(3, 3, 4, 4) * 2 - 1
    torch.manual_seed(5)
    ref = mc_rewards_loop(x, 0.4, 4, "independent_iid", lambda y: {"r": _score(y).tolist()})["r"].mean(0)
    torch.manual_seed(5)
    gen = torch.Generator().manual_seed(5)  # CPU default generator seeded identically draws the same normals
    ours, _ = box_smoothed_scores(x, _score, 0.4, 4, lo=-1.0, hi=1.0, generator=gen)
    assert torch.allclose(ours, ref, atol=1e-4)


def test_annealed_sigma_endpoints():
    assert annealed_sigma(2.0, 2.0, 0.5, 0.25) == pytest.approx(0.25)
    assert annealed_sigma(0.5, 2.0, 0.5, 0.25) == 0.0
    assert annealed_sigma(0.1, 2.0, 0.5, 0.25) == 0.0
    assert annealed_sigma(1.25, 2.0, 0.5, 0.25) == pytest.approx(0.125)


def test_selectors():
    s = torch.tensor([[0.1, 0.9, 0.3], [2.0, 2.0, 1.0]])
    assert select_argmax(s).tolist() == [1, 0]
    idx = select_softmax(s, 1e6, torch.Generator().manual_seed(0))
    assert idx[0].item() == 1
    ens = torch.stack([s, s + 0.2, s - 0.2])
    assert torch.allclose(ensemble_mean(ens), s)
    assert torch.allclose(ensemble_lcb(ens, 1.0), s - 0.2)


def test_lidar_delta_eps_matches_get_sample_guide():
    """lidar_delta_eps(alpha=sqrt(abar), sigma=sqrt(1-abar)) == sqrt(1-abar) * get_sample_guide."""
    from fkd_pipeline_sd import FKDStableDiffusion
    torch.manual_seed(0)
    abar = torch.linspace(0.999, 0.01, 1000)
    fake = types.SimpleNamespace(scheduler=types.SimpleNamespace(alphas_cumprod=abar))
    B, K = 2, 5
    lat = torch.randn(B, 4, 8, 8)
    cands = torch.randn(K, 4, 8, 8)
    rew = torch.rand(K)
    for t in (100, 600, 950):
        guide = FKDStableDiffusion.get_sample_guide(
            fake, {"latents": [cands], "rewards": [rew]}, t, lat, 5.0).float()
        a = float(abar[t]) ** 0.5
        s = (1 - float(abar[t])) ** 0.5
        ours = lidar_delta_eps(lat, cands, rew, 5.0, a, s)
        assert torch.allclose(ours, s * guide, rtol=2e-3, atol=2e-3)


def test_lidar_delta_eps_zero_when_rewards_equal_and_mask_respected():
    x = torch.randn(3, 6, 2)
    c = torch.randn(3, 4, 6, 2)
    d = lidar_delta_eps(x, c, torch.zeros(3, 4), 100.0, 0.7, 0.7)
    assert torch.allclose(d, torch.zeros_like(d), atol=1e-6)
    mask = torch.ones(6, 2)
    mask[0] = 0
    d = lidar_delta_eps(x, c, torch.randn(3, 4), 100.0, 0.7, 0.7, mask=mask)
    assert torch.all(d[:, 0] == 0)


# ------------------------------------------------------------------ time-smooth smoothing noise (RL plans)
def test_smooth_time_noise_unit_variance_and_correlation():
    import math
    import torch
    from rs_box_smoothing import smooth_time_noise
    g = torch.Generator().manual_seed(0)
    u = smooth_time_noise((4000, 32, 3), 3.0, g)
    assert u.shape == (4000, 32, 3)
    assert abs(float(u.std()) - 1.0) < 0.02 and abs(float(u.mean())) < 0.02
    lag1 = float((u[:, 1:] * u[:, :-1]).mean())
    assert abs(lag1 - math.exp(-1 / 36)) < 0.03            # exp(-d^2 / (4 l^2)) at d = 1, l = 3
    cross = float((u[..., 0] * u[..., 1]).mean())
    assert abs(cross) < 0.03                                # channels independent
    u2 = smooth_time_noise((4000, 32, 3), 3.0, torch.Generator().manual_seed(0))
    assert torch.equal(u, u2)


def test_corr_len_zero_is_the_iid_default_and_mask_holds():
    import torch
    from rs_box_smoothing import box_smoothed_scores
    x = torch.randn(6, 8, 4).clamp(-1.5, 1.5)
    mask = torch.ones(8, 4)
    mask[0] = 0
    f = lambda y: y.sum(dim=(1, 2))
    a, _ = box_smoothed_scores(x, f, 0.3, 4, -2.0, 2.0, mask, torch.Generator().manual_seed(1))
    b, _ = box_smoothed_scores(x, f, 0.3, 4, -2.0, 2.0, mask, torch.Generator().manual_seed(1), corr_len=0.0)
    assert torch.equal(a, b)
    seen = []
    box_smoothed_scores(x, lambda y: (seen.append(y.clone()), y.sum(dim=(1, 2)))[1], 0.3, 2, -2.0, 2.0, mask,
                        torch.Generator().manual_seed(1), corr_len=3.0)
    for y in seen:
        assert torch.equal(y[:, 0], x[:, 0])                # observed first state never perturbed
        assert not torch.equal(y[:, 1:], x[:, 1:])
        assert float(y.max()) <= 2.0 and float(y.min()) >= -2.0
        d = (y - x)[:, 1:]
        assert float((d[:, 1:] - d[:, :-1]).abs().mean()) < float(d.abs().mean())   # smooth along time
