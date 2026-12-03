"""CPU tests for rl.dv_host: the re-implemented sampling loop equals CleanDiffuser's, and the hooks behave.

Skipped when the vendored CleanDiffuser (third_party/CleanDiffuser) or its light dependencies are unavailable.
"""
import pytest
import torch

from rl.dv_host import COMMON, LidarHook, SMCHook, add_cleandiffuser_path, sample_plans

add_cleandiffuser_path()
cd = pytest.importorskip("cleandiffuser.diffusion")
pytest.importorskip("einops")


def _tiny_planner(H=8, D=5, depth=1):
    from rl.dv_host import build_planner
    cfg = dict(COMMON, horizon=H, depth=depth, planner_d_model=64, planner_emb_dim=32)
    torch.manual_seed(0)
    p = build_planner(D, cfg, "cpu")
    p.eval()
    return p


def _prior(n, H=8, D=5):
    torch.manual_seed(1)
    pr = torch.zeros(n, H, D)
    pr[:, 0] = torch.randn(n, D)
    return pr


@pytest.mark.parametrize("solver", ["ddim", "ddpm"])
def test_loop_matches_cleandiffuser_sample(solver):
    p = _tiny_planner()
    prior = _prior(6)
    torch.manual_seed(42)
    ref, _ = p.sample(prior.clone(), solver=solver, n_samples=6, sample_steps=7, use_ema=True,
                      condition_cfg=None, w_cfg=1.0, temperature=1.0)
    torch.manual_seed(42)
    ours, _ = sample_plans(p, prior.clone(), sample_steps=7, solver=solver)
    assert torch.allclose(ours, ref, atol=1e-5)
    assert torch.equal(ours[:, 0], prior[:, 0])  # observed state kept


def test_generator_crn_and_zero_scale_lidar_is_identity():
    p = _tiny_planner()
    prior = _prior(4)
    a, _ = sample_plans(p, prior, 6, "ddim", generator=torch.Generator().manual_seed(3))
    hook = LidarHook(cands=torch.randn(4, 5, 8, 5), scores=torch.randn(4, 5), lam=100.0, scale=0.0)
    b, _ = sample_plans(p, prior, 6, "ddim", generator=torch.Generator().manual_seed(3), lidar=hook)
    assert torch.equal(a, b)


def test_lidar_pulls_toward_high_score_candidate():
    """With an exact denoiser for a point-mass data distribution at 0 (eps_theta = x_t / sigma_t), unguided
    sampling returns ~0; LiDAR guidance toward the high-score candidate moves the plan toward it."""
    p = _tiny_planner()

    def exact_eps(xt, t, alpha, sigma, model, *a, **k):  # E[eps | x_t] when x_0 = 0
        return xt / sigma, None
    p.guided_sampling = exact_eps
    prior = _prior(2)
    cands = torch.randn(2, 3, 8, 5) * 3
    cands[:, :, 0] = prior[:, None, 0]
    scores = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    mask = torch.ones(8, 5)
    mask[0] = 0
    g = torch.Generator().manual_seed(0)
    base, _ = sample_plans(p, prior, 10, "ddim", generator=g)
    g = torch.Generator().manual_seed(0)
    hook = LidarHook(cands=cands, scores=scores, lam=1e4, scale=1.0, t_end=0.0, mask=mask)
    guided, _ = sample_plans(p, prior, 10, "ddim", generator=g, lidar=hook)
    target = cands[torch.arange(2), scores.argmax(1)]
    d_base = ((base - target)[:, 1:] ** 2).sum()
    d_guided = ((guided - target)[:, 1:] ** 2).sum()
    assert d_guided < d_base


def test_smc_groups_and_resample_count():
    p = _tiny_planner()
    prior = _prior(2).repeat_interleave(4, 0)  # 2 groups x 4 particles
    calls = []

    def score(x0, j):
        calls.append(j)
        return x0[:, 1:].sum(dim=(1, 2))

    hook = SMCHook(score_fn=score, n_particles=4, lam=10.0, resample_steps=[2, 4],
                   generator=torch.Generator().manual_seed(0))
    x, info = sample_plans(p, prior, 6, "ddpm", generator=torch.Generator().manual_seed(0), smc=hook)
    assert info["n_resamples"] == 3 and calls == [2, 4, 6]
    assert torch.equal(x[:4, 0], prior[:4, 0]) and torch.equal(x[4:, 0], prior[4:, 0])  # no cross-group mixing


def test_import_d4rl_registers_pointmaze(tmp_path, monkeypatch):
    """d4rl's own __init__ may skip pointmaze (hand_manipulation_suite needs mjrl); import_d4rl imports it anyway."""
    import sys
    from rl.dv_host import import_d4rl
    pkg = tmp_path / "d4rl"
    (pkg / "pointmaze").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "pointmaze" / "__init__.py").write_text("REGISTERED = True\n")
    for name in [m for m in sys.modules if m == "d4rl" or m.startswith("d4rl.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path))
    import_d4rl()
    assert sys.modules["d4rl.pointmaze"].REGISTERED
    sys.modules.pop("d4rl.pointmaze", None)
    sys.modules.pop("d4rl", None)
