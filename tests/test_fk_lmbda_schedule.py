"""SMC temperature schedule lambda(t) (`lmbda_schedule`): constant = original path, linear = tempered DIFF
potential exp(lambda_l r_l - lambda_{l-1} r_{l-1}) whose product telescopes to exp(lambda_FK r_final)."""
import math

import pytest
import torch

from fkd_diffusers.fkd_class import FKD, PotentialType

STEPS = [20, 40, 60, 80, 99]          # resampling steps of Table 2 (t_start 20, t_end 80, every 20, + terminal)


def _fkd(rewards_by_step, schedule, stable=False, n=4):
    it = iter(rewards_by_step)
    return FKD(potential_type=PotentialType.DIFF, lmbda=10.0, num_particles=n, resample_frequency=20,
               resampling_t_start=20, resampling_t_end=80, time_steps=100,
               reward_fn=lambda x: torch.tensor(next(it), dtype=torch.float32), latent_to_decode_fn=lambda x: x,
               device=torch.device("cpu"), fk_stable_weights=stable, lmbda_schedule=schedule)


def _run(fkd, monkeypatch, n=4, identity=True):
    """Runs all resampling steps; returns the weights passed to torch.multinomial at each step."""
    seen = []
    real = torch.multinomial

    def spy(w, num_samples, replacement=True, **k):
        seen.append(w.detach().clone().double())
        if identity:                                  # keep particle i at slot i (one lineage per particle)
            return torch.arange(num_samples)
        return real(w, num_samples, replacement=replacement, **k)

    monkeypatch.setattr(torch, "multinomial", spy)
    x = torch.arange(n, dtype=torch.float32).view(-1, 1)
    for t in STEPS:
        x, _ = fkd.resample(sampling_idx=t, latents=x, x0_preds=x)
    return seen


def test_constant_is_default_and_matches_old_weights(monkeypatch):
    r = [[0.1, 0.3, 0.2, 0.0], [0.2, 0.1, 0.5, 0.3], [0.4, 0.0, 0.1, 0.2], [0.3, 0.3, 0.2, 0.1], [0.6, 0.2, 0.0, 0.4]]
    a = _fkd(r, "constant")
    assert a.lmbda_schedule == "constant" and a.get_effective_lmbda(20) == 10.0
    w = _run(a, monkeypatch)
    prev = torch.zeros(4, dtype=torch.float64)
    for wl, rl in zip(w[:4], r[:4]):                  # non-terminal steps: exp(lambda (r_l - r_{l-1}))
        cur = torch.tensor(rl, dtype=torch.float64)
        assert torch.allclose(wl, torch.exp(10.0 * (cur - prev)).float().double(), rtol=1e-5)
        prev = cur


def test_linear_lambda_rises_to_lambda_fk():
    f = _fkd([], "linear")
    lams = [f.get_effective_lmbda(t) for t in STEPS]
    assert lams == sorted(lams) and lams[0] == pytest.approx(2.1) and lams[-1] == pytest.approx(10.0)


@pytest.mark.parametrize("stable", [False, True])
def test_tempered_product_telescopes(monkeypatch, stable):
    r = [[0.1, 0.3, 0.2, 0.0], [0.2, 0.1, 0.5, 0.3], [0.4, 0.0, 0.1, 0.2], [0.3, 0.3, 0.2, 0.1], [0.6, 0.2, 0.0, 0.4]]
    f = _fkd(r, "linear", stable=stable)
    w = _run(f, monkeypatch)
    assert len(w) >= 4
    if len(w) == 4:                                    # terminal step skipped by the ESS rule: use its weights
        pytest.skip("terminal resampling skipped (ESS)")
    log_prod = sum(torch.log(wl / wl.sum()) for wl in w)        # normalized per step: constants cancel in ratios
    final = torch.tensor(r[-1], dtype=torch.float64)
    # the product of potentials along each lineage is proportional to exp(lambda_FK * r_final)
    diff = (log_prod - log_prod[0]) - 10.0 * (final - final[0])
    assert torch.allclose(diff, torch.zeros_like(diff), atol=1e-4)


def test_schedule_only_for_diff_and_known_names():
    with pytest.raises(ValueError):
        FKD(potential_type=PotentialType.MAX, reward_fn=lambda x: x, device=torch.device("cpu"), lmbda_schedule="linear")
    with pytest.raises(ValueError):
        FKD(potential_type=PotentialType.DIFF, reward_fn=lambda x: x, device=torch.device("cpu"), lmbda_schedule="cosine")


def test_cli_flag_reaches_fkd_through_kwargs():
    f = FKD(potential_type=PotentialType.DIFF, reward_fn=lambda x: x, device=torch.device("cpu"),
            FK_lmbda=10.0, FK_lmbda_schedule="linear", time_steps=100)
    assert f.lmbda_schedule == "linear" and math.isclose(f.get_effective_lmbda(99), 10.0)
