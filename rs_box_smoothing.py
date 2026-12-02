"""Randomized smoothing of a learned score on a box-constrained sample, and candidate selectors.

Domain-agnostic version of the RS-TTA score used outside text-to-image (RL plans, super-resolution):

    R_sigma(x) = (1/M) sum_m R( Pi(x + sigma * mask * u_m) ),   u_m ~ N(0, I),

where `mask` selects the coordinates that are perturbed (e.g. not the observed first state of a plan, not
constant dimensions), and `Pi` clips the perturbed coordinates to [lo, hi] (e.g. the data range in
normalized units, or [-1, 1] for images). Unlike `lookahead_sampling.mc_rewards_loop` and
`FKD._smoothed_rewards`, the smoothing noise is drawn from a dedicated `torch.Generator`, so that smoothing
never shifts the global random stream of the sampler (common random numbers across experimental arms),
and sigma = 0 returns `score_fn(x)` unchanged (no clamping).
"""
from typing import Callable, Optional, Tuple

import torch


def _perturb(x: torch.Tensor, sigma: float, mask: Optional[torch.Tensor], lo, hi,
             generator: Optional[torch.Generator]) -> torch.Tensor:
    u = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
    if mask is not None:
        u = u * mask.to(device=x.device, dtype=x.dtype)
    y = x + sigma * u
    if lo is not None or hi is not None:
        y_clipped = y
        if lo is not None:
            y_clipped = torch.maximum(y_clipped, torch.as_tensor(lo, device=x.device, dtype=x.dtype))
        if hi is not None:
            y_clipped = torch.minimum(y_clipped, torch.as_tensor(hi, device=x.device, dtype=x.dtype))
        if mask is not None:  # clip only the perturbed coordinates; the others stay exactly as given
            m = mask.to(device=x.device, dtype=torch.bool).expand_as(y)
            y = torch.where(m, y_clipped, x)
        else:
            y = y_clipped
    return y


@torch.no_grad()
def box_smoothed_scores(
    x: torch.Tensor,
    score_fn: Callable[[torch.Tensor], torch.Tensor],
    sigma: float,
    M: int = 4,
    lo=None,
    hi=None,
    mask: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Monte Carlo smoothed scores of a batch.

    x: [N, ...] samples; score_fn maps [N, ...] -> [N] (or [N, 1]); mask/lo/hi broadcast to x.shape[1:]
    (or to x). Returns (mean over the M perturbations [N], per-perturbation scores [M, N]).
    sigma <= 0 or M <= 0: returns score_fn(x) as the mean and as a single row.
    """
    if sigma <= 0 or M <= 0:
        s = score_fn(x).reshape(x.shape[0]).float()
        return s, s.unsqueeze(0)
    rows = []
    for _ in range(M):
        rows.append(score_fn(_perturb(x, sigma, mask, lo, hi, generator)).reshape(x.shape[0]).float())
    allm = torch.stack(rows, 0)
    return allm.mean(0), allm


def annealed_sigma(psi_t: float, psi_start: float, psi_end: float, sigma_init: float) -> float:
    """RS-SMC radius schedule of the paper (Eq. 13): affine in psi(t) from sigma_init at psi_start to 0 at psi_end."""
    if psi_start <= psi_end:
        return 0.0
    frac = (psi_t - psi_end) / (psi_start - psi_end)
    return float(sigma_init * min(1.0, max(0.0, frac)))


# ---------------------------------------------------------------- selectors over candidate scores
def select_argmax(scores: torch.Tensor) -> torch.Tensor:
    """scores [B, K] -> index [B] of the highest score (first index on ties)."""
    return torch.argmax(scores, dim=-1)


def select_softmax(scores: torch.Tensor, lam: float, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """scores [B, K] -> index [B] drawn from softmax(lam * scores) (fp32), using the given generator."""
    p = torch.softmax(lam * scores.float(), dim=-1)
    return torch.multinomial(p, 1, generator=generator).squeeze(-1)


def ensemble_mean(scores_ens: torch.Tensor) -> torch.Tensor:
    """scores_ens [E, B, K] -> [B, K]."""
    return scores_ens.mean(0)


def ensemble_lcb(scores_ens: torch.Tensor, kappa: float) -> torch.Tensor:
    """Pessimistic lower confidence bound mean - kappa * std over E critics: [E, B, K] -> [B, K]."""
    return scores_ens.mean(0) - kappa * scores_ens.std(0, unbiased=True)
