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
import math
from typing import Callable, Optional, Tuple

import torch


def smooth_time_noise(shape, corr_len: float, generator: Optional[torch.Generator] = None, device=None,
                      dtype=torch.float32) -> torch.Tensor:
    """Gaussian noise of unit marginal variance that varies smoothly along the time axis (dim -2).

    shape: (..., H, D). i.i.d. N(0, 1) noise on an extended time axis of length H + 2r is convolved along time with
    a Gaussian kernel of standard deviation `corr_len` (in time steps, r = ceil(3 corr_len)) normalised to unit L2
    norm, so every entry is exactly N(0, 1) and entries d steps apart have correlation exp(-d^2 / (4 corr_len^2)).
    Channels (dim -1) stay independent. Used to perturb plans (sequences of states) without making them jagged.
    """
    *lead, H, D = shape
    r = max(1, int(math.ceil(3 * corr_len)))
    t = torch.arange(-r, r + 1, device=device, dtype=torch.float64)
    g = torch.exp(-0.5 * (t / corr_len) ** 2)
    g = (g / g.norm()).to(dtype)
    n = int(math.prod(lead)) if lead else 1
    z = torch.randn((n * D, 1, H + 2 * r), generator=generator, device=device, dtype=dtype)
    u = torch.nn.functional.conv1d(z, g.view(1, 1, -1))                     # [n * D, 1, H]
    return u.view(n, D, H).transpose(1, 2).reshape(*lead, H, D)


def _perturb(x: torch.Tensor, sigma: float, mask: Optional[torch.Tensor], lo, hi,
             generator: Optional[torch.Generator], corr_len: float = 0.0) -> torch.Tensor:
    if corr_len > 0:
        u = smooth_time_noise(x.shape, corr_len, generator, x.device, x.dtype)
    else:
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
    corr_len: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Monte Carlo smoothed scores of a batch.

    x: [N, ...] samples; score_fn maps [N, ...] -> [N] (or [N, 1]); mask/lo/hi broadcast to x.shape[1:]
    (or to x). Returns (mean over the M perturbations [N], per-perturbation scores [M, N]).
    sigma <= 0 or M <= 0: returns score_fn(x) as the mean and as a single row.
    corr_len > 0: the noise is smooth along dim -2 (time axis of a plan [N, H, D], see smooth_time_noise) instead
    of i.i.d.; same marginal standard deviation sigma per entry. corr_len = 0 (default) is the i.i.d. case.
    """
    if sigma <= 0 or M <= 0:
        s = score_fn(x).reshape(x.shape[0]).float()
        return s, s.unsqueeze(0)
    rows = []
    for _ in range(M):
        rows.append(score_fn(_perturb(x, sigma, mask, lo, hi, generator, corr_len)).reshape(x.shape[0]).float())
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
