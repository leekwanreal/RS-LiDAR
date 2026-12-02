"""Closed-form LiDAR lookahead guidance as a pure function, for any variance-preserving diffusion model.

Same mathematics as `FKDStableDiffusionPipeline.get_sample_guide` (fkd_diffusers/fkd_pipeline_sd.py), written
for a generic forward process x_t = alpha_t x_0 + sigma_t eps (for SD: alpha_t = sqrt(abar_t),
sigma_t = sqrt(1 - abar_t)). With K lookahead candidates x_0^k and their scores r_k:

    potential_k = -||x_t - alpha_t x_0^k||^2 / (2 sigma_t^2),
    w = softmax(potential),  w_r = softmax(lam * r + potential),
    delta_eps = sigma_t * alpha_t / sigma_t^2 * sum_k (w_r,k - w_k) x_0^k = (alpha_t / sigma_t) * sum_k (...),

and the guided noise prediction is eps - scale * delta_eps (in SD: noise_pred -= sqrt(1 - abar) * scale * guide).
`mask` (1 = free coordinate) restricts the distance and the guidance to the coordinates the model generates,
e.g. excludes the fixed first state of a plan.
"""
from typing import Optional

import torch


def lidar_delta_eps(
    x_t: torch.Tensor,
    cands: torch.Tensor,
    rewards: torch.Tensor,
    lam: float,
    alpha_t: float,
    sigma_t: float,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """x_t [B, *S]; cands [B, K, *S] or [K, *S]; rewards [B, K] or [K]; mask broadcastable to S.

    Returns delta_eps [B, *S] in the dtype of x_t (computed in fp32).
    """
    B = x_t.shape[0]
    S = x_t.shape[1:]
    xt = x_t.float().unsqueeze(1)                       # [B, 1, *S]
    c = cands.float()
    if c.dim() == len(S) + 1:                           # shared candidates [K, *S]
        c = c.unsqueeze(0)                              # [1, K, *S]
    r = rewards.float()
    if r.dim() == 1:
        r = r.unsqueeze(0)                              # [1, K]
    m = None
    if mask is not None:  # broadcast to the sample shape S; trailing-dimension broadcasting covers [B, K, *S]
        m = mask.to(device=x_t.device, dtype=torch.float32).expand(S)
    diff = xt - alpha_t * c
    if m is not None:
        diff = diff * m
    red = tuple(range(2, 2 + len(S)))
    potential = -(diff ** 2).sum(dim=red) / (2.0 * sigma_t ** 2)          # [B, K]
    w = torch.softmax(potential, dim=1)
    w_r = torch.softmax(lam * r + potential, dim=1)
    dw = (w_r - w).reshape(w.shape + (1,) * len(S))                      # [B, K, 1...]
    g = (dw * c).sum(dim=1)                                              # [B, *S]
    if g.shape[0] != B:
        g = g.expand((B,) + tuple(S))
    if m is not None:
        g = g * m
    return ((alpha_t / sigma_t) * g).to(x_t.dtype)
