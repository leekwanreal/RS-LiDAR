"""Diffusion Veteran (DV) host for RS-TTA experiments on D4RL (planner + horizon critic + inverse dynamics).

Builds exactly the networks of CleanDiffuser `pipelines/veteran_d4rl_{kitchen,antmaze,maze2d}.py` (commit pinned in
third_party/CleanDiffuser), loads their checkpoints, and re-implements the planner's sampling loop
(`ContinuousDiffusionSDE.sample`, solvers "ddim" (DV default, deterministic) and "ddpm" (stochastic, for SMC))
with two hooks:
  * LiDAR guidance: eps <- eps - scale * delta_eps(x_t; lookahead candidates, their scores) for t > t_end;
  * SMC resampling of particle groups on the critic score of the Tweedie estimate x0_hat (DIFF potential,
    as FKD with fk_stable_weights; RS-SMC smooths that score with an annealed radius sigma(t)).
Without hooks the loop reproduces `planner.sample` exactly (tests/test_rl_dv_host.py).

Heavy dependencies (gym, d4rl, CleanDiffuser datasets) are imported inside functions, so that this module and
its pure helpers import on any machine. CleanDiffuser must be on sys.path (`add_cleandiffuser_path`).
"""
import os
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import torch

# --------------------------------------------------------------------------- task configuration (DV configs)
COMMON = dict(planner_emb_dim=128, planner_d_model=256, critic_depth=2, planner_sampling_steps=20,
              planner_ema_rate=0.9999, policy_hidden_dim=256, policy_diffusion_steps=10,
              policy_sampling_steps=10, policy_ema_rate=0.995, policy_learning_rate=3e-4,
              critic_learning_rate=3e-4, policy_temperature=0.5, batch_size=128,
              planner_diffusion_gradient_steps=1_000_000, policy_diffusion_gradient_steps=1_000_000,
              critic_ckpt=200_000, planner_ckpt=1_000_000, policy_ckpt=1_000_000)

TASKS: Dict[str, dict] = {
    "kitchen-partial-v0": dict(family="kitchen", horizon=32, stride=4, depth=2, max_path_length=280,
                               n_default=150, rebase=False, discount=0.997),
    "kitchen-mixed-v0": dict(family="kitchen", horizon=32, stride=4, depth=2, max_path_length=280,
                             n_default=150, rebase=False, discount=0.997),
    "antmaze-medium-play-v2": dict(family="antmaze", horizon=40, stride=25, depth=8, max_path_length=1000,
                                   n_default=50, rebase=True, discount=1.0),
    "antmaze-large-diverse-v2": dict(family="antmaze", horizon=40, stride=25, depth=8, max_path_length=1000,
                                     n_default=50, rebase=True, discount=1.0),
    "maze2d-large-v1": dict(family="maze2d", horizon=32, stride=15, depth=2, max_path_length=800,
                            n_default=50, rebase=True, discount=1.0),
}


def task_config(env_name: str, stride: Optional[int] = None) -> dict:
    cfg = dict(COMMON)
    cfg.update(TASKS[env_name])
    cfg["env_name"] = env_name
    if stride is not None:
        cfg["stride"] = int(stride)
    return cfg


def add_cleandiffuser_path(root: Optional[str] = None) -> str:
    """Put the vendored CleanDiffuser on sys.path (default: env CLEANDIFFUSER_ROOT or ../third_party/CleanDiffuser)."""
    root = root or os.environ.get("CLEANDIFFUSER_ROOT") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "third_party", "CleanDiffuser")
    if root not in sys.path:
        sys.path.insert(0, root)
    return root


def run_dir(base: str, env_name: str, stride: int, seed: int) -> str:
    return os.path.join(base, env_name, f"stride{stride}", f"seed{seed}")


# --------------------------------------------------------------------------- datasets (need gym + d4rl)
def import_d4rl():
    """Import d4rl and make sure the maze2d environments are registered.

    d4rl/__init__.py imports locomotion, hand_manipulation_suite, pointmaze, ... in one try block. Without `mjrl`
    (not installed in our env) hand_manipulation_suite fails first, so pointmaze (maze2d-*) is never registered,
    and with D4RL_SUPPRESS_IMPORT_ERROR=1 nothing is printed. Import pointmaze explicitly."""
    import d4rl  # noqa: F401
    try:
        import d4rl.pointmaze  # noqa: F401  (registers maze2d-*)
    except ImportError as e:
        print(f"[import_d4rl] d4rl.pointmaze not importable ({e}); maze2d tasks unavailable", file=sys.stderr)
    return d4rl


def make_datasets(cfg: dict):
    """planner and policy datasets exactly as in the DV pipelines (returns (planner_ds, policy_ds))."""
    import_d4rl()  # registers the environments
    import gym
    env = gym.make(cfg["env_name"])
    data = env.get_dataset()
    fam, H, m = cfg["family"], cfg["horizon"], cfg["stride"]
    if fam == "kitchen":
        from cleandiffuser.dataset.d4rl_kitchen_dataset import DV_D4RLKitchenSeqDataset as DS
        kw = dict(horizon=H, discount=cfg["discount"], stride=m, center_mapping=True)
        return DS(data, **kw), DS(data, **kw)
    if fam == "antmaze":
        from cleandiffuser.dataset.d4rl_antmaze_dataset import DV_D4RLAntmazeSeqDataset as DS
    else:
        from cleandiffuser.dataset.d4rl_maze2d_dataset import DV_D4RLMaze2DSeqDataset as DS
    kw = dict(horizon=H, discount=cfg["discount"], continous_reward_at_done=True, reward_tune="iql",
              stride=m, center_mapping=True)
    return DS(data, learn_policy=False, **kw), DS(data, learn_policy=True, **kw)


def normalized_bounds(dataset, normalizer) -> Dict[str, np.ndarray]:
    """Per-dimension [lo, hi] of the normalized observations and the mask of non-constant dimensions."""
    obs = np.asarray(dataset.seq_obs).reshape(-1, dataset.o_dim)
    lo, hi = obs.min(0), obs.max(0)
    nonconst = hi - lo > 1e-6          # constant dimensions (e.g. kitchen goal dims) normalize to a single value
    return {"lo": lo.astype(np.float32), "hi": hi.astype(np.float32), "nonconst": nonconst.astype(np.float32)}


# --------------------------------------------------------------------------- networks (same as DV pipelines)
def build_planner(obs_dim: int, cfg: dict, device: str):
    from cleandiffuser.diffusion import ContinuousDiffusionSDE
    from cleandiffuser.nn_diffusion import DiT1d
    H = cfg["horizon"]
    nn_diffusion = DiT1d(obs_dim, emb_dim=cfg["planner_emb_dim"], d_model=cfg["planner_d_model"],
                         n_heads=cfg["planner_d_model"] // 64, depth=cfg["depth"], timestep_emb_type="fourier")
    fix_mask = torch.zeros((H, obs_dim))
    fix_mask[0, :obs_dim] = 1.0
    loss_weight = torch.ones((H, obs_dim))
    loss_weight[1] = 1.0  # planner_next_obs_loss_weight
    return ContinuousDiffusionSDE(nn_diffusion, nn_condition=None, fix_mask=fix_mask, loss_weight=loss_weight,
                                  classifier=None, ema_rate=cfg["planner_ema_rate"], device=device,
                                  predict_noise=True, noise_schedule="linear")


def build_critic(obs_dim: int, cfg: dict, device: str):
    from cleandiffuser.utils import DVHorizonCritic
    return DVHorizonCritic(obs_dim, emb_dim=cfg["planner_emb_dim"], d_model=cfg["planner_d_model"],
                           n_heads=cfg["planner_d_model"] // 64, depth=cfg["critic_depth"],
                           norm_type="pre").to(device)


def build_policy(obs_dim: int, act_dim: int, cfg: dict, device: str):
    from cleandiffuser.diffusion import DiscreteDiffusionSDE
    from cleandiffuser.nn_condition import IdentityCondition
    from cleandiffuser.nn_diffusion import DVInvMlp
    nn_diffusion = DVInvMlp(obs_dim, act_dim, emb_dim=64, hidden_dim=cfg["policy_hidden_dim"],
                            timestep_emb_type="positional").to(device)
    nn_condition = IdentityCondition(dropout=0.0).to(device)
    return DiscreteDiffusionSDE(nn_diffusion, nn_condition, predict_noise=True,
                                optim_params={"lr": cfg["policy_learning_rate"]},
                                x_max=+1.0 * torch.ones((1, act_dim), device=device),
                                x_min=-1.0 * torch.ones((1, act_dim), device=device),
                                diffusion_steps=cfg["policy_diffusion_steps"], ema_rate=cfg["policy_ema_rate"],
                                device=device)


# --------------------------------------------------------------------------- sampling loop with hooks
@dataclass
class LidarHook:
    """LiDAR guidance: candidates [B, K, H, D] and their scores [B, K]; applied while t > t_end."""
    cands: torch.Tensor
    scores: torch.Tensor
    lam: float
    scale: float
    t_end: float = 0.2
    mask: Optional[torch.Tensor] = None   # [H, D], 1 = free coordinate (row 0 = observed state is 0)


@dataclass
class SMCHook:
    """SMC over groups of `n_particles` consecutive samples, DIFF potential exp(lam (r_now - r_prev))."""
    score_fn: Callable[[torch.Tensor, int], torch.Tensor]   # (x0_hat [B*N, H, D], loop index j) -> [B*N]
    n_particles: int
    lam: float
    resample_steps: List[int] = field(default_factory=lambda: [4, 8, 12, 16])
    generator: Optional[torch.Generator] = None
    n_resamples: int = 0


def psi_schedule(planner, sample_steps: int) -> List[float]:
    """psi = sigma_t / alpha_t at loop index j = 0..sample_steps-1 (j = sample_steps: final sample, psi ~ 0)."""
    from cleandiffuser.utils import SUPPORTED_SAMPLING_STEP_SCHEDULE
    sched = SUPPORTED_SAMPLING_STEP_SCHEDULE["uniform_continuous"](planner.t_diffusion, sample_steps)
    alphas, sigmas = planner.noise_schedule_funcs["forward"](sched, **(planner.noise_schedule_params or {}))
    psi = [float(sigmas[i] / alphas[i]) for i in reversed(range(1, sample_steps + 1))]
    return psi + [float(sigmas[0] / alphas[0])]


def sample_plans(planner, prior: torch.Tensor, sample_steps: int = 20, solver: str = "ddim",
                 use_ema: bool = True, temperature: float = 1.0, generator: Optional[torch.Generator] = None,
                 lidar: Optional[LidarHook] = None, smc: Optional[SMCHook] = None,
                 x_init: Optional[torch.Tensor] = None):
    """Copy of `ContinuousDiffusionSDE.sample` (no CFG/CG, uniform_continuous schedule) with LiDAR/SMC hooks.

    prior: [n, H, D] with the observed first state in prior[:, 0]. Initial and DDPM noise come from `generator`
    (None = global RNG, which reproduces `planner.sample` exactly). With `smc`, the final plans of each group
    are resampled once more on the final score, and the returned plan of a group is particle 0.
    Returns (x0 [n, H, D], info dict).
    """
    from cleandiffuser.utils import SUPPORTED_SAMPLING_STEP_SCHEDULE
    assert solver in ("ddim", "ddpm")
    model = planner.model_ema if use_ema else planner.model
    dev = planner.device
    prior = prior.to(dev)
    fix = planner.fix_mask
    if x_init is not None:
        xt = x_init.to(dev, prior.dtype) * temperature
    elif generator is None:
        xt = torch.randn_like(prior) * temperature
    else:
        xt = torch.randn(prior.shape, generator=generator, device=dev, dtype=prior.dtype) * temperature
    xt = xt * (1.0 - fix) + prior * fix

    sched = SUPPORTED_SAMPLING_STEP_SCHEDULE["uniform_continuous"](planner.t_diffusion, sample_steps)
    alphas, sigmas = planner.noise_schedule_funcs["forward"](sched, **(planner.noise_schedule_params or {}))
    stds = torch.zeros((sample_steps + 1,), device=dev)
    stds[1:] = sigmas[:-1] / sigmas[1:] * (1 - (alphas[1:] / alphas[:-1]) ** 2).sqrt()

    info = {"n_resamples": 0}
    r_prev = None
    if smc is not None:
        assert prior.shape[0] % smc.n_particles == 0
        r_prev = torch.zeros(prior.shape[0], device=dev)

    for j, i in enumerate(reversed(range(1, sample_steps + 1))):
        t = torch.full((prior.shape[0],), float(sched[i]), dtype=torch.float32, device=dev)
        pred, _ = planner.guided_sampling(xt, t, alphas[i], sigmas[i], model, None, 1.0, None, 0.0, False)
        pred = planner.clip_prediction(pred, xt, alphas[i], sigmas[i])
        eps = pred  # predict_noise=True for DV
        if lidar is not None and float(sched[i]) > lidar.t_end and lidar.scale != 0.0:
            from lidar_guidance_core import lidar_delta_eps
            eps = eps - lidar.scale * lidar_delta_eps(xt, lidar.cands, lidar.scores, lidar.lam,
                                                      float(alphas[i]), float(sigmas[i]), lidar.mask)
        x_theta = (xt - sigmas[i] * eps) / alphas[i]

        if smc is not None and j in smc.resample_steps:
            idx, r_new = _smc_resample(smc, x_theta, j, r_prev)
            xt, x_theta, eps, r_prev = xt[idx], x_theta[idx], eps[idx], r_new[idx]
            info["n_resamples"] += 1

        if solver == "ddpm":
            xt = (alphas[i - 1] / alphas[i]) * (xt - sigmas[i] * eps) + \
                 (sigmas[i - 1] ** 2 - stds[i] ** 2 + 1e-8).sqrt() * eps
            if i > 1:
                noise = torch.randn_like(xt) if generator is None else torch.randn(
                    xt.shape, generator=generator, device=dev, dtype=xt.dtype)
                xt = xt + stds[i] * noise
        else:
            xt = alphas[i - 1] * ((xt - sigmas[i] * eps) / alphas[i]) + sigmas[i - 1] * eps
        xt = xt * (1.0 - fix) + prior * fix

    if smc is not None:  # final resampling on the final sample (sigma = 0 by the annealed schedule)
        idx, _ = _smc_resample(smc, xt, sample_steps, r_prev)
        xt = xt[idx]
        info["n_resamples"] += 1
    return xt, info


def _smc_resample(smc: SMCHook, x0_hat: torch.Tensor, j: int, r_prev: torch.Tensor):
    """Multinomial resampling within each group of n_particles with weights exp(lam (r - r_prev)) (stable form)."""
    r = smc.score_fn(x0_hat, j).reshape(-1).float()
    n = smc.n_particles
    G = r.shape[0] // n
    logw = (smc.lam * (r - r_prev)).view(G, n)
    logw = torch.nan_to_num(logw, nan=float("-inf"))
    w = torch.exp(logw - logw.max(dim=1, keepdim=True).values)
    pick = torch.multinomial(w, n, replacement=True, generator=smc.generator)     # [G, n]
    idx = (pick + torch.arange(G, device=pick.device).unsqueeze(1) * n).reshape(-1)
    return idx, r


# --------------------------------------------------------------------------- host
class _Gauss:
    """Same arithmetic as CleanDiffuser's GaussianNormalizer, from cached mean / std."""

    def __init__(self, mean, std):
        self.mean, self.std = np.asarray(mean), np.asarray(std)

    def normalize(self, x):
        return (x - self.mean) / self.std

    def unnormalize(self, x):
        return x * self.std + self.mean


class DVHost:
    """Loads a trained DV run and exposes planning primitives on normalized observations."""

    def __init__(self, cfg: dict, ckpt_dir: str, device: str = "cuda", critic_paths: Optional[List[str]] = None,
                 datasets=None):
        self.cfg, self.device = cfg, device
        cache = os.path.join(ckpt_dir, "data_stats.npz")   # normalizer + bounds, so evaluation skips the dataset
        if datasets is None and os.path.exists(cache):
            z = np.load(cache)
            self.normalizer = _Gauss(z["mean"], z["std"])
            self.obs_dim, self.act_dim = int(z["o_dim"]), int(z["a_dim"])
            b = {"lo": z["lo"], "hi": z["hi"], "nonconst": z["nonconst"]}
        else:
            planner_ds, _ = datasets if datasets is not None else make_datasets(cfg)
            self.normalizer = planner_ds.get_normalizer()
            self.obs_dim, self.act_dim = planner_ds.o_dim, planner_ds.a_dim
            b = normalized_bounds(planner_ds, self.normalizer)
            try:
                np.savez(cache, mean=self.normalizer.mean, std=self.normalizer.std, lo=b["lo"], hi=b["hi"],
                         nonconst=b["nonconst"], o_dim=self.obs_dim, a_dim=self.act_dim)
            except OSError:
                pass
        H, D = cfg["horizon"], self.obs_dim
        self.lo = torch.tensor(b["lo"], device=device).expand(H, D)
        self.hi = torch.tensor(b["hi"], device=device).expand(H, D)
        free = torch.ones(H, D, device=device)
        free[0] = 0.0
        self.free_mask = free                                                    # LiDAR distance / guidance
        self.smooth_mask = free * torch.tensor(b["nonconst"], device=device)      # RS perturbation

        self.planner = build_planner(D, cfg, device)
        self.planner.load(os.path.join(ckpt_dir, f"planner_ckpt_{cfg['planner_ckpt']}.pt"))
        self.planner.eval()
        self.policy = build_policy(D, self.act_dim, cfg, device)
        self.policy.load(os.path.join(ckpt_dir, f"policy_ckpt_{cfg['policy_ckpt']}.pt"))
        self.policy.eval()
        paths = critic_paths or [os.path.join(ckpt_dir, f"critic_ckpt_{cfg['critic_ckpt']}.pt")]
        self.critics = []
        for p in paths:
            c = build_critic(D, cfg, device)
            c.load_state_dict(torch.load(p, map_location=device)["critic"])
            c.eval()
            self.critics.append(c)

    # ---- primitives
    def normalize(self, obs: np.ndarray) -> torch.Tensor:
        return torch.tensor(self.normalizer.normalize(obs), device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def critic_score(self, plans: torch.Tensor, which: int = 0, chunk: int = 8192) -> torch.Tensor:
        out = [self.critics[which](plans[s:s + chunk]).reshape(-1) for s in range(0, plans.shape[0], chunk)]
        return torch.cat(out).float()

    def prior(self, obs_norm: torch.Tensor, n_per: int) -> torch.Tensor:
        B = obs_norm.shape[0]
        p = torch.zeros((B * n_per, self.cfg["horizon"], self.obs_dim), device=self.device)
        p[:, 0, :] = obs_norm.unsqueeze(1).repeat(1, n_per, 1).view(-1, self.obs_dim)
        return p

    @torch.no_grad()
    def plan(self, obs_norm: torch.Tensor, n_per: int, generator: Optional[torch.Generator] = None,
             steps: Optional[int] = None, solver: str = "ddim", lidar: Optional[LidarHook] = None,
             smc: Optional[SMCHook] = None, chunk_envs: Optional[int] = None) -> torch.Tensor:
        """Plans [B, n_per, H, D] for B observations (chunked over observations to bound memory).

        The initial noise of all B * n_per samples is drawn first from `generator` (so the draws do not depend
        on the chunking), then sampling runs chunk by chunk.
        """
        steps = steps or self.cfg["planner_sampling_steps"]
        B, H, D = obs_norm.shape[0], self.cfg["horizon"], self.obs_dim
        x_init = torch.randn((B * n_per, H, D), generator=generator, device=self.device) \
            if generator is not None else torch.randn((B * n_per, H, D), device=self.device)
        chunk_envs = chunk_envs or max(1, 25600 // max(1, n_per))
        outs = []
        for s in range(0, B, chunk_envs):
            sl = slice(s, min(B, s + chunk_envs))
            lid = None
            if lidar is not None:
                lid = LidarHook(lidar.cands[sl].repeat_interleave(n_per, 0), lidar.scores[sl].repeat_interleave(n_per, 0),
                                lidar.lam, lidar.scale, lidar.t_end, lidar.mask)
            x, _ = sample_plans(self.planner, self.prior(obs_norm[sl], n_per), steps, solver,
                                generator=generator, lidar=lid, smc=smc,
                                x_init=x_init[sl.start * n_per: sl.stop * n_per])
            outs.append(x.view(-1, n_per, H, D))
        return torch.cat(outs, 0)

    @torch.no_grad()
    def act(self, obs_norm: torch.Tensor, next_state_norm: torch.Tensor) -> np.ndarray:
        """Inverse-dynamics action toward the plan's next waypoint (as in DV, with rebasing for mazes)."""
        o, n = obs_norm.clone(), next_state_norm.clone()
        if self.cfg["rebase"]:
            n[:, :2] -= o[:, :2]
            o[:, :2] = 0
        prior = torch.zeros((o.shape[0], self.act_dim), device=self.device)
        act, _ = self.policy.sample(prior, solver="ddpm", n_samples=o.shape[0],
                                    sample_steps=self.cfg["policy_sampling_steps"],
                                    condition_cfg=torch.cat([o, n], dim=-1), w_cfg=1.0, use_ema=True,
                                    temperature=self.cfg["policy_temperature"])
        return act.cpu().numpy()
