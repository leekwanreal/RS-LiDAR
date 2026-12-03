"""Closed-loop D4RL evaluation of DV planning arms (MCSS, softmax, LiDAR, SMC) with raw or smoothed critics.

Scoring is the standard one: per-episode return with rewards masked after `done` (no auto-reset), then the D4RL
normalized score x 100 (kitchen return clipped to [0, 4] and antmaze to [0, 1], as DV does; maze2d: env return,
not DV's "sticky success"). A block of B episodes runs in lockstep: all B environments stay in the planning batch
until the block ends (finished ones are frozen), so every arm sees the same batch composition and the same
per-step seeds (common random numbers): planner noise, inverse-dynamics noise, smoothing noise and resampling
noise each come from their own per-step seed.
"""
import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, List, Optional

import numpy as np
import torch

from rs_box_smoothing import (annealed_sigma, box_smoothed_scores, ensemble_lcb, ensemble_mean, select_argmax,
                              select_softmax)
from rl.dv_host import DVHost, LidarHook, SMCHook, psi_schedule

SCORE_CLIP = {"kitchen": (0.0, 4.0), "antmaze": (0.0, 1.0), "maze2d": (None, None)}


@dataclass
class Arm:
    host: str = "mcss"            # mcss | softmax | lidar | smc
    score: str = "raw"            # raw | rs | ens_mean | lcb | noisecritic
    N: int = 150                  # candidates (mcss/softmax) or particles (smc)
    sigma: float = 0.0            # smoothing radius in normalized-state std units (rs); sigma_init for rs-smc
    corr_len: float = 0.0         # 0: i.i.d. smoothing noise; > 0: noise smooth along the plan's time axis
    M: int = 4
    lam: float = 100.0            # softmax / LiDAR temperature
    scale: float = 0.3            # LiDAR guidance scale
    t_end: float = 0.2            # LiDAR guidance active while t > t_end (continuous time in (0, 1])
    K: int = 50                   # LiDAR lookahead candidates
    lookahead_steps: int = 5      # LiDAR lookahead DDIM steps
    kappa: float = 1.0            # LCB pessimism
    lam_fk: float = 10.0          # SMC temperature
    resample_steps: List[int] = field(default_factory=lambda: [4, 8, 12, 16])
    critic_idx: List[int] = field(default_factory=lambda: [0])

    def tag(self) -> str:
        base = f"{self.host}_{self.score}_N{self.N}"
        if self.score == "rs":
            base += f"_s{self.sigma:g}_M{self.M}"
            if self.corr_len > 0:
                base += f"_c{self.corr_len:g}"
        if self.score == "lcb":
            base += f"_k{self.kappa:g}"
        if self.host == "softmax":
            base += f"_lam{self.lam:g}"
        if self.host == "lidar":
            base += f"_K{self.K}_lam{self.lam:g}_sc{self.scale:g}_te{self.t_end:g}"
        if self.host == "smc":
            base += f"_lfk{self.lam_fk:g}"
        return base


def seed_of(*parts: int) -> int:
    s = 0
    for p in parts:
        s = (s * 1_000_003 + int(p)) % (2 ** 62)
    return s


def make_scorer(host: DVHost, arm: Arm, step_seed: int) -> Callable[[torch.Tensor, float], torch.Tensor]:
    """score(plans [n, H, D], sigma) -> [n]; sigma only matters for score == 'rs'."""
    def raw(x, i=0):
        return host.critic_score(x, i)

    def fn(x: torch.Tensor, sigma: float) -> torch.Tensor:
        if arm.score == "raw":
            return raw(x, arm.critic_idx[0])
        if arm.score == "noisecritic":
            return raw(x, arm.critic_idx[0])
        if arm.score in ("ens_mean", "lcb"):
            ens = torch.stack([raw(x, i) for i in arm.critic_idx]).unsqueeze(1)    # [E, 1, n]
            out = ensemble_mean(ens) if arm.score == "ens_mean" else ensemble_lcb(ens, arm.kappa)
            return out.reshape(-1)
        if arm.score == "rs":
            gen = torch.Generator(device=x.device).manual_seed(seed_of(step_seed, 11))
            mean, _ = box_smoothed_scores(x, lambda y: raw(y, arm.critic_idx[0]), sigma, arm.M,
                                          lo=host.lo, hi=host.hi, mask=host.smooth_mask, generator=gen,
                                          corr_len=arm.corr_len)
            return mean
        raise ValueError(arm.score)
    return fn


@torch.no_grad()
def choose_plans(host: DVHost, obs_norm: torch.Tensor, arm: Arm, step_seed: int) -> torch.Tensor:
    """One plan per observation, [B, H, D]."""
    B, H, D = obs_norm.shape[0], host.cfg["horizon"], host.obs_dim
    dev = host.device
    scorer = make_scorer(host, arm, step_seed)
    gen_plan = torch.Generator(device=dev).manual_seed(seed_of(step_seed, 1))
    if arm.host in ("mcss", "softmax"):
        plans = host.plan(obs_norm, arm.N, generator=gen_plan)                       # [B, N, H, D]
        s = scorer(plans.view(-1, H, D), arm.sigma).view(B, arm.N)
        if arm.host == "mcss":
            idx = select_argmax(s)
        else:
            idx = select_softmax(s, arm.lam, torch.Generator(device=dev).manual_seed(seed_of(step_seed, 2)))
        return plans[torch.arange(B, device=dev), idx]
    if arm.host == "lidar":
        cands = host.plan(obs_norm, arm.K, generator=gen_plan, steps=arm.lookahead_steps)   # [B, K, H, D]
        s = scorer(cands.view(-1, H, D), arm.sigma).view(B, arm.K)
        hook = LidarHook(cands=cands, scores=s, lam=arm.lam, scale=arm.scale, t_end=arm.t_end, mask=host.free_mask)
        gen_main = torch.Generator(device=dev).manual_seed(seed_of(step_seed, 3))
        return host.plan(obs_norm, 1, generator=gen_main, lidar=hook)[:, 0]
    if arm.host == "smc":
        steps = host.cfg["planner_sampling_steps"]
        psi = psi_schedule(host.planner, steps)
        first = min(arm.resample_steps)

        def smc_score(x0_hat, j):
            sig = 0.0
            if arm.score == "rs":
                sig = annealed_sigma(psi[j], psi[first], psi[steps], arm.sigma)
            return scorer(x0_hat, sig)
        hook = SMCHook(score_fn=smc_score, n_particles=arm.N, lam=arm.lam_fk, resample_steps=list(arm.resample_steps),
                       generator=torch.Generator(device=dev).manual_seed(seed_of(step_seed, 4)))
        plans = host.plan(obs_norm, arm.N, generator=gen_plan, solver="ddpm", smc=hook,
                          chunk_envs=max(1, 25600 // arm.N))
        return plans[:, 0]
    raise ValueError(arm.host)


def _env_reset(env, seed: int):
    try:
        env.seed(int(seed))
        return env.reset()
    except Exception:
        out = env.reset(seed=int(seed))
        return out[0] if isinstance(out, tuple) else out


def _env_step(env, act):
    out = env.step(act)
    if len(out) == 5:
        obs, rew, term, trunc, info = out
        return obs, rew, bool(term or trunc), info
    return out


def normalized_score(env, family: str, ret: float) -> float:
    lo, hi = SCORE_CLIP[family]
    r = ret if lo is None else float(np.clip(ret, lo, hi))
    return 100.0 * float(env.get_normalized_score(r))


def run_block(host: DVHost, arm: Arm, episode_ids: List[int], base_seed: int,
              max_steps: Optional[int] = None, record_every: int = 0) -> List[dict]:
    """Run len(episode_ids) episodes in lockstep; returns one record per episode.

    record_every > 0: each record also holds the normalized observations visited every `record_every` steps
    ("states", used to build the state bank)."""
    from rl.dv_host import import_d4rl
    import_d4rl()
    import gym
    cfg = host.cfg
    T = max_steps or cfg["max_path_length"]
    envs = [gym.make(cfg["env_name"]) for _ in episode_ids]
    obs = np.stack([_env_reset(e, seed_of(base_seed, ep)) for e, ep in zip(envs, episode_ids)])
    B = len(envs)
    done = np.zeros(B, bool)
    ret = np.zeros(B)
    length = np.zeros(B, int)
    sel_val = [[] for _ in range(B)]
    planned_next = {}  # (env, t + stride) -> planned normalized state
    dev_err = [[] for _ in range(B)]
    states = [[] for _ in range(B)]
    block_seed = seed_of(base_seed, episode_ids[0], len(episode_ids))
    t0 = time.time()
    for t in range(T):
        if done.all():
            break
        step_seed = seed_of(block_seed, t)
        obs_n = host.normalize(obs)
        plan = choose_plans(host, obs_n, arm, step_seed)                          # [B, H, D]
        v = host.critic_score(plan, 0).cpu().numpy()
        torch.manual_seed(seed_of(step_seed, 5))                                  # inverse-dynamics noise
        act = host.act(obs_n, plan[:, 1])
        for b in range(B):
            if done[b]:
                continue
            if record_every and t % record_every == 0:
                states[b].append(obs_n[b].cpu().numpy().tolist())
            sel_val[b].append(float(v[b]))
            key = (b, t + cfg["stride"])
            planned_next[key] = plan[b, 1].cpu().numpy()
            if (b, t) in planned_next:
                real = host.normalize(obs[b:b + 1])[0].cpu().numpy()
                m = host.smooth_mask[1].cpu().numpy() > 0
                dev_err[b].append(float(np.linalg.norm((real - planned_next.pop((b, t)))[m])))
            o2, r, d, _ = _env_step(envs[b], act[b])
            obs[b] = o2
            ret[b] += float(r)
            length[b] += 1
            if d:
                done[b] = True
    secs = time.time() - t0
    fam = cfg["family"]
    recs = []
    for b, ep in enumerate(episode_ids):
        recs.append(dict(episode=int(ep), arm=arm.tag(), ret=float(ret[b]),
                         score=normalized_score(envs[b], fam, ret[b]), success=bool(ret[b] > 0),
                         length=int(length[b]), mean_selected_value=float(np.mean(sel_val[b])) if sel_val[b] else None,
                         mean_exec_dev=float(np.mean(dev_err[b])) if dev_err[b] else None,
                         block_seconds=secs, n_env=B))
        if record_every:
            recs[-1]["states"] = states[b]
    return recs


def run_arm(host: DVHost, arm: Arm, out_jsonl: str, episodes: List[int], block: int, base_seed: int,
            max_steps: Optional[int] = None) -> List[dict]:
    """Resumable: episodes already in out_jsonl are skipped; blocks are written as they finish."""
    done_eps = set()
    if os.path.exists(out_jsonl):
        with open(out_jsonl) as f:
            done_eps = {json.loads(l)["episode"] for l in f if l.strip()}
    todo = [e for e in episodes if e not in done_eps]
    for s in range(0, len(todo), block):
        recs = run_block(host, arm, todo[s:s + block], base_seed, max_steps)
        with open(out_jsonl, "a") as f:
            for r in recs:
                f.write(json.dumps(dict(r, arm_config=asdict(arm))) + "\n")
        print(f"[{arm.tag()}] episodes {todo[s]}..{todo[min(len(todo), s + block) - 1]}: "
              f"mean score {np.mean([r['score'] for r in recs]):.1f} ({recs[0]['block_seconds']:.0f}s)", flush=True)
    with open(out_jsonl) as f:
        return [json.loads(l) for l in f if l.strip()]
