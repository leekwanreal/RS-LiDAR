"""Closed-loop D4RL evaluation of one planning arm of a trained DV run (MCSS / softmax / LiDAR / SMC x score type).

Writes one JSON line per episode to <out_dir>/<arm tag>.jsonl (resumable: finished episodes are skipped) and a
summary <arm tag>.summary.json. Episodes are identified by integer ids; use disjoint id ranges for development
(parameter choice) and test runs (--episode_start). All arms with the same --base_seed and episode ids share the
per-step planner / inverse-dynamics noise (common random numbers).

Usage (from the repo root, in the D4RL environment):
  python -m experiments.rl_eval --run_dir .../kitchen-partial-v0/stride4/seed0 --task kitchen-partial-v0 \
      --host mcss --score rs --N 500 --sigma 0.2 --episodes 100 --episode_start 0 --out_dir .../eval
"""
import argparse
import json
import os


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run_dir", required=True, help="directory with planner/critic/policy checkpoints")
    p.add_argument("--task", required=True)
    p.add_argument("--stride", type=int, default=None)
    p.add_argument("--host", default="mcss", choices=["mcss", "softmax", "lidar", "smc"])
    p.add_argument("--score", default="raw", choices=["raw", "rs", "ens_mean", "lcb", "noisecritic"])
    p.add_argument("--N", type=int, default=None, help="candidates (mcss/softmax) or particles (smc); default: DV's N")
    p.add_argument("--sigma", type=float, default=0.0, help="smoothing radius (std units); sigma_init for RS-SMC")
    p.add_argument("--M", type=int, default=4)
    p.add_argument("--corr_len", type=float, default=0.0,
                   help="smoothing noise correlated along the plan's time axis (std of the kernel, in plan steps); "
                        "0 = i.i.d. noise")
    p.add_argument("--lam", type=float, default=100.0)
    p.add_argument("--scale", type=float, default=0.3)
    p.add_argument("--t_end", type=float, default=0.2)
    p.add_argument("--K", type=int, default=50)
    p.add_argument("--lookahead_steps", type=int, default=5)
    p.add_argument("--kappa", type=float, default=1.0)
    p.add_argument("--lam_fk", type=float, default=10.0)
    p.add_argument("--resample_steps", default="4,8,12,16")
    p.add_argument("--extra_critics", default="", help="comma-separated critic checkpoints (ensemble members)")
    p.add_argument("--noise_critic", default="", help="critic checkpoint trained with noise augmentation")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--episode_start", type=int, default=0)
    p.add_argument("--block", type=int, default=50, help="episodes run in lockstep")
    p.add_argument("--base_seed", type=int, default=100)
    p.add_argument("--max_steps", type=int, default=None, help="cap episode length (smoke tests only)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--cleandiffuser_root", default=None)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    import numpy as np
    import torch

    from rl.dv_host import DVHost, add_cleandiffuser_path, task_config
    add_cleandiffuser_path(args.cleandiffuser_root)
    from rl.d4rl_eval import Arm, run_arm

    cfg = task_config(args.task, args.stride)
    dev = args.device if torch.cuda.is_available() else "cpu"
    critic_paths = [os.path.join(args.run_dir, f"critic_ckpt_{cfg['critic_ckpt']}.pt")]
    critic_idx = [0]
    extra = [p for p in args.extra_critics.split(",") if p]
    if args.score in ("ens_mean", "lcb"):
        critic_paths += extra
        critic_idx = list(range(len(critic_paths)))
        assert len(critic_idx) >= 2, "ensemble scores need --extra_critics"
    if args.score == "noisecritic":
        assert args.noise_critic, "--noise_critic is required"
        critic_paths = [args.noise_critic]
    host = DVHost(cfg, args.run_dir, dev, critic_paths=critic_paths)
    arm = Arm(host=args.host, score=args.score, N=args.N or cfg["n_default"], sigma=args.sigma, M=args.M,
              corr_len=args.corr_len,
              lam=args.lam, scale=args.scale, t_end=args.t_end, K=args.K, lookahead_steps=args.lookahead_steps,
              kappa=args.kappa, lam_fk=args.lam_fk,
              resample_steps=[int(s) for s in args.resample_steps.split(",") if s], critic_idx=critic_idx)
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, arm.tag() + ".jsonl")
    eps = list(range(args.episode_start, args.episode_start + args.episodes))
    recs = run_arm(host, arm, out, eps, args.block, args.base_seed, args.max_steps)
    recs = [r for r in recs if r["episode"] in set(eps)]
    s = np.array([r["score"] for r in recs])
    summary = dict(arm=arm.tag(), task=args.task, run_dir=args.run_dir, n=len(recs), mean_score=float(s.mean()),
                   std_score=float(s.std()), success_rate=float(np.mean([r["success"] for r in recs])),
                   mean_selected_value=float(np.nanmean([r["mean_selected_value"] or np.nan for r in recs])),
                   mean_exec_dev=float(np.nanmean([r["mean_exec_dev"] or np.nan for r in recs])),
                   episode_start=args.episode_start, base_seed=args.base_seed, args=vars(args))
    with open(os.path.join(args.out_dir, arm.tag() + ".summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: summary[k] for k in ("arm", "n", "mean_score", "success_rate", "mean_selected_value")}))


if __name__ == "__main__":
    main()
