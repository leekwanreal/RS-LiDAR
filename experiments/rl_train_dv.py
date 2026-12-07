"""Train Diffusion Veteran (planner + horizon critic + diffusion inverse dynamics) on D4RL, resumable on Colab.

Same models, data, losses, optimizers and schedules as CleanDiffuser `pipelines/veteran_d4rl_*.py` (MCSS, separate
pipeline, diffusion inverse dynamics); checkpoints use DV's file names (planner_ckpt_<k>.pt, critic_ckpt_<k>.pt,
policy_ckpt_<k>.pt every --save_every steps). Adds a full resume state (models, EMA, optimizers, schedulers, step,
RNG) written every --resume_every steps, so a disconnected Colab session continues where it stopped.

--critic_only trains one extra horizon critic (ensemble member, --critic_seed) on the planner dataset with DV's
critic recipe (Adam 3e-4, cosine schedule over the planner's 1M steps, checkpoint at --critic_steps = 200k), and
--noise_aug_sigma s adds Gaussian noise of std s (normalized units, planned states only, clipped to the data range)
to the critic input during training (training-time smoothing baseline, cf. TD3 target policy smoothing).

Usage (from the repo root, in the D4RL environment):
  python -m experiments.rl_train_dv --task kitchen-partial-v0 --seed 0 --out_root /content/drive/MyDrive/RS-LiDAR/rl_runs
  python -m experiments.rl_train_dv --task kitchen-partial-v0 --seed 0 --out_root ... --critic_only --critic_seed 1
"""
import argparse
import os
import random
import time


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--task", required=True)
    p.add_argument("--seed", type=int, default=0, help="training seed of the DV run")
    p.add_argument("--stride", type=int, default=None, help="override the task stride (e.g. 1, the DV* setting)")
    p.add_argument("--out_root", required=True)
    p.add_argument("--steps", type=int, default=None, help="gradient steps (default: DV's 1,000,000)")
    p.add_argument("--save_every", type=int, default=100_000)
    p.add_argument("--resume_every", type=int, default=10_000)
    p.add_argument("--log_every", type=int, default=1000)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--critic_only", action="store_true")
    p.add_argument("--critic_seed", type=int, default=1)
    p.add_argument("--critic_steps", type=int, default=200_000)
    p.add_argument("--noise_aug_sigma", type=float, default=0.0)
    p.add_argument("--noise_aug_corr_len", type=float, default=0.0,
                   help="noise augmentation correlated along the plan's time axis (0 = i.i.d.), as chosen in the pilot")
    p.add_argument("--cleandiffuser_root", default=None)
    return p


def _rng_state():
    import numpy as np
    import torch
    st = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "random": random.getstate()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st):
    import numpy as np
    import torch
    # The resume file is read with torch.load(map_location=<cuda>), which moves these ByteTensors to the GPU, while
    # the RNG setters only accept CPU ByteTensors.
    torch.set_rng_state(st["torch"].cpu())
    np.random.set_state(st["numpy"])
    random.setstate(st["random"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in st["cuda"]])


def _atomic_save(obj, path):
    import torch
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main(argv=None):
    args = build_parser().parse_args(argv)
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from torch.utils.data import DataLoader

    from rl.dv_host import (add_cleandiffuser_path, build_critic, build_planner, build_policy, make_datasets,
                            normalized_bounds, run_dir, task_config)
    add_cleandiffuser_path(args.cleandiffuser_root)
    from cleandiffuser.dataset.dataset_utils import loop_dataloader, loop_two_dataloaders

    cfg = task_config(args.task, args.stride)
    out = run_dir(args.out_root, args.task, cfg["stride"], args.seed)
    os.makedirs(out, exist_ok=True)
    dev = args.device if torch.cuda.is_available() else "cpu"
    seed = args.seed if not args.critic_only else 10_000 * (args.critic_seed + 1) + args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    planner_ds, policy_ds = make_datasets(cfg)
    D, A = planner_ds.o_dim, planner_ds.a_dim
    stats = os.path.join(out, "data_stats.npz")       # read by rl.dv_host.DVHost at evaluation time
    if not os.path.exists(stats):
        nrm = planner_ds.get_normalizer()
        b0 = normalized_bounds(planner_ds, nrm)
        np.savez(stats, mean=nrm.mean, std=nrm.std, lo=b0["lo"], hi=b0["hi"], nonconst=b0["nonconst"], o_dim=D, a_dim=A)
    mk = lambda ds: DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=args.num_workers,
                               pin_memory=True, drop_last=True)
    total = args.steps or cfg["planner_diffusion_gradient_steps"]

    critic = build_critic(D, cfg, dev)
    critic_optim = torch.optim.Adam(critic.parameters(), lr=cfg["critic_learning_rate"])
    critic_sched = CosineAnnealingLR(critic_optim, total)

    if args.critic_only:
        tag = f"critic_s{args.critic_seed}" + (f"_noise{args.noise_aug_sigma:g}" if args.noise_aug_sigma > 0 else "") \
            + (f"_c{args.noise_aug_corr_len:g}" if args.noise_aug_sigma > 0 and args.noise_aug_corr_len > 0 else "")
        resume_path = os.path.join(out, f"resume_{tag}.pt")
        b = normalized_bounds(planner_ds, planner_ds.get_normalizer())
        H = cfg["horizon"]
        lo = torch.tensor(b["lo"], device=dev).expand(H, D)
        hi = torch.tensor(b["hi"], device=dev).expand(H, D)
        mask = torch.zeros(H, D, device=dev)
        mask[1:] = torch.tensor(b["nonconst"], device=dev)
        step = 0
        if os.path.exists(resume_path):
            st = torch.load(resume_path, map_location=dev)
            critic.load_state_dict(st["critic"]); critic_optim.load_state_dict(st["optim"])
            critic_sched.load_state_dict(st["sched"]); step = st["step"]; _set_rng_state(st["rng"])
            print(f"resumed {tag} at step {step}")
        critic.train()
        acc, t0 = 0.0, time.time()
        for batch in loop_dataloader(mk(planner_ds)):
            if step >= args.critic_steps:
                break
            x = batch["obs"]["state"].to(dev)
            y = batch["val"].to(dev)
            if args.noise_aug_sigma > 0:
                if args.noise_aug_corr_len > 0:
                    from rs_box_smoothing import smooth_time_noise
                    u = smooth_time_noise(x.shape, args.noise_aug_corr_len, None, x.device, x.dtype)
                else:
                    u = torch.randn_like(x)
                xn = x + args.noise_aug_sigma * u * mask
                x = torch.where(mask.bool().expand_as(x), torch.minimum(torch.maximum(xn, lo), hi), x)
            loss = F.mse_loss(critic(x), y)
            critic_optim.zero_grad(); loss.backward(); critic_optim.step(); critic_sched.step()
            acc += loss.item(); step += 1
            if step % args.log_every == 0:
                print(f"[{tag}] step {step} loss {acc / args.log_every:.5f} ({time.time() - t0:.0f}s)", flush=True)
                acc = 0.0
            if step % args.resume_every == 0 or step == args.critic_steps:
                _atomic_save({"critic": critic.state_dict(), "optim": critic_optim.state_dict(),
                              "sched": critic_sched.state_dict(), "step": step, "rng": _rng_state()}, resume_path)
        _atomic_save({"critic": critic.state_dict()}, os.path.join(out, f"{tag}_ckpt_{args.critic_steps}.pt"))
        print("done", tag)
        return

    planner = build_planner(D, cfg, dev)
    policy = build_policy(D, A, cfg, dev)
    planner_sched = CosineAnnealingLR(planner.optimizer, total)
    policy_steps = args.steps or cfg["policy_diffusion_gradient_steps"]
    policy_sched = CosineAnnealingLR(policy.optimizer, policy_steps)
    resume_path = os.path.join(out, "resume_full.pt")
    step = 0
    if os.path.exists(resume_path):
        st = torch.load(resume_path, map_location=dev)
        planner.model.load_state_dict(st["planner"]); planner.model_ema.load_state_dict(st["planner_ema"])
        planner.optimizer.load_state_dict(st["planner_optim"]); planner_sched.load_state_dict(st["planner_sched"])
        critic.load_state_dict(st["critic"]); critic_optim.load_state_dict(st["critic_optim"])
        critic_sched.load_state_dict(st["critic_sched"])
        policy.model.load_state_dict(st["policy"]); policy.model_ema.load_state_dict(st["policy_ema"])
        policy.optimizer.load_state_dict(st["policy_optim"]); policy_sched.load_state_dict(st["policy_sched"])
        step = st["step"]; _set_rng_state(st["rng"])
        print(f"resumed full training at step {step}")
    planner.train(); critic.train(); policy.train()
    log = {"planner": 0.0, "critic": 0.0, "policy": 0.0}
    t0 = time.time()
    for pb, qb in loop_two_dataloaders(mk(planner_ds), mk(policy_ds)):
        if step >= total and step >= policy_steps:
            break
        x = pb["obs"]["state"].to(dev)
        val = pb["val"].to(dev)
        qobs = qb["obs"]["state"].to(dev)
        qact = qb["act"].to(dev)
        if step < total:
            log["planner"] += planner.update(x)["loss"]
            planner_sched.step()
            v = critic(x)
            closs = F.mse_loss(v, val)
            critic_optim.zero_grad(); closs.backward(); critic_optim.step(); critic_sched.step()
            log["critic"] += closs.item()
        if step < policy_steps:
            log["policy"] += policy.update(qact[:, 0], torch.cat([qobs[:, 0], qobs[:, 1]], dim=-1))["loss"]
            policy_sched.step()
        step += 1
        if step % args.log_every == 0:
            print(f"step {step} " + " ".join(f"{k} {v / args.log_every:.5f}" for k, v in log.items())
                  + f" ({time.time() - t0:.0f}s)", flush=True)
            log = {k: 0.0 for k in log}
        if step % args.save_every == 0:
            planner.save(os.path.join(out, f"planner_ckpt_{step}.pt"))
            _atomic_save({"critic": critic.state_dict()}, os.path.join(out, f"critic_ckpt_{step}.pt"))
            policy.save(os.path.join(out, f"policy_ckpt_{step}.pt"))
        if step % args.resume_every == 0:
            _atomic_save({
                "planner": planner.model.state_dict(), "planner_ema": planner.model_ema.state_dict(),
                "planner_optim": planner.optimizer.state_dict(), "planner_sched": planner_sched.state_dict(),
                "critic": critic.state_dict(), "critic_optim": critic_optim.state_dict(),
                "critic_sched": critic_sched.state_dict(),
                "policy": policy.model.state_dict(), "policy_ema": policy.model_ema.state_dict(),
                "policy_optim": policy.optimizer.state_dict(), "policy_sched": policy_sched.state_dict(),
                "step": step, "rng": _rng_state()}, resume_path)
    print("done; checkpoints in", out)


if __name__ == "__main__":
    main()
