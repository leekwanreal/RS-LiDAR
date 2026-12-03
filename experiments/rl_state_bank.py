"""State bank for the RL mechanism analysis: does the critic's top plan keep its lead under small perturbations?

--collect: run DV's default arm (MCSS, raw critic, default N) on development episodes and store the normalized
           observations visited every --every steps (bank.npy).
--analyze: for each bank state, draw --n_max candidate plans (fixed per-state seed), score them with the raw critic,
           the smoothed critic for every sigma of --sigmas (M = --M), and optional extra critics; then, with
           A = argmax_raw and B = argmax_smoothed(sigma_ref), measure the lead R(A + s u) - R(B + s u) averaged over
           --n_profile perturbations shared by A and B, for every s in --profile_sigmas (the RL analogue of the
           paper's lead-profile table). Scores are kept for every candidate so that selections at any N <= n_max
           (first N candidates) can be recomputed offline. Resumable per state (scores/<idx>.npz).
--summarize: aggregate the per-state files into bank_summary.json.
"""
import argparse
import json
import os


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run_dir", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--stride", type=int, default=None)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--analyze", action="store_true")
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--episodes", type=int, default=20, help="development episodes for --collect")
    p.add_argument("--episode_start", type=int, default=900_000, help="dev ids, disjoint from test ids")
    p.add_argument("--every", type=int, default=10)
    p.add_argument("--max_states", type=int, default=2000)
    p.add_argument("--n_max", type=int, default=500)
    p.add_argument("--sigmas", default="0.05,0.1,0.2,0.3,0.5")
    p.add_argument("--sigma_ref", type=float, default=0.2)
    p.add_argument("--profile_sigmas", default="0,0.05,0.1,0.2,0.3,0.5")
    p.add_argument("--n_profile", type=int, default=16)
    p.add_argument("--M", type=int, default=4)
    p.add_argument("--corr_len", type=float, default=0.0,
                   help="smoothing / profile noise correlated along the plan's time axis (0 = i.i.d.)")
    p.add_argument("--extra_critics", default="")
    p.add_argument("--base_seed", type=int, default=100)
    p.add_argument("--device", default="cuda")
    p.add_argument("--cleandiffuser_root", default=None)
    return p


def lead_profile(score_fn, a, b, sigmas, n, gen, lo, hi, mask, corr_len=0.0):
    """Mean over n shared perturbations u of score(Pi(a + s u)) - score(Pi(b + s u)), for each s (a, b: [H, D])."""
    import torch
    out = {}
    if corr_len > 0:
        from rs_box_smoothing import smooth_time_noise
        u = smooth_time_noise((n,) + tuple(a.shape), corr_len, gen, a.device, a.dtype) * mask
    else:
        u = torch.randn((n,) + tuple(a.shape), generator=gen, device=a.device) * mask
    for s in sigmas:
        xa = torch.where(mask.bool(), torch.minimum(torch.maximum(a + s * u, lo), hi), a.expand_as(u))
        xb = torch.where(mask.bool(), torch.minimum(torch.maximum(b + s * u, lo), hi), b.expand_as(u))
        out[s] = (score_fn(xa) - score_fn(xb)).float().cpu().numpy()
    return out


def main(argv=None):
    args = build_parser().parse_args(argv)
    import numpy as np
    import torch

    from rl.dv_host import DVHost, add_cleandiffuser_path, task_config
    add_cleandiffuser_path(args.cleandiffuser_root)
    os.makedirs(args.out_dir, exist_ok=True)
    bank_path = os.path.join(args.out_dir, "bank.npy")

    if args.summarize:
        return summarize(args)

    from rl.d4rl_eval import Arm, run_block, seed_of
    from rs_box_smoothing import box_smoothed_scores
    cfg = task_config(args.task, args.stride)
    dev = args.device if torch.cuda.is_available() else "cpu"
    extra = [p for p in args.extra_critics.split(",") if p]
    host = DVHost(cfg, args.run_dir, dev,
                  critic_paths=[os.path.join(args.run_dir, f"critic_ckpt_{cfg['critic_ckpt']}.pt")] + extra)

    if args.collect:
        arm = Arm(host="mcss", score="raw", N=cfg["n_default"])
        eps = list(range(args.episode_start, args.episode_start + args.episodes))
        recs = run_block(host, arm, eps, args.base_seed, record_every=args.every)
        states = [s for r in recs for s in r["states"]]
        rng = np.random.default_rng(args.base_seed)
        if len(states) > args.max_states:
            states = [states[i] for i in sorted(rng.choice(len(states), args.max_states, replace=False))]
        np.save(bank_path, np.asarray(states, dtype=np.float32))
        with open(os.path.join(args.out_dir, "collect_episodes.json"), "w") as f:
            json.dump([{k: v for k, v in r.items() if k != "states"} for r in recs], f, indent=1)
        print(f"bank: {len(states)} states from {len(eps)} dev episodes -> {bank_path}")

    if args.analyze:
        bank = np.load(bank_path)
        sigmas = [float(s) for s in args.sigmas.split(",") if s]
        prof_s = [float(s) for s in args.profile_sigmas.split(",") if s]
        sdir = os.path.join(args.out_dir, "scores")
        os.makedirs(sdir, exist_ok=True)
        H, D = cfg["horizon"], host.obs_dim
        for i in range(len(bank)):
            fp = os.path.join(sdir, f"{i:05d}.npz")
            if os.path.exists(fp):
                continue
            obs = torch.tensor(bank[i:i + 1], device=dev)
            gen = torch.Generator(device=dev).manual_seed(seed_of(args.base_seed, 77, i))
            cands = host.plan(obs, args.n_max, generator=gen)[0]                       # [n_max, H, D]
            raw = host.critic_score(cands, 0)
            rec = {"raw": raw.cpu().numpy()}
            for s in sigmas:
                g = torch.Generator(device=dev).manual_seed(seed_of(args.base_seed, 78, i))
                m, _ = box_smoothed_scores(cands, lambda y: host.critic_score(y, 0), s, args.M, host.lo, host.hi,
                                           host.smooth_mask, g, corr_len=args.corr_len)
                rec[f"rs_{s:g}"] = m.cpu().numpy()
            for j in range(1, len(host.critics)):
                rec[f"critic{j}"] = host.critic_score(cands, j).cpu().numpy()
            a = int(np.argmax(rec["raw"]))
            b = int(np.argmax(rec[f"rs_{args.sigma_ref:g}"]))
            g = torch.Generator(device=dev).manual_seed(seed_of(args.base_seed, 79, i))
            prof = lead_profile(lambda y: host.critic_score(y, 0), cands[a], cands[b], prof_s, args.n_profile, g,
                                host.lo, host.hi, host.smooth_mask, args.corr_len)
            for s, v in prof.items():
                rec[f"lead_{s:g}"] = v
            rec["A"], rec["B"] = np.int64(a), np.int64(b)
            np.savez_compressed(fp, **rec)
            if i % 100 == 0:
                print(f"state {i}/{len(bank)}: A={a} B={b} lead(0)={prof[prof_s[0]].mean():+.3f}", flush=True)
        summarize(args)


def summarize(args):
    import glob
    import numpy as np
    files = sorted(glob.glob(os.path.join(args.out_dir, "scores", "*.npz")))
    if not files:
        print("no per-state files")
        return
    recs = [dict(np.load(f)) for f in files]
    prof_s = [float(s) for s in args.profile_sigmas.split(",") if s]
    sigmas = [float(s) for s in args.sigmas.split(",") if s]
    flip = [r for r in recs if int(r["A"]) != int(r["B"])]
    out = {"n_states": len(recs), "sigma_ref": args.sigma_ref, "corr_len": args.corr_len,
           "flip_rate": len(flip) / len(recs),
           "lead_profile_flipped": {f"{s:g}": float(np.mean([r[f'lead_{s:g}'].mean() for r in flip])) if flip else None
                                    for s in prof_s},
           "A_ahead_pct_flipped": {f"{s:g}": float(100 * np.mean([r[f'lead_{s:g}'].mean() > 0 for r in flip]))
                                   if flip else None for s in prof_s}}
    from scipy.stats import kendalltau
    out["kendall_raw_vs_rs"] = {f"{s:g}": float(np.mean([kendalltau(r["raw"], r[f"rs_{s:g}"])[0] for r in recs]))
                                for s in sigmas}
    ns = [n for n in (5, 10, 50, 150, 500) if n <= len(recs[0]["raw"])]
    out["top1_differs_by_N"] = {
        f"{s:g}": {str(n): float(np.mean([np.argmax(r["raw"][:n]) != np.argmax(r[f"rs_{s:g}"][:n]) for r in recs]))
                   for n in ns} for s in sigmas}
    with open(os.path.join(args.out_dir, "bank_summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
