"""Smoke test and timing for the RL environment (run in the D4RL environment before any training).

For each --tasks entry: loads the D4RL dataset through the DV dataset class (dimensions, normalizer, number of
constant dimensions), runs one short episode with random actions (checks env.step and the normalized score), and
times DV planning with a randomly initialised planner (same architecture as the task's DV config) for
--num_envs observations and each N of --time_N. Prints and writes <out>.json (seconds per planning call).
"""
import argparse
import json
import time


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tasks", default="kitchen-partial-v0,kitchen-mixed-v0,antmaze-medium-play-v2,maze2d-large-v1")
    p.add_argument("--time_N", default="50,150,500")
    p.add_argument("--num_envs", type=int, default=50)
    p.add_argument("--out", default="rl_smoke.json")
    p.add_argument("--device", default="cuda")
    p.add_argument("--cleandiffuser_root", default=None)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    import numpy as np
    import torch

    from rl.dv_host import add_cleandiffuser_path, build_critic, build_planner, import_d4rl, make_datasets, \
        normalized_bounds, sample_plans, task_config
    add_cleandiffuser_path(args.cleandiffuser_root)
    import_d4rl()
    import gym
    dev = args.device if torch.cuda.is_available() else "cpu"
    out = {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    for task in [t for t in args.tasks.split(",") if t]:
        cfg = task_config(task)
        t0 = time.time()
        pds, _ = make_datasets(cfg)
        b = normalized_bounds(pds, pds.get_normalizer())
        rec = {"obs_dim": pds.o_dim, "act_dim": pds.a_dim, "n_segments": len(pds),
               "n_constant_dims": int((b["nonconst"] == 0).sum()), "dataset_seconds": time.time() - t0}
        env = gym.make(task)
        env.seed(0)
        env.reset()
        ret, steps = 0.0, 0
        for _ in range(50):
            o, r, d, _ = env.step(env.action_space.sample())
            ret += r
            steps += 1
            if d:
                break
        rec["random_return_50_steps"] = ret
        rec["normalized_score_of_random"] = float(env.get_normalized_score(ret))
        planner = build_planner(pds.o_dim, cfg, dev)
        planner.eval()
        critic = build_critic(pds.o_dim, cfg, dev)
        timing = {}
        for n in [int(x) for x in args.time_N.split(",") if x]:
            prior = torch.zeros((args.num_envs * n, cfg["horizon"], pds.o_dim), device=dev)
            chunk = max(1, 25600 // n) * n
            if dev == "cuda":
                torch.cuda.synchronize()
            t1 = time.time()
            with torch.no_grad():
                for s in range(0, prior.shape[0], chunk):
                    x, _ = sample_plans(planner, prior[s:s + chunk], cfg["planner_sampling_steps"], "ddim")
                    critic(x)
            if dev == "cuda":
                torch.cuda.synchronize()
            timing[str(n)] = time.time() - t1
        rec["seconds_per_planning_step"] = timing
        rec["est_hours_per_episode_block_at_maxN"] = timing[str(max(int(x) for x in timing))] * cfg["max_path_length"] / 3600
        out[task] = rec
        print(task, json.dumps(rec), flush=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
