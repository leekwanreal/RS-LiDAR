"""Aggregate RL evaluation runs: per-arm D4RL scores per training seed, mean +- std over seeds, paired differences.

Each --eval_dirs entry is the output directory of experiments.rl_eval for one training seed (same arms, same
episode ids). Writes <out>.json and <out>.md with, per arm: mean normalized score per seed, mean and std over
seeds, success rate, mean selected critic value, mean execution deviation; and, for every pair given by --pairs
("armA:armB"), the per-seed paired difference (B - A) on common episodes and the number of seeds with B > A.
CPU only.
"""
import argparse
import glob
import json
import os


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--eval_dirs", required=True, help="comma-separated rl_eval output dirs, one per training seed")
    p.add_argument("--pairs", default="", help="comma-separated armA:armB tags (B - A is reported)")
    p.add_argument("--out", required=True, help="output path prefix")
    return p


def load_dir(d):
    import json as _j
    arms = {}
    for f in glob.glob(os.path.join(d, "*.jsonl")):
        with open(f) as fh:
            recs = [_j.loads(l) for l in fh if l.strip()]
        if recs:
            arms[os.path.basename(f)[:-6]] = {r["episode"]: r for r in recs}
    return arms


def main(argv=None):
    args = build_parser().parse_args(argv)
    import numpy as np
    dirs = [d for d in args.eval_dirs.split(",") if d]
    per_seed = [load_dir(d) for d in dirs]
    tags = sorted(set().union(*[set(a) for a in per_seed]))
    table = {}
    for tag in tags:
        seeds = []
        for d, arms in zip(dirs, per_seed):
            if tag in arms:
                rs = list(arms[tag].values())
                seeds.append(dict(seed=os.path.basename(d.rstrip("/\\")), n=len(rs), score=float(np.mean([r["score"] for r in rs])),
                                  success=float(np.mean([r["success"] for r in rs])),
                                  value=float(np.nanmean([r["mean_selected_value"] if r["mean_selected_value"] is not None
                                                          else np.nan for r in rs])),
                                  exec_dev=float(np.nanmean([r["mean_exec_dev"] if r["mean_exec_dev"] is not None
                                                             else np.nan for r in rs]))))
        sc = [s["score"] for s in seeds]
        table[tag] = dict(per_seed=seeds, mean=float(np.mean(sc)),
                          std=float(np.std(sc, ddof=1)) if len(sc) > 1 else 0.0, n_seeds=len(sc))
    pairs = {}
    for pr in [p for p in args.pairs.split(",") if p]:
        a, b = pr.split(":")
        diffs, dseeds = [], []
        for d, arms in zip(dirs, per_seed):
            if a in arms and b in arms:
                common = sorted(set(arms[a]) & set(arms[b]))
                if common:
                    diffs.append(float(np.mean([arms[b][e]["score"] - arms[a][e]["score"] for e in common])))
                    dseeds.append(os.path.basename(d.rstrip("/\\")))
        pairs[pr] = dict(per_seed_diff=diffs, diff_seeds=dseeds, mean=float(np.mean(diffs)) if diffs else None,
                         seeds_b_better=int(sum(d > 0 for d in diffs)), n_seeds=len(diffs))
    out = {"arms": table, "pairs": pairs, "eval_dirs": dirs}
    with open(args.out + ".json", "w") as f:
        json.dump(out, f, indent=2)
    lines = ["| arm | seeds | score mean | std | success | value | exec dev |", "|---|---|---|---|---|---|---|"]
    for tag, v in table.items():
        ps = v["per_seed"]
        lines.append(f"| {tag} | {v['n_seeds']} | {v['mean']:.1f} | {v['std']:.1f} | "
                     f"{np.mean([s['success'] for s in ps]):.2f} | {np.mean([s['value'] for s in ps]):+.3f} | "
                     f"{np.mean([s['exec_dev'] for s in ps]):.3f} |")
    if pairs:
        lines += ["", "| pair (B - A) | per-seed diff | mean | seeds B > A |", "|---|---|---|---|"]
        for pr, v in pairs.items():
            lines.append(f"| {pr} | {', '.join(f'{d:+.1f}' for d in v['per_seed_diff'])} | "
                         f"{v['mean'] if v['mean'] is None else round(v['mean'], 2)} | {v['seeds_b_better']}/{v['n_seeds']} |")
    with open(args.out + ".md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
