"""Analyse the super-resolution experiment (CPU): Best-of-N selection rules, mechanism checks, LiDAR frontiers.

Reads under --root: pool_scores/<name>.json and pool_metrics.json (experiments.sr_score), and every
<arm>_metrics.json next to generated folders (base/seed*, lidar_*, smc_*). Writes <root>/sr_analysis.json and .md:
  1. Best-of-N on the shared pool: for each rule (raw guide, smoothed guide rs_<sigma>, TTA average, blur score,
     score-noise with the variance of (rs - raw), z-scored IQA ensemble, MUSIQ guide, first candidate = no
     selection) the mean held-out / full-reference metrics of the selected images.
  2. Mechanism (pilot gates G3-G5): Kendall tau(raw, rs) within images; top-1 retention of the raw choice and of the
     smoothed choice under an independent smoothed evaluation (rs2); Spearman correlation of (rs - raw) with the
     candidates' high-frequency energy; |Spearman| between the guide and each held-out NR metric; lead of
     A = argmax raw over B = argmax rs_<sigma_ref> at each sigma (images with A != B).
  3. Summaries of generated arms (base, LiDAR scale sweep, SMC) for frontier plots (guide vs held-out / fidelity).
"""
import argparse
import glob
import json
import os

HELD = ["qalign_4bit", "maniqa", "maniqa-pipal", "topiq_nr", "musiq", "niqe", "clipiqa", "psnry", "ssim", "psnry_ycbcr",
        "ssim_ycbcr", "lpips", "dists", "lr_psnr"]


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", required=True)
    p.add_argument("--sigmas", default="0.008,0.016,0.031")
    p.add_argument("--sigma_ref", type=float, default=0.016)
    p.add_argument("--seed", type=int, default=100)
    return p


def choose_sigma_star(mech, sigmas, tau_min=0.5, hf_max=0.3, fallback=0.016):
    """Pre-registered rule (S_preregistration.json): the largest sigma with Kendall tau(raw, rs) >= tau_min and
    |Spearman(rs - raw, high-frequency energy)| < hf_max. If no sigma passes, keep `fallback` and mark G3 failed."""
    import math
    per, passed = {}, []
    for sg in sigmas:
        k = f"rs_{sg:g}"
        tau, hf = mech.get("kendall_raw_rs", {}).get(k), mech.get("hf_bias_spearman", {}).get(k)
        ok = (tau is not None and hf is not None and not math.isnan(tau) and not math.isnan(hf)
              and tau >= tau_min and abs(hf) < hf_max)
        per[k] = {"kendall_tau": tau, "hf_bias": hf, "passes": bool(ok)}
        if ok:
            passed.append(sg)
    return {"sigma_star": max(passed) if passed else fallback, "g3_pass": bool(passed), "per_sigma": per,
            "rule": f"largest sigma with tau >= {tau_min} and |hf bias| < {hf_max}; none -> {fallback:g} (G3 fails)"}


def hf_energy(path):
    import numpy as np
    from PIL import Image
    g = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def main(argv=None):
    args = build_parser().parse_args(argv)
    import numpy as np
    from scipy.stats import kendalltau, spearmanr
    sigmas = [float(s) for s in args.sigmas.split(",") if s]
    out = {}
    lines = []
    score_files = sorted(glob.glob(os.path.join(args.root, "pool_scores", "*.json")))
    pm_path = os.path.join(args.root, "pool_metrics.json")
    if score_files:
        S = {os.path.basename(f)[:-5]: json.load(open(f)) for f in score_files}
        PM = json.load(open(pm_path)) if os.path.exists(pm_path) else {}
        rng = np.random.default_rng(args.seed)
        rules = {"first (no selection)": lambda s: 0, "raw": lambda s: int(np.argmax(s["raw"]))}
        for sg in sigmas:
            rules[f"rs_{sg:g}"] = (lambda k: (lambda s: int(np.argmax(s[k]))))(f"rs_{sg:g}")
        rules["tta"] = lambda s: int(np.argmax(s["tta"]))
        rules["blur"] = lambda s: int(np.argmax(s["blur"]))
        rules["musiq guide"] = lambda s: int(np.argmax(s["musiq"]))

        def score_noise(s):
            d = np.asarray(s[f"rs_{args.sigma_ref:g}"]) - np.asarray(s["raw"])
            return int(np.argmax(np.asarray(s["raw"]) + rng.normal(0, d.std() + 1e-12, len(d))))
        rules["score-noise"] = score_noise

        def ens(s):
            z = [(np.asarray(s[k]) - np.mean(s[k])) / (np.std(s[k]) + 1e-12) for k in ("raw", "musiq", "maniqa")]
            return int(np.argmax(np.mean(z, 0)))
        rules["IQA ensemble"] = ens
        bon = {}
        for rname, rule in rules.items():
            sel = {n: rule(s) for n, s in S.items()}
            row = {"n": len(sel), "guide_raw": float(np.mean([S[n]["raw"][k] for n, k in sel.items()]))}
            for m in HELD:
                vals = [PM[n][m][k] for n, k in sel.items() if n in PM and m in PM[n]]
                if vals:
                    row[m] = float(np.mean(vals))
            bon[rname] = row
        out["best_of_n"] = bon
        lines += ["## Best-of-N on the shared pool", "",
                  "| rule | n | guide | " + " | ".join(HELD) + " |", "|---" * (len(HELD) + 3) + "|"]
        for rname, row in bon.items():
            lines.append(f"| {rname} | {row['n']} | {row['guide_raw']:.4f} | " +
                         " | ".join(f"{row[m]:.4f}" if m in row else "-" for m in HELD) + " |")

        mech = {"kendall_raw_rs": {}, "top1_retention_raw": {}, "top1_retention_rs": {}, "hf_bias_spearman": {},
                "lead_A_over_B_flipped": {}, "pct_A_ahead_flipped": {}}
        for sg in sigmas:
            k = f"rs_{sg:g}"
            mech["kendall_raw_rs"][k] = float(np.mean([kendalltau(s["raw"], s[k])[0] for s in S.values()]))
            mech["top1_retention_raw"][k] = float(np.mean([np.argmax(s["raw"]) == np.argmax(s["rs2_" + k[3:]])
                                                           for s in S.values()]))
            mech["top1_retention_rs"][k] = float(np.mean([np.argmax(s[k]) == np.argmax(s["rs2_" + k[3:]])
                                                          for s in S.values()]))
        kref = f"rs_{args.sigma_ref:g}"
        hf = {n: [hf_energy(os.path.join(args.root, "pool", n, f)) for f in s["files"]] for n, s in S.items()}
        for sg in sigmas:  # every sigma: the pre-registered sigma* rule needs the high-frequency bias of each
            k = f"rs_{sg:g}"
            hf_rho = [spearmanr(np.asarray(s[k]) - np.asarray(s["raw"]), hf[n])[0] for n, s in S.items()]
            mech["hf_bias_spearman"][k] = float(np.nanmean(hf_rho))
        out["sigma_star_rule"] = choose_sigma_star(mech, sigmas, fallback=args.sigma_ref)
        flipped = [s for s in S.values() if np.argmax(s["raw"]) != np.argmax(s[kref])]
        mech["flip_rate"] = len(flipped) / len(S)
        for key in ["raw"] + [f"rs_{sg:g}" for sg in sigmas]:
            leads = [s[key][int(np.argmax(s["raw"]))] - s[key][int(np.argmax(s[kref]))] for s in flipped]
            mech["lead_A_over_B_flipped"][key] = float(np.mean(leads)) if leads else None
            mech["pct_A_ahead_flipped"][key] = float(100 * np.mean(np.asarray(leads) > 0)) if leads else None
        if PM:
            indep = {}
            for m in ["qalign_4bit", "maniqa", "topiq_nr", "musiq", "niqe"]:
                rhos = [spearmanr(S[n]["raw"], PM[n][m])[0] for n in S if n in PM and m in PM[n]]
                if rhos:
                    indep[m] = float(np.nanmean(np.abs(rhos)))
            mech["abs_spearman_guide_vs_heldout"] = indep
        out["mechanism"] = mech
        lines += ["", "## Mechanism", "", "```", json.dumps(mech, indent=1), "```",
                  "", "## sigma* (pre-registered rule)", "", "```", json.dumps(out["sigma_star_rule"], indent=1), "```"]

    arms = {}
    for f in glob.glob(os.path.join(args.root, "**", "*_summary.json"), recursive=True):
        arms[os.path.relpath(f, args.root)[:-13]] = json.load(open(f))
    out["arms"] = arms
    if arms:
        lines += ["", "## Generated arms", "", "| arm | n | " + " | ".join(HELD) + " |", "|---" * (len(HELD) + 2) + "|"]
        for a in sorted(arms):
            v = arms[a]
            lines.append(f"| {a} | {v.get('n')} | " + " | ".join(f"{v[m]:.4f}" if m in v else "-" for m in HELD) + " |")
    with open(os.path.join(args.root, "sr_analysis.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(args.root, "sr_analysis.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
