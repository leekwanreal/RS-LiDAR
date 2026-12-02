"""Response of no-reference IQA metrics to additive Gaussian pixel noise (pilot check for the smoothing radius).

For each HR image in --hr_dir (first --count), adds i.i.d. Gaussian noise of std sigma (pixels in [-1, 1], clipped)
for every sigma of --sigmas (n_draws draws each) and records the mean score of each metric. Writes
<out>.json with per-sigma means over images, and the Spearman rank correlation across images between the clean and
the noisy score (does noise preserve the ranking of images, or only shift the level?). Default Colab environment.
"""
import argparse
import glob
import json
import os


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--hr_dir", required=True)
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--metrics", default="clipiqa,musiq,maniqa")
    p.add_argument("--sigmas", default="0,0.004,0.008,0.016,0.031,0.063")
    p.add_argument("--n_draws", type=int, default=2)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    import numpy as np
    import pyiqa
    import torch
    from scipy.stats import spearmanr

    from experiments.sr_score import load_pm1
    dev = args.device if torch.cuda.is_available() else "cpu"
    files = sorted(glob.glob(os.path.join(args.hr_dir, "*.png")))[:args.count]
    sigmas = [float(s) for s in args.sigmas.split(",") if s != ""]
    res = {}
    for m in [x for x in args.metrics.split(",") if x]:
        model = pyiqa.create_metric(m, device=dev, as_loss=False)
        table = np.zeros((len(sigmas), len(files)))
        for j, f in enumerate(files):
            x = load_pm1([f], dev)
            for i, s in enumerate(sigmas):
                vals = []
                for d in range(args.n_draws if s > 0 else 1):
                    g = torch.Generator(device=dev).manual_seed(args.seed * 1000 + j * 10 + d)
                    y = (x + s * torch.randn(x.shape, generator=g, device=dev)).clamp(-1, 1)
                    with torch.no_grad():
                        vals.append(float(model(((y + 1) / 2).clamp(0, 1)).reshape(-1)[0]))
                table[i, j] = np.mean(vals)
        res[m] = {f"{s:g}": {"mean": float(table[i].mean()),
                             "spearman_vs_clean": float(spearmanr(table[0], table[i])[0]) if i else 1.0}
                  for i, s in enumerate(sigmas)}
        print(m, json.dumps(res[m]), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(dict(results=res, files=[os.path.basename(f) for f in files], args=vars(args)), f, indent=1)


if __name__ == "__main__":
    main()
