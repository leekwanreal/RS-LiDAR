"""Generate SeeSR super-resolution outputs for the RS-TTA experiment (run in the SeeSR environment).

Modes (outputs under --out_dir, one PNG per LR image, resumable: existing files are skipped):
  base       plain SeeSR (50 DDPM steps), one sample per seed           -> base/seed<s>/<name>.png
  pool       --N samples per image with per-sample seeds (Best-of-N)    -> pool/<name>/<k>.png
  lookahead  --K candidates with a --lookahead_steps DPM-Solver          -> lookahead/<name>/<k>.png + lookahead/<name>.pt
  lidar      main 50-step DDPM trajectory guided toward the lookahead candidates, with candidate scores read from
             --scores_dir/<name>.json (key --score_key, e.g. "raw" or "rs_0.016"; scored by experiments.sr_score)
                                                                         -> lidar_<score_key>_sc<scale>_seed<s>/<name>.png
  smc        --N particles resampled on the guide reward of the decoded Tweedie estimate (pyiqa must import in
             this environment), smoothed when --sigma > 0; the output is one particle drawn from the final weights
                                                                         -> smc_<raw|rs_sigma>_lfk<lam>_seed<s>/<name>.png
Per-image seeds: seed_of(seed, image index, sample index) for every mode, so all arms share their noise.
"""
import argparse
import glob
import json
import os


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--mode", required=True, choices=["base", "pool", "lookahead", "lidar", "smc"])
    p.add_argument("--lr_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=100000)
    p.add_argument("--seeds", default="0", help="comma-separated seeds (base, lidar, smc)")
    p.add_argument("--N", type=int, default=16)
    p.add_argument("--K", type=int, default=50)
    p.add_argument("--lookahead_steps", type=int, default=5)
    p.add_argument("--chunk", type=int, default=8, help="samples per pipeline call")
    p.add_argument("--scores_dir", default="")
    p.add_argument("--score_key", default="raw")
    p.add_argument("--lam", type=float, default=5000.0)
    p.add_argument("--scales", default="1.0", help="comma-separated LiDAR guidance scales")
    p.add_argument("--t_end", type=int, default=200)
    p.add_argument("--guide", default="clipiqa")
    p.add_argument("--sigma", type=float, default=0.0)
    p.add_argument("--M", type=int, default=4)
    p.add_argument("--lam_fk", type=float, default=10.0)
    p.add_argument("--resample_idx", default="10,15,20,25,30,35,40")
    p.add_argument("--seesr_root", default=None)
    p.add_argument("--seesr_model_path", default="preset/models/seesr")
    p.add_argument("--sd_path", default="preset/models/stable-diffusion-2-base")
    p.add_argument("--ram_path", default="preset/models/ram_swin_large_14m.pth")
    p.add_argument("--ram_ft_path", default="preset/models/DAPE.pth")
    p.add_argument("--xformers", action="store_true")
    p.add_argument("--max_lr_side", type=int, default=256,
                   help="stop if an LR input is larger (x4 upscaling of an HR-sized image runs out of GPU memory)")
    return p


def check_lr_inputs(names, max_lr_side):
    """Stop early (before loading any model) if there is no input or an input is too large to be an LR image."""
    from PIL import Image
    if not names:
        raise SystemExit("[sr_generate] no LR images found")
    if max_lr_side > 0:
        big = []
        for p in names:
            with Image.open(p) as im:
                if max(im.size) > max_lr_side:
                    big.append(f"{os.path.basename(p)} {im.size}")
        if big:
            raise SystemExit(f"[sr_generate] {len(big)} LR inputs larger than {max_lr_side} px (HR images in the LR "
                             f"folder?): " + ", ".join(big[:5]))


def main(argv=None):
    args = build_parser().parse_args(argv)
    names = sorted(glob.glob(os.path.join(args.lr_dir, "*.png")))[args.start:args.start + args.count]
    check_lr_inputs(names, args.max_lr_side)
    import torch
    from PIL import Image

    from sr.seesr_host import (SeeSRHost, SRLidarHook, SRSMCHook, add_seesr_path, pil_to_pm1, seed_of)
    root = add_seesr_path(args.seesr_root)
    absp = lambda p: p if os.path.isabs(p) else os.path.join(root, p)
    host = SeeSRHost(root, absp(args.seesr_model_path), absp(args.sd_path), absp(args.ram_path),
                     absp(args.ram_ft_path), xformers=args.xformers)
    dev = host.device
    seeds = [int(s) for s in args.seeds.split(",") if s]
    gens = lambda img_i, base, n, off=0: [torch.Generator(device=dev).manual_seed(seed_of(base, img_i, off + k))
                                          for k in range(n)]

    guide = None
    if args.mode == "smc":
        import pyiqa
        metric = pyiqa.create_metric(args.guide, device=dev, as_loss=False)
        from rs_box_smoothing import box_smoothed_scores
        from experiments.sr_score import metric_values   # one image per call: SeeSR already holds ~15 GB of the GPU
        guide = lambda x: torch.tensor(metric_values(metric, ((x.float() + 1) / 2).clamp(0, 1)), device=x.device)

    for gi, path in enumerate(names):
        img_i = args.start + gi
        name = os.path.splitext(os.path.basename(path))[0]
        lr = Image.open(path).convert("RGB")
        prep = None

        def get_prep():
            nonlocal prep
            if prep is None:
                prep = host.prepare(lr)
            return prep

        if args.mode == "base":
            for s in seeds:
                out = os.path.join(args.out_dir, "base", f"seed{s}", name + ".png")
                if os.path.exists(out):
                    continue
                os.makedirs(os.path.dirname(out), exist_ok=True)
                host.generate(get_prep(), gens(img_i, s, 1))[0][0].save(out)

        elif args.mode == "pool":
            d = os.path.join(args.out_dir, "pool", name)
            if os.path.exists(os.path.join(d, f"{args.N - 1:02d}.png")):
                continue
            os.makedirs(d, exist_ok=True)
            for c in range(0, args.N, args.chunk):
                n = min(args.chunk, args.N - c)
                imgs, _ = host.generate(get_prep(), gens(img_i, 1000 + seeds[0], n, c))
                for k, im in enumerate(imgs):
                    im.save(os.path.join(d, f"{c + k:02d}.png"))

        elif args.mode == "lookahead":
            d = os.path.join(args.out_dir, "lookahead", name)
            pt = os.path.join(args.out_dir, "lookahead", name + ".pt")
            if os.path.exists(pt):
                continue
            os.makedirs(d, exist_ok=True)
            lats = []
            for c in range(0, args.K, args.chunk):
                n = min(args.chunk, args.K - c)
                imgs, lat = host.generate(get_prep(), gens(img_i, 2000 + seeds[0], n, c), steps=args.lookahead_steps,
                                          solver="dpm", return_latents=True)
                lats.append(lat.float().cpu())
                for k, im in enumerate(imgs):
                    im.save(os.path.join(d, f"{c + k:02d}.png"))
            torch.save(torch.cat(lats), pt)

        elif args.mode == "lidar":
            cands = torch.load(os.path.join(args.out_dir, "lookahead", name + ".pt")).to(dev)
            sc = json.load(open(os.path.join(args.scores_dir, name + ".json")))[args.score_key]
            scores = torch.tensor(sc, dtype=torch.float32, device=dev)
            for scale in [float(x) for x in args.scales.split(",") if x]:
                for s in seeds:
                    out = os.path.join(args.out_dir, f"lidar_{args.score_key}_sc{scale:g}_seed{s}", name + ".png")
                    if os.path.exists(out):
                        continue
                    os.makedirs(os.path.dirname(out), exist_ok=True)
                    hook = SRLidarHook(cands=cands.half(), scores=scores, lam=args.lam, scale=scale, t_end=args.t_end)
                    host.generate(get_prep(), gens(img_i, s, 1), lidar=hook)[0][0].save(out)

        elif args.mode == "smc":
            tag = "raw" if args.sigma <= 0 else f"rs_{args.sigma:g}"
            for s in seeds:
                out = os.path.join(args.out_dir, f"smc_{tag}_lfk{args.lam_fk:g}_seed{s}", name + ".png")
                if os.path.exists(out):
                    continue
                os.makedirs(os.path.dirname(out), exist_ok=True)

                def score_fn(img, j, s=s):
                    if args.sigma <= 0:
                        return guide(img)
                    g = torch.Generator(device=dev).manual_seed(seed_of(s, img_i, 9000 + j))
                    return box_smoothed_scores(img, guide, args.sigma, args.M, -1.0, 1.0, None, g)[0]
                hook = SRSMCHook(score_fn=score_fn, lam=args.lam_fk,
                                 resample_idx=[int(x) for x in args.resample_idx.split(",") if x],
                                 generator=torch.Generator(device=dev).manual_seed(seed_of(s, img_i, 7)))
                imgs, _ = host.generate(get_prep(), gens(img_i, s, args.N), smc=hook)
                r_final = guide(pil_to_pm1(imgs, dev))                       # final weights: sigma = 0
                r_prev = hook.r_prev if hook.r_prev is not None else torch.zeros_like(r_final)
                logw = args.lam_fk * (r_final - r_prev.to(r_final.device))
                w = torch.exp(logw - logw.max())
                pick = int(torch.multinomial(w, 1, generator=torch.Generator(device=dev).manual_seed(
                    seed_of(s, img_i, 8))).item())
                imgs[pick].save(out)
        print(f"[{args.mode}] {img_i} {name} done", flush=True)


if __name__ == "__main__":
    main()
