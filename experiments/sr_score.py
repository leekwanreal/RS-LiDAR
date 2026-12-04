"""Score SeeSR outputs with pyiqa (run in Colab's default environment with a recent pyiqa).

--mode guide: for every image folder under <root>/<what>/<name>/ (what = pool or lookahead) write
    <root>/<what>_scores/<name>.json with, per candidate, the guide reward ("raw"), its Gaussian-smoothed versions
    "rs_<sigma>" (M perturbations, pixels in [-1, 1], clipped) plus an independent second draw "rs2_<sigma>"
    (top-1 retention), and the controls at the same number of reward calls: "tta" (mean over the 4 flips),
    "blur" (reward of a Gaussian-blurred image), and raw MUSIQ / MANIQA (for the IQA-ensemble and MUSIQ-guide
    controls). The LiDAR mode of experiments.sr_generate reads these files (key raw or rs_<sigma>).
--mode heldout: per-image metrics of every PNG in each --img_dirs folder (or of every pool candidate with
    --pool_root): held-out no-reference IQA (qalign_4bit, maniqa, topiq_nr, musiq, niqe), the guide (clipiqa),
    full-reference metrics against the HR image (psnry, ssim, lpips, dists) and LR consistency (PSNR between the
    bicubic x1/4 downsampled output and the LR input). LR/HR files are matched by sorted order. Resumable: images
    already scored are re-opened only for metrics they do not have yet.

SR convention (used by SeeSR Table 2): PSNR/SSIM on the BT.601 YCbCr Y channel in [16, 235] ("psnry_ycbcr",
"ssim_ycbcr"); pyiqa's own "psnry"/"ssim" use the full-range YIQ luminance, which gives exactly 20*log10(255/219)
= 1.32 dB lower PSNR. "maniqa" in pyiqa >= 0.1.8 is the KonIQ-trained model; "maniqa-pipal" was the default before.
"""
import argparse
import glob
import json
import os

NR = ["qalign_4bit", "maniqa", "maniqa-pipal", "topiq_nr", "musiq", "niqe", "clipiqa"]
FR = ["psnry", "ssim", "psnry_ycbcr", "ssim_ycbcr", "lpips", "dists"]
# our metric name -> (pyiqa metric name, extra options)
VARIANTS = {"psnry_ycbcr": ("psnry", {"color_space": "ycbcr"}), "ssim_ycbcr": ("ssim", {"color_space": "ycbcr"})}


def create_metric(pyiqa, name, dev):
    base, opts = VARIANTS.get(name, (name, {}))
    return pyiqa.create_metric(base, device=dev, as_loss=False, **opts)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--mode", required=True, choices=["guide", "heldout"])
    p.add_argument("--root", default="")
    p.add_argument("--what", default="pool", choices=["pool", "lookahead"])
    p.add_argument("--guide", default="clipiqa")
    p.add_argument("--sigmas", default="0.008,0.016,0.031")
    p.add_argument("--M", type=int, default=4)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--img_dirs", default="")
    p.add_argument("--pool_root", default="")
    p.add_argument("--hr_dir", default="")
    p.add_argument("--lr_dir", default="")
    p.add_argument("--metrics", default=",".join(NR + FR))
    p.add_argument("--device", default="cuda")
    return p


def load_pm1(paths, device):
    import numpy as np
    import torch
    from PIL import Image
    arr = np.stack([np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0 for p in paths])
    return torch.tensor(arr, device=device).permute(0, 3, 1, 2) * 2 - 1


def _stable_hash(s: str) -> int:
    h = 0
    for ch in s:
        h = (h * 131 + ord(ch)) % (2 ** 31)
    return h


def main(argv=None):
    args = build_parser().parse_args(argv)
    import numpy as np
    import pyiqa
    import torch
    import torchvision.transforms.functional as TF

    from rs_box_smoothing import box_smoothed_scores
    dev = args.device if torch.cuda.is_available() else "cpu"

    if args.mode == "guide":
        g = pyiqa.create_metric(args.guide, device=dev, as_loss=False)
        musiq = pyiqa.create_metric("musiq", device=dev, as_loss=False)
        maniqa = pyiqa.create_metric("maniqa", device=dev, as_loss=False)
        R = lambda x: g(((x + 1) / 2).clamp(0, 1)).reshape(-1).float()
        sigmas = [float(s) for s in args.sigmas.split(",") if s]
        out_dir = os.path.join(args.root, f"{args.what}_scores")
        os.makedirs(out_dir, exist_ok=True)
        for d in sorted(glob.glob(os.path.join(args.root, args.what, "*"))):
            if not os.path.isdir(d):
                continue
            name = os.path.basename(d)
            fp = os.path.join(out_dir, name + ".json")
            if os.path.exists(fp):
                continue
            paths = sorted(glob.glob(os.path.join(d, "*.png")))
            res = {"files": [os.path.basename(p) for p in paths]}
            cols = {k: [] for k in ["raw", "tta", "blur", "musiq", "maniqa"] +
                    [f"rs_{s:g}" for s in sigmas] + [f"rs2_{s:g}" for s in sigmas]}
            for c in range(0, len(paths), 8):
                x = load_pm1(paths[c:c + 8], dev)
                with torch.no_grad():
                    cols["raw"] += R(x).tolist()
                    flips = [x, x.flip(-1), x.flip(-2), x.flip(-1).flip(-2)]
                    cols["tta"] += torch.stack([R(f) for f in flips]).mean(0).tolist()
                    cols["blur"] += R(TF.gaussian_blur(x, kernel_size=5, sigma=1.0)).tolist()
                    cols["musiq"] += musiq(((x + 1) / 2).clamp(0, 1)).reshape(-1).tolist()
                    cols["maniqa"] += maniqa(((x + 1) / 2).clamp(0, 1)).reshape(-1).tolist()
                    for s in sigmas:
                        for key, salt in ((f"rs_{s:g}", 1), (f"rs2_{s:g}", 2)):
                            gen = torch.Generator(device=dev).manual_seed(
                                (args.seed * 1_000_003 + _stable_hash(name) * 7 + c * 13 + salt) % (2 ** 62))
                            cols[key] += box_smoothed_scores(x, R, s, args.M, -1.0, 1.0, None, gen)[0].tolist()
            res.update(cols)
            with open(fp, "w") as f:
                json.dump(res, f)
            print(f"[guide] {name}: raw top {max(cols['raw']):.4f}", flush=True)
        return

    if not args.lr_dir:
        raise SystemExit("--lr_dir is required for --mode heldout (outputs are matched to LR/HR by LR file name)")
    metrics = [m for m in args.metrics.split(",") if m]
    models = {m: create_metric(pyiqa, m, dev) for m in metrics}
    hr = sorted(glob.glob(os.path.join(args.hr_dir, "*.png"))) if args.hr_dir else []
    lr = sorted(glob.glob(os.path.join(args.lr_dir, "*.png"))) if args.lr_dir else []
    lr_names = [os.path.splitext(os.path.basename(p))[0] for p in lr]

    def todo(have):
        """metrics still missing for one cached entry (lr_psnr counts when --lr_dir is given)."""
        need = [m for m in metrics if not (m in FR and not hr)] + (["lr_psnr"] if lr else [])
        return [m for m in need if m not in have]

    def score_files(files, ref_index, only=None):
        out = {}
        x = load_pm1(files, dev)
        x01 = ((x + 1) / 2).clamp(0, 1)
        with torch.no_grad():
            for m, model in models.items():
                if only is not None and m not in only:
                    continue
                if m in FR:
                    if not hr:
                        continue
                    ref = ((load_pm1([hr[ref_index]] * len(files), dev) + 1) / 2).clamp(0, 1)
                    out[m] = model(x01, ref).reshape(-1).tolist()
                else:
                    out[m] = model(x01).reshape(-1).tolist()
            if lr and (only is None or "lr_psnr" in only):
                lrt = ((load_pm1([lr[ref_index]], dev) + 1) / 2).clamp(0, 1)
                down = torch.nn.functional.interpolate(x01, size=lrt.shape[-2:], mode="bicubic", align_corners=False)
                mse = ((down.clamp(0, 1) - lrt) ** 2).mean(dim=(1, 2, 3))
                out["lr_psnr"] = (10 * torch.log10(1.0 / mse.clamp_min(1e-10))).tolist()
        return out

    if args.pool_root:
        fp = os.path.join(args.pool_root, "pool_metrics.json")
        res = json.load(open(fp)) if os.path.exists(fp) else {}
        for d in sorted(glob.glob(os.path.join(args.pool_root, "pool", "*"))):
            name = os.path.basename(d)
            if name not in lr_names or (name in res and not todo(res[name])):
                continue
            files = sorted(glob.glob(os.path.join(d, "*.png")))
            res[name] = {**res.get(name, {}),
                         **score_files(files, lr_names.index(name), todo(res[name]) if name in res else None)}
            with open(fp, "w") as f:
                json.dump(res, f)
            print(f"[heldout pool] {name}", flush=True)
        return

    for d in [x for x in args.img_dirs.split(",") if x]:
        fp = d.rstrip("/\\") + "_metrics.json"
        res = json.load(open(fp)) if os.path.exists(fp) else {}
        for p in sorted(glob.glob(os.path.join(d, "*.png"))):
            name = os.path.splitext(os.path.basename(p))[0]
            if name not in lr_names or (name in res and not todo(res[name])):
                continue
            new = score_files([p], lr_names.index(name), todo(res[name]) if name in res else None)
            res[name] = {**res.get(name, {}), **{k: v[0] for k, v in new.items()}}
            with open(fp, "w") as f:
                json.dump(res, f)
        keys = sorted({k for v in res.values() for k in v})
        summ = {k: float(np.mean([v[k] for v in res.values() if k in v])) for k in keys}
        with open(d.rstrip("/\\") + "_summary.json", "w") as f:
            json.dump(dict(n=len(res), **summ), f, indent=1)
        print(f"[heldout] {d}: n={len(res)} " + " ".join(f"{k}={v:.4f}" for k, v in summ.items()), flush=True)


if __name__ == "__main__":
    main()
