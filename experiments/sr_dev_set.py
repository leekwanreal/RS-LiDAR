"""Build the SR dev set (parameter choice only) from a paired LR/HR folder, with checks.

StableSR-TestSets ships DIV2K_V2_val/lq (LR, 128 px) and DIV2K_V2_val/gt (HR, 512 px), same file names, 30 patches
per DIV2K source image (<id>_pch_<k>.png). The LR and HR folders are found by image size (not by folder name):
HR must be exactly --scale times LR and LR must be at most --max_lr_side. --count patches are taken from --count
different source images (evenly spaced over the sorted source ids, middle patch of each), and copied with the same
file name to <out>/LR and <out>/HR. <out>/dev_set.json records the selection.

An existing <out> that does not hold exactly this selection with the expected sizes (e.g. LR copies of HR images)
is renamed to <out>_bad_<time> (never deleted), so nothing generated from a wrong dev set is reused.
"""
import argparse
import glob
import json
import os
import shutil
import time


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--src", required=True, help="folder holding the LR and HR subfolders (e.g. DIV2K_V2_val)")
    p.add_argument("--out", required=True)
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--scale", type=int, default=4)
    p.add_argument("--max_lr_side", type=int, default=256)
    return p


def _size(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def find_pair_dirs(src, scale=4, max_lr_side=256):
    """(lr_dir, hr_dir, lr_size, hr_size): the folders with the smallest and largest images under src."""
    by_dir = {}
    for p in glob.glob(os.path.join(src, "**", "*.png"), recursive=True):
        by_dir.setdefault(os.path.dirname(p), []).append(p)
    sizes = {d: _size(sorted(ps)[0]) for d, ps in by_dir.items()}
    if len(sizes) < 2:
        raise SystemExit(f"[sr_dev_set] need an LR and an HR folder under {src}, found: {sizes}")
    lr_dir = min(sizes, key=lambda d: min(sizes[d]))
    hr_dir = max(sizes, key=lambda d: min(sizes[d]))
    lr, hr = sizes[lr_dir], sizes[hr_dir]
    if hr != (lr[0] * scale, lr[1] * scale) or max(lr) > max_lr_side:
        raise SystemExit(f"[sr_dev_set] no LR/HR pair with HR = {scale} x LR and LR <= {max_lr_side} px under {src}: "
                         + ", ".join(f"{os.path.relpath(d, src)} {s}" for d, s in sizes.items()))
    return lr_dir, hr_dir, lr, hr


def select(names, count):
    """count names from count different sources (prefix before '_pch'), evenly spaced; middle patch of each."""
    groups = {}
    for n in sorted(names):
        groups.setdefault(n.split("_pch")[0], []).append(n)
    keys = sorted(groups)
    if len(keys) >= count:
        return [groups[keys[i * len(keys) // count]][len(groups[keys[i * len(keys) // count]]) // 2]
                for i in range(count)]
    alln = sorted(names)
    if len(alln) < count:
        raise SystemExit(f"[sr_dev_set] only {len(alln)} paired images, need {count}")
    return [alln[i * len(alln) // count] for i in range(count)]


def existing_ok(out, names, lr_size, hr_size):
    for sub, size in (("LR", lr_size), ("HR", hr_size)):
        have = sorted(os.path.basename(p) for p in glob.glob(os.path.join(out, sub, "*.png")))
        if have != sorted(names) or any(_size(os.path.join(out, sub, n)) != size for n in have):
            return False
    return True


def main(argv=None):
    args = build_parser().parse_args(argv)
    lr_dir, hr_dir, lr_size, hr_size = find_pair_dirs(args.src, args.scale, args.max_lr_side)
    common = sorted(set(map(os.path.basename, glob.glob(os.path.join(lr_dir, "*.png"))))
                    & set(map(os.path.basename, glob.glob(os.path.join(hr_dir, "*.png")))))
    names = select(common, args.count)
    out = args.out.rstrip("/\\")
    has_any = any(glob.glob(os.path.join(out, sub, "*.png")) for sub in ("LR", "HR"))
    if has_any and not existing_ok(out, names, lr_size, hr_size):
        bad = f"{out}_bad_{time.strftime('%Y%m%d_%H%M%S')}"
        os.rename(out, bad)
        print(f"[sr_dev_set] existing dev set did not match (wrong images or sizes) -> moved to {bad}", flush=True)
    for sub, d in (("LR", lr_dir), ("HR", hr_dir)):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
        for n in names:
            t = os.path.join(out, sub, n)
            if not os.path.exists(t):
                shutil.copyfile(os.path.join(d, n), t)
    if not existing_ok(out, names, lr_size, hr_size):
        raise SystemExit(f"[sr_dev_set] copy check failed in {out}")
    info = dict(src=args.src, lr_dir=lr_dir, hr_dir=hr_dir, lr_size=list(lr_size), hr_size=list(hr_size),
                count=len(names), names=names)
    with open(os.path.join(out, "dev_set.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"[sr_dev_set] {len(names)} images from {len(set(n.split('_pch')[0] for n in names))} sources | "
          f"LR {os.path.relpath(lr_dir, args.src)} {lr_size} | HR {os.path.relpath(hr_dir, args.src)} {hr_size}",
          flush=True)


if __name__ == "__main__":
    main()
