"""G4: re-run the qualitative example of the paper (Figure 1, Appendix D.5) and record its guidance trajectory.

The Vanilla, LiDAR and RS-LiDAR images of the paper for GenEval prompts 98 ("a photo of a couch and a horse"), 80
and 138 come from `experiments/landscape_slicing.py` (Kaggle, 14/10/2026): its own lookahead pool (DPM-5, 50
candidates, seed 42 + prompt), sigma = 1, DDIM-50 target, scales 12.5, t_end = 200, one image per method, initial
noise seed 42 * 1000 + prompt. With the Table 1 hyperparameters M = 4 and lambda = 5000 (run 5) and with M = 16,
lambda = 1500 (a later run made only for smoother 1D slices) the images of prompts 98 and 80 are byte-identical. The
run is deterministic given its seeds (per-prompt generators, DDIM with eta = 0) and its Phase 1 / Phase 2 code has
not changed numerically since. This script re-runs it with the *same* functions of `experiments.landscape_slicing`
(imported, not copied):

  1. Phase 1: `run_phase1_lookahead_dual_annotation` -> the 50 candidates scored by R and by the smoothed score.
     A = argmax R (LiDAR follows it), B = argmax smoothed score (RS-LiDAR follows it); both are saved as images.
  2. Reference Phase 2: `run_phase2_target_steering` -> Vanilla, LiDAR and RS-LiDAR images, compared with the
     fingerprints of the paper images (`experiments/example_reference.py`): bitwise equal, visually equal, or not.
  3. Logged Phase 2: LiDAR and RS-LiDAR again from the same initial noise and the same guidance arguments, observed
     through `callback_on_step_end` (the callback returns nothing). At every DDIM step it records, for the Tweedie
     estimate x0_hat(x_t): the pixel L2 distance to A and to B, ImageReward, and the softmax mass of the reward
     weights on A and on B; it saves previews at chosen steps. The final images are checked to be identical to the
     reference run.
--configs lists (lambda, M) pairs tried in order until the paper images are reproduced; the default tries the
Table 1 hyperparameters (5000, 4) first and the later slicing run (1500, 16) only if the first does not reproduce.

Usage (from the repository root, one GPU; a T4 is enough, ~4 minutes per prompt):
  python -m experiments.example_trajectory --prompt_indices 98,80,138 --out_dir <dir>

Outputs in <out_dir>: trajectory_{lidar,rs}_<idx>.json (same schema as experiments/guidance_trajectory.py),
previews_{lidar,rs}_<idx>.png, final_{unsteered,lidar,rs}_<idx>.png, candidate_{A,B}_<idx>.png,
candidates_<idx>.json (all 50 raw and smoothed scores), summary_<idx>.json and summary.json (with the check).
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

from experiments import guidance_trajectory as gt
from experiments import pool_tools as pt
from experiments.example_reference import REFERENCE, REFERENCE_CONFIG

BRANCHES = (("unsteered", "img_unsteered"), ("lidar", "img_vanilla"), ("rs", "img_rs"))
REF_BRANCH = {"unsteered": "unsteered", "lidar": "vanilla", "rs": "rs"}  # key names used by the Kaggle run
FIXED_KEYS = ("seed", "num_lookahead", "lookahead_steps", "sigma", "use_crn", "guidance_scale", "particle_scale",
              "target_steps", "resampling_t_end")  # must equal the reference run for the image check to apply


# ----------------------------------------------------------------------------------------------------------------
# pure helpers (CPU-testable)
# ----------------------------------------------------------------------------------------------------------------
def fingerprint(img):
    """(sha256 of the RGB uint8 pixels, 8 x 8 box thumbnail flattened) of a PIL image."""
    from PIL import Image
    im = img.convert("RGB")
    a = np.asarray(im)
    thumb = np.asarray(im.resize((8, 8), Image.BOX)).astype(int).flatten()
    return hashlib.sha256(a.tobytes()).hexdigest(), thumb


def compare_to_reference(img, key, visual_tol=3.0):
    """'bitwise', 'visual' (mean |thumbnail diff| <= visual_tol on 0..255) or 'different'; (None, None) if no reference."""
    ref = REFERENCE.get(key)
    if ref is None:
        return None, None
    sha, thumb = fingerprint(img)
    mad = float(np.abs(thumb - np.asarray(ref["thumb8"])).mean())
    if sha == ref["sha256"]:
        return "bitwise", mad
    return ("visual" if mad <= visual_tol else "different"), mad


def check_applies(args):
    """The image check is meaningful only if every setting other than (lambda, M) equals the reference run."""
    return all(getattr(args, k) == REFERENCE_CONFIG[k] for k in FIXED_KEYS)


def parse_configs(s):
    """'5000:4,1500:16' -> [(5000.0, 4), (1500.0, 16)]."""
    out = []
    for item in str(s).split(","):
        if item.strip():
            lam, m = item.split(":")
            out.append((float(lam), int(m)))
    return out


def reproduced(check):
    return bool(check) and all(c["verdict"] in ("bitwise", "visual") for c in check.values())


def compare_phase1(stats, ref, tol=1e-6):
    """(exact, gaps): exact if mean, max and min of the raw scores equal the original run's within tol."""
    gaps = {k: abs(float(stats[k]) - float(ref[k])) for k in ("r_mean", "r_max", "r_min")}
    return max(gaps.values()) <= tol, gaps


def environment_versions():
    """Versions of the libraries that decide the numerics of the run (printed and stored with every result)."""
    import importlib
    import platform
    out = {"python": platform.python_version()}
    out["torch"] = torch.__version__
    out["cuda"] = torch.version.cuda
    out["cudnn"] = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    for mod in ("torchvision", "diffusers", "transformers", "timm", "ImageReward", "PIL", "numpy", "accelerate"):
        try:
            out[mod] = getattr(importlib.import_module(mod), "__version__", None)
        except Exception:  # noqa: BLE001 - a missing package is reported, not fatal
            out[mod] = None
    return out


def landscape_fkd_args(ds, idx, lmbda, scale, target_steps, t_end):
    """The guidance arguments of `landscape_slicing.run_phase2_target_steering` (LiDAR and RS-LiDAR branches)."""
    return dict(lmbda=lmbda, scale=scale, reward_type="ImageReward", num_particles=1, use_smc=False, use_rag=True,
                FK_lmbda=lmbda, FK_resample_t_start=1000, FK_resample_t_end=t_end,
                top_k=len(ds.data[idx]["latents"]), rag_dataset=ds, adaptive_resampling=False, resample_frequency=1,
                time_steps=target_steps, resampling_t_end=t_end, guidance_reward_fn="ImageReward",
                potential_type="l2")


# ----------------------------------------------------------------------------------------------------------------
# run
# ----------------------------------------------------------------------------------------------------------------
def load_models(model_name, device):
    """Pipeline and ImageReward exactly as `landscape_slicing.main` loads them."""
    import experiments.landscape_slicing as ls  # applies its transformers compatibility shims on import
    dtype = torch.float16 if "cuda" in device else torch.float32
    pipe_cls = ls.FKDStableDiffusion if ls.FKDStableDiffusion is not None else ls.StableDiffusionPipeline
    pipe = pipe_cls.from_pretrained(model_name, torch_dtype=dtype, safety_checker=None).to(device)
    pipe.set_progress_bar_config(disable=True)
    if "x0_preds" not in pipe._callback_tensor_inputs:  # let the step callback read the Tweedie estimate
        pipe._callback_tensor_inputs = list(pipe._callback_tensor_inputs) + ["x0_preds"]
    if ls.rm_load is None:
        raise RuntimeError("ImageReward could not be imported")
    ir_model = ls.rm_load("ImageReward-v1.0")
    return ls, pipe, ir_model


def make_score_fn(ls, ir_model, device):
    """score_fn(prompt, x[N,3,H,W] in [-1,1]) -> {"ImageReward": float64[N]} with the Kaggle run's scorer."""
    def score(prompt, x):
        pils = pt.to_pil(x)
        return {"ImageReward": np.asarray(ls.score_single_reward_model(pils, prompt, "ImageReward", ir_model,
                                                                       device=device), dtype=np.float64)}
    return score


def logged_phase2(pipe, ds, idx, prompt, lmbda, args, device, logger):
    """One guided Phase 2 run from the reference initial noise, observed by `logger`."""
    from experiments.landscape_slicing import extract_single_pil_image
    init_gen = torch.Generator(device=device).manual_seed(args.seed * 1000 + idx)
    init_latents = torch.randn((1, 4, 64, 64), generator=init_gen, device=device,
                               dtype=torch.float16 if "cuda" in device else torch.float32)
    fkd = landscape_fkd_args(ds, idx, lmbda, args.particle_scale, args.target_steps, args.resampling_t_end)
    with torch.inference_mode():
        out = pipe(prompt=prompt, prompt_idx=idx, num_inference_steps=args.target_steps,
                   guidance_scale=args.guidance_scale, latents=init_latents.clone(), fkd_args=fkd,
                   callback_on_step_end=logger, callback_on_step_end_tensor_inputs=["latents", "x0_preds"])
    return extract_single_pil_image(out)


def phase1(ls, pipe, ir_model, args, idx, prompt, mc_samples, device):
    return ls.run_phase1_lookahead_dual_annotation(
        pipe=pipe, vae=pipe.vae, ir_model=ir_model, prompt=prompt, real_idx=idx, num_particles=args.num_lookahead,
        guidance_steps=args.lookahead_steps, sigma=args.sigma, mc_samples=mc_samples, use_crn=args.use_crn,
        seed=args.seed, device=device)


def unsteered_image(ls, pipe, prompt, idx, args, device):
    """The Vanilla branch of `landscape_slicing.run_phase2_target_steering` (same noise, scheduler and call)."""
    init_gen = torch.Generator(device=device).manual_seed(args.seed * 1000 + idx)
    init_latents = torch.randn((1, 4, 64, 64), generator=init_gen, device=device,
                               dtype=torch.float16 if "cuda" in device else torch.float32)
    if ls.DDIMScheduler is not None and not isinstance(pipe.scheduler, ls.DDIMScheduler):
        pipe.scheduler = ls.DDIMScheduler.from_config(pipe.scheduler.config)
    with torch.inference_mode():
        out = ls.StableDiffusionPipeline.__call__(pipe, prompt=prompt, num_inference_steps=args.target_steps,
                                                  guidance_scale=args.guidance_scale, latents=init_latents.clone())
    return ls.extract_single_pil_image(out)


def probe(ls, pipe, ir_model, args, prompts, meta, device):
    """Cheap check that this environment reproduces the original run exactly (no smoothing, no guidance).

    Per prompt: Phase 1 raw scores (mean, max, min must equal the original to float precision) and the Vanilla image
    (must be bitwise equal to the paper image). Also saves the five candidates ranked first by R. Writes probe.json.
    """
    from PIL import ImageDraw
    from experiments.example_reference import REFERENCE_PHASE1
    rows = []
    for idx in prompts:
        prompt = meta[idx]["prompt"]
        ds_raw, _, p1 = phase1(ls, pipe, ir_model, args, idx, prompt, 0, device)  # M = 0: raw scores only
        stats = {"r_mean": p1["r_vanilla_mean"], "r_max": p1["r_vanilla_max"], "r_min": p1["r_vanilla_min"]}
        ref = REFERENCE_PHASE1.get(idx)
        exact, gaps = compare_phase1(stats, ref) if ref else (None, None)
        img = unsteered_image(ls, pipe, prompt, idx, args, device)
        verdict, mad = compare_to_reference(img, f"{idx}_unsteered")
        r = ds_raw.data[idx]["rewards"].numpy().astype(float)
        top = np.argsort(-r)[:5]
        pils = pt.to_pil(pt.decode(pipe.vae, ds_raw.data[idx]["latents"][list(top)], batch_size=5, clamp=True))
        from PIL import Image
        grid = Image.new("RGB", (5 * 256, 276), "white")
        draw = ImageDraw.Draw(grid)
        for j, (k, im) in enumerate(zip(top, pils)):
            grid.paste(im.resize((256, 256)), (j * 256, 20))
            draw.text((j * 256 + 4, 4), f"#{k}  R {r[k]:+.4f}", fill="black")
        grid.save(os.path.join(args.out_dir, f"probe_top5_{idx:05d}.png"))
        img.save(os.path.join(args.out_dir, f"probe_unsteered_{idx:05d}.png"))
        row = dict(prompt_index=idx, phase1_exact=exact, phase1_gaps=gaps, phase1_stats=stats,
                   unsteered=verdict, unsteered_thumb_diff=mad, top5=[[int(k), float(r[k])] for k in top])
        rows.append(row)
        print(f"probe prompt {idx}: Phase 1 exact {exact} (largest gap {max(gaps.values()) if gaps else float('nan'):.2e}) | "
              f"Vanilla image {verdict} (thumb diff {mad:.2f}) | top-5 R " +
              ", ".join(f"#{k} {r[k]:+.4f}" for k in top), flush=True)
    env = environment_versions()
    match = all(row["phase1_exact"] and row["unsteered"] == "bitwise" for row in rows)
    json.dump({"env": env, "match": match, "prompts": rows}, open(os.path.join(args.out_dir, "probe.json"), "w"),
              indent=1)
    print("environment:", env, flush=True)
    print(f"ENV MATCH: {match}", flush=True)
    return match


def run_prompt(ls, pipe, ir_model, score_fn, args, idx, prompt, device):
    out_dir = args.out_dir
    # 1-2. for each (lambda, M): Phase 1 with M, reference Phase 2 with lambda, image check; stop once reproduced
    tried = []
    for lmbda, m_samples in parse_configs(args.configs):
        t0 = time.time()
        ds_raw, ds_rs, p1 = phase1(ls, pipe, ir_model, args, idx, prompt, m_samples, device)
        res = ls.run_phase2_target_steering(
            pipe=pipe, prompt=prompt, real_idx=idx, ds_vanilla=ds_raw, ds_rs=ds_rs, ir_model=ir_model,
            guidance_scale=args.guidance_scale, particle_scale=args.particle_scale, target_steps=args.target_steps,
            lmbda=lmbda, resampling_t_end=args.resampling_t_end, seed=args.seed, device=device)
        imgs = {b: ls.extract_single_pil_image(res[k]) for b, k in BRANCHES}
        check = {}
        if check_applies(args):
            for b in imgs:
                verdict, mad = compare_to_reference(imgs[b], f"{idx}_{REF_BRANCH[b]}")
                if verdict is not None:
                    check[b] = {"verdict": verdict, "thumb_mad": mad}
        print(f"prompt {idx}, lambda {lmbda:g}, M {m_samples}: paper images "
              + (", ".join(f"{b} {c['verdict']} (thumb diff {c['thumb_mad']:.2f})" for b, c in check.items())
                 or "not stored for this prompt") + f" ({time.time() - t0:.0f} s)", flush=True)
        tried.append(dict(lmbda=lmbda, M=m_samples, ds_raw=ds_raw, ds_rs=ds_rs, p1=p1, imgs=imgs, check=check))
        if not check or reproduced(check):
            break
    good = [t for t in tried if reproduced(t["check"])]
    run = good[0] if good else tried[0]
    if tried[0]["check"] and not good:
        print(f"  WARNING: prompt {idx}: no configuration reproduces the paper images; the trajectory uses "
              f"lambda {run['lmbda']:g}, M {run['M']}", flush=True)
    lmbda, ds_raw, ds_rs, ref_imgs = run["lmbda"], run["ds_raw"], run["ds_rs"], run["imgs"]

    lat = ds_raw.data[idx]["latents"]
    r_raw = ds_raw.data[idx]["rewards"].numpy().astype(float)
    r_rs = ds_rs.data[idx]["rewards"].numpy().astype(float)
    a_idx, b_idx = gt.find_ab(r_raw, r_rs)
    refs = pt.decode(pipe.vae, lat[[a_idx, b_idx]], batch_size=2, clamp=True)  # [2, 3, 512, 512]
    for name, im in zip(("A", "B"), pt.to_pil(refs)):
        im.save(os.path.join(out_dir, f"candidate_{name}_{idx:05d}.png"))
    for b, im in ref_imgs.items():
        im.save(os.path.join(out_dir, f"final_{b}_{idx:05d}.png"))
    l2_ab = float(gt.l2_to_refs(refs[:1], refs[1:])[0, 0])
    order_raw, order_rs = np.argsort(-r_raw), np.argsort(-r_rs)
    json.dump({"prompt_index": idx, "prompt": prompt, "lmbda": lmbda, "M": run["M"], "R": r_raw.tolist(),
               "R_smoothed": r_rs.tolist(), "A_index": a_idx, "B_index": b_idx,
               "rank_of_A_under_smoothed": int(np.where(order_rs == a_idx)[0][0]) + 1,
               "rank_of_B_under_R": int(np.where(order_raw == b_idx)[0][0]) + 1, "phase1": run["p1"]},
              open(os.path.join(out_dir, f"candidates_{idx:05d}.json"), "w"), indent=1)
    r_final = {b: float(score_fn(prompt, pt.pil_to_tensor([im]))["ImageReward"][0]) for b, im in ref_imgs.items()}
    print(f"  A = #{a_idx} (R {r_raw[a_idx]:+.3f}, smoothed {r_rs[a_idx]:+.3f}), B = #{b_idx} "
          f"(R {r_raw[b_idx]:+.3f}, smoothed {r_rs[b_idx]:+.3f}); final R " +
          ", ".join(f"{k} {v:+.3f}" for k, v in r_final.items()), flush=True)

    # 3. logged runs (same noise, same arguments) -> trajectories
    out = {"prompt_index": idx, "prompt": prompt, "lmbda": lmbda, "M": run["M"], "A_index": a_idx, "B_index": b_idx,
           "R_A": float(r_raw[a_idx]), "R_B": float(r_raw[b_idx]), "smoothed_A": float(r_rs[a_idx]),
           "smoothed_B": float(r_rs[b_idx]), "l2_AB": l2_ab, "R_final": r_final,
           "reproduction": {f"lambda{t['lmbda']:g}_M{t['M']}": t["check"] for t in tried}, "methods": {}}
    for m, ds in (("lidar", ds_raw), ("rs", ds_rs)):
        logger = gt.TrajectoryLogger(pipe.vae, refs, lat, ds.data[idx]["rewards"], a_idx, b_idx, lmbda,
                                     args.resampling_t_end, prompt, score_fn, gt.parse_int_list(args.preview_steps),
                                     reward_every=args.reward_every, decode_batch=1)
        t1 = time.time()
        final = logged_phase2(pipe, ds, idx, prompt, lmbda, args, device, logger)
        same = fingerprint(final)[0] == fingerprint(ref_imgs[m])[0]
        x_final = pt.pil_to_tensor([final])
        d_final = gt.l2_to_refs(x_final, refs)
        rows = [[logger.previews[s][0] for s in sorted(logger.previews)] + [final]]
        gt.preview_grid(rows).save(os.path.join(out_dir, f"previews_{m}_{idx:05d}.png"))
        summary = {"final_l2_A": d_final[:, 0].tolist(), "final_l2_B": d_final[:, 1].tolist(),
                   "final_R": [r_final[m]], "seconds": time.time() - t1, "preview_steps": sorted(logger.previews),
                   "identical_to_reference_run": bool(same)}
        json.dump({"method": m, "prompt_index": idx, "prompt": prompt, "A_index_in_method_order": a_idx,
                   "B_index_in_method_order": b_idx, "R_A": float(r_raw[a_idx]), "R_B": float(r_raw[b_idx]),
                   "l2_AB": l2_ab, "lmbda": lmbda, "M": run["M"], "record": logger.rec, "summary": summary,
                   "args": vars(args)}, open(os.path.join(out_dir, f"trajectory_{m}_{idx:05d}.json"), "w"), indent=1)
        out["methods"][m] = summary
        print(f"  {m}: final L2 to A {d_final[0, 0]:.1f}, to B {d_final[0, 1]:.1f}; final R {r_final[m]:+.3f}; "
              f"logged run identical to reference run: {same} ({summary['seconds']:.0f} s)", flush=True)
    return out


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    from rslidar_utils import setup_runtime
    setup_runtime()
    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        torch.cuda.set_device(0)
        device = "cuda:0"
    else:
        device = "cpu"
    ls, pipe, ir_model = load_models(args.model_name, device)
    meta = pt.load_metadata(args.prompt_path)
    if args.probe:
        probe(ls, pipe, ir_model, args, gt.parse_int_list(args.prompt_indices), meta, device)
        return
    score_fn = make_score_fn(ls, ir_model, device)
    print("environment:", environment_versions(), flush=True)
    results = []
    for idx in gt.parse_int_list(args.prompt_indices):
        sfile = os.path.join(args.out_dir, f"summary_{idx:05d}.json")
        if args.resume and os.path.exists(sfile):
            results.append(json.load(open(sfile)))
            print(f"prompt {idx}: done before, skipped", flush=True)
            continue
        res = run_prompt(ls, pipe, ir_model, score_fn, args, idx, meta[idx]["prompt"], device)
        json.dump(res, open(sfile, "w"), indent=1)
        results.append(res)
    json.dump({"prompts": results, "args": vars(args), "env": environment_versions()},
              open(os.path.join(args.out_dir, "summary.json"), "w"), indent=1)
    print("wrote", os.path.join(args.out_dir, "summary.json"))


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompt_indices", default="98,80,138")
    p.add_argument("--prompt_path", default=pt.DEFAULT_METADATA)
    p.add_argument("--model_name", default="runwayml/stable-diffusion-v1-5")
    p.add_argument("--configs", default="5000:4,1500:16",
                   help="(lambda:M) pairs tried in order until the paper images are reproduced")
    p.add_argument("--seed", type=int, default=REFERENCE_CONFIG["seed"])
    p.add_argument("--num_lookahead", type=int, default=REFERENCE_CONFIG["num_lookahead"])
    p.add_argument("--lookahead_steps", type=int, default=REFERENCE_CONFIG["lookahead_steps"])
    p.add_argument("--sigma", type=float, default=REFERENCE_CONFIG["sigma"])
    p.add_argument("--use_crn", action="store_true", default=REFERENCE_CONFIG["use_crn"])
    p.add_argument("--no_crn", action="store_false", dest="use_crn")
    p.add_argument("--guidance_scale", type=float, default=REFERENCE_CONFIG["guidance_scale"])
    p.add_argument("--particle_scale", type=float, default=REFERENCE_CONFIG["particle_scale"])
    p.add_argument("--target_steps", type=int, default=REFERENCE_CONFIG["target_steps"])
    p.add_argument("--resampling_t_end", type=int, default=REFERENCE_CONFIG["resampling_t_end"])
    p.add_argument("--preview_steps", default="0,5,10,20,30,40", help="DDIM step indices whose x0_hat previews are saved")
    p.add_argument("--reward_every", type=int, default=1, help="score x0_hat every n steps (0: never)")
    p.add_argument("--device", default=None)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--probe", action="store_true",
                   help="only check that this environment reproduces the original run (Phase 1 raw scores and the "
                        "Vanilla image), writing probe.json; ~1 minute per prompt")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
