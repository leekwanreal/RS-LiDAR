"""G5: the reward around the two candidates of the paper's example (Figure 1, Appendix D.5).

For GenEval prompt 98 ("a photo of a couch and a horse"), A is the lookahead candidate ranked first by ImageReward
(LiDAR follows it) and B the one ranked first by the smoothed score (RS-LiDAR follows it). This script measures the
reward *around* A and B: for each noise level sigma it scores Gaussian perturbations Pi(x + sigma u) of A and of B
(u shared by A and B), and records their pixel distance ||Pi(x + sigma u) - x|| to the centre. A reward that is high
only at the centre falls quickly with sigma; a stable one does not. Together with the guidance trajectory of G4
(distance of x0_hat to A and B at every step), this shows where the final images land and what the reward is there.

Everything follows the setting of the paper images (`experiments/landscape_slicing.py`, reproduced bit for bit by
`experiments/example_trajectory.py` in the original Kaggle environment): the same Phase 1 candidates (DPM-5, 50
candidates, seed 42 + prompt), decoded exactly as Phase 1 decodes them (fp16 VAE, chunks of 10, clamped), perturbed
in the decoder dtype and clamped, converted to PIL with the pipeline's image processor and scored by the same
ImageReward call. Two exact checks are printed and saved:
  * sigma = 0 gives the stored R(A) and R(B);
  * the four Phase 1 perturbation seeds (CRN seeds 10000 + m on the full 50-candidate tensor) give the stored
    smoothed scores of A and B.

It also runs Phase 2 once more from the same initial noise with the particle (guidance) scale set to 0 and records
it with the G4 logger: its x0_hat at step 0 is the common start point from which the LiDAR and RS-LiDAR trajectories
of G4 are pulled toward A and B, and the whole run is the unguided reference trajectory.

Usage (repository root, one GPU, a T4 is enough; ~7 minutes for the defaults):
  python -m experiments.reward_rings --prompt_index 98 --out_dir <dir>

Output: <out_dir>/reward_rings_<idx>.json with, per centre (A, B) and per sigma, the scores and distances of every
draw and their summary statistics, the unguided trajectory (same schema as the `record` of G4), the checks, the
environment and the arguments; final_unguided_<idx>.png and x0_step0_unguided_<idx>.png.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from experiments import example_trajectory as et
from experiments import guidance_trajectory as gt
from experiments import pool_tools as pt
from experiments.example_reference import REFERENCE_CONFIG


# ----------------------------------------------------------------------------------------------------------------
# pure helpers (CPU-testable)
# ----------------------------------------------------------------------------------------------------------------
def parse_floats(s):
    return [float(v) for v in str(s).split(",") if v.strip()]


def draw_seed(seed, sigma_index, draw):
    """Generator seed of one draw; the same draw is shared by A and B."""
    return int(seed) * 100000 + int(sigma_index) * 1000 + int(draw)


def perturb(x, sigma, gen):
    """x [C, 3, H, W] (centres) -> Pi(x + sigma u) with ONE u [1, 3, H, W] shared by all centres, in x's dtype."""
    u = torch.randn((1,) + tuple(x.shape[1:]), generator=gen, device=x.device, dtype=x.dtype)
    return (x + u * sigma).clamp(-1.0, 1.0)


def summarize(scores, dists):
    s = np.asarray(scores, dtype=float)
    d = np.asarray(dists, dtype=float)
    q = np.quantile(s, [0.1, 0.25, 0.5, 0.75, 0.9]) if len(s) else [np.nan] * 5
    return dict(n=int(len(s)), mean=float(s.mean()), std=float(s.std(ddof=1)) if len(s) > 1 else 0.0,
                q10=float(q[0]), q25=float(q[1]), median=float(q[2]), q75=float(q[3]), q90=float(q[4]),
                min=float(s.min()), max=float(s.max()), dist_mean=float(d.mean()), dist_std=float(d.std()))


def rings(centres, names, sigmas, n_draws, seed, score_batch, batch=8):
    """Score `n_draws` shared perturbations of each centre at each sigma (one draw at sigma = 0).

    centres [C, 3, H, W]; score_batch(x [N, 3, H, W]) -> float array [N]. Returns {name: {sigma: {...}}}.
    """
    out = {n: {} for n in names}
    for si, sigma in enumerate(sigmas):
        k = 1 if sigma == 0 else int(n_draws)
        scores = {n: [] for n in names}
        dists = {n: [] for n in names}
        for start in range(0, k, batch):
            ys = []
            for j in range(start, min(k, start + batch)):
                gen = torch.Generator(device=centres.device).manual_seed(draw_seed(seed, si, j))
                ys.append(perturb(centres, sigma, gen))
            y = torch.stack(ys)                                   # [b, C, 3, H, W]
            d = (y.float() - centres.float().unsqueeze(0)).flatten(2).norm(dim=2)  # [b, C]
            r = np.asarray(score_batch(y.flatten(0, 1)), dtype=float).reshape(y.shape[0], y.shape[1])
            for c, n in enumerate(names):
                scores[n] += r[:, c].tolist()
                dists[n] += d[:, c].double().cpu().tolist()
        for n in names:
            out[n][f"{sigma:g}"] = dict(sigma=float(sigma), scores=scores[n], dists=dists[n],
                                        **summarize(scores[n], dists[n]))
    return out


# ----------------------------------------------------------------------------------------------------------------
# run
# ----------------------------------------------------------------------------------------------------------------
def decode_like_phase1(pipe, latents, device, chunk=10):
    """`landscape_slicing.run_phase1_lookahead_dual_annotation`, step 2: fp16 VAE, chunks of 10, clamped."""
    vae = pipe.vae
    scaled = (latents / vae.config.scaling_factor).to(device=device, dtype=vae.dtype)
    outs = [vae.decode(scaled[i:i + chunk], return_dict=False)[0].clamp(-1.0, 1.0)
            for i in range(0, scaled.shape[0], chunk)]
    return torch.cat(outs, dim=0)


def phase1_check(ls, pipe, ir_model, decoded, prompt, a_idx, b_idx, sigma, mc_samples, device):
    """The Phase 1 smoothed scores of A and B recomputed with its own CRN seeds (10000 + m, full tensor)."""
    per_m = []
    for m in range(mc_samples):
        gen = torch.Generator(device=device).manual_seed(10000 + m)
        noise = torch.randn(decoded.shape, generator=gen, device=device, dtype=decoded.dtype) * sigma
        pert = (decoded[[a_idx, b_idx]] + noise[[a_idx, b_idx]]).clamp(-1.0, 1.0)
        pils = pipe.image_processor.postprocess(pert, output_type="pil")
        per_m.append(np.asarray(ls.score_single_reward_model(pils, prompt, "ImageReward", ir_model, device=device),
                                dtype=float))
    return np.mean(per_m, axis=0)


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    from rslidar_utils import setup_runtime
    setup_runtime()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    ls, pipe, ir_model = et.load_models(args.model_name, device)
    meta = pt.load_metadata(args.prompt_path)
    idx = args.prompt_index
    prompt = meta[idx]["prompt"]
    env = et.environment_versions()
    print("environment:", env, flush=True)

    t0 = time.time()
    with torch.inference_mode():
        ds_raw, ds_rs, p1 = et.phase1(ls, pipe, ir_model, args, idx, prompt, args.mc_samples, device)
        r_raw = ds_raw.data[idx]["rewards"].numpy().astype(float)
        r_rs = ds_rs.data[idx]["rewards"].numpy().astype(float)
        a_idx, b_idx = gt.find_ab(r_raw, r_rs)
        decoded = decode_like_phase1(pipe, ds_raw.data[idx]["latents"], device)
        print(f"prompt {idx}: A = #{a_idx} (R {r_raw[a_idx]:+.4f}, smoothed {r_rs[a_idx]:+.4f}), B = #{b_idx} "
              f"(R {r_raw[b_idx]:+.4f}, smoothed {r_rs[b_idx]:+.4f}); Phase 1 {time.time() - t0:.0f} s", flush=True)

        def score_batch(x):
            pils = pipe.image_processor.postprocess(x, output_type="pil")
            return ls.score_single_reward_model(pils, prompt, "ImageReward", ir_model, device=device)

        centres = decoded[[a_idx, b_idx]]                          # [2, 3, 512, 512], decoder dtype
        r0 = np.asarray(score_batch(centres), dtype=float)
        sm = phase1_check(ls, pipe, ir_model, decoded, prompt, a_idx, b_idx, args.sigma, args.mc_samples, device)
        checks = dict(R_stored=[float(r_raw[a_idx]), float(r_raw[b_idx])], R_recomputed=r0.tolist(),
                      smoothed_stored=[float(r_rs[a_idx]), float(r_rs[b_idx])], smoothed_recomputed=sm.tolist())
        checks["R_exact"] = bool(np.allclose(r0, checks["R_stored"], atol=1e-5))
        checks["smoothed_exact"] = bool(np.allclose(sm, checks["smoothed_stored"], atol=1e-5))
        print(f"check: R(A), R(B) recomputed {r0[0]:+.4f}, {r0[1]:+.4f} (stored {r_raw[a_idx]:+.4f}, "
              f"{r_raw[b_idx]:+.4f}) -> exact {checks['R_exact']}; smoothed recomputed {sm[0]:+.4f}, {sm[1]:+.4f} "
              f"(stored {r_rs[a_idx]:+.4f}, {r_rs[b_idx]:+.4f}) -> exact {checks['smoothed_exact']}", flush=True)
        l2_ab = float(gt.l2_to_refs(centres[:1].float(), centres[1:].float())[0, 0])

        t1 = time.time()
        res = rings(centres, ("A", "B"), parse_floats(args.sigmas), args.num_draws, args.ring_seed, score_batch,
                    batch=args.batch)
        # 3. the same initial noise without guidance (particle scale 0): the common start point of the trajectories
        #    of G4, recorded with the G4 logger (same decoding of A and B, same distances, same reward call)
        if ls.DDIMScheduler is not None and not isinstance(pipe.scheduler, ls.DDIMScheduler):
            pipe.scheduler = ls.DDIMScheduler.from_config(pipe.scheduler.config)  # as run_phase2_target_steering
        lat = ds_raw.data[idx]["latents"]
        refs = pt.decode(pipe.vae, lat[[a_idx, b_idx]], batch_size=2, clamp=True)  # as example_trajectory
        logger = gt.TrajectoryLogger(pipe.vae, refs, lat, ds_raw.data[idx]["rewards"], a_idx, b_idx, args.lmbda,
                                     args.resampling_t_end, prompt, et.make_score_fn(ls, ir_model, device), [0],
                                     reward_every=1, decode_batch=1)
        unguided_args = argparse.Namespace(**{**vars(args), "particle_scale": 0.0})
        t2 = time.time()
        final_unguided = et.logged_phase2(pipe, ds_raw, idx, prompt, args.lmbda, unguided_args, device, logger)
        final_unguided.save(os.path.join(args.out_dir, f"final_unguided_{idx:05d}.png"))
        logger.previews[0][0].save(os.path.join(args.out_dir, f"x0_step0_unguided_{idx:05d}.png"))
        rec = logger.rec
        print(f"unguided run: step 0 x0_hat at L2 {rec['l2_A'][0][0]:.1f} from A, {rec['l2_B'][0][0]:.1f} from B, "
              f"R {rec['R_x0'][0][0]:+.3f}; final at {rec['l2_A'][-1][0]:.1f} / {rec['l2_B'][-1][0]:.1f}, "
              f"R {rec['R_x0'][-1][0]:+.3f} ({time.time() - t2:.0f} s)", flush=True)
    for s in parse_floats(args.sigmas):
        a, b = res["A"][f"{s:g}"], res["B"][f"{s:g}"]
        print(f"sigma {s:<5g} | A: mean {a['mean']:+.3f} (q10 {a['q10']:+.3f}, q90 {a['q90']:+.3f}), dist {a['dist_mean']:6.1f}"
              f" | B: mean {b['mean']:+.3f} (q10 {b['q10']:+.3f}, q90 {b['q90']:+.3f}), dist {b['dist_mean']:6.1f}",
              flush=True)
    out = dict(prompt_index=idx, prompt=prompt, A_index=a_idx, B_index=b_idx, l2_AB=l2_ab,
               R_A=float(r_raw[a_idx]), R_B=float(r_raw[b_idx]), smoothed_A=float(r_rs[a_idx]),
               smoothed_B=float(r_rs[b_idx]), phase1=p1, checks=checks, rings=res, seconds=time.time() - t1,
               unguided_trajectory=rec, env=env, args=vars(args))
    path = os.path.join(args.out_dir, f"reward_rings_{idx:05d}.json")
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path, flush=True)
    return out


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--prompt_index", type=int, default=98)
    p.add_argument("--prompt_path", default=pt.DEFAULT_METADATA)
    p.add_argument("--model_name", default="runwayml/stable-diffusion-v1-5")
    p.add_argument("--sigmas", default="0,0.05,0.1,0.25,0.5,0.75,1",
                   help="noise levels (pixel standard deviation on the [-1, 1] scale)")
    p.add_argument("--num_draws", type=int, default=32, help="perturbations per sigma (one at sigma = 0)")
    p.add_argument("--ring_seed", type=int, default=2026, help="seed of the ring draws (independent of Phase 1)")
    p.add_argument("--batch", type=int, default=8, help="draws scored per batch (x 2 centres)")
    # Phase 1 setting of the paper images (must stay equal to experiments/example_reference.REFERENCE_CONFIG)
    p.add_argument("--num_lookahead", type=int, default=REFERENCE_CONFIG["num_lookahead"])
    p.add_argument("--lookahead_steps", type=int, default=REFERENCE_CONFIG["lookahead_steps"])
    p.add_argument("--sigma", type=float, default=REFERENCE_CONFIG["sigma"], help="Phase 1 smoothing radius")
    p.add_argument("--mc_samples", type=int, default=REFERENCE_CONFIG["mc_samples"], help="Phase 1 M")
    p.add_argument("--use_crn", action="store_true", default=REFERENCE_CONFIG["use_crn"])
    p.add_argument("--seed", type=int, default=REFERENCE_CONFIG["seed"], help="Phase 1 seed (read by et.phase1)")
    # Phase 2 setting of the paper images, used for the unguided run (particle scale set to 0)
    p.add_argument("--lmbda", type=float, default=REFERENCE_CONFIG["lmbda"])
    p.add_argument("--guidance_scale", type=float, default=REFERENCE_CONFIG["guidance_scale"])
    p.add_argument("--particle_scale", type=float, default=REFERENCE_CONFIG["particle_scale"])
    p.add_argument("--target_steps", type=int, default=REFERENCE_CONFIG["target_steps"])
    p.add_argument("--resampling_t_end", type=int, default=REFERENCE_CONFIG["resampling_t_end"])
    p.add_argument("--device", default=None)
    p.add_argument("--out_dir", required=True)
    return p


if __name__ == "__main__":
    a = build_parser().parse_args()
    main(a)
