"""G4: trajectory of the LiDAR and RS-LiDAR target samplers toward the candidates A and B (Table 1 configuration).

For a GenEval prompt, A is the lookahead candidate ranked first by the raw reward R (LiDAR follows it) and B the
candidate ranked first by the smoothed score (RS-LiDAR follows it), both taken from the Table 1 pools (SD 1.5,
DPM-5, K = 50, seed 100; smoothed pool sigma = 1, M = 4, i.i.d.), the pools behind Table 1, Table 4 and the
371-prompt curve. Both methods run Phase 2 with the Table 1 setting (DDPM-100, eta = 1, scale 12.5, lambda = 5000,
K = 50, four particles, guidance for t > 200) through the unmodified pipeline
`fkd_diffusers.fkd_pipeline_sd.FKDStableDiffusion`, from the seed that `LiDAR_sampling.py --per_prompt_seed` uses for
the prompt (`rslidar_utils.prompt_seed(seed, idx)`), so both methods start from the same noise and the images can be
regenerated with the standard entry point. This script only observes the run through `callback_on_step_end`; with
--verify_plain it repeats each run without the callback and checks that the final images are pixel-identical.
At every step it records, for the Tweedie estimate x0_hat(x_t) of each particle:
  * the pixel L2 distance (decoded, [-1, 1], D = 3 * 512 * 512) to A, to B and to the start of the run;
  * the reward R(x0_hat) (ImageReward by default);
  * the softmax mass that the reward weights w^r of Eq. (6) put on A and on B (recomputed with the formula of
    `FKDStableDiffusion.get_sample_guide`, in float32);
and it saves decoded previews of x0_hat at chosen steps and the final images.

Nothing here changes the samplers: the pipeline, `LiDAR_sampling.py` and the pools are read only.

Usage (from the repository root, on a GPU; one T4 is enough):
  python -m experiments.guidance_trajectory \
      --raw_pool Lookahead_samples/Lookahead_SD15_DPM5_n50_seed100 \
      --rs_pool Lookahead_samples/RSLookahead_SD15_DPM5_n50_sig1.0_M4_seed100 \
      --prompt_indices 98,138,80,12,331,457 --verify_plain --out_dir <drive>/extra_experiments/G4_trajectory

Outputs (per prompt and method): trajectory_<method>_<idx>.json, previews_<method>_<idx>.png (one row per
particle, one column per preview step, the last column being the final image), final_<method>_<idx>_<n>.png; and
summary.json over all prompts.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from experiments import pool_tools as pt
from rslidar_utils import prompt_seed

METHODS = ("lidar", "rs")  # LiDAR follows the raw pool, RS-LiDAR the smoothed pool (same latents)


# ----------------------------------------------------------------------------------------------------------------
# pure helpers (CPU-testable)
# ----------------------------------------------------------------------------------------------------------------
def reward_weights(cand_latents, rewards, latents, alpha_prod_t, lmbda):
    """LiDAR weights of Eq. (6)-(7) for the current latents, as in `FKDStableDiffusion.get_sample_guide`.

    cand_latents: [K, 4, h, w]; rewards: [K]; latents: [B, 4, h, w]; alpha_prod_t: scalar (alpha-bar_t).
    Returns (w [B, K], w_r [B, K]) in float32: w = softmax(potential), w_r = softmax(lmbda * r + potential) with
    potential_k = -||x_t - sqrt(abar_t) z_k||^2 / (2 (1 - abar_t)).
    """
    a = float(alpha_prod_t)
    x = latents.float().unsqueeze(1)  # [B, 1, 4, h, w]
    z = cand_latents.float().unsqueeze(0)  # [1, K, 4, h, w]
    potential = -((x - (a ** 0.5) * z) ** 2).sum(dim=(2, 3, 4)) / (2 * (1 - a))  # [B, K]
    r = rewards.float().view(1, -1)
    w = torch.softmax(potential, dim=1)
    w_r = torch.softmax(lmbda * r + potential, dim=1)
    return w, w_r


def l2_to_refs(x, refs):
    """Pixel L2 distances: x [B, 3, H, W], refs [R, 3, H, W] -> [B, R] (float64)."""
    xb = x.double().flatten(1)
    rb = refs.double().flatten(1)
    return torch.cdist(xb, rb)


def find_ab(raw_rewards, rs_rewards_in_raw_order):
    """Indices (raw order) of A = argmax raw reward and B = argmax smoothed reward."""
    return int(np.argmax(np.asarray(raw_rewards))), int(np.argmax(np.asarray(rs_rewards_in_raw_order)))


def preview_grid(rows, cell=160):
    """rows: list (particles) of lists (steps) of PIL images -> one PIL grid, `cell` px per image."""
    from PIL import Image
    n_rows, n_cols = len(rows), max(len(r) for r in rows)
    grid = Image.new("RGB", (n_cols * cell, n_rows * cell), "white")
    for i, row in enumerate(rows):
        for j, im in enumerate(row):
            grid.paste(im.resize((cell, cell), Image.LANCZOS), (j * cell, i * cell))
    return grid


def parse_int_list(s):
    return [int(v) for v in str(s).split(",") if v.strip()]


# ----------------------------------------------------------------------------------------------------------------
# step observer
# ----------------------------------------------------------------------------------------------------------------
class TrajectoryLogger:
    """`callback_on_step_end` that records distances, rewards and weight masses of x0_hat at every step."""

    def __init__(self, vae, refs, cand_latents, rewards, a_idx, b_idx, lmbda, t_end, prompt, score_fn,
                 preview_steps, reward_every=1, decode_batch=4):
        self.vae, self.refs = vae, refs  # refs: [2, 3, H, W] decoded A and B in [-1, 1]
        self.cand, self.rewards = cand_latents, rewards
        self.a, self.b, self.lmbda, self.t_end = a_idx, b_idx, lmbda, t_end
        self.prompt, self.score_fn = prompt, score_fn
        self.preview_steps = set(preview_steps)
        self.reward_every, self.decode_batch = reward_every, decode_batch
        self.rec = {k: [] for k in ("step", "t", "guidance_active", "l2_A", "l2_B", "l2_start", "R_x0", "wA", "wB",
                                    "w_top", "w_top_idx")}
        self.previews = {}  # step -> list of PIL (per particle)
        self.x_start = None
        self.t0 = time.time()

    def __call__(self, pipe, i, t, kwargs):
        latents = kwargs["latents"]  # x_{t-1} after the step
        x0 = kwargs["x0_preds"]  # Tweedie estimate at step t (pred_original_sample)
        t_int = int(t)
        imgs = pt.decode(self.vae, x0, batch_size=self.decode_batch, clamp=True)  # [B, 3, 512, 512] cpu float32
        if self.x_start is None:
            self.x_start = imgs.clone()
        d = l2_to_refs(imgs, self.refs)  # [B, 2]
        d0 = l2_to_refs(imgs, self.x_start).diagonal()  # [B]
        active = t_int > self.t_end
        if active:
            abar = pipe.scheduler.alphas_cumprod[t_int]
            # weights that produced this step's guidance use x_t, which is no longer available here; the weights at
            # x_{t-1} (the next step's input) are recorded instead, with the step index of that next step
            w, w_r = reward_weights(self.cand.to(latents.device), self.rewards.to(latents.device), latents, abar,
                                    self.lmbda)
            w_r = w_r.cpu()
            top = w_r.max(dim=1)
            wa, wb, wt, wi = w_r[:, self.a], w_r[:, self.b], top.values, top.indices
        else:
            n = latents.shape[0]
            wa = wb = wt = torch.full((n,), float("nan"))
            wi = torch.full((n,), -1, dtype=torch.long)
        if self.reward_every and i % self.reward_every == 0:
            r = self.score_fn(self.prompt, imgs)["ImageReward"]
        else:
            r = np.full(imgs.shape[0], np.nan)
        self.rec["step"].append(i); self.rec["t"].append(t_int); self.rec["guidance_active"].append(bool(active))
        self.rec["l2_A"].append(d[:, 0].tolist()); self.rec["l2_B"].append(d[:, 1].tolist())
        self.rec["l2_start"].append(d0.tolist()); self.rec["R_x0"].append(np.asarray(r, dtype=float).tolist())
        self.rec["wA"].append(wa.tolist()); self.rec["wB"].append(wb.tolist())
        self.rec["w_top"].append(wt.tolist()); self.rec["w_top_idx"].append(wi.tolist())
        if i in self.preview_steps:
            self.previews[i] = pt.to_pil(imgs)
        if i % 10 == 0:
            print(f"    step {i:3d} t={t_int:3d} | L2 to A {d[:, 0].mean():6.1f} to B {d[:, 1].mean():6.1f} | "
                  f"R(x0) {np.nanmean(r):+.3f} | wA {np.nanmean(wa.numpy()):.3f} wB {np.nanmean(wb.numpy()):.3f} "
                  f"({time.time() - self.t0:.0f} s)", flush=True)
        return {}


# ----------------------------------------------------------------------------------------------------------------
# run
# ----------------------------------------------------------------------------------------------------------------
def build_fkd_args(args, dataset):
    """The Phase 2 arguments of `LiDAR_sampling.py` for closed-form lookahead guidance without SMC."""
    return dict(
        lmbda=args.lmbda, scale=args.scale, reward_type="ImageReward", num_particles=args.num_particles,
        use_smc=False, use_rag=True, use_smc_smoothing=False, smc_sigma=0.0, smc_num_mc_samples=1,
        smc_use_crn=False, smc_smoothing_mode="pixel", smc_anneal_sigma=False, smc_anneal_schedule="linear",
        smc_sigma_min=0.0, smc_terminal_resample=False, fk_stable_weights=False, FK_lmbda=10.0,
        FK_resample_t_start=1000, FK_resample_t_end=0, top_k=args.top_k, rag_dataset=dataset,
        adaptive_resampling=False, resample_frequency=1, time_steps=args.num_inference_steps,
        resampling_t_start=1000, resampling_t_end=args.resample_t_end, guidance_start=1.0, guidance_end=0.0,
        guidance_reward_fn="ImageReward", potential_type="diff", s_flow=0.0, flux_debug=False,
    )


def run_prompt(pipe, vae, score_fn, args, idx, prompt, out_dir):
    import LiDAR_sampling as ls
    from lookahead_datasets import gen_lookahead_samples

    # the two pools share latents; `gen_lookahead_samples` permutes them with random.seed(42), identically for both
    pools = {"lidar": gen_lookahead_samples(args.raw_pool, args.top_k), "rs": gen_lookahead_samples(args.rs_pool, args.top_k)}
    for m in METHODS:
        if idx not in pools[m]:
            raise KeyError(f"prompt {idx} missing from the {m} pool")
    raw, rs = pools["lidar"][idx], pools["rs"][idx]
    perm = pt.match_candidates(raw["latents"], rs["latents"])
    if perm is None:
        raise RuntimeError(f"prompt {idx}: the two pools do not share latents")
    rs_in_raw = pt.reorder_to_ref(rs["rewards"].numpy(), perm)
    a_idx, b_idx = find_ab(raw["rewards"].numpy(), rs_in_raw)
    print(f"prompt {idx}: A = raw #{a_idx} (R {raw['rewards'][a_idx]:.3f}, smoothed {rs_in_raw[a_idx]:.3f}), "
          f"B = raw #{b_idx} (R {raw['rewards'][b_idx]:.3f}, smoothed {rs_in_raw[b_idx]:.3f})", flush=True)
    refs = pt.decode(vae, raw["latents"][[a_idx, b_idx]], batch_size=2, clamp=True)  # [2, 3, 512, 512]
    pt.to_pil(refs)[0].save(os.path.join(out_dir, f"candidate_A_{idx:05d}.png"))
    pt.to_pil(refs)[1].save(os.path.join(out_dir, f"candidate_B_{idx:05d}.png"))
    r_ab = score_fn(prompt, refs)["ImageReward"]
    l2_ab = float(l2_to_refs(refs[:1], refs[1:])[0, 0])  # distance between the two candidates (anchor for plots)

    out = {"prompt_index": idx, "prompt": prompt, "A_raw_index": a_idx, "B_raw_index": b_idx,
           "R_A": float(r_ab[0]), "R_B": float(r_ab[1]), "smoothed_A": float(rs_in_raw[a_idx]),
           "smoothed_B": float(rs_in_raw[b_idx]), "l2_AB": l2_ab, "methods": {}}
    for m in METHODS:
        js = os.path.join(out_dir, f"trajectory_{m}_{idx:05d}.json")
        if args.resume and os.path.exists(js):
            out["methods"][m] = json.load(open(js))["summary"]
            print(f"  {m}: found {js}, skipped", flush=True)
            continue
        sub = pools[m][idx]
        # candidates in the order of this method's dataset: the weights use its own rewards (R or smoothed)
        if m == "lidar":
            cand, rew, a_m, b_m = sub["latents"], sub["rewards"], a_idx, b_idx
        else:
            cand, rew = sub["latents"], sub["rewards"]
            inv = np.empty_like(perm); inv[perm] = np.arange(len(perm))  # raw index -> rs index
            a_m, b_m = int(inv[a_idx]), int(inv[b_idx])
        logger = TrajectoryLogger(vae, refs, cand, rew, a_m, b_m, args.lmbda, args.resample_t_end, prompt, score_fn,
                                  parse_int_list(args.preview_steps), reward_every=args.reward_every)
        fkd_args = build_fkd_args(args, pools[m])
        seed = prompt_seed(args.seed, idx)  # as LiDAR_sampling.py --per_prompt_seed: same noise for both methods
        torch.manual_seed(seed)
        t0 = time.time()
        with torch.no_grad():
            result = pipe([prompt] * args.num_particles, prompt_idx=idx, num_inference_steps=args.num_inference_steps,
                          eta=args.eta, fkd_args=fkd_args, callback_on_step_end=logger,
                          callback_on_step_end_tensor_inputs=["latents", "x0_preds"])
        finals = list(ls._extract_pil_images(result))
        identical_to_plain = None
        if args.verify_plain:  # same run without the observer: the images must not change
            torch.manual_seed(seed)
            with torch.no_grad():
                plain = list(ls._extract_pil_images(pipe([prompt] * args.num_particles, prompt_idx=idx,
                                                         num_inference_steps=args.num_inference_steps, eta=args.eta,
                                                         fkd_args=build_fkd_args(args, pools[m]))))
            identical_to_plain = all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(finals, plain))
        for n, im in enumerate(finals):
            im.save(os.path.join(out_dir, f"final_{m}_{idx:05d}_{n}.png"))
        x_final = pt.pil_to_tensor(finals)
        d_final = l2_to_refs(x_final, refs)
        r_final = score_fn(prompt, x_final)["ImageReward"]
        rows = [[logger.previews[s][n] for s in sorted(logger.previews)] + [finals[n]] for n in range(len(finals))]
        preview_grid(rows).save(os.path.join(out_dir, f"previews_{m}_{idx:05d}.png"))
        summary = {"final_l2_A": d_final[:, 0].tolist(), "final_l2_B": d_final[:, 1].tolist(),
                   "final_R": np.asarray(r_final, dtype=float).tolist(), "seconds": time.time() - t0,
                   "preview_steps": sorted(logger.previews), "seed": seed,
                   "identical_to_plain_run": identical_to_plain}
        json.dump({"method": m, "prompt_index": idx, "prompt": prompt, "A_index_in_method_order": a_m,
                   "B_index_in_method_order": b_m, "R_A": float(r_ab[0]), "R_B": float(r_ab[1]), "l2_AB": l2_ab,
                   "record": logger.rec, "summary": summary, "args": vars(args)}, open(js, "w"), indent=1)
        out["methods"][m] = summary
        print(f"  {m}: final L2 to A {np.mean(summary['final_l2_A']):.1f}, to B {np.mean(summary['final_l2_B']):.1f}, "
              f"final R {np.mean(summary['final_R']):+.3f}; identical without logging: {identical_to_plain} "
              f"({summary['seconds']:.0f} s)", flush=True)
    return out


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    from rslidar_utils import setup_runtime
    setup_runtime()
    import LiDAR_sampling as ls  # the Phase 2 model loader (DDIM scheduler, fp16), unchanged
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = ls.load_target_pipeline(args.model_name).to(device)
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    pipe.set_progress_bar_config(disable=True)
    if "x0_preds" not in pipe._callback_tensor_inputs:  # let the callback receive the Tweedie estimate
        pipe._callback_tensor_inputs = list(pipe._callback_tensor_inputs) + ["x0_preds"]
    vae = pipe.vae
    score_fn = pt.make_reward_fn(("ImageReward",))
    meta = pt.load_metadata(args.prompt_path)
    results = []
    for idx in parse_int_list(args.prompt_indices):
        results.append(run_prompt(pipe, vae, score_fn, args, idx, meta[idx]["prompt"], args.out_dir))
    json.dump({"prompts": results, "args": vars(args)}, open(os.path.join(args.out_dir, "summary.json"), "w"), indent=1)
    print("wrote", os.path.join(args.out_dir, "summary.json"))


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw_pool", required=True, help="LiDAR lookahead pool (raw ImageReward)")
    p.add_argument("--rs_pool", required=True, help="RS lookahead pool (smoothed scores, same latents)")
    p.add_argument("--prompt_indices", default="98,138,80,12,331,457",
                   help="comma-separated GenEval prompt indices (default: the paper's examples 98, 138, 80 and three "
                        "prompts with A != B drawn at random, seed 2026)")
    p.add_argument("--verify_plain", action="store_true",
                   help="repeat each run without the step callback and check the final images are identical")
    p.add_argument("--prompt_path", default=pt.DEFAULT_METADATA)
    p.add_argument("--model_name", default="runwayml/stable-diffusion-v1-5")
    p.add_argument("--num_inference_steps", type=int, default=100)
    p.add_argument("--eta", type=float, default=1.0)
    p.add_argument("--lmbda", type=float, default=5000.0)
    p.add_argument("--scale", type=float, default=12.5)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--num_particles", type=int, default=4)
    p.add_argument("--resample_t_end", type=int, default=200, help="guidance is applied for t > this value")
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--preview_steps", default="0,10,25,50,75", help="step indices whose x0_hat previews are saved")
    p.add_argument("--reward_every", type=int, default=1, help="score x0_hat every n steps (0: never)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--resume", action="store_true")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
