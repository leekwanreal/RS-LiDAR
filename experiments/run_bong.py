"""Best-of-N guidance (BoNG) and RS-BoNG on SD 1.5 and SDXL.

BoNG (Kim et al., NeurIPS 2026) scores the Tweedie estimate of each of the N particles in a short window of
sampling steps and pulls the other particles toward the highest-scored one, the anchor. RS-BoNG
(`--use_bong_smoothing`) chooses the anchor by the smoothed reward, the mean over M clipped Gaussian pixel
perturbations, and changes nothing else. The perturbations use their own random generator, so both methods
return the same images whenever they select the same anchor.

Guidance is injected through `BoNGDDIMScheduler` (`experiments/bong_core.py`); the SD 1.5 / SDXL pipelines,
reward wrappers and metrics are those of the repository.

Usage (from the repository root):
  python -m experiments.run_bong --model_name runwayml/stable-diffusion-v1-5 \
      --num_particles 4 --num_inference_steps 100 --eta 1.0 --guidance_scale 7.5 \
      --bong_scale 6.0 --bong_t_start 40 --bong_t_end 44 \
      --use_bong_smoothing True --bong_sigma 0.25 --bong_num_mc_samples 4 --seed 100
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FKD_DIR = REPO_ROOT / "fkd_diffusers"

for _p in (str(REPO_ROOT), str(FKD_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rslidar_utils import (  # noqa: E402
    load_geneval_metadata,
    parse_prompt_indices,
    prompt_seed,
    setup_runtime,
    str2bool,
)

# Must execute before importing diffusers / ImageReward.
setup_runtime()

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402

import diffusers  # noqa: E402
from fkd_diffusers.fkd_pipeline_sd import FKDStableDiffusion  # noqa: E402
from fkd_diffusers.fkd_pipeline_sdxl import FKDStableDiffusionXL  # noqa: E402
from fkd_diffusers.rewards import get_reward_function  # noqa: E402
from fks_utils import do_eval  # noqa: E402

from experiments.bong_core import (  # noqa: E402
    BoNGConfig,
    BoNGDDIMScheduler,
    BoNGDiagnostics,
    decode_x0_latents,
    default_bong_hparams,
    make_bong_generator,
)


def _extract_pil_images(raw_imgs):
    """Return a list of PIL images from any diffusers pipeline output format."""
    if hasattr(raw_imgs, "images"):
        return raw_imgs.images
    if isinstance(raw_imgs, (tuple, list)) and len(raw_imgs) > 0:
        first = raw_imgs[0]
        if hasattr(first, "images"):
            return first.images
        if isinstance(first, (tuple, list)):
            return _extract_pil_images(first)
        return list(raw_imgs)
    return raw_imgs


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def load_pipeline(model_name: str):
    """Load SD 1.5 or SDXL pipeline and attach `BoNGDDIMScheduler`."""
    if BoNGDDIMScheduler is None:
        raise ImportError("diffusers.DDIMScheduler is required to run run_bong.py.")
    if "xl" in model_name.lower():
        print(f"Loading SDXL pipeline: {model_name}")
        pipe = FKDStableDiffusionXL.from_pretrained(model_name, torch_dtype=torch.float16)
    else:
        print(f"Loading SD pipeline: {model_name}")
        pipe = FKDStableDiffusion.from_pretrained(model_name, torch_dtype=torch.float16)
    pipe.scheduler = BoNGDDIMScheduler.from_config(pipe.scheduler.config)
    return pipe


def default_run_name(args) -> str:
    model_tag = "SDXL" if "xl" in args.model_name.lower() else "SD15"
    sampler_tag = f"DDPM{args.num_inference_steps}" if args.eta > 0 else f"DDIM{args.num_inference_steps}"
    if not args.use_bong:
        method_tag = f"{model_tag}_Vanilla_N{args.num_particles}_{sampler_tag}"
    elif args.use_bong_smoothing and args.bong_sigma > 0:
        mode_tag = "crn" if args.bong_noise_mode == "coupled_crn" else "iid"
        method_tag = (
            f"{model_tag}_RSBoNG_N{args.num_particles}_{sampler_tag}"
            f"_w{args.bong_t_start}-{args.bong_t_end}_s{args.bong_scale}"
            f"_sig{args.bong_sigma}_M{args.bong_num_mc_samples}_{mode_tag}"
        )
    else:
        method_tag = (
            f"{model_tag}_BoNG_N{args.num_particles}_{sampler_tag}"
            f"_w{args.bong_t_start}-{args.bong_t_end}_s{args.bong_scale}"
        )
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{method_tag}_seed{args.seed}_{ts}"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Best-of-N guidance (BoNG) and RS-BoNG on SD 1.5 and SDXL.")
    p.add_argument("--model_name", type=str, default="runwayml/stable-diffusion-v1-5")
    p.add_argument("--prompt_path", type=str, default=str(REPO_ROOT / "prompt_files" / "geneval_metadata.jsonl"))
    p.add_argument("--prompt_indices", type=str, default=None,
                   help="Optional subset: 'stratified_100', '0-4', '1,5,9', or JSON path.")
    p.add_argument("--max_prompt", type=int, default=None)

    p.add_argument("--num_particles", type=int, default=4)
    p.add_argument("--num_inference_steps", type=int, default=100)
    p.add_argument("--eta", type=float, default=1.0, help="1.0 for DDPM, 0.0 for DDIM ODE.")
    p.add_argument("--guidance_scale", type=float, default=7.5)

    # BoNG / RS-BoNG parameters
    p.add_argument("--use_bong", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument("--bong_scale", type=float, default=None,
                   help="Guidance scale s (auto: 6.0 for SD 1.5, 4.0 for SDXL).")
    p.add_argument("--bong_t_start", type=int, default=None,
                   help="0-based step start (auto from BoNG Section B.2).")
    p.add_argument("--bong_t_end", type=int, default=None,
                   help="0-based step end, half-open [t_start, t_end) (auto from BoNG Section B.2).")
    p.add_argument("--use_bong_smoothing", type=str2bool, nargs="?", const=True, default=False)
    p.add_argument("--bong_sigma", type=float, default=0.25)
    p.add_argument("--bong_num_mc_samples", "--bong_M", dest="bong_num_mc_samples", type=int, default=4)
    p.add_argument("--bong_noise_mode", type=str, default="independent_iid",
                   choices=["independent_iid", "coupled_crn"])
    p.add_argument("--bong_log_diagnostics", type=str2bool, nargs="?", const=True, default=False)
    p.add_argument("--vae_chunk_size", type=int, default=None,
                   help="Optional chunk size for VAE decoding Tweedie estimates (default: 1 on SDXL, N on SD 1.5).")

    p.add_argument("--guidance_reward_fn", type=str, default="ImageReward")
    p.add_argument("--metrics_to_compute", type=str, default="ImageReward#Clip-Score#HumanPreference")

    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--per_prompt_seed", type=str2bool, nargs="?", const=True, default=True)

    p.add_argument("--save_individual_images", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument("--resume", type=str2bool, nargs="?", const=True, default=True)
    p.add_argument("--overwrite", action="store_true", default=False)

    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_id", type=int, default=0)
    p.add_argument("--gpu_id", type=int, default=None)

    p.add_argument("--output_dir", type=str, default="BoNG_samples")
    p.add_argument("--run_name", type=str, default="")
    return p


def main(args) -> None:
    if torch.cuda.is_available():
        num_devices = torch.cuda.device_count()
        gpu_id = (args.gpu_id % num_devices) if args.gpu_id is not None else 0
        torch.cuda.set_device(gpu_id)
        device = f"cuda:{gpu_id}"
        print(f"Using CUDA device {gpu_id}: {torch.cuda.get_device_name(gpu_id)}")
    else:
        device = "cpu"
        print("Using CPU.")

    auto_scale, auto_start, auto_end = default_bong_hparams(
        args.model_name, args.num_inference_steps, args.eta
    )
    if args.bong_scale is None:
        args.bong_scale = auto_scale
    if args.bong_t_start is None:
        args.bong_t_start = auto_start
    if args.bong_t_end is None:
        args.bong_t_end = auto_end

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    # Change cwd temporarily if relative prompt_files lookup is needed.
    prompt_path = args.prompt_path
    if not os.path.exists(prompt_path):
        alt = REPO_ROOT / prompt_path
        if alt.exists():
            prompt_path = str(alt)

    parsed_indices = parse_prompt_indices(args.prompt_indices)
    if args.prompt_indices and str(args.prompt_indices).strip().lower() in ("stratified_100", "100_representative"):
        repr_path = REPO_ROOT / "prompt_files" / "geneval_100_representative.json"
        if repr_path.exists():
            with open(repr_path, "r", encoding="utf-8") as f:
                parsed_indices = json.load(f)

    prompt_data = load_geneval_metadata(
        prompt_path, max_prompts=args.max_prompt, prompt_indices=parsed_indices
    )
    if len(prompt_data) == 0:
        raise ValueError("No prompts loaded. Check --prompt_path and --prompt_indices.")

    run_name = args.run_name or default_run_name(args)
    output_dir = os.path.join(args.output_dir, run_name)
    os.makedirs(output_dir, exist_ok=True)

    run_meta = dict(vars(args))
    run_meta.update(
        {
            "run_name": run_name,
            "prompt_path": prompt_path,
            "num_loaded_prompts": len(prompt_data),
            "git_commit": _git_commit(),
            "torch_version": torch.__version__,
            "diffusers_version": diffusers.__version__,
            "device": device,
        }
    )
    with open(os.path.join(output_dir, "args.json"), "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2)

    pipe = load_pipeline(args.model_name)
    pipe = pipe.to(device)
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()

    metrics_to_compute = [m.strip() for m in args.metrics_to_compute.split("#") if m.strip()]
    # Warm up reward models once (avoids polluting first prompt's timing).
    do_eval(
        prompt=["test"],
        images=[Image.new("RGB", (224, 224))],
        metrics_to_compute=metrics_to_compute,
    )
    # Warm up guidance reward model if not already in metrics_to_compute.
    if args.use_bong and args.guidance_reward_fn not in metrics_to_compute:
        get_reward_function(
            args.guidance_reward_fn,
            images=[Image.new("RGB", (224, 224))],
            prompts=["test"],
        )

    bong_cfg = BoNGConfig(
        enabled=bool(args.use_bong),
        scale=float(args.bong_scale),
        t_start=int(args.bong_t_start),
        t_end=int(args.bong_t_end),
        use_smoothing=bool(args.use_bong_smoothing),
        sigma=float(args.bong_sigma),
        num_mc_samples=int(args.bong_num_mc_samples),
        noise_mode=str(args.bong_noise_mode),
        log_diagnostics=bool(args.bong_log_diagnostics),
        guidance_reward_fn=str(args.guidance_reward_fn),
    )

    metrics_arr = {
        metric: dict(mean=0.0, max=0.0, min=0.0, std=0.0) for metric in metrics_to_compute
    }
    n_samples = 0
    total_time = 0.0
    max_peak_mem_gib = 0.0

    total_prompts = len(prompt_data)
    if args.num_shards > 1:
        per_shard = math.ceil(total_prompts / args.num_shards)
        start_idx = args.shard_id * per_shard
        end_idx = min(start_idx + per_shard, total_prompts)
        print(f"Shard {args.shard_id + 1}/{args.num_shards}: prompts [{start_idx}, {end_idx})")
    else:
        start_idx = 0
        end_idx = total_prompts

    decode_fn = lambda x0: decode_x0_latents(pipe, x0, chunk_size=args.vae_chunk_size)  # noqa: E731

    for pos in tqdm(range(start_idx, end_idx), desc=f"{run_name[:32]}"):
        item = prompt_data[pos]
        real_idx = int(item.get("original_idx", pos))
        prompt_text = item["prompt"]
        prompt_list = [prompt_text] * args.num_particles

        prompt_dir = os.path.join(output_dir, f"{real_idx:05d}")
        os.makedirs(prompt_dir, exist_ok=True)
        results_file = os.path.join(prompt_dir, "results.json")

        if args.resume and not args.overwrite and os.path.exists(results_file):
            try:
                with open(results_file, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                for metric in metrics_to_compute:
                    if metric in cached:
                        for stat in ("mean", "max", "min", "std"):
                            metrics_arr[metric][stat] += float(cached[metric][stat])
                total_time += float(cached.get("time_taken", 0.0))
                max_peak_mem_gib = max(max_peak_mem_gib, float(cached.get("peak_mem_gib", 0.0)))
                n_samples += 1
                continue
            except Exception as e:
                print(f"Warning: failed to load cache for prompt {real_idx}: {e}; rerunning.")

        with open(os.path.join(prompt_dir, "metadata.jsonl"), "w", encoding="utf-8") as f:
            json.dump(item, f)

        if args.per_prompt_seed:
            pseed = prompt_seed(args.seed, real_idx)
            torch.manual_seed(pseed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(pseed)
                torch.cuda.manual_seed_all(pseed)

        bong_gen = make_bong_generator(args.seed, real_idx, device)
        diagnostics = BoNGDiagnostics() if args.bong_log_diagnostics else None

        def _reward_fn(x_img: torch.Tensor, _p_text: str = prompt_text):
            pils = pipe.image_processor.postprocess(x_img, output_type="pil")
            prompts_ = [_p_text] * len(pils)
            scores = get_reward_function(
                args.guidance_reward_fn,
                images=pils,
                prompts=prompts_,
            )
            return torch.as_tensor(scores, device=x_img.device, dtype=torch.float32)

        pipe.scheduler.attach_bong(
            config=bong_cfg,
            decode_fn=decode_fn,
            reward_fn=_reward_fn,
            generator=bong_gen,
            diagnostics=diagnostics,
        )

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        try:
            raw_out = pipe(
                prompt_list,
                prompt_idx=real_idx,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                eta=args.eta,
                fkd_args=None,
            )
        finally:
            pipe.scheduler.detach_bong()
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
            peak_mem_gib = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
        else:
            peak_mem_gib = 0.0
        time_taken = float(time.perf_counter() - t0)

        images = _extract_pil_images(raw_out)
        results = do_eval(
            prompt=[prompt_text] * len(images),
            images=images,
            metrics_to_compute=metrics_to_compute,
        )

        # Always sort descending by RAW guidance reward so samples/00000.png is BoN.
        if args.guidance_reward_fn in results:
            guidance_scores = np.array(results[args.guidance_reward_fn]["result"], dtype=np.float64)
            sorted_idx = np.argsort(guidance_scores)[::-1].tolist()
            images = [images[i] for i in sorted_idx]
            for metric in metrics_to_compute:
                results[metric]["result"] = [results[metric]["result"][i] for i in sorted_idx]

        results["time_taken"] = time_taken
        results["peak_mem_gib"] = peak_mem_gib
        results["prompt"] = prompt_list
        results["prompt_index"] = real_idx
        if diagnostics is not None:
            results["bong_diagnostics"] = diagnostics.summary()

        n_samples += 1
        total_time += time_taken
        max_peak_mem_gib = max(max_peak_mem_gib, peak_mem_gib)

        for metric in metrics_to_compute:
            for stat in ("mean", "max", "min", "std"):
                metrics_arr[metric][stat] += float(results[metric][stat])

        if args.save_individual_images:
            sample_dir = os.path.join(prompt_dir, "samples")
            os.makedirs(sample_dir, exist_ok=True)
            for idx_img, img in enumerate(images):
                img.save(os.path.join(sample_dir, f"{idx_img:05d}.png"))

            bon_dir = os.path.join(prompt_dir, "best_of_n_samples")
            os.makedirs(bon_dir, exist_ok=True)
            images[0].save(os.path.join(bon_dir, "00000.png"))

            n_show = len(images)
            fig, axes = plt.subplots(1, n_show, figsize=(n_show * 4, 4))
            if n_show == 1:
                axes = [axes]
            for ax, img in zip(axes, images):
                ax.imshow(img)
                ax.axis("off")
            plt.suptitle(prompt_text)
            plt.tight_layout()
            plt.savefig(os.path.join(prompt_dir, "grid.png"))
            plt.close(fig)

        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(results, f)

        if n_samples % 10 == 0 or n_samples == 1:
            ir_info = ""
            if "ImageReward" in metrics_arr:
                ir_info = (
                    f" | IR mean={metrics_arr['ImageReward']['mean']/n_samples:.4f} "
                    f"BoN={metrics_arr['ImageReward']['max']/n_samples:.4f}"
                )
            print(
                f"[{n_samples}/{end_idx - start_idx}] avg_time={total_time/n_samples:.2f}s "
                f"peak_mem={max_peak_mem_gib:.2f}GiB{ir_info}"
            )

    summary = {}
    if n_samples > 0:
        for metric in metrics_to_compute:
            summary[metric] = {
                stat: metrics_arr[metric][stat] / n_samples
                for stat in ("mean", "max", "min", "std")
            }
    summary["num_prompts"] = n_samples
    summary["avg_time_taken"] = (total_time / n_samples) if n_samples > 0 else 0.0
    summary["max_peak_mem_gib"] = max_peak_mem_gib

    fname = f"final_metrics_shard_{args.shard_id}.json" if args.num_shards > 1 else "final_metrics.json"
    with open(os.path.join(output_dir, fname), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Done: {output_dir} ({n_samples} prompts, avg_time={summary['avg_time_taken']:.2f}s)")


if __name__ == "__main__":
    main(build_parser().parse_args())
