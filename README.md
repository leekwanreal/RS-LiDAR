# Choosing Which Candidate to Follow: Randomized Smoothing of Rewards for Test-Time Alignment of Diffusion Models

Code for **RS-TTA**: derivative-free test-time alignment in which each candidate is scored by its average reward
under Gaussian perturbations,

    R_sigma(x) ~= (1/M) * sum_{m=1..M} R( clip_[-1,1](x + sigma * u_m) ),   u_m ~ N(0, I) i.i.d.,

computed on the decoded image (pixels in [-1, 1]). The smoothed score replaces the reward in two samplers:

| Method | What changes | Where |
|---|---|---|
| **RS-LiDAR** | lookahead candidates are scored with the smoothed reward; the closed-form lookahead guidance is unchanged | `lookahead_sampling.py` (scoring), `LiDAR_sampling.py`, `fkd_diffusers/fkd_pipeline_{sd,sdxl}.py` (`get_sample_guide`) |
| **RS-SMC** | Feynman-Kac potentials use the smoothed reward of the Tweedie estimate, with a radius sigma(t) that shrinks with the Tweedie scale and is 0 from the last resampling step on | `fkd_diffusers/fkd_class.py` (`get_effective_smc_sigma`, `resample`) |
| **RS-BoNG** | the particle that Best-of-N guidance pulls the others toward is chosen by the smoothed reward of the Tweedie estimates; the guidance is unchanged | `experiments/bong_core.py`, `experiments/run_bong.py` |
| **FLUX** | the same lookahead guidance written for the velocity of a rectified-flow model | `rs_flow_lidar.py`, `fkd_diffusers/fkd_pipeline_flux.py` |
| **Offline planning** | the smoothed score of a learned critic selects or steers plans of a diffusion planner | `rs_box_smoothing.py`, `rl/`, `experiments/rl_*.py` |

LiDAR is recovered by leaving out `--use_smoothing`, SMC by leaving out `--use_smc_smoothing`.

**Origin of the code.** The image experiments build on the public code of LiDAR (Kim et al., "Lookahead Sample
Reward Guidance for Test-Time Scaling of Diffusion Models", ICML 2026,
<https://github.com/aailab-kaist/Diffusion-LiDAR-Sampling>, Apache-2.0, see `LICENSE`), whose SMC sampler and
reward wrappers in `fkd_diffusers/` come from FK steering (Singhal et al., 2025,
<https://github.com/zacharyhorvitz/Fk-Diffusion-Steering>). The diffusers pipelines keep their original license
headers. Best-of-N guidance (Kim et al., "Best-of-N Guidance for Test-time Diffusion Alignment", NeurIPS 2026) is
implemented in `experiments/bong_core.py` as a scheduler subclass on top of the same pipelines.
The planning experiments use Diffusion Veteran as implemented in CleanDiffuser
(<https://github.com/CleanDiffuserTeam/CleanDiffuser>), which is installed separately (see below).

## Layout

```
lookahead_sampling.py        Phase 1: lookahead candidates and their (smoothed) scores
LiDAR_sampling.py            Phase 2: LiDAR / RS-LiDAR guidance, SMC / RS-SMC, FLUX
lookahead_datasets.py        loads the Phase 1 output for Phase 2
fks_utils.py                 reward models (ImageReward, CLIP score, HPS v2.1, aesthetic predictor)
rs_flow_lidar.py             lookahead guidance for the FLUX velocity
lidar_guidance_core.py       closed-form lookahead guidance used by the planner
rs_box_smoothing.py          smoothing of a learned score on a box-constrained sample (planning)
geneval_hf_eval.py           GenEval scoring (Hugging Face Mask2Former Swin-S)
compute_diversity_metrics.py particle diversity of SMC / RS-SMC runs
multi_reward_evaluator.py    optional multi-reward potential (--use_pareto); not used in the paper
rslidar_utils.py             shared command-line helpers
fkd_diffusers/               SD 1.5 / SDXL / FLUX pipelines, SMC core, reward wrappers
experiments/                 analyses and ablations of the paper, Best-of-N guidance, offline planning
rl/                          Diffusion Veteran host and D4RL evaluation
prompt_files/                GenEval prompts (553) with metadata, DrawBench prompts, prompt subsets
```

## Installation

Image experiments: Python 3.10, one CUDA GPU. The reported runs used one A100 (40 GB); SD 1.5 runs fit on a
16 GB GPU, SDXL needs about 34 GB for the 100 one-step candidates.

```bash
pip install torch torchvision            # CUDA build matching your driver
pip install -r requirements.txt          # SD 1.5 / SDXL, GenEval scoring, analyses
```

FLUX uses a separate environment (FLUX.1-dev is gated on Hugging Face: accept its license and set `HF_TOKEN`):

```bash
pip install torch torchvision
pip install -r requirements-flux.txt
pip install --no-build-isolation git+https://github.com/openai/CLIP.git
```

Offline planning uses its own environment: Python 3.9, `torch==2.1.2`, `gym==0.23.1`, `mujoco-py==2.1.2.14` with
MuJoCo 2.1.0, D4RL (`pip install --no-deps git+https://github.com/Farama-Foundation/D4RL@master`), and CleanDiffuser
at commit `05f17fc9dbeae7c19a5e264632c9ae9aaac5994e`. The planning scripts find CleanDiffuser through
`--cleandiffuser_root <path>`.

All commands run from the repository root. Phase 1 writes to `Lookahead_samples/<run_name>/`, Phase 2 to
`Target_samples/<run_name>/` (one folder per prompt with `results.json` and, with `--save_individual_images`, the
images in `samples/`). Several command-line defaults differ from the configurations of the paper, so the commands
below give every flag that matters.

## Text-to-image: LiDAR and RS-LiDAR (SD 1.5 and SDXL)

SD 1.5, DPM-Solver lookahead with 5 steps and K = 50 candidates, DDPM-100 target sampler, four images per prompt:

```bash
# Phase 1, LiDAR candidates (raw ImageReward)
python lookahead_sampling.py --model_name runwayml/stable-diffusion-v1-5 \
  --num_particles 50 --num_inference_steps 5 --seed 100 \
  --guidance_reward_fn ImageReward --metrics_to_compute ImageReward \
  --prompt_path prompt_files/geneval_metadata.jsonl --run_name Lookahead_SD15_DPM5_n50_seed100

# Phase 1, RS-LiDAR candidates: the same candidates (same seed), smoothed ImageReward with sigma = 1, M = 4, i.i.d.
python lookahead_sampling.py --model_name runwayml/stable-diffusion-v1-5 \
  --num_particles 50 --num_inference_steps 5 --seed 100 \
  --guidance_reward_fn ImageReward --metrics_to_compute ImageReward \
  --prompt_path prompt_files/geneval_metadata.jsonl \
  --use_smoothing --sigma 1.0 --num_mc_samples 4 --noise_mode independent_iid \
  --reuse_latents_from Lookahead_SD15_DPM5_n50_seed100 \
  --run_name RSLookahead_SD15_DPM5_n50_sig1.0_M4_seed100

# Phase 2 (run once per Phase 1 folder)
python LiDAR_sampling.py --model_name runwayml/stable-diffusion-v1-5 \
  --num_particles 4 --num_inference_steps 100 --eta 1.0 --seed 100 \
  --use_rag --lookahead_path RSLookahead_SD15_DPM5_n50_sig1.0_M4_seed100 --top_k 50 \
  --scale 12.5 --lmbda 5000 --resample_t_end 200 \
  --prompt_path prompt_files/geneval_metadata.jsonl --guidance_reward_fn ImageReward \
  --metrics_to_compute "ImageReward#Clip-Score#HumanPreference" \
  --save_individual_images --run_name RSLiDAR_SD15_DDPM100_seed100
```

DDIM-50 target sampler: `--num_inference_steps 50 --eta 0.0`. `--reuse_latents_from` makes RS-LiDAR score exactly
the candidates of the LiDAR run; without it the smoothing noise shifts the random stream and the candidates differ
from the second prompt on. LiDAR Phase 2 is the same command with `--lookahead_path Lookahead_SD15_DPM5_n50_seed100`.

SDXL: one-step DMD2 lookahead with K = 100 candidates, sigma = 0.25, guidance scale 8 (first the LiDAR candidates,
as above without the smoothing flags and with `--run_name Lookahead_SDXL_DMD1_n100_seed100`):

```bash
python lookahead_sampling.py --model_name dmd2_sdxl_1step_unet_fp16.bin \
  --num_particles 100 --num_inference_steps 1 --seed 100 \
  --guidance_reward_fn ImageReward --metrics_to_compute ImageReward \
  --use_smoothing --sigma 0.25 --num_mc_samples 4 --noise_mode independent_iid \
  --reuse_latents_from Lookahead_SDXL_DMD1_n100_seed100 --run_name RSLookahead_SDXL_DMD1_n100_sig0.25_M4_seed100
python LiDAR_sampling.py --model_name stabilityai/stable-diffusion-xl-base-1.0 \
  --num_particles 4 --num_inference_steps 100 --eta 1.0 --seed 100 \
  --use_rag --lookahead_path RSLookahead_SDXL_DMD1_n100_sig0.25_M4_seed100 --top_k 100 \
  --scale 8.0 --lmbda 5000 --resample_t_end 200 --guidance_reward_fn ImageReward \
  --metrics_to_compute "ImageReward#Clip-Score#HumanPreference" \
  --save_individual_images --run_name RSLiDAR_SDXL_DDPM100_seed100
```

The tables report the mean over three seeds: change `--seed` and `--run_name` for each seed.
`--prompt_indices` restricts a run to a subset (`stratified_100`, `0-99`, `1,5,9`); `prompt_files/drawbench.jsonl`
is the second prompt set (`--prompt_path prompt_files/drawbench.jsonl`).

## Text-to-image: SMC and RS-SMC (SD 1.5)

DDPM-100, N particles, resampling at steps 20, 40, 60 and 80 with lambda_FK = 10, and at the last step when the
effective sample size is below N/2:

```bash
# RS-SMC: sigma_init = 0.25, M = 4, i.i.d., Tweedie schedule, sigma = 0 from the last resampling step on
python LiDAR_sampling.py --model_name runwayml/stable-diffusion-v1-5 \
  --num_particles 4 --num_inference_steps 100 --eta 1.0 --scale 12.5 --seed 100 \
  --use_smc --use_smc_smoothing --smc_sigma 0.25 --smc_num_mc_samples 4 --smc_smoothing_mode vectorized \
  --smc_anneal_sigma --smc_anneal_schedule tweedie_analytical --smc_sigma_min 0.0 \
  --resample_frequency 20 --FK_lmbda 10.0 --FK_resample_t_start 20 --FK_resample_t_end 80 \
  --smc_terminal_resample True --metrics_to_compute ImageReward \
  --save_individual_images --run_name RSSMC_SD15_N4_seed100

# SMC: the same command without the --use_smc_smoothing ... --smc_sigma_min 0.0 flags
```

`--num_particles` takes N = 2, 4, 8, 16. Lower block of the SMC table (SMC and RS-SMC with LiDAR guidance): add
`--use_rag --lookahead_path Lookahead_SD15_DPM5_n50_seed100 --top_k 50 --lmbda 5000` to both. Schedules of the
smoothing radius: `--smc_anneal_schedule {tweedie_analytical,linear,cosine}`, or leave out `--smc_anneal_sigma`
for a constant radius. Particle diversity: `python compute_diversity_metrics.py --help`.

## Text-to-image: FLUX.1-dev

Hyper-FLUX 8-step lookahead with K = 50 candidates; FLUX.1-dev with 28 Euler steps, one image per prompt, guidance
for t in [0.95, 1], s_flow = 3, lambda = 5000; seeds 50, 100 and 150 in Phase 2. First the LiDAR candidates (the
command below without the smoothing flags and `--reuse_latents_from`, `--run_name FLUX_100_50_8`), then:

```bash
python lookahead_sampling.py --model_name ByteDance/Hyper-SD/Hyper-FLUX.1-dev-8steps-lora.safetensors \
  --num_particles 50 --num_inference_steps 8 --seed 100 \
  --guidance_reward_fn ImageReward --metrics_to_compute ImageReward \
  --use_smoothing --sigma 0.25 --num_mc_samples 4 --noise_mode independent_iid \
  --reuse_latents_from FLUX_100_50_8 --run_name FLUX_100_50_8_rs_sig0.25_M4_iid
python LiDAR_sampling.py --model_name black-forest-labs/FLUX.1-dev --method RS-FlowLiDAR \
  --use_rag --lookahead_path FLUX_100_50_8_rs_sig0.25_M4_iid --top_k 50 \
  --s_flow 3.0 --lmbda 5000 --guidance_start 1.0 --guidance_end 0.95 \
  --num_inference_steps 28 --num_particles 1 --seed 100 --guidance_reward_fn ImageReward \
  --metrics_to_compute "ImageReward#Clip-Score" --save_individual_images --run_name FLUX_RSLiDAR_seed100
```

LiDAR on FLUX: Phase 2 with `--method LiDAR --lookahead_path FLUX_100_50_8`.

## Text-to-image: BoNG and RS-BoNG (SD 1.5 and SDXL)

Best-of-N guidance (BoNG) needs no Phase 1. In a short window of sampling steps it scores the Tweedie estimate of
each of the N particles and pulls the other particles toward the highest-scored one. RS-BoNG chooses this particle
by the smoothed reward and changes nothing else. N = 4, classifier-free guidance scale 7.5, ImageReward as the
reward; seeds 100, 50 and 150. Runs write to `BoNG_samples/<run_name>/` in the layout of Phase 2.

```bash
# BoNG, SD 1.5, DDPM-100: BoNG scale 6, four guided steps (40 to 43, counted from 0; --bong_t_end is exclusive)
python -m experiments.run_bong --model_name runwayml/stable-diffusion-v1-5 \
  --num_particles 4 --num_inference_steps 100 --eta 1.0 --guidance_scale 7.5 \
  --bong_scale 6.0 --bong_t_start 40 --bong_t_end 44 --use_bong_smoothing False \
  --guidance_reward_fn ImageReward --metrics_to_compute "ImageReward#Clip-Score#HumanPreference" \
  --seed 100 --per_prompt_seed True --bong_log_diagnostics True --run_name BoNG_SD15_DDPM100_seed100

# RS-BoNG: the same run with the smoothed choice (sigma = 0.25, M = 4, i.i.d.)
python -m experiments.run_bong --model_name runwayml/stable-diffusion-v1-5 \
  --num_particles 4 --num_inference_steps 100 --eta 1.0 --guidance_scale 7.5 \
  --bong_scale 6.0 --bong_t_start 40 --bong_t_end 44 \
  --use_bong_smoothing True --bong_sigma 0.25 --bong_num_mc_samples 4 --bong_noise_mode independent_iid \
  --guidance_reward_fn ImageReward --metrics_to_compute "ImageReward#Clip-Score#HumanPreference" \
  --seed 100 --per_prompt_seed True --bong_log_diagnostics True --run_name RSBoNG_SD15_DDPM100_seed100
```

SD 1.5 with DDIM-50: `--num_inference_steps 50 --eta 0.0 --bong_t_start 21 --bong_t_end 23` (two guided steps).
SDXL with DDIM-50: `--model_name stabilityai/stable-diffusion-xl-base-1.0 --num_inference_steps 50 --eta 0.0
--bong_scale 4.0 --bong_t_start 20 --bong_t_end 22 --vae_chunk_size 1`. sigma was chosen on SD 1.5 with DDPM-100 on
the 100 prompts of `--prompt_indices stratified_100`.

The perturbations come from their own random generator, so BoNG and RS-BoNG return the same images on a prompt
unless the smoothed score selects another particle at some guided step. With `--bong_log_diagnostics True`,
`results.json` stores for every guided step the smoothed and the raw scores and whether the selected particle
differs (`bong_diagnostics`). GenEval is scored as in the next section, with `--target_dir BoNG_samples/<run_name>`.

## Evaluation

ImageReward, CLIP score and HPS v2.1 are computed at the end of Phase 2 (`--metrics_to_compute`) and stored per
prompt in `results.json`. GenEval is scored separately with the Hugging Face port of the GenEval detector:

```bash
python geneval_hf_eval.py --target_dir Target_samples/RSLiDAR_SD15_DDPM100_seed100
```

It applies the rules of the official GenEval evaluator (Mask2Former Swin-S on COCO, thresholds 0.9 for counting and
0.3 otherwise, OpenCLIP ViT-L-14 for colours) and writes `geneval_summary.csv` (six tasks and the overall score)
and `geneval_per_prompt.json`.

## Analyses and ablations

```bash
# Slopes of four reward models with and without smoothing (553 prompts x 10 particles)
python -m experiments.lipschitz_empirical --prompts_file prompt_files/geneval_metadata.jsonl \
  --num_prompts 553 --num_particles 10 --sigma1 0.1 --sigma2 1.0 --sigma2_list 0.0,0.1,0.25,0.5,1.0 \
  --num_mc_samples 4 --reward_models ImageReward,CLIP-Score,HPS,Aesthetic --use_crn \
  --output_dir results/lipschitz

# Candidates A (top under R) and B (top under the smoothed score): lead of A under perturbations,
# stability of the top candidate with M = 4, distance of the final images to A and B, guidance trajectories
python -m experiments.perturbation_profile --raw_pool Lookahead_samples/Lookahead_SD15_DPM5_n50_seed100 \
  --rs_pool Lookahead_samples/RSLookahead_SD15_DPM5_n50_sig1.0_M4_seed100 --out_dir results/perturbation_profile
python -m experiments.rank_stability --raw_pool Lookahead_samples/Lookahead_SD15_DPM5_n50_seed100 \
  --rs_pool Lookahead_samples/RSLookahead_SD15_DPM5_n50_sig1.0_M4_seed100 --out_dir results/rank_stability --resume
python -m experiments.copy_distance --raw_pool Lookahead_samples/Lookahead_SD15_DPM5_n50_seed100 \
  --rs_pool Lookahead_samples/RSLookahead_SD15_DPM5_n50_sig1.0_M4_seed100 \
  --lidar_run Target_samples/LiDAR_SD15_DDPM100_seed100 --rs_run Target_samples/RSLiDAR_SD15_DDPM100_seed100 \
  --out_dir results/copy_distance
python -m experiments.guidance_trajectory --raw_pool Lookahead_samples/Lookahead_SD15_DPM5_n50_seed100 \
  --rs_pool Lookahead_samples/RSLookahead_SD15_DPM5_n50_sig1.0_M4_seed100 \
  --prompt_indices 98,138,80,12,331,457 --verify_plain --out_dir results/guidance_trajectory

# Reward landscape along the segment between the LiDAR and RS-LiDAR images (qualitative examples)
python -m experiments.landscape_slicing --prompt_indices 98 --num_lookahead 50 --lookahead_steps 5 \
  --target_steps 50 --sigma 1.0 --mc_samples 16 --output_dir results/landscape

# Number of target sampling steps
python -m experiments.target_steps_ablation --model_name runwayml/stable-diffusion-v1-5 \
  --use_rag --lookahead_path RSLookahead_SD15_DPM5_n50_sig1.0_M4_seed100 --num_inference_steps 50 --eta 0.0 \
  --eval_checkpoint_steps 25,30,35,40,45,50 --run_name RSLiDAR_SD15_steps

# Time and peak memory by stage
python -m experiments.efficiency_benchmark --setting sdv1.5_ddpm100 --method rs-lidar
```

Smoothing radius, sample size and perturbation structure are Phase 1 flags: `--sigma`, `--num_mc_samples`, and
`--noise_mode {independent_iid,coupled_crn,independent_antithetic}`.

## Offline planning (D4RL Kitchen-partial)

```bash
# Train planner (1M steps), critic (checkpoint at 200k) and inverse dynamics (1M) for one training seed
python -m experiments.rl_train_dv --task kitchen-partial-v0 --stride 1 --seed 100 --out_root runs/rl \
  --cleandiffuser_root <path to CleanDiffuser>

# 100 test episodes per arm; all arms share the episodes and the random seed of every step
E="python -m experiments.rl_eval --run_dir runs/rl/kitchen-partial-v0/stride1/seed100 --task kitchen-partial-v0 \
  --stride 1 --episodes 100 --episode_start 0 --block 50 --out_dir runs/rl_eval/seed100 \
  --cleandiffuser_root <path to CleanDiffuser>"
$E --host mcss  --score raw --N 500                                              # Best-of-N
$E --host mcss  --score rs  --N 500 --sigma 0.05 --M 4                           # smoothed Best-of-N
$E --host lidar --score raw --N 1 --K 150 --lam 1000 --scale 1 --t_end 0.2       # LiDAR
$E --host lidar --score rs  --N 1 --K 150 --lam 1000 --scale 1 --t_end 0.2 --sigma 0.05 --M 4   # RS-LiDAR
$E --host smc   --score raw --N 8 --lam_fk 100                                   # SMC
$E --host smc   --score rs  --N 8 --lam_fk 100 --sigma 0.05 --M 4                # RS-SMC

# Scores per seed and paired differences, over the training seeds 100, 50 and 150
python -m experiments.rl_analyze --eval_dirs runs/rl_eval/seed100,runs/rl_eval/seed50,runs/rl_eval/seed150 \
  --out runs/rl_eval/summary
```

Development episodes for parameter selection use ids from 900000 on (`--episode_start 900000 --episodes 20`),
disjoint from the test ids. `python -m experiments.rl_state_bank --help` runs the analysis of the two top plans on a
bank of visited states.
