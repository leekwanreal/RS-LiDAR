"""CPU unit tests for BoNG / RS-BoNG (`bong_core.py` and `eval_bong.py`).

Runnable with either `python notebooks_temp/extra_experiments/B_bong/test_bong.py` or
`pytest notebooks_temp/extra_experiments/B_bong/test_bong.py`. Does not require `diffusers`
for tests 1–8; test 9 automatically runs when `diffusers` is available (e.g., on Colab).
"""
import inspect
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import torch

B_BONG_DIR = Path(__file__).resolve().parent
if str(B_BONG_DIR) not in sys.path:
    sys.path.insert(0, str(B_BONG_DIR))

from bong_core import (  # noqa: E402
    BoNGConfig,
    BoNGDDIMScheduler,
    BoNGDiagnostics,
    compute_bong_rewards,
    decode_x0_latents,
    default_bong_hparams,
    make_bong_ddim_scheduler_cls,
    make_bong_generator,
)
from eval_bong import (  # noqa: E402
    TASKS,
    anchor_switch_stats,
    build_markdown_report,
    compute_gain_by_flip,
    geneval_overall,
    non_overwriting_path,
    paired_bootstrap_ci,
    select_pilot_choice,
    split_heldout_and_full,
)


class _MockDDIMScheduler:
    """Minimal DDIMScheduler stand-in matching diffusers' `set_timesteps` / `step` API."""

    def __init__(self, num_train_timesteps: int = 1000, prediction_type: str = "epsilon"):
        self.config = types.SimpleNamespace(
            prediction_type=prediction_type,
            num_train_timesteps=num_train_timesteps,
        )
        betas = torch.linspace(0.00085, 0.012, num_train_timesteps, dtype=torch.float32)
        self.alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
        self.timesteps = torch.tensor([], dtype=torch.long)
        self.last_model_output = None

    def set_timesteps(self, num_inference_steps: int):
        self.timesteps = torch.linspace(
            self.config.num_train_timesteps - 1, 0, num_inference_steps, dtype=torch.long
        )

    def step(self, model_output, timestep, sample, eta: float = 0.0, generator=None, return_dict: bool = True):
        self.last_model_output = model_output.clone()
        t_int = int(timestep.item()) if torch.is_tensor(timestep) else int(timestep)
        a_t = self.alphas_cumprod[t_int].to(device=sample.device, dtype=sample.dtype)
        prev = sample - 0.05 * model_output
        if eta > 0.0:
            # Consumes global RNG identically to DDPM stochastic sampling.
            prev = prev + eta * 0.01 * torch.randn_like(sample)
        x0_pred = (sample - torch.sqrt(1.0 - a_t) * model_output) / torch.sqrt(a_t)
        if return_dict:
            return {"prev_sample": prev, "pred_original_sample": x0_pred}
        return (prev,)


MockBoNGScheduler = make_bong_ddim_scheduler_cls(_MockDDIMScheduler)


def _fake_decode(x0_hat: torch.Tensor) -> torch.Tensor:
    return x0_hat.clamp(-1.0, 1.0)


def _run_loop(scheduler, latents_init: torch.Tensor, num_steps: int, eta: float):
    scheduler.set_timesteps(num_steps)
    latents = latents_init.clone()
    outputs = []
    for t in scheduler.timesteps:
        # Deterministic mock UNet prediction.
        noise_pred = (0.3 * latents + 0.1).to(latents.dtype)
        step_dict = scheduler.step(noise_pred, t, latents, eta=eta, return_dict=True)
        outputs.append(scheduler.last_model_output.clone())
        latents = step_dict["prev_sample"]
    return latents, outputs


class TestBoNGCore(unittest.TestCase):
    def test_sigma_zero_equivalence(self):
        lat0 = torch.randn(4, 3, 8, 8)
        reward_fn = lambda x: x.mean(dim=(1, 2, 3))

        s_raw = MockBoNGScheduler()
        d_raw = BoNGDiagnostics()
        s_raw.attach_bong(
            config=BoNGConfig(enabled=True, scale=6.0, t_start=2, t_end=5, use_smoothing=False, log_diagnostics=True),
            decode_fn=_fake_decode,
            reward_fn=reward_fn,
            generator=make_bong_generator(100, 7, "cpu"),
            diagnostics=d_raw,
        )
        torch.manual_seed(1234)
        lat_raw, out_raw = _run_loop(s_raw, lat0, num_steps=8, eta=1.0)

        s_z = MockBoNGScheduler()
        d_z = BoNGDiagnostics()
        s_z.attach_bong(
            config=BoNGConfig(
                enabled=True, scale=6.0, t_start=2, t_end=5, use_smoothing=True, sigma=0.0, log_diagnostics=True
            ),
            decode_fn=_fake_decode,
            reward_fn=reward_fn,
            generator=make_bong_generator(100, 7, "cpu"),
            diagnostics=d_z,
        )
        torch.manual_seed(1234)
        lat_z, out_z = _run_loop(s_z, lat0, num_steps=8, eta=1.0)

        self.assertTrue(torch.equal(lat_raw, lat_z))
        for a, b in zip(out_raw, out_z):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(d_raw.summary()["best_indices"], d_z.summary()["best_indices"])

    def test_rng_isolation(self):
        lat0 = torch.randn(4, 3, 8, 8)
        const_reward = lambda x: torch.zeros(x.shape[0], device=x.device)

        torch.manual_seed(777)
        s_raw = MockBoNGScheduler()
        s_raw.attach_bong(
            config=BoNGConfig(enabled=True, scale=6.0, t_start=1, t_end=5, use_smoothing=False),
            decode_fn=_fake_decode,
            reward_fn=const_reward,
        )
        lat_raw, _ = _run_loop(s_raw, lat0, num_steps=6, eta=1.0)
        rng_raw = torch.get_rng_state()

        torch.manual_seed(777)
        s_rs = MockBoNGScheduler()
        s_rs.attach_bong(
            config=BoNGConfig(
                enabled=True, scale=6.0, t_start=1, t_end=5,
                use_smoothing=True, sigma=0.35, num_mc_samples=4, noise_mode="independent_iid",
            ),
            decode_fn=_fake_decode,
            reward_fn=const_reward,
            generator=make_bong_generator(100, 42, "cpu"),
        )
        lat_rs, _ = _run_loop(s_rs, lat0, num_steps=6, eta=1.0)
        rng_rs = torch.get_rng_state()

        self.assertTrue(torch.equal(rng_raw, rng_rs))
        self.assertTrue(torch.equal(lat_raw, lat_rs))

    def test_guidance_math_and_anchor_zero(self):
        for dtype in (torch.float32, torch.float16):
            sched = MockBoNGScheduler()
            sched.set_timesteps(10)
            t = sched.timesteps[4]
            sample = torch.randn(4, 2, 4, 4, dtype=dtype)
            model_out = torch.randn(4, 2, 4, 4, dtype=dtype)
            # Force particle 2 to win.
            scores = torch.tensor([0.1, 0.2, 5.0, -1.0], dtype=torch.float32)
            sched.attach_bong(
                config=BoNGConfig(enabled=True, scale=6.0, t_start=0, t_end=1, use_smoothing=False),
                decode_fn=_fake_decode,
                reward_fn=lambda x: scores,
            )
            sched.step(model_out, t, sample, eta=0.0, return_dict=True)
            actual = sched.last_model_output
            self.assertEqual(actual.dtype, dtype)

            a_t = sched.alphas_cumprod[int(t.item())].float()
            sqrt_a = torch.sqrt(a_t)
            sigma_t = torch.sqrt(1.0 - a_t)
            x0_hat = (sample.float() - sigma_t * model_out.float()) / sqrt_a
            expected = (
                model_out.float() - sqrt_a * 6.0 * (x0_hat[2:3] - x0_hat) / sigma_t
            ).to(dtype)

            # Anchor particle 2 must receive zero shift.
            self.assertTrue(torch.equal(actual[2], model_out[2]))
            # Non-anchor particles must match exact analytical update.
            tol = 1e-5 if dtype == torch.float32 else 5e-3
            self.assertTrue(torch.allclose(actual, expected, atol=tol, rtol=tol))

    def test_window_indexing_and_reset(self):
        calls = []

        def reward_fn(x):
            calls.append(x.shape[0])
            return torch.arange(x.shape[0], dtype=torch.float32)

        sched = MockBoNGScheduler()
        diag = BoNGDiagnostics()
        sched.attach_bong(
            config=BoNGConfig(enabled=True, scale=4.0, t_start=3, t_end=7, use_smoothing=False, log_diagnostics=True),
            decode_fn=_fake_decode,
            reward_fn=reward_fn,
            diagnostics=diag,
        )
        lat0 = torch.zeros(3, 2, 4, 4)
        _run_loop(sched, lat0, num_steps=10, eta=0.0)
        self.assertEqual(len(calls), 4)
        self.assertEqual([s["step_idx"] for s in diag.steps], [3, 4, 5, 6])

        # Second prompt resets step counter and diagnostics cleanly.
        calls.clear()
        _run_loop(sched, lat0, num_steps=10, eta=0.0)
        self.assertEqual(len(calls), 4)
        self.assertEqual([s["step_idx"] for s in diag.steps], [3, 4, 5, 6])

        # Diffusers `prepare_extra_step_kwargs` inspects `scheduler.step`'s signature for `eta` and `generator`.
        step_params = set(inspect.signature(sched.step).parameters.keys())
        self.assertIn("eta", step_params)
        self.assertIn("generator", step_params)

    def test_noise_modes_determinism_iid_and_crn(self):
        x = torch.zeros(4, 3, 6, 6)
        seen_iid = []
        seen_crn = []

        r_iid = compute_bong_rewards(
            x, lambda z: (seen_iid.append(z.clone()), z.mean(dim=(1, 2, 3)))[1],
            use_smoothing=True, sigma=0.5, num_mc_samples=2,
            noise_mode="independent_iid", generator=make_bong_generator(10, 3, "cpu"),
        )
        # Particles in IID must differ.
        self.assertFalse(torch.allclose(seen_iid[0][0], seen_iid[0][1]))

        # Determinism check.
        r_iid_2 = compute_bong_rewards(
            x, lambda z: z.mean(dim=(1, 2, 3)),
            use_smoothing=True, sigma=0.5, num_mc_samples=2,
            noise_mode="independent_iid", generator=make_bong_generator(10, 3, "cpu"),
        )
        self.assertTrue(torch.equal(r_iid, r_iid_2))

        r_crn = compute_bong_rewards(
            x, lambda z: (seen_crn.append(z.clone()), z.mean(dim=(1, 2, 3)))[1],
            use_smoothing=True, sigma=0.5, num_mc_samples=2,
            noise_mode="coupled_crn", generator=make_bong_generator(10, 3, "cpu"),
        )
        # Particles in CRN must receive identical perturbation.
        for draw in seen_crn:
            for k in range(1, draw.shape[0]):
                self.assertTrue(torch.equal(draw[0], draw[k]))
        self.assertTrue(torch.allclose(r_crn, r_crn[0].expand_as(r_crn)))

    def test_sdxl_fp32_vae_cast(self):
        decode_dtypes = []
        decode_batches = []

        class _FakeVAE:
            def __init__(self):
                self.dtype = torch.float16
                self.config = types.SimpleNamespace(force_upcast=True, scaling_factor=0.13025)
                self.post_quant_conv = torch.nn.Conv2d(4, 4, 1).to(dtype=torch.float16)

            def to(self, dtype):
                self.dtype = dtype
                self.post_quant_conv = self.post_quant_conv.to(dtype=dtype)
                return self

            def decode(self, chunk, return_dict=False):
                decode_dtypes.append(chunk.dtype)
                decode_batches.append(chunk.shape[0])
                out = torch.zeros(chunk.shape[0], 3, 16, 16, dtype=chunk.dtype)
                return (out,)

        class _FakePipe:
            def __init__(self):
                self.vae = _FakeVAE()
                self.upcast_called = False

            def upcast_vae(self):
                self.upcast_called = True
                self.vae.to(dtype=torch.float32)

        pipe = _FakePipe()
        x0 = torch.randn(3, 4, 4, 4, dtype=torch.float16)
        img = decode_x0_latents(pipe, x0, chunk_size=None)
        self.assertTrue(pipe.upcast_called)
        self.assertEqual(decode_dtypes, [torch.float32, torch.float32, torch.float32])
        self.assertEqual(decode_batches, [1, 1, 1])
        self.assertEqual(img.shape, (3, 3, 16, 16))
        self.assertEqual(img.dtype, torch.float32)
        self.assertEqual(pipe.vae.dtype, torch.float16)

        # SD 1.5 pipeline (no `upcast_vae` method, even if `force_upcast=True` in diffusers>=0.31)
        decode_dtypes.clear()
        decode_batches.clear()

        class _FakeSD15Pipe:
            def __init__(self):
                self.vae = _FakeVAE()

        sd15_pipe = _FakeSD15Pipe()
        img15 = decode_x0_latents(sd15_pipe, x0, chunk_size=None)
        self.assertEqual(decode_dtypes, [torch.float16])
        self.assertEqual(decode_batches, [3])
        self.assertEqual(img15.dtype, torch.float16)
        self.assertEqual(sd15_pipe.vae.dtype, torch.float16)

    def test_diagnostics_flip_and_switch(self):
        diag = BoNGDiagnostics()
        # Step 0: raw best=1, used best=2 (flip), first step (no switch).
        diag.record_step(
            step_idx=40, timestep=599,
            used_rewards=torch.tensor([0.1, 0.4, 0.9, 0.2]),
            best_idx=2,
            raw_rewards=torch.tensor([0.1, 1.0, 0.6, 0.2]),
        )
        # Step 1: raw best=2, used best=2 (no flip), same as prev (no switch).
        diag.record_step(
            step_idx=41, timestep=589,
            used_rewards=torch.tensor([0.1, 0.3, 0.8, 0.2]),
            best_idx=2,
            raw_rewards=torch.tensor([0.1, 0.3, 0.8, 0.2]),
        )
        # Step 2: raw best=0, used best=0 (no flip), switched 2->0.
        diag.record_step(
            step_idx=42, timestep=579,
            used_rewards=torch.tensor([1.2, 0.3, 0.8, 0.2]),
            best_idx=0,
            raw_rewards=torch.tensor([1.2, 0.3, 0.8, 0.2]),
        )
        s = diag.summary()
        self.assertEqual(s["num_guided_steps"], 3)
        self.assertTrue(s["any_step_flipped"])
        self.assertEqual(s["flip_count"], 1)
        self.assertAlmostEqual(s["flip_rate"], 1.0 / 3.0)
        self.assertAlmostEqual(s["mean_raw_gap_at_flip"], 0.4, places=6)
        self.assertEqual(s["switch_count"], 1)
        self.assertEqual(s["switch_transitions"], 2)
        self.assertAlmostEqual(s["switch_rate"], 0.5)
        self.assertEqual(default_bong_hparams("runwayml/stable-diffusion-v1-5", 100, 1.0), (6.0, 40, 44))
        self.assertEqual(default_bong_hparams("runwayml/stable-diffusion-v1-5", 50, 0.0), (6.0, 21, 23))
        self.assertEqual(default_bong_hparams("stabilityai/stable-diffusion-xl-base-1.0", 100, 1.0), (4.0, 24, 28))
        self.assertEqual(default_bong_hparams("stabilityai/stable-diffusion-xl-base-1.0", 50, 0.0), (4.0, 20, 22))

    def test_eval_stats_and_pilot_selection(self):
        # Bootstrap CI
        res = paired_bootstrap_ci([0.0, 0.1, 0.2, 0.3], [0.5, 0.6, 0.7, 0.8], n_boot=2000, seed=0)
        self.assertTrue(res["significant"])
        self.assertAlmostEqual(res["mean_diff"], 0.5, places=6)
        self.assertEqual((res["wins"], res["ties"], res["losses"]), (4, 0, 0))

        # Macro GenEval over 6 tasks
        meta = {i: {"tag": TASKS[i]} for i in range(6)}
        meta[6] = {"tag": TASKS[0]}
        scores = {0: 1.0, 1: 0.0, 2: 0.5, 3: 0.5, 4: 1.0, 5: 0.0, 6: 0.0}
        # Task 0 avg = 0.5; others = 0.0, 0.5, 0.5, 1.0, 0.0 -> overall = 2.5 / 6
        self.assertAlmostEqual(geneval_overall(scores, meta), 2.5 / 6.0, places=6)

        # Gain-by-Flip (unchanged MUST be 0.0)
        base_pp = {
            0: {"ImageReward": {"mean": 0.4, "max": 0.8}},
            1: {"ImageReward": {"mean": 0.2, "max": 0.5}},
        }
        rs_pp = {
            0: {"ImageReward": {"mean": 0.4, "max": 0.8}, "bong_diagnostics": {"any_step_flipped": False, "switch_rate": 0.0}},
            1: {"ImageReward": {"mean": 0.6, "max": 0.9}, "bong_diagnostics": {"any_step_flipped": True, "switch_rate": 0.5}},
        }
        gbf = compute_gain_by_flip(base_pp, rs_pp, base_geneval_mean={0: 0.5, 1: 0.0}, rs_geneval_mean={0: 0.5, 1: 1.0})
        self.assertEqual(gbf["unchanged"]["n"], 1)
        self.assertEqual(gbf["unchanged"]["delta_mean_ir"], 0.0)
        self.assertEqual(gbf["unchanged"]["delta_bon_ir"], 0.0)
        self.assertAlmostEqual(gbf["flipped"]["delta_mean_ir"], 0.4, places=6)
        self.assertAlmostEqual(gbf["flipped"]["delta_mean_geneval"], 1.0, places=6)
        self.assertAlmostEqual(anchor_switch_stats(rs_pp)["mean"], 0.25)

        # Held-out split
        heldout, full = split_heldout_and_full(range(553), dev_ids=list(range(100)))
        self.assertEqual(len(heldout), 453)
        self.assertEqual(len(full), 553)

        # Pilot selection: IID vs CRN rule and Diversity guardrail
        pm = {
            "bong_n4": {"sigma": 0.0, "noise_mode": "independent_iid", "num_particles": 4,
                        "mean_ir": 0.50, "bon_ir": 0.89, "mean_geneval": 0.51, "mean_clip": 0.280, "clip_distance": 0.220},
            "rs_010": {"sigma": 0.10, "noise_mode": "independent_iid", "num_particles": 4,
                       "mean_ir": 0.51, "bon_ir": 0.90, "mean_geneval": 0.512, "mean_clip": 0.280, "clip_distance": 0.220},
            "rs_025_iid": {"sigma": 0.25, "noise_mode": "independent_iid", "num_particles": 4,
                           "mean_ir": 0.54, "bon_ir": 0.92, "mean_geneval": 0.520, "mean_clip": 0.281, "clip_distance": 0.222},
            "rs_025_crn": {"sigma": 0.25, "noise_mode": "coupled_crn", "num_particles": 4,
                           "mean_ir": 0.548, "bon_ir": 0.925, "mean_geneval": 0.521, "mean_clip": 0.281, "clip_distance": 0.221},
            # Higher IR but collapses diversity -> must be filtered by guardrails.
            "rs_100_collapse": {"sigma": 1.00, "noise_mode": "independent_iid", "num_particles": 4,
                                "mean_ir": 0.65, "bon_ir": 0.95, "mean_geneval": 0.525, "mean_clip": 0.281, "clip_distance": 0.150},
        }
        choice = select_pilot_choice(pm, "bong_n4")
        self.assertEqual(choice["sigma_star"], 0.25)
        self.assertEqual(choice["noise_mode_star"], "independent_iid")  # CRN gain 0.008 < 0.015
        self.assertEqual(choice["gate_b1_scenario"], "A")

        # Non-overwriting report path + markdown builder
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "BAO_CAO_BONG.md")
            with open(p1, "w", encoding="utf-8") as f:
                f.write("existing")
            p2 = non_overwriting_path(p1)
            self.assertNotEqual(p1, p2)

            md = build_markdown_report(
                root=tmp,
                runs={
                    "base": {"run_name": "base", "args": {"use_bong": True, "use_bong_smoothing": False, "num_particles": 4, "seed": 100}, "per_prompt": base_pp},
                    "rs": {"run_name": "rs", "args": {"use_bong": True, "use_bong_smoothing": True, "bong_sigma": 0.25, "bong_num_mc_samples": 4, "num_particles": 4, "seed": 100}, "per_prompt": rs_pp},
                },
                geneval_caches={},
                diversity_caches={},
                meta_by_idx=meta,
                pilot_choice=choice,
            )
            self.assertIn("Gain-by-Flip", md)
            self.assertIn("Gate B1", md)

    @unittest.skipUnless(BoNGDDIMScheduler is not None, "diffusers not installed")
    def test_real_diffusers_ddim_scheduler(self):
        from diffusers import DDIMScheduler

        base = DDIMScheduler(num_train_timesteps=1000)
        sched = BoNGDDIMScheduler.from_config(base.config)
        step_params = set(inspect.signature(sched.step).parameters.keys())
        self.assertIn("eta", step_params)
        self.assertIn("generator", step_params)
        diag = BoNGDiagnostics()
        sched.attach_bong(
            config=BoNGConfig(enabled=True, scale=6.0, t_start=1, t_end=3, use_smoothing=True, sigma=0.25, num_mc_samples=2, log_diagnostics=True),
            decode_fn=_fake_decode,
            reward_fn=lambda x: x.mean(dim=(1, 2, 3)),
            generator=make_bong_generator(100, 0, "cpu"),
            diagnostics=diag,
        )
        sched.set_timesteps(5)
        lat = torch.randn(4, 4, 8, 8)
        for t in sched.timesteps:
            out = sched.step(torch.randn_like(lat), t, lat, eta=0.0, return_dict=True)
            lat = out["prev_sample"]
        self.assertEqual(diag.summary()["num_guided_steps"], 2)
        self.assertEqual(lat.shape, (4, 4, 8, 8))


if __name__ == "__main__":
    unittest.main(verbosity=2)
