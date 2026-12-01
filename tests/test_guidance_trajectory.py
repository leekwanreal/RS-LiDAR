"""CPU tests for experiments/guidance_trajectory.py (no model download)."""
import os
import subprocess
import sys
import types
import unittest

import numpy as np
import torch

from experiments import guidance_trajectory as gt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestGuidanceTrajectory(unittest.TestCase):
    def test_reward_weights_match_pipeline_formula(self):
        """The recomputed weights reproduce the guide of FKDStableDiffusion.get_sample_guide."""
        from fkd_diffusers.fkd_pipeline_sd import FKDStableDiffusion

        g = torch.Generator().manual_seed(0)
        K, B = 7, 3
        cand = torch.randn(K, 4, 8, 8, generator=g)
        rewards = torch.randn(K, generator=g)
        latents = torch.randn(B, 4, 8, 8, generator=g)
        abar = torch.linspace(0.01, 0.99, 1000)
        t, lmbda = 700, 5000.0
        dummy = types.SimpleNamespace(scheduler=types.SimpleNamespace(alphas_cumprod=abar))
        subset = {"latents": [cand], "rewards": [rewards]}
        guide_ref = FKDStableDiffusion.get_sample_guide(dummy, subset, t, latents.clone(), lmbda).float()

        w, w_r = gt.reward_weights(cand, rewards, latents, abar[t], lmbda)
        self.assertEqual(tuple(w.shape), (B, K))
        self.assertTrue(torch.allclose(w.sum(1), torch.ones(B), atol=1e-6))
        a = float(abar[t])
        guide = ((w_r - w)[..., None, None, None] * cand.unsqueeze(0)).sum(1) * (a ** 0.5) / (1 - a)
        self.assertTrue(torch.allclose(guide, guide_ref, rtol=1e-2, atol=1e-2))

    def test_l2_and_find_ab(self):
        x = torch.zeros(2, 3, 4, 4)
        refs = torch.stack([torch.ones(3, 4, 4), -torch.ones(3, 4, 4)])
        d = gt.l2_to_refs(x, refs)
        self.assertEqual(tuple(d.shape), (2, 2))
        self.assertTrue(torch.allclose(d, torch.full((2, 2), float(np.sqrt(48)), dtype=torch.float64)))
        a, b = gt.find_ab([0.1, 0.9, 0.5], [0.3, 0.2, 0.8])
        self.assertEqual((a, b), (1, 2))

    def test_preview_grid_and_parse(self):
        from PIL import Image
        rows = [[Image.new("RGB", (32, 32), "red")] * 3, [Image.new("RGB", (32, 32), "blue")] * 3]
        grid = gt.preview_grid(rows, cell=16)
        self.assertEqual(grid.size, (48, 32))
        self.assertEqual(gt.parse_int_list("0,10, 25"), [0, 10, 25])

    def test_build_fkd_args_is_rag_only(self):
        args = gt.build_parser().parse_args(["--raw_pool", "a", "--rs_pool", "b", "--out_dir", "o"])
        fk = gt.build_fkd_args(args, dataset=None)
        self.assertTrue(fk["use_rag"]); self.assertFalse(fk["use_smc"])
        self.assertEqual((fk["lmbda"], fk["scale"], fk["resampling_t_end"], fk["top_k"]), (5000.0, 12.5, 200, 50))

    def test_seed_follows_per_prompt_seed_of_lidar_sampling(self):
        """The script seeds each prompt as `LiDAR_sampling.py --per_prompt_seed` does, so the images are regenerable."""
        from rslidar_utils import prompt_seed
        self.assertEqual(prompt_seed(100, 98), 198)
        src = open(os.path.join(ROOT, "LiDAR_sampling.py"), encoding="utf-8").read()
        self.assertIn("torch.manual_seed(prompt_seed(args.seed, real_idx))", src)
        mod = open(os.path.join(ROOT, "experiments", "guidance_trajectory.py"), encoding="utf-8").read()
        self.assertIn("prompt_seed(args.seed, idx)", mod)
        args = gt.build_parser().parse_args(["--raw_pool", "a", "--rs_pool", "b", "--out_dir", "o"])
        self.assertEqual(gt.parse_int_list(args.prompt_indices)[:3], [98, 138, 80])
        self.assertEqual((args.seed, args.num_inference_steps, args.eta, args.lmbda, args.num_particles),
                         (100, 100, 1.0, 5000.0, 4))

    def test_help_runs(self):
        out = subprocess.run([sys.executable, "-m", "experiments.guidance_trajectory", "--help"], cwd=ROOT,
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("--raw_pool", out.stdout)


if __name__ == "__main__":
    unittest.main()
