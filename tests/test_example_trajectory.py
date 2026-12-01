"""CPU tests for experiments/example_trajectory.py (no model download)."""
import ast
import os
import subprocess
import sys
import types
import unittest

import numpy as np

from experiments import example_trajectory as et
from experiments.example_reference import REFERENCE, REFERENCE_CONFIG

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _landscape_fkd_dict_source():
    """Keyword names and constant values of `fkd_args_vanilla` in landscape_slicing.run_phase2_target_steering."""
    src = open(os.path.join(ROOT, "experiments", "landscape_slicing.py"), encoding="utf-8").read()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef) and node.name == "run_phase2_target_steering":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign) and getattr(sub.targets[0], "id", "") == "fkd_args_vanilla":
                    call = sub.value
                    return {kw.arg: (kw.value.value if isinstance(kw.value, ast.Constant) else ast.unparse(kw.value))
                            for kw in call.keywords}
    raise AssertionError("fkd_args_vanilla not found")


class TestExampleTrajectory(unittest.TestCase):
    def test_fkd_args_match_the_kaggle_function(self):
        ref = _landscape_fkd_dict_source()
        ds = types.SimpleNamespace(data={98: {"latents": np.zeros((50, 4, 8, 8))}})
        ours = et.landscape_fkd_args(ds, 98, lmbda=1500.0, scale=12.5, target_steps=50, t_end=200)
        self.assertEqual(set(ours), set(ref))
        for k, v in ref.items():
            if not isinstance(v, str) or k in ("reward_type", "guidance_reward_fn", "potential_type"):
                self.assertEqual(ours[k], v, k)  # constants (num_particles, use_smc, use_rag, ...) are identical
        mapped = {"lmbda": 1500.0, "scale": 12.5, "FK_lmbda": 1500.0, "FK_resample_t_end": 200, "time_steps": 50,
                  "resampling_t_end": 200, "top_k": 50}
        for k, v in mapped.items():
            self.assertEqual(ours[k], v, k)

    def test_reference_fingerprints(self):
        self.assertEqual(len(REFERENCE), 9)
        for k, v in REFERENCE.items():
            self.assertEqual(len(v["sha256"]), 64, k)
            self.assertEqual(len(v["thumb8"]), 192, k)

    def test_compare_to_reference(self):
        from PIL import Image
        thumb = np.asarray(REFERENCE["98_rs"]["thumb8"], dtype=np.uint8).reshape(8, 8, 3)
        img = Image.fromarray(thumb).resize((512, 512), Image.NEAREST)  # same 8x8 box means, different pixels
        verdict, mad = et.compare_to_reference(img, "98_rs")
        self.assertEqual(verdict, "visual")
        self.assertLess(mad, 1.0)
        black = Image.new("RGB", (512, 512), "black")
        self.assertEqual(et.compare_to_reference(black, "98_rs")[0], "different")
        self.assertEqual(et.compare_to_reference(black, "12_rs"), (None, None))

    def test_check_applies_and_configs(self):
        args = et.build_parser().parse_args(["--out_dir", "o"])
        self.assertTrue(et.check_applies(args))
        self.assertEqual(et.parse_configs(args.configs), [(5000.0, 4), (1500.0, 16)])  # Table 1 values first
        self.assertEqual((REFERENCE_CONFIG["lmbda"], REFERENCE_CONFIG["mc_samples"]), (5000.0, 4))
        args = et.build_parser().parse_args(["--out_dir", "o", "--target_steps", "5"])
        self.assertFalse(et.check_applies(args))
        self.assertFalse(et.reproduced({}))
        self.assertTrue(et.reproduced({"rs": {"verdict": "bitwise"}, "lidar": {"verdict": "visual"}}))
        self.assertFalse(et.reproduced({"rs": {"verdict": "different"}}))

    def test_compare_phase1(self):
        from experiments.example_reference import REFERENCE_PHASE1
        ref = REFERENCE_PHASE1[98]
        ok, gaps = et.compare_phase1({"r_mean": ref["r_mean"], "r_max": ref["r_max"], "r_min": ref["r_min"]}, ref)
        self.assertTrue(ok)
        self.assertEqual(max(gaps.values()), 0.0)
        ok, gaps = et.compare_phase1({"r_mean": -0.1369, "r_max": 1.8445, "r_min": -2.1806}, ref)  # the 1/12 Kaggle run
        self.assertFalse(ok)
        self.assertGreater(gaps["r_max"], 0.01)

    def test_torch_candidates(self):
        from experiments import torch_versions as tv
        times = {"2.6.0": "2025-01-29T17:00:00Z", "2.5.1": "2024-10-29T17:00:00Z", "2.5.0": "2024-10-17T17:00:00Z",
                 "2.7.0": "2025-04-23T17:00:00Z", "2.7.1": "2025-06-04T17:00:00Z", "2.8.0rc1": "2025-07-01T00:00:00Z",
                 "2.9.0": "2025-10-15T00:00:00Z", "1.13.1": "2022-12-15T00:00:00Z"}
        self.assertEqual(tv.pick_latest_patches(times, "2025-10-01T00:00:00Z", 3), ["2.7.1", "2.6.0", "2.5.1"])
        self.assertEqual(tv.torchvision_spec("2.6.0"), "0.21.*")
        c = tv.candidates(times, "2025-10-01T00:00:00Z", 1)
        self.assertEqual(c[0], ("2.7.1", "0.22.*", "pypi"))
        self.assertEqual(len(c), len(tv.INDEXES))

    def test_help_runs(self):
        out = subprocess.run([sys.executable, "-m", "experiments.example_trajectory", "--help"], cwd=ROOT,
                             capture_output=True, text=True, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("--configs", out.stdout)
        self.assertIn("--probe", out.stdout)


if __name__ == "__main__":
    unittest.main()
