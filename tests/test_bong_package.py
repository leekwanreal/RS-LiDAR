"""The packaged BoNG scripts (`experiments/bong_core.py`, `experiments/run_bong.py`) must stay in step with the
versions that produced the runs (`notebooks_temp/extra_experiments/B_bong/`), and the core must run on CPU.

`bong_core.py` is a byte-for-byte copy. `run_bong.py` differs only by the substitutions listed in
`RUN_BONG_SUBSTITUTIONS` (module docstring, repository-root lookup, import path, default output folder).
"""
import os
import py_compile

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(REPO, "notebooks_temp", "extra_experiments", "B_bong")
PKG_DIR = os.path.join(REPO, "experiments")

RUN_BONG_SUBSTITUTIONS = [
    (
        '"""Standalone CLI runner for BoNG vs RS-BoNG experiments (zero-touch repo integration).\n'
        "\n"
        "Reuses `rslidar_utils`, `fks_utils`, `fkd_diffusers/rewards.py`, and the repository's\n"
        "SD 1.5 / SDXL pipelines without modifying any existing file. Guidance is injected through\n"
        "`BoNGDDIMScheduler` (`bong_core.py`).\n"
        '"""\n',
        '"""Best-of-N guidance (BoNG) and RS-BoNG on SD 1.5 and SDXL.\n'
        "\n"
        "BoNG (Kim et al., NeurIPS 2026) scores the Tweedie estimate of each of the N particles in a short window of\n"
        "sampling steps and pulls the other particles toward the highest-scored one, the anchor. RS-BoNG\n"
        "(`--use_bong_smoothing`) chooses the anchor by the smoothed reward, the mean over M clipped Gaussian pixel\n"
        "perturbations, and changes nothing else. The perturbations use their own random generator, so both methods\n"
        "return the same images whenever they select the same anchor.\n"
        "\n"
        "Guidance is injected through `BoNGDDIMScheduler` (`experiments/bong_core.py`); the SD 1.5 / SDXL pipelines,\n"
        "reward wrappers and metrics are those of the repository.\n"
        "\n"
        "Usage (from the repository root):\n"
        "  python -m experiments.run_bong --model_name runwayml/stable-diffusion-v1-5 \\\n"
        "      --num_particles 4 --num_inference_steps 100 --eta 1.0 --guidance_scale 7.5 \\\n"
        "      --bong_scale 6.0 --bong_t_start 40 --bong_t_end 44 \\\n"
        "      --use_bong_smoothing True --bong_sigma 0.25 --bong_num_mc_samples 4 --seed 100\n"
        '"""\n',
    ),
    (
        "B_BONG_DIR = Path(__file__).resolve().parent\n"
        "REPO_ROOT = B_BONG_DIR.parents[2]\n",
        "REPO_ROOT = Path(__file__).resolve().parents[1]\n",
    ),
    (
        "for _p in (str(REPO_ROOT), str(FKD_DIR), str(B_BONG_DIR)):\n",
        "for _p in (str(REPO_ROOT), str(FKD_DIR)):\n",
    ),
    ("from bong_core import (  # noqa: E402\n", "from experiments.bong_core import (  # noqa: E402\n"),
    (
        'description="Standalone BoNG vs RS-BoNG runner (zero-touch)."',
        'description="Best-of-N guidance (BoNG) and RS-BoNG on SD 1.5 and SDXL."',
    ),
    ('default=str(B_BONG_DIR / "runs"))', 'default="BoNG_samples")'),
]


def _read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return f.read().replace("\r\n", "\n")


def expected_run_bong(src_text):
    out = src_text
    for old, new in RUN_BONG_SUBSTITUTIONS:
        assert out.count(old) == 1, f"substitution source not found exactly once: {old[:50]!r}"
        out = out.replace(old, new)
    return out


needs_source = pytest.mark.skipif(not os.path.isdir(SRC_DIR), reason="notebook copy of the BoNG scripts not present")


@needs_source
def test_bong_core_is_identical_copy():
    assert _read(os.path.join(PKG_DIR, "bong_core.py")) == _read(os.path.join(SRC_DIR, "bong_core.py"))


@needs_source
def test_run_bong_differs_only_by_listed_substitutions():
    assert _read(os.path.join(PKG_DIR, "run_bong.py")) == expected_run_bong(_read(os.path.join(SRC_DIR, "run_bong.py")))


def test_packaged_scripts_compile_and_do_not_reference_the_notebook_folder():
    for name in ("bong_core.py", "run_bong.py"):
        path = os.path.join(PKG_DIR, name)
        py_compile.compile(path, doraise=True)
        text = _read(path)
        assert "notebooks_temp" not in text and "B_BONG_DIR" not in text


def test_smoothed_reward_shape_range_and_isolated_generator():
    from experiments.bong_core import compute_bong_rewards, make_bong_generator

    x = torch.linspace(-1, 1, 4 * 3 * 8 * 8).reshape(4, 3, 8, 8)
    seen = []

    def reward_fn(img):
        seen.append((float(img.min()), float(img.max())))
        return img.flatten(1).mean(dim=1)

    raw = compute_bong_rewards(x, reward_fn, use_smoothing=False, sigma=0.25, num_mc_samples=4)
    assert raw.shape == (4,) and torch.allclose(raw, x.flatten(1).mean(dim=1))

    torch.manual_seed(0)
    before = torch.get_rng_state().clone()
    gen = make_bong_generator(100, 7, "cpu")
    smoothed = compute_bong_rewards(x, reward_fn, use_smoothing=True, sigma=0.25, num_mc_samples=4, generator=gen)
    assert smoothed.shape == (4,) and smoothed.dtype == torch.float32 and bool(torch.isfinite(smoothed).all())
    assert torch.equal(torch.get_rng_state(), before), "smoothing must not consume the global random stream"
    assert all(lo >= -1.0 and hi <= 1.0 for lo, hi in seen), "perturbed images are clipped to [-1, 1]"
    assert len(seen) == 1 + 4, "one reward call for the raw score, M = 4 sequential calls for the smoothed score"

    again = compute_bong_rewards(x, reward_fn, use_smoothing=True, sigma=0.25, num_mc_samples=4,
                                 generator=make_bong_generator(100, 7, "cpu"))
    assert torch.equal(smoothed, again), "same seed and prompt index give the same perturbations"


def test_default_hyperparameters_match_the_paper_settings():
    from experiments.bong_core import default_bong_hparams

    assert default_bong_hparams("runwayml/stable-diffusion-v1-5", 100, 1.0) == (6.0, 40, 44)
    assert default_bong_hparams("runwayml/stable-diffusion-v1-5", 50, 0.0) == (6.0, 21, 23)
    assert default_bong_hparams("stabilityai/stable-diffusion-xl-base-1.0", 50, 0.0) == (4.0, 20, 22)
