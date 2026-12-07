"""experiments.rl_train_dv resume: the RNG state saved in resume_*.pt is restored even when torch.load moved its
tensors to the GPU (map_location=cuda), which raised 'RNG state must be a torch.ByteTensor' on Colab (7/12/2026)."""
import random

import numpy as np
import torch

from experiments.rl_train_dv import _rng_state, _set_rng_state


class _OnGpu:
    """Stands in for a ByteTensor that torch.load(map_location='cuda') put on the GPU: not accepted by the RNG
    setters until it is moved back with .cpu()."""

    def __init__(self, t):
        self.t = t

    def cpu(self):
        return self.t


def _draws():
    return torch.rand(3).tolist(), np.random.rand(3).tolist(), [random.random() for _ in range(3)]


def test_resume_rng_roundtrip_through_file(tmp_path):
    torch.manual_seed(1); np.random.seed(1); random.seed(1)
    p = tmp_path / "resume.pt"
    torch.save({"rng": _rng_state()}, p)
    want = _draws()
    _set_rng_state(torch.load(p, map_location="cuda" if torch.cuda.is_available() else "cpu", weights_only=False)["rng"])
    assert _draws() == want


def test_resume_rng_accepts_state_loaded_onto_gpu():
    torch.manual_seed(2); np.random.seed(2); random.seed(2)
    st = _rng_state()
    want = _draws()
    st["torch"] = _OnGpu(st["torch"])
    if "cuda" in st:
        st["cuda"] = [_OnGpu(s) for s in st["cuda"]]
    _set_rng_state(st)                         # before the fix: TypeError: RNG state must be a torch.ByteTensor
    assert _draws() == want
