"""Phase 2 loader `gen_lookahead_samples`: which reward key guides LiDAR (H1, HPS guidance).

The H1 notebook writes c * HPS under the "ImageReward" key of a derived pool, so Phase 2 runs unchanged with
--guidance_reward_fn=ImageReward. These tests pin the loader behaviour that this relies on, and the silent fallback to
ImageReward when a pool has no rewards under the requested key (the reason H1 must rescore the Table 1 pool first).
"""
import json
import os

import torch

from lookahead_datasets import gen_lookahead_samples

K = 5


def _pool(tmp, metrics):
    d = os.path.join(tmp, "pool", "00007")
    os.makedirs(os.path.join(d, "samples"))
    torch.save(torch.arange(K * 4, dtype=torch.float32).view(K, 4), os.path.join(d, "samples", "latent.pt"))
    res = {"prompt": ["a cat"] * K}
    res.update({m: {"result": v} for m, v in metrics.items()})
    json.dump(res, open(os.path.join(d, "results.json"), "w"))
    return os.path.join(tmp, "pool")


def _rewards_by_latent(ds):
    item = ds.data[7]
    return {int(item["latents"][k][0]) // 4: round(float(item["rewards"][k]), 5) for k in range(K)}


def test_reads_requested_key(tmp_path):
    ir, hps = [0.1, 0.2, 0.3, 0.4, 0.5], [2.0, 1.0, 4.0, 3.0, 5.0]
    root = _pool(str(tmp_path), {"ImageReward": ir, "HumanPreference": hps})
    assert _rewards_by_latent(gen_lookahead_samples(root, top_k=K)) == dict(enumerate(ir))
    assert _rewards_by_latent(gen_lookahead_samples(root, top_k=K, reward_key="HumanPreference")) == dict(enumerate(hps))


def test_missing_key_falls_back_to_imagereward(tmp_path, capsys):
    ir = [0.1, 0.2, 0.3, 0.4, 0.5]
    root = _pool(str(tmp_path), {"ImageReward": ir})
    ds = gen_lookahead_samples(root, top_k=K, reward_key="HumanPreference")
    assert "has no 'HumanPreference' rewards; using ImageReward instead" in capsys.readouterr().out
    assert _rewards_by_latent(ds) == dict(enumerate(ir))
