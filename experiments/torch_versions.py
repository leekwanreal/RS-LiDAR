"""Candidate PyTorch builds for reproducing a past run (used by the G4 example notebook).

A Kaggle image updates PyTorch between sessions, and a different PyTorch build changes fp16 numerics enough to change
which lookahead candidate ranks first when two candidates score within 0.01 (prompt 98). This module lists the
PyTorch releases that existed before a given date, newest first, with the CUDA wheel indices to try, so that a
notebook can install each build into a separate folder, run `experiments.example_trajectory --probe` with it, and keep
the first one that reproduces the original run exactly.

Usage:
  python -m experiments.torch_versions --before 2026-10-14T12:00:00Z --n_minor 6
prints one line per candidate: "<torch version> <torchvision spec> <index url or 'pypi'>".
"""
import argparse
import json
import urllib.request

INDEXES = ("pypi", "https://download.pytorch.org/whl/cu124", "https://download.pytorch.org/whl/cu126",
           "https://download.pytorch.org/whl/cu121", "https://download.pytorch.org/whl/cu128",
           "https://download.pytorch.org/whl/cu118")


def _key(v):
    return tuple(int(x) for x in v.split("."))


def pick_latest_patches(upload_times, before, n_minor=6):
    """Newest-first list of the latest patch of each torch 2.x minor release uploaded before `before`.

    upload_times: {version: ISO upload time of its first file}; only plain 'X.Y.Z' versions are considered.
    """
    best = {}
    for v, t in upload_times.items():
        parts = v.split(".")
        if len(parts) != 3 or not all(p.isdigit() for p in parts) or parts[0] != "2" or not t or t >= before:
            continue
        minor = (int(parts[0]), int(parts[1]))
        if minor not in best or _key(v) > _key(best[minor]):
            best[minor] = v
    return [best[m] for m in sorted(best, reverse=True)[:n_minor]]


def torchvision_spec(torch_version):
    """torchvision release line that matches a torch 2.x version (2.Y -> 0.(Y+15))."""
    major, minor, _ = (int(x) for x in torch_version.split("."))
    if major != 2:
        raise ValueError(torch_version)
    return f"0.{minor + 15}.*"


def candidates(upload_times, before, n_minor=6, indexes=INDEXES):
    """[(torch, torchvision spec, index)] ordered by version (newest first), then by index."""
    return [(v, torchvision_spec(v), idx) for v in pick_latest_patches(upload_times, before, n_minor) for idx in indexes]


def pypi_upload_times(package="torch"):
    """{version: earliest upload time} from the PyPI JSON API."""
    with urllib.request.urlopen(f"https://pypi.org/pypi/{package}/json", timeout=60) as r:
        data = json.load(r)
    return {v: min((f["upload_time_iso_8601"] for f in files), default=None) for v, files in data["releases"].items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--before", default="2026-10-14T12:00:00Z")
    p.add_argument("--n_minor", type=int, default=6)
    args = p.parse_args()
    for v, tv, idx in candidates(pypi_upload_times(), args.before, args.n_minor):
        print(v, tv, idx)


if __name__ == "__main__":
    main()
