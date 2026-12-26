"""Evaluation, statistical analysis, pre-registration, and report builder for BoNG vs RS-BoNG.

Features:
- Pure-NumPy CPU-testable helpers: paired bootstrap 95% CI, macro-averaged GenEval over
  the 6 official tasks, Gain-by-Flip breakdown, anchor-switching stats, 453 held-out vs
  553 full split, Gate B1 pilot selection (`pilot_choice.json`), non-overwriting reports.
- Optional HF Mask2Former Swin-S + OpenCLIP ViT-L-14 GenEval scorer (exact parity with
  `main.tex` Appendix C.2 and E1 notebook Cell 18), caching per-image `[0/1]` scores so
  both Mean GenEval and BoN GenEval (`index 0`) are obtained in one pass.
- Optional Diversity scorer reusing `compute_diversity_metrics.py` (Vendi, LPIPS, CLIP dist).
- Writes `BAO_CAO_BONG.md` (Vietnamese), never overwriting an existing report file.
"""
import argparse
import glob
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

B_BONG_DIR = Path(__file__).resolve().parent
REPO_ROOT = B_BONG_DIR.parents[2]

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from rslidar_utils import STRATIFIED_100
except ImportError:  # pragma: no cover
    STRATIFIED_100 = []

TASKS = ["single_object", "two_object", "counting", "colors", "position", "color_attr"]

COCO_CLASSES_80 = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "computer mouse", "tv remote",
    "computer keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]

COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white"]


# -----------------------------------------------------------------------------
# Pure-Python / NumPy helpers (CPU-testable, zero GPU dependencies)
# -----------------------------------------------------------------------------

def non_overwriting_path(path: str) -> str:
    """Return `path` if it does not exist, else append `_YYYYMMDD-HHMMSS` before extension."""
    if not os.path.exists(path):
        return path
    root, ext = os.path.splitext(path)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    candidate = f"{root}_{ts}{ext}"
    idx = 1
    while os.path.exists(candidate):
        candidate = f"{root}_{ts}_{idx}{ext}"
        idx += 1
    return candidate


def load_geneval_metadata_map(prompt_path: Optional[str] = None) -> Dict[int, Dict[str, Any]]:
    path = prompt_path or str(REPO_ROOT / "prompt_files" / "geneval_metadata.jsonl")
    meta: Dict[int, Dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if "prompt" not in item and "text" in item:
                item["prompt"] = item["text"]
            meta[idx] = item
    return meta


def load_dev_indices() -> List[int]:
    repr_path = REPO_ROOT / "prompt_files" / "geneval_100_representative.json"
    if repr_path.exists():
        with open(repr_path, "r", encoding="utf-8") as f:
            return [int(x) for x in json.load(f)]
    return [int(x) for x in STRATIFIED_100]


def split_heldout_and_full(
    prompt_ids: Iterable[int],
    dev_ids: Optional[Sequence[int]] = None,
) -> Tuple[List[int], List[int]]:
    """Split `prompt_ids` into `(heldout_ids, full_ids)` excluding `dev_ids`."""
    full_ids = sorted({int(i) for i in prompt_ids})
    dev_set = set(int(i) for i in (dev_ids if dev_ids is not None else load_dev_indices()))
    heldout_ids = [i for i in full_ids if i not in dev_set]
    return heldout_ids, full_ids


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    n_boot: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Paired bootstrap CI for `vals_b - vals_a` (positive => `b` > `a`)."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Paired arrays must match shape, got {a.shape} vs {b.shape}")
    valid = np.isfinite(a) & np.isfinite(b)
    a = a[valid]
    b = b[valid]
    n = int(a.size)
    if n == 0:
        return {
            "n": 0, "mean_diff": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"),
            "significant": False, "wins": 0, "ties": 0, "losses": 0,
        }
    diffs = b - a
    mean_diff = float(np.mean(diffs))
    wins = int(np.sum(diffs > 1e-12))
    losses = int(np.sum(diffs < -1e-12))
    ties = n - wins - losses

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = diffs[idx].mean(axis=1)
    ci_lo = float(np.quantile(boot_means, alpha / 2.0))
    ci_hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    significant = bool(ci_lo > 0.0 or ci_hi < 0.0)
    return {
        "n": n,
        "mean_diff": mean_diff,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "significant": significant,
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def geneval_overall(
    per_prompt_scores: Dict[int, float],
    meta_by_idx: Dict[int, Dict[str, Any]],
    ids: Optional[Iterable[int]] = None,
) -> float:
    """Official GenEval overall score: macro-average across the 6 task categories."""
    if ids is None:
        selected = sorted(per_prompt_scores.keys())
    else:
        selected = [int(i) for i in ids if int(i) in per_prompt_scores]
    task_means = []
    for task in TASKS:
        vals = [
            float(per_prompt_scores[i])
            for i in selected
            if i in meta_by_idx and meta_by_idx[i].get("tag") == task
        ]
        if vals:
            task_means.append(float(np.mean(vals)))
    return float(np.mean(task_means)) if task_means else float("nan")


def compute_gain_by_flip(
    base_per_prompt: Dict[int, Dict[str, Any]],
    rs_per_prompt: Dict[int, Dict[str, Any]],
    *,
    base_geneval_mean: Optional[Dict[int, float]] = None,
    rs_geneval_mean: Optional[Dict[int, float]] = None,
    base_geneval_bon: Optional[Dict[int, float]] = None,
    rs_geneval_bon: Optional[Dict[int, float]] = None,
    ids: Optional[Iterable[int]] = None,
) -> Dict[str, Any]:
    """Break down `RS-BoNG - BoNG` by `any_step_flipped` logged in RS-BoNG diagnostics."""
    common_ids = sorted(set(base_per_prompt.keys()) & set(rs_per_prompt.keys()))
    if ids is not None:
        id_set = {int(i) for i in ids}
        common_ids = [i for i in common_ids if i in id_set]

    groups: Dict[str, List[int]] = {"flipped": [], "unchanged": []}
    for i in common_ids:
        diag = rs_per_prompt[i].get("bong_diagnostics") or {}
        flag = diag.get("any_step_flipped")
        if flag is None:
            continue
        groups["flipped" if bool(flag) else "unchanged"].append(i)

    def _agg(group_ids: List[int]) -> Dict[str, Any]:
        if not group_ids:
            return {
                "n": 0,
                "delta_mean_ir": float("nan"),
                "delta_bon_ir": float("nan"),
                "delta_mean_geneval": None,
                "delta_bon_geneval": None,
                "max_abs_delta_mean_ir": 0.0,
                "max_abs_delta_bon_ir": 0.0,
            }
        d_mean_ir = [
            float(rs_per_prompt[i]["ImageReward"]["mean"]) - float(base_per_prompt[i]["ImageReward"]["mean"])
            for i in group_ids
            if "ImageReward" in base_per_prompt[i] and "ImageReward" in rs_per_prompt[i]
        ]
        d_bon_ir = [
            float(rs_per_prompt[i]["ImageReward"]["max"]) - float(base_per_prompt[i]["ImageReward"]["max"])
            for i in group_ids
            if "ImageReward" in base_per_prompt[i] and "ImageReward" in rs_per_prompt[i]
        ]
        d_ge_mean = None
        if base_geneval_mean is not None and rs_geneval_mean is not None:
            vals = [
                float(rs_geneval_mean[i]) - float(base_geneval_mean[i])
                for i in group_ids
                if i in base_geneval_mean and i in rs_geneval_mean
            ]
            d_ge_mean = float(np.mean(vals)) if vals else None
        d_ge_bon = None
        if base_geneval_bon is not None and rs_geneval_bon is not None:
            vals = [
                float(rs_geneval_bon[i]) - float(base_geneval_bon[i])
                for i in group_ids
                if i in base_geneval_bon and i in rs_geneval_bon
            ]
            d_ge_bon = float(np.mean(vals)) if vals else None

        return {
            "n": len(group_ids),
            "delta_mean_ir": float(np.mean(d_mean_ir)) if d_mean_ir else float("nan"),
            "delta_bon_ir": float(np.mean(d_bon_ir)) if d_bon_ir else float("nan"),
            "delta_mean_geneval": d_ge_mean,
            "delta_bon_geneval": d_ge_bon,
            "max_abs_delta_mean_ir": float(np.max(np.abs(d_mean_ir))) if d_mean_ir else 0.0,
            "max_abs_delta_bon_ir": float(np.max(np.abs(d_bon_ir))) if d_bon_ir else 0.0,
        }

    total_labeled = len(groups["flipped"]) + len(groups["unchanged"])
    out = {
        "total_labeled": total_labeled,
        "flip_prompt_rate": (len(groups["flipped"]) / total_labeled) if total_labeled > 0 else float("nan"),
        "flipped": _agg(groups["flipped"]),
        "unchanged": _agg(groups["unchanged"]),
    }
    return out


def anchor_switch_stats(per_prompt: Dict[int, Dict[str, Any]]) -> Dict[str, Optional[float]]:
    rates = []
    for rec in per_prompt.values():
        diag = rec.get("bong_diagnostics") or {}
        sr = diag.get("switch_rate")
        if sr is not None and np.isfinite(sr):
            rates.append(float(sr))
    if not rates:
        return {"n": 0, "mean": None, "median": None, "std": None}
    arr = np.asarray(rates, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
    }


def select_pilot_choice(
    pilot_metrics: Dict[str, Dict[str, Any]],
    baseline_name: str,
) -> Dict[str, Any]:
    """Select locked `(sigma_star, noise_mode_star)` using the pre-registered Gate B1 rule.

    Each value in `pilot_metrics` should contain:
        sigma (float), noise_mode (str), num_particles (int),
        mean_ir (float), bon_ir (float, optional),
        mean_geneval (float, optional), mean_clip (float, optional),
        clip_distance (float, optional).
    """
    if baseline_name not in pilot_metrics:
        raise KeyError(f"Baseline '{baseline_name}' missing from pilot_metrics.")
    base = pilot_metrics[baseline_name]
    base_n = int(base.get("num_particles", 4))
    base_ir = float(base["mean_ir"])
    base_ge = base.get("mean_geneval")
    base_clip = base.get("mean_clip")
    base_div = base.get("clip_distance")

    iid_candidates = []
    for name, m in pilot_metrics.items():
        if name == baseline_name:
            continue
        if int(m.get("num_particles", base_n)) != base_n:
            continue
        if float(m.get("sigma", 0.0)) <= 0.0:
            continue
        if m.get("noise_mode", "independent_iid") != "independent_iid":
            continue
        # Guardrail 1: Diversity drop <= 5% (or <= 0.015 absolute CLIP distance drop).
        div_ok = True
        cand_div = m.get("clip_distance")
        if base_div is not None and cand_div is not None and float(base_div) > 0.0:
            rel_drop = (float(base_div) - float(cand_div)) / float(base_div)
            abs_drop = float(base_div) - float(cand_div)
            div_ok = (rel_drop <= 0.05) or (abs_drop <= 0.015)
        # Guardrail 2: Held-out CLIP drop <= 0.002.
        clip_ok = True
        cand_clip = m.get("mean_clip")
        if base_clip is not None and cand_clip is not None:
            clip_ok = (float(base_clip) - float(cand_clip)) <= 0.002
        entry = dict(m)
        entry["run_name"] = name
        entry["div_ok"] = div_ok
        entry["clip_ok"] = clip_ok
        entry["guardrails_ok"] = bool(div_ok and clip_ok)
        iid_candidates.append(entry)

    if not iid_candidates:
        raise ValueError("No IID RS-BoNG candidates found in pilot_metrics.")

    eligible = [c for c in iid_candidates if c["guardrails_ok"]]
    pool = eligible if eligible else iid_candidates
    max_ir = max(float(c["mean_ir"]) for c in pool)
    near_top = [c for c in pool if (max_ir - float(c["mean_ir"])) < 0.010]

    def _tie_key(c: Dict[str, Any]) -> Tuple[float, float, float]:
        ge = float(c["mean_geneval"]) if c.get("mean_geneval") is not None else -1e9
        bon = float(c["bon_ir"]) if c.get("bon_ir") is not None else -1e9
        return (ge, bon, float(c["mean_ir"]))

    best_iid = max(near_top, key=_tie_key)
    sigma_star = float(best_iid["sigma"])
    chosen = best_iid
    noise_mode_star = "independent_iid"
    crn_reason = "No coupled_crn candidate at sigma_star; keeping independent_iid."

    crn_matches = [
        dict(m, run_name=name)
        for name, m in pilot_metrics.items()
        if int(m.get("num_particles", base_n)) == base_n
        and m.get("noise_mode") == "coupled_crn"
        and abs(float(m.get("sigma", -1.0)) - sigma_star) < 1e-6
    ]
    if crn_matches:
        crn = max(crn_matches, key=lambda c: float(c["mean_ir"]))
        d_ir = float(crn["mean_ir"]) - float(best_iid["mean_ir"])
        ge_ok = True
        if crn.get("mean_geneval") is not None and best_iid.get("mean_geneval") is not None:
            ge_ok = (float(crn["mean_geneval"]) - float(best_iid["mean_geneval"])) >= -0.002
        if d_ir >= 0.015 and ge_ok:
            chosen = crn
            noise_mode_star = "coupled_crn"
            crn_reason = f"coupled_crn beats independent_iid by {d_ir:+.4f} mean_ir without GenEval drop."
        else:
            crn_reason = f"coupled_crn delta={d_ir:+.4f} mean_ir (ge_ok={ge_ok}); keeping independent_iid."

    delta_n4_ir = float(chosen["mean_ir"]) - base_ir
    delta_n4_ge = (
        (float(chosen["mean_geneval"]) - float(base_ge))
        if (chosen.get("mean_geneval") is not None and base_ge is not None)
        else None
    )

    # Check optional N=8 probe runs.
    n8_base = [m for m in pilot_metrics.values() if int(m.get("num_particles", 0)) == 8 and float(m.get("sigma", 0.0)) == 0.0]
    n8_rs = [
        m for m in pilot_metrics.values()
        if int(m.get("num_particles", 0)) == 8 and abs(float(m.get("sigma", -1.0)) - sigma_star) < 1e-6
    ]
    delta_n8_ir: Optional[float] = None
    if n8_base and n8_rs:
        delta_n8_ir = float(max(n8_rs, key=lambda x: float(x["mean_ir"]))["mean_ir"]) - float(n8_base[0]["mean_ir"])

    ge_pass = (delta_n4_ge is None) or (delta_n4_ge >= 0.0)
    if chosen.get("guardrails_ok", True) and delta_n4_ir >= 0.020 and ge_pass:
        scenario = "A"
    elif (delta_n8_ir is not None and delta_n8_ir >= 0.025) or (0.005 <= delta_n4_ir < 0.020):
        scenario = "B"
    else:
        scenario = "C"

    return {
        "baseline_name": baseline_name,
        "selected_run": chosen["run_name"],
        "sigma_star": sigma_star,
        "noise_mode_star": noise_mode_star,
        "crn_decision": crn_reason,
        "guardrails_ok": bool(chosen.get("guardrails_ok", True)),
        "delta_n4_mean_ir": delta_n4_ir,
        "delta_n4_mean_geneval": delta_n4_ge,
        "delta_n8_mean_ir": delta_n8_ir,
        "gate_b1_scenario": scenario,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }


def _fmt(v: Optional[float], nd: int = 3, sign: bool = False) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> List[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return lines


def load_run_info(run_dir: str) -> Dict[str, Any]:
    """Load `args.json`, per-prompt `results.json`, and `final_metrics.json` for one run."""
    args_path = os.path.join(run_dir, "args.json")
    args_info = json.load(open(args_path, encoding="utf-8")) if os.path.exists(args_path) else {}
    args_stamp = str(round(os.path.getmtime(args_path))) if os.path.exists(args_path) else None

    per_prompt: Dict[int, Dict[str, Any]] = {}
    for rf in sorted(glob.glob(os.path.join(run_dir, "[0-9]*", "results.json"))):
        p_name = os.path.basename(os.path.dirname(rf))
        if not p_name.isdigit():
            continue
        try:
            with open(rf, encoding="utf-8") as f:
                per_prompt[int(p_name)] = json.load(f)
        except (OSError, ValueError):
            continue

    fm_path = os.path.join(run_dir, "final_metrics.json")
    final_metrics = json.load(open(fm_path, encoding="utf-8")) if os.path.exists(fm_path) else {}
    return {
        "run_name": os.path.basename(os.path.normpath(run_dir)),
        "run_dir": run_dir,
        "args": args_info,
        "stamp": args_stamp,
        "per_prompt": per_prompt,
        "final_metrics": final_metrics,
    }


def _metric_mean(per_prompt: Dict[int, Dict[str, Any]], metric: str, stat: str, ids: Sequence[int]) -> Optional[float]:
    vals = [
        float(per_prompt[i][metric][stat])
        for i in ids
        if i in per_prompt and metric in per_prompt[i] and stat in per_prompt[i][metric]
    ]
    return float(np.mean(vals)) if vals else None


def build_markdown_report(
    *,
    root: str,
    runs: Dict[str, Dict[str, Any]],
    geneval_caches: Dict[str, Dict[str, Any]],
    diversity_caches: Dict[str, Dict[str, Any]],
    meta_by_idx: Dict[int, Dict[str, Any]],
    pilot_choice: Optional[Dict[str, Any]] = None,
) -> str:
    """Build a Vietnamese Markdown report summarizing all discovered BoNG / RS-BoNG runs."""
    dev_ids = load_dev_indices()
    lines: List[str] = [
        "# Báo cáo thí nghiệm BoNG vs RS-BoNG",
        "",
        f"> Tự động tạo bởi `eval_bong.py` lúc **{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}** · Root: `{root}`",
        "> Mọi số trong báo cáo này là số **THẬT** đọc từ `results.json` và cache chấm điểm.",
        "",
        "## 1. Tổng quan các run đã có",
        "",
    ]

    # Reference row for sanity check
    lines += [
        "Mốc đối chiếu `THẬT` từ bài **BoNG** (NeurIPS 2026, SD 1.5 DDPM-100, `N = 4`, 553 GenEval prompts):",
        "Mean IR **`0.506`**, Mean CLIP **`0.280`**, Mean GenEval **`0.511`**, Diversity **`0.224`**, "
        "BoN IR **`0.894`**, BoN CLIP **`0.286`**, BoN GenEval **`0.555`**, Switch rate **`0.2656`**, "
        "Time **`8.06 s`** (A100), VRAM **`8.90 GiB`**.",
        "",
    ]

    overview_rows = []
    for name in sorted(runs.keys()):
        info = runs[name]
        args = info["args"]
        per = info["per_prompt"]
        ids = sorted(per.keys())
        n_p = len(ids)
        ge_blob = geneval_caches.get(name, {})
        ge_mean_map = {int(k): float(np.mean(v)) for k, v in ge_blob.get("per_prompt_images", {}).items()}
        ge_bon_map = {int(k): float(v[0]) for k, v in ge_blob.get("per_prompt_images", {}).items() if v}
        div_blob = diversity_caches.get(name, {}).get("per_prompt", {})
        div_clip = [float(v["clip_distance"]) for v in div_blob.values() if v.get("clip_distance") is not None]
        div_vendi = [float(v["vendi"]) for v in div_blob.values() if v.get("vendi") is not None]
        sw = anchor_switch_stats(per)
        times = [float(per[i].get("time_taken", np.nan)) for i in ids if per[i].get("time_taken") is not None]
        mems = [float(per[i].get("peak_mem_gib", np.nan)) for i in ids if per[i].get("peak_mem_gib") is not None]
        is_rs = bool(args.get("use_bong_smoothing", False) and float(args.get("bong_sigma", 0.0)) > 0.0)
        mode = f"RS(σ={args.get('bong_sigma')},M={args.get('bong_num_mc_samples')})" if is_rs else (
            "BoNG" if args.get("use_bong", True) else "Vanilla"
        )
        overview_rows.append([
            f"`{name}`",
            f"{mode} · N={args.get('num_particles', '?')} · s={args.get('seed', '?')}",
            n_p,
            _fmt(_metric_mean(per, "ImageReward", "mean", ids)),
            _fmt(_metric_mean(per, "ImageReward", "max", ids)),
            _fmt(geneval_overall(ge_mean_map, meta_by_idx, ids) if ge_mean_map else None),
            _fmt(geneval_overall(ge_bon_map, meta_by_idx, ids) if ge_bon_map else None),
            _fmt(_metric_mean(per, "Clip-Score", "mean", ids)),
            _fmt(_metric_mean(per, "HumanPreference", "mean", ids)),
            _fmt(float(np.mean(div_clip)) if div_clip else None),
            _fmt(float(np.mean(div_vendi)) if div_vendi else None),
            _fmt(sw["mean"]),
            _fmt(float(np.nanmean(times)) if times else None, 2),
            _fmt(float(np.nanmax(mems)) if mems else None, 2),
        ])

    if overview_rows:
        lines += _md_table(
            ["Run", "Chế độ", "Prompts", "Mean IR", "BoN IR", "Mean GE", "BoN GE", "CLIP", "HPS",
             "CLIP dist", "Vendi", "Switch", "Time (s)", "VRAM (GiB)"],
            overview_rows,
        )
    else:
        lines.append("*Chưa tìm thấy thư mục run nào trong `runs/`.*")
    lines.append("")

    if pilot_choice is not None:
        lines += [
            "## 2. Kết quả chọn tham số Pilot (Gate B1)",
            "",
            f"- **Baseline:** `{pilot_choice['baseline_name']}`",
            f"- **Run được chọn:** `{pilot_choice['selected_run']}`",
            f"- **σ\\*:** `{pilot_choice['sigma_star']}` · **noise_mode\\*:** `{pilot_choice['noise_mode_star']}`",
            f"- **Quyết định CRN vs IID:** {pilot_choice['crn_decision']}",
            f"- **Δ Mean IR (N=4):** `{_fmt(pilot_choice['delta_n4_mean_ir'], 4, sign=True)}` · "
            f"**Δ Mean GenEval (N=4):** `{_fmt(pilot_choice.get('delta_n4_mean_geneval'), 4, sign=True)}` · "
            f"**Δ Mean IR (N=8):** `{_fmt(pilot_choice.get('delta_n8_mean_ir'), 4, sign=True)}`",
            f"- **Guardrails (Diversity & CLIP):** `{'ĐẠT' if pilot_choice.get('guardrails_ok') else 'KHÔNG ĐẠT'}`",
            f"- **Kịch bản Gate B1:** **`{pilot_choice['gate_b1_scenario']}`**",
            "",
        ]

    # Automatic paired comparisons: match RS-BoNG runs against BoNG runs with same (model, steps, eta, N, window, scale, seed).
    def _pair_key(info: Dict[str, Any]) -> Tuple[Any, ...]:
        a = info["args"]
        return (
            a.get("model_name"),
            a.get("num_inference_steps"),
            a.get("eta"),
            a.get("num_particles"),
            a.get("bong_t_start"),
            a.get("bong_t_end"),
            a.get("bong_scale"),
            a.get("seed"),
        )

    base_by_key: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    rs_runs: List[Dict[str, Any]] = []
    for info in runs.values():
        a = info["args"]
        if not a.get("use_bong", True):
            continue
        if a.get("use_bong_smoothing", False) and float(a.get("bong_sigma", 0.0)) > 0.0:
            rs_runs.append(info)
        else:
            key = _pair_key(info)
            prev = base_by_key.get(key)
            if prev is None or len(info["per_prompt"]) > len(prev["per_prompt"]):
                base_by_key[key] = info

    pair_rows = []
    flip_sections = []
    heldout_rows = []
    for rs_info in sorted(rs_runs, key=lambda x: x["run_name"]):
        key = _pair_key(rs_info)
        if key not in base_by_key:
            continue
        b_info = base_by_key[key]
        b_name, r_name = b_info["run_name"], rs_info["run_name"]
        common = sorted(set(b_info["per_prompt"].keys()) & set(rs_info["per_prompt"].keys()))
        if not common:
            continue

        ir_mean_ci = paired_bootstrap_ci(
            [b_info["per_prompt"][i]["ImageReward"]["mean"] for i in common],
            [rs_info["per_prompt"][i]["ImageReward"]["mean"] for i in common],
        )
        ir_bon_ci = paired_bootstrap_ci(
            [b_info["per_prompt"][i]["ImageReward"]["max"] for i in common],
            [rs_info["per_prompt"][i]["ImageReward"]["max"] for i in common],
        )
        star_m = "*" if ir_mean_ci["significant"] else ""
        star_b = "*" if ir_bon_ci["significant"] else ""

        b_ge = {int(k): float(np.mean(v)) for k, v in geneval_caches.get(b_name, {}).get("per_prompt_images", {}).items()}
        r_ge = {int(k): float(np.mean(v)) for k, v in geneval_caches.get(r_name, {}).get("per_prompt_images", {}).items()}
        b_ge_bon = {int(k): float(v[0]) for k, v in geneval_caches.get(b_name, {}).get("per_prompt_images", {}).items() if v}
        r_ge_bon = {int(k): float(v[0]) for k, v in geneval_caches.get(r_name, {}).get("per_prompt_images", {}).items() if v}
        ge_diff = None
        if b_ge and r_ge:
            ge_diff = geneval_overall(r_ge, meta_by_idx, common) - geneval_overall(b_ge, meta_by_idx, common)

        pair_rows.append([
            f"`{r_name}` vs `{b_name}`",
            len(common),
            f"{_fmt(ir_mean_ci['mean_diff'], 4, True)} [{_fmt(ir_mean_ci['ci_lo'], 4, True)}, {_fmt(ir_mean_ci['ci_hi'], 4, True)}]{star_m}",
            f"{_fmt(ir_bon_ci['mean_diff'], 4, True)} [{_fmt(ir_bon_ci['ci_lo'], 4, True)}, {_fmt(ir_bon_ci['ci_hi'], 4, True)}]{star_b}",
            _fmt(ge_diff, 4, True),
            f"{ir_mean_ci['wins']}/{ir_mean_ci['ties']}/{ir_mean_ci['losses']}",
        ])

        if len(common) >= 400:
            heldout_ids, full_ids = split_heldout_and_full(common, dev_ids=dev_ids)
            if heldout_ids:
                ho_ir = paired_bootstrap_ci(
                    [b_info["per_prompt"][i]["ImageReward"]["mean"] for i in heldout_ids],
                    [rs_info["per_prompt"][i]["ImageReward"]["mean"] for i in heldout_ids],
                )
                ho_ge = (
                    geneval_overall(r_ge, meta_by_idx, heldout_ids) - geneval_overall(b_ge, meta_by_idx, heldout_ids)
                    if (b_ge and r_ge) else None
                )
                heldout_rows.append([
                    f"`{r_name}`",
                    f"{len(heldout_ids)} / {len(full_ids)}",
                    f"{_fmt(ho_ir['mean_diff'], 4, True)} [{_fmt(ho_ir['ci_lo'], 4, True)}, {_fmt(ho_ir['ci_hi'], 4, True)}]"
                    f"{'*' if ho_ir['significant'] else ''}",
                    _fmt(ho_ge, 4, True),
                    _fmt(ir_mean_ci["mean_diff"], 4, True),
                    _fmt(ge_diff, 4, True),
                ])

        gbf = compute_gain_by_flip(
            b_info["per_prompt"],
            rs_info["per_prompt"],
            base_geneval_mean=b_ge or None,
            rs_geneval_mean=r_ge or None,
            base_geneval_bon=b_ge_bon or None,
            rs_geneval_bon=r_ge_bon or None,
            ids=common,
        )
        if gbf["total_labeled"] > 0:
            flip_sections += [
                f"### `{r_name}` vs `{b_name}` (flip rate: `{gbf['flip_prompt_rate']*100:.1f}%`, {gbf['total_labeled']} prompts)",
                "",
            ]
            flip_sections += _md_table(
                ["Nhóm", "n", "Δ Mean IR", "Δ BoN IR", "Δ Mean GE", "Δ BoN GE", "max |Δ Mean IR|"],
                [
                    [
                        "Có đổi anchor",
                        gbf["flipped"]["n"],
                        _fmt(gbf["flipped"]["delta_mean_ir"], 4, True),
                        _fmt(gbf["flipped"]["delta_bon_ir"], 4, True),
                        _fmt(gbf["flipped"]["delta_mean_geneval"], 4, True),
                        _fmt(gbf["flipped"]["delta_bon_geneval"], 4, True),
                        _fmt(gbf["flipped"]["max_abs_delta_mean_ir"], 4),
                    ],
                    [
                        "Không đổi anchor",
                        gbf["unchanged"]["n"],
                        _fmt(gbf["unchanged"]["delta_mean_ir"], 4, True),
                        _fmt(gbf["unchanged"]["delta_bon_ir"], 4, True),
                        _fmt(gbf["unchanged"]["delta_mean_geneval"], 4, True),
                        _fmt(gbf["unchanged"]["delta_bon_geneval"], 4, True),
                        _fmt(gbf["unchanged"]["max_abs_delta_mean_ir"], 4),
                    ],
                ],
            )
            flip_sections.append("")

    if pair_rows:
        lines += ["## 3. So sánh ghép cặp (RS-BoNG − BoNG, paired bootstrap 95% CI)", ""]
        lines += _md_table(
            ["Cặp run", "n", "Δ Mean IR [95% CI]", "Δ BoN IR [95% CI]", "Δ Mean GE", "W/T/L (Mean IR)"],
            pair_rows,
        )
        lines.append("")

    if heldout_rows:
        lines += ["## 4. Tách tập 453 held-out vs 553 full prompts", ""]
        lines += _md_table(
            ["Run RS-BoNG", "Held-out / Full", "Δ Mean IR held-out [95% CI]", "Δ Mean GE held-out",
             "Δ Mean IR full", "Δ Mean GE full"],
            heldout_rows,
        )
        lines.append("")

    if flip_sections:
        lines += ["## 5. Phân tích Gain-by-Flip (kiểm chứng RNG isolation & cơ chế)", ""]
        lines += flip_sections

    return "\n".join(lines).rstrip() + "\n"


# -----------------------------------------------------------------------------
# Lazy GPU scorers: GenEval (HF Mask2Former Swin-S + OpenCLIP) and Diversity
# -----------------------------------------------------------------------------

def _score_geneval_for_run(
    run_info: Dict[str, Any],
    cache_dir: str,
    meta_by_idx: Dict[int, Dict[str, Any]],
    *,
    overwrite: bool = False,
    scorer_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Score per-image GenEval `[0/1]` using HF Mask2Former Swin-S + OpenCLIP ViT-L-14."""
    import torch
    from PIL import Image
    from tqdm import tqdm
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{run_info['run_name']}.json")
    stamp = run_info["stamp"]
    cached: Dict[str, List[float]] = {}
    if os.path.exists(cache_path) and not overwrite:
        blob = json.load(open(cache_path, encoding="utf-8"))
        assert blob.get("backend") == "open_clip", f"Unexpected GenEval cache backend: {blob.get('backend')}"
        if blob.get("stamp") == stamp:
            cached = blob.get("per_prompt_images", {})

    run_dir = run_info["run_dir"]
    prompt_ids = sorted(run_info["per_prompt"].keys())
    todo = [i for i in prompt_ids if str(i) not in cached and glob.glob(os.path.join(run_dir, f"{i:05d}", "samples", "*.png"))]
    if not todo:
        return {"backend": "open_clip", "stamp": stamp, "per_prompt_images": cached}

    if scorer_state is None:
        scorer_state = {}
    if "detector" not in scorer_state:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        mask2former_id = "facebook/mask2former-swin-small-coco-instance"
        image_processor = AutoImageProcessor.from_pretrained(mask2former_id)
        image_processor.size = {"shortest_edge": 800, "longest_edge": 1333}
        detector = Mask2FormerForUniversalSegmentation.from_pretrained(mask2former_id).to(device).eval()

        import open_clip

        clip_model, _, clip_transform = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="openai", device=device
        )
        clip_tokenizer = open_clip.get_tokenizer("ViT-L-14")
        clip_model.eval()
        scorer_state.update(
            {
                "device": device,
                "image_processor": image_processor,
                "detector": detector,
                "id2label": detector.config.id2label,
                "clip_model": clip_model,
                "clip_transform": clip_transform,
                "clip_tokenizer": clip_tokenizer,
                "color_classifiers": {},
            }
        )

    device = scorer_state["device"]
    image_processor = scorer_state["image_processor"]
    detector = scorer_state["detector"]
    id2label = scorer_state["id2label"]
    clip_model = scorer_state["clip_model"]
    clip_transform = scorer_state["clip_transform"]
    clip_tokenizer = scorer_state["clip_tokenizer"]
    color_classifiers = scorer_state["color_classifiers"]

    def _get_color_clf(classname: str):
        if classname not in color_classifiers:
            c_name = classname if classname else "object"
            templates = [
                "a photo of a {c} " + c_name,
                "a photo of a {c}-colored " + c_name,
                "a photo of a {c} object",
            ]
            with torch.inference_mode():
                ws = []
                for c in COLORS:
                    tokens = clip_tokenizer([t.format(c=c) for t in templates]).to(device)
                    emb = clip_model.encode_text(tokens)
                    emb = emb / emb.norm(dim=-1, keepdim=True)
                    cls_emb = emb.mean(dim=0)
                    cls_emb = cls_emb / cls_emb.norm(dim=-1, keepdim=True)
                    ws.append(cls_emb)
                color_classifiers[classname] = torch.stack(ws, dim=1)
        return color_classifiers[classname]

    def _classify_color(image, objects, classname: str) -> List[str]:
        if not objects:
            return []
        clf = _get_color_clf(classname)
        blank = Image.new("RGB", image.size, color="#999")
        crops = []
        for obj in objects:
            box, mask = obj[0], obj[1] if len(obj) > 1 else None
            x1, y1 = int(max(0, box[0])), int(max(0, box[1]))
            x2, y2 = int(min(image.width, box[2])), int(min(image.height, box[3]))
            if x2 - x1 <= 12 or y2 - y1 <= 12:
                crops.append(clip_transform(Image.new("RGB", (224, 224), color="#999")))
                continue
            comp = Image.composite(image, blank, Image.fromarray((mask > 0).astype(np.uint8) * 255)) if mask is not None else image
            crops.append(clip_transform(comp.crop((x1, y1, x2, y2))))
        batch = torch.stack(crops).to(device)
        with torch.inference_mode():
            feats = clip_model.encode_image(batch)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            logits = 100.0 * (feats @ clf)
            preds = logits.argmax(dim=-1).cpu().tolist()
        return [COLORS[p] for p in preds]

    def _rel_pos(obj_a, obj_b):
        box_a = obj_a[0] if isinstance(obj_a, (tuple, list)) else obj_a
        box_b = obj_b[0] if isinstance(obj_b, (tuple, list)) else obj_b
        boxes = np.array([box_a[:4], box_b[:4]])[:, :4].reshape(2, 2, 2)
        center_a, center_b = boxes.mean(axis=-2)
        dim_a, dim_b = np.abs(np.diff(boxes, axis=-2))[..., 0, :]
        offset = center_a - center_b
        revised = np.maximum(np.abs(offset) - 0.1 * (dim_a + dim_b), 0) * np.sign(offset)
        if np.all(np.abs(revised) < 1e-3):
            return set()
        norm_off = np.linalg.norm(offset)
        if norm_off <= 1e-5:
            return set()
        dx, dy = revised / norm_off
        rels = set()
        if dx < -0.5:
            rels.add("left of")
        if dx > 0.5:
            rels.add("right of")
        if dy < -0.5:
            rels.add("above")
        if dy > 0.5:
            rels.add("below")
        return rels

    def _eval_image(image, objects, meta) -> float:
        correct = True
        matched_groups = []
        for req in meta.get("include", []):
            classname = req["class"].lower()
            matched = True
            found = objects.get(classname, [])[: req["count"]]
            if len(found) < req["count"]:
                correct = matched = False
            else:
                if "color" in req:
                    cols = _classify_color(image, found, classname)
                    if cols.count(req["color"].lower()) < req["count"]:
                        correct = matched = False
                if "position" in req and matched:
                    exp_rel, tgt = req["position"]
                    if tgt >= len(matched_groups) or matched_groups[tgt] is None:
                        correct = matched = False
                    else:
                        for oa in found:
                            for ob in matched_groups[tgt]:
                                if exp_rel not in _rel_pos(oa, ob):
                                    correct = matched = False
                                    break
                            if not matched:
                                break
            matched_groups.append(found if matched else None)
        for req in meta.get("exclude", []):
            if len(objects.get(req["class"].lower(), [])) >= req["count"]:
                correct = False
        return 1.0 if correct else 0.0

    for n, i in enumerate(tqdm(todo, desc=f"GenEval {run_info['run_name'][:32]}")):
        meta = meta_by_idx[i]
        tag = meta.get("tag", "single_object")
        conf_thr = 0.9 if tag == "counting" else 0.3
        img_paths = sorted(glob.glob(os.path.join(run_dir, f"{i:05d}", "samples", "*.png")))
        images = [Image.open(p).convert("RGB") for p in img_paths]
        image_processor.size = {"shortest_edge": 800, "longest_edge": 1333}
        inputs = image_processor(images=images, return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = detector(**inputs)
        results = image_processor.post_process_instance_segmentation(
            outputs, target_sizes=[im.size[::-1] for im in images], threshold=conf_thr
        )
        scores = []
        for im, res in zip(images, results):
            seg_map = res["segmentation"].detach().cpu().numpy()
            seg_info = sorted(res["segments_info"], key=lambda s: s.get("score", 0.0), reverse=True)
            detected: Dict[str, List[Any]] = {}
            for seg in seg_info:
                lbl_id = seg["label_id"]
                c_name = (
                    COCO_CLASSES_80[lbl_id].lower()
                    if (0 <= lbl_id < len(COCO_CLASSES_80))
                    else id2label.get(lbl_id, "unknown").lower()
                )
                mask = seg_map == seg["id"]
                ys, xs = np.where(mask)
                if len(xs) > 0 and len(ys) > 0:
                    box = [float(np.min(xs)), float(np.min(ys)), float(np.max(xs)), float(np.max(ys)),
                           seg.get("score", 1.0)]
                    if len(detected.setdefault(c_name, [])) < 16:
                        detected[c_name].append((box, mask))
            scores.append(_eval_image(im, detected, meta))
        cached[str(i)] = scores
        if n % 50 == 49:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump({"backend": "open_clip", "stamp": stamp, "per_prompt_images": cached}, f)

    blob_out = {"backend": "open_clip", "stamp": stamp, "per_prompt_images": cached}
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(blob_out, f)
    return blob_out


def _score_diversity_for_run(
    run_info: Dict[str, Any],
    cache_dir: str,
    *,
    overwrite: bool = False,
    div_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute Vendi, pairwise CLIP cosine distance, and pairwise LPIPS (AlexNet)."""
    import lpips
    import torch
    import torchvision.transforms as T
    from PIL import Image
    from tqdm import tqdm
    from transformers import CLIPModel, CLIPProcessor

    from compute_diversity_metrics import (
        compute_pairwise_clip_distance,
        compute_pairwise_lpips_batch,
        compute_vendi_score,
    )

    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{run_info['run_name']}.json")
    stamp = run_info["stamp"]
    cached: Dict[str, Dict[str, float]] = {}
    if os.path.exists(cache_path) and not overwrite:
        blob = json.load(open(cache_path, encoding="utf-8"))
        if blob.get("stamp") == stamp:
            cached = blob.get("per_prompt", {})

    run_dir = run_info["run_dir"]
    prompt_ids = sorted(run_info["per_prompt"].keys())
    todo = [
        i for i in prompt_ids
        if str(i) not in cached and len(glob.glob(os.path.join(run_dir, f"{i:05d}", "samples", "*.png"))) >= 2
    ]
    if not todo:
        return {"stamp": stamp, "per_prompt": cached}

    if div_state is None:
        div_state = {}
    if "clip_model" not in div_state:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        clip_id = "openai/clip-vit-base-patch32"
        div_state["device"] = device
        div_state["clip_model"] = CLIPModel.from_pretrained(clip_id).to(device).eval()
        div_state["clip_processor"] = CLIPProcessor.from_pretrained(clip_id)
        div_state["lpips_fn"] = lpips.LPIPS(net="alex").to(device).eval()
        div_state["lpips_tf"] = T.Compose([
            T.Resize((256, 256)),
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

    device = div_state["device"]
    clip_model = div_state["clip_model"]
    clip_processor = div_state["clip_processor"]
    lpips_fn = div_state["lpips_fn"]
    lpips_tf = div_state["lpips_tf"]

    for n, i in enumerate(tqdm(todo, desc=f"Diversity {run_info['run_name'][:30]}")):
        img_paths = sorted(glob.glob(os.path.join(run_dir, f"{i:05d}", "samples", "*.png")))
        pils = [Image.open(p).convert("RGB") for p in img_paths]
        if len(pils) < 2:
            continue
        with torch.inference_mode():
            c_in = clip_processor(images=pils, return_tensors="pt").to(device)
            feats = clip_model.get_image_features(**c_in)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            emb = feats.cpu().numpy()
            l_t = torch.stack([lpips_tf(im) for im in pils], dim=0).to(device)
            l_dist = compute_pairwise_lpips_batch(l_t, lpips_fn)
        cached[str(i)] = {
            "vendi": compute_vendi_score(emb),
            "clip_distance": compute_pairwise_clip_distance(emb),
            "lpips": l_dist,
        }
        if n % 50 == 49:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump({"stamp": stamp, "per_prompt": cached}, f)

    blob_out = {"stamp": stamp, "per_prompt": cached}
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(blob_out, f)
    return blob_out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate and summarize BoNG vs RS-BoNG runs.")
    p.add_argument("--root", type=str, required=True, help="Experiment root containing runs/ subfolder.")
    p.add_argument("--prompt_path", type=str, default=str(REPO_ROOT / "prompt_files" / "geneval_metadata.jsonl"))
    p.add_argument("--runs", type=str, default="", help="Optional comma-separated run names to include.")
    p.add_argument("--score_geneval", action="store_true", default=False)
    p.add_argument("--score_diversity", action="store_true", default=False)
    p.add_argument("--overwrite_cache", action="store_true", default=False)
    p.add_argument("--select_pilot", action="store_true", default=False)
    p.add_argument("--pilot_baseline", type=str, default="", help="Run name of the B0 BoNG baseline.")
    p.add_argument("--out", type=str, default="", help="Report path (default: <root>/BAO_CAO_BONG.md).")
    return p


def main(args) -> None:
    runs_root = os.path.join(args.root, "runs")
    if not os.path.isdir(runs_root):
        raise FileNotFoundError(f"runs directory not found: {runs_root}")

    allow = {x.strip() for x in args.runs.split(",") if x.strip()} if args.runs else None
    runs: Dict[str, Dict[str, Any]] = {}
    for entry in sorted(os.listdir(runs_root)):
        full = os.path.join(runs_root, entry)
        if not os.path.isdir(full):
            continue
        if allow is not None and entry not in allow:
            continue
        info = load_run_info(full)
        if info["per_prompt"]:
            runs[entry] = info

    meta_by_idx = load_geneval_metadata_map(args.prompt_path)
    ge_dir = os.path.join(args.root, "geneval_cache")
    div_dir = os.path.join(args.root, "diversity_cache")
    geneval_caches: Dict[str, Dict[str, Any]] = {}
    diversity_caches: Dict[str, Dict[str, Any]] = {}

    ge_state: Dict[str, Any] = {}
    div_state: Dict[str, Any] = {}
    for name, info in sorted(runs.items()):
        if args.score_geneval:
            geneval_caches[name] = _score_geneval_for_run(
                info, ge_dir, meta_by_idx, overwrite=args.overwrite_cache, scorer_state=ge_state
            )
        else:
            cp = os.path.join(ge_dir, f"{name}.json")
            if os.path.exists(cp):
                geneval_caches[name] = json.load(open(cp, encoding="utf-8"))

        if args.score_diversity:
            diversity_caches[name] = _score_diversity_for_run(
                info, div_dir, overwrite=args.overwrite_cache, div_state=div_state
            )
        else:
            cp = os.path.join(div_dir, f"{name}.json")
            if os.path.exists(cp):
                diversity_caches[name] = json.load(open(cp, encoding="utf-8"))

    pilot_choice: Optional[Dict[str, Any]] = None
    pilot_path = os.path.join(args.root, "pilot_choice.json")
    if args.select_pilot:
        if not args.pilot_baseline or args.pilot_baseline not in runs:
            raise ValueError(f"--pilot_baseline must be one of {sorted(runs.keys())}")
        pm = {}
        for name, info in runs.items():
            a = info["args"]
            ids = sorted(info["per_prompt"].keys())
            ge_imgs = geneval_caches.get(name, {}).get("per_prompt_images", {})
            ge_m = {int(k): float(np.mean(v)) for k, v in ge_imgs.items()}
            d_m = diversity_caches.get(name, {}).get("per_prompt", {})
            d_vals = [float(v["clip_distance"]) for v in d_m.values() if v.get("clip_distance") is not None]
            is_rs = bool(a.get("use_bong_smoothing", False) and float(a.get("bong_sigma", 0.0)) > 0.0)
            pm[name] = {
                "sigma": float(a.get("bong_sigma", 0.0)) if is_rs else 0.0,
                "noise_mode": a.get("bong_noise_mode", "independent_iid"),
                "num_particles": int(a.get("num_particles", 4)),
                "mean_ir": _metric_mean(info["per_prompt"], "ImageReward", "mean", ids),
                "bon_ir": _metric_mean(info["per_prompt"], "ImageReward", "max", ids),
                "mean_geneval": geneval_overall(ge_m, meta_by_idx, ids) if ge_m else None,
                "mean_clip": _metric_mean(info["per_prompt"], "Clip-Score", "mean", ids),
                "clip_distance": float(np.mean(d_vals)) if d_vals else None,
            }
        pilot_choice = select_pilot_choice(pm, args.pilot_baseline)
        with open(pilot_path, "w", encoding="utf-8") as f:
            json.dump(pilot_choice, f, indent=2)
        print(f"Wrote pilot choice to: {pilot_path}")
    elif os.path.exists(pilot_path):
        pilot_choice = json.load(open(pilot_path, encoding="utf-8"))

    report_md = build_markdown_report(
        root=args.root,
        runs=runs,
        geneval_caches=geneval_caches,
        diversity_caches=diversity_caches,
        meta_by_idx=meta_by_idx,
        pilot_choice=pilot_choice,
    )
    out_path = non_overwriting_path(args.out or os.path.join(args.root, "BAO_CAO_BONG.md"))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report_md)
    print(f"Wrote report to: {out_path}")


if __name__ == "__main__":
    main(build_parser().parse_args())
