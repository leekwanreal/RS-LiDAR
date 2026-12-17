"""Readable Markdown report (Vietnamese) of the RL or SR extension experiments, built from whatever files exist.

--exp rl --root <.../R_rl_planning>        -> <root>/BAO_CAO_RL.md
--exp sr --root <.../S_super_resolution>   -> <root>/BAO_CAO_SR.md
An existing report is never overwritten: if the file exists, the new report goes to <name>_<date_time>.md.

Reads only result files written by the other experiments.* scripts (R0_smoke.json, pilot_choice_*.json,
bank_summary.json, *.summary.json, summary_<task>.json; S0 summaries, S0_checks.json, S1_noise_response.json,
sr_analysis.json, sr_pilot_choice.json), explains every table in plain words and evaluates the pilot gates.
Standard library only, so it runs in any environment (D4RL env, SeeSR env or Colab's default Python).
"""
import argparse
import glob
import json
import os
import time


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--exp", required=True, choices=["rl", "sr"])
    p.add_argument("--root", required=True, help="R_rl_planning or S_super_resolution folder")
    p.add_argument("--out", default="", help="output .md (default: <root>/BAO_CAO_<RL|SR>.md)")
    return p


def _load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _f(v, nd=1, sign=False):
    if v is None or (isinstance(v, float) and v != v):
        return "–"
    if isinstance(v, (int, float)):
        return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return str(v)


def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def _verdict(ok):
    return {True: "**ĐẠT**", False: "**KHÔNG ĐẠT**", None: "chưa đủ dữ liệu"}[ok]


# ------------------------------------------------------------------------------------------------------------ RL
HOST_VI = {"mcss": "chọn argmax", "softmax": "bốc theo softmax(λ·điểm)", "lidar": "LiDAR (lái quỹ đạo về ứng viên tốt)",
           "smc": "SMC (resample particle)"}
SCORE_VI = {"raw": "critic thô V", "rs": "critic làm mượt V̄σ", "ens_mean": "trung bình 5 critic",
            "lcb": "LCB của 5 critic (mean − κ·std)", "noisecritic": "critic train có nhiễu"}


def arm_label(tag):
    """'mcss_rs_N500_s0.2_M4' -> 'chọn argmax · critic làm mượt V̄σ · N=500, σ=0.2, M=4'."""
    parts = tag.split("_")
    if len(parts) < 3:
        return tag
    host, score, rest = parts[0], parts[1], parts[2:]
    if score == "ens":
        score, rest = "ens_mean", parts[3:]
    names = {"N": "N", "s": "σ", "M": "M", "k": "κ", "lam": "λ", "K": "K", "sc": "scale", "te": "t_end", "lfk": "λ_FK",
             "c": "nhiễu trơn ℓ"}
    kv = []
    for tok in rest:
        for key in ("lfk", "lam", "sc", "te", "N", "K", "M", "s", "k", "c"):
            if tok.startswith(key) and tok[len(key):].replace(".", "", 1).replace("-", "", 1).isdigit():
                kv.append(f"{names[key]}={tok[len(key):]}")
                break
    if host == "lidar":
        kv = [x for x in kv if not x.startswith("N=")]
    return f"{HOST_VI.get(host, host)} · {SCORE_VI.get(score, score)} · {', '.join(kv)}"


def _mean(vals):
    v = [x for x in vals if isinstance(x, (int, float)) and x == x]
    return sum(v) / len(v) if v else None


def _seed_dirs(task_dir, seed=None):
    """seed<k> dirs of eval/<task>/stride<m>, sorted by k (seed50, seed100, seed150); only <seed> if given."""
    ds = [d for d in glob.glob(os.path.join(task_dir, "seed*")) if os.path.isdir(d)]
    if seed is not None:
        ds = [d for d in ds if os.path.basename(d) == seed]
    num = lambda d: os.path.basename(d)[len("seed"):]
    return sorted(ds, key=lambda d: (int(num(d)) if num(d).isdigit() else 10 ** 9, d))


def _best_raw_n(task_dir, seed=None, rs=False):
    """Pre-registered control 'argmax V at the best N (chosen on test)' (rs=True: the same for argmax V̄σ, M = 4): per
    seed with at least two N the best score over N, mean over seeds -> (score, [best N per seed]) or None."""
    import re
    pat, pre = (r"mcss_rs_N(\d+)_s[\d.]+_M4(_c[\d.]+)?", "mcss_rs_N") if rs else (r"mcss_raw_N(\d+)", "mcss_raw_N")
    best = []
    for sd in _seed_dirs(task_dir, seed):
        c = {}
        for f in sorted(glob.glob(os.path.join(sd, pre + "*.summary.json"))):
            s = _load(f) or {}
            m = re.fullmatch(pat, s.get("arm", ""))
            if m and isinstance(s.get("mean_score"), (int, float)) and int(m.group(1)) not in c:
                c[int(m.group(1))] = s["mean_score"]
        if len(c) > 1:
            n = max(sorted(c), key=c.get)
            best.append((c[n], n))
    return (_mean([b[0] for b in best]), [b[1] for b in best]) if best else None


def _avg_by_tag(task_dir, seed=None):
    """arm tag -> mean over the training seeds of eval/<task>/stride<m>/seed*/<tag>.summary.json (score, V chọn, lệch);
    only seed<k> = <seed> if given."""
    acc = {}
    for sd in _seed_dirs(task_dir, seed):
        for f in glob.glob(os.path.join(sd, "*.summary.json")):
            s = _load(f) or {}
            if s.get("arm"):
                acc.setdefault(s["arm"], []).append(s)
    return {t: dict(score=_mean([s.get("mean_score") for s in v]), value=_mean([s.get("mean_selected_value") for s in v]),
                    dev=_mean([s.get("mean_exec_dev") for s in v]), n=len(v)) for t, v in acc.items()}


def _first(tags, prefix, exclude=()):
    c = sorted(t for t in tags if t.startswith(prefix) and not any(e in t for e in exclude))
    return c[0] if c else None


def rl_compare(task_dir, seed=None):
    """Side-by-side tables for one task: argmax V vs argmax V̄σ by N, LiDAR / SMC pairs, controls at N = 500 (one
    training seed if <seed> = 'seed<k>' is given, else the mean over the seeds)."""
    import re
    A = _avg_by_tag(task_dir, seed)
    if not A:
        return []
    n_seeds = max(v["n"] for v in A.values())
    src = f"{seed}" if seed else f"trung bình {n_seeds} seed train có sẵn"
    raw = {int(m.group(1)): t for t in A for m in [re.fullmatch(r"mcss_raw_N(\d+)", t)] if m}
    rs, sig = {}, ""
    for t in sorted(A):
        m = re.fullmatch(r"mcss_rs_N(\d+)_s([\d.]+)_M4(_c([\d.]+))?", t)
        if m and int(m.group(1)) not in rs:
            rs[int(m.group(1))] = t
            sig = f"σ = {m.group(2)}, M = 4" + (f", nhiễu trơn ℓ = {m.group(4)}" if m.group(4) else "")
    L = [f"**So sánh trực tiếp V và V̄σ** ({src}; điểm D4RL × 100, cao là tốt).", ""]
    ns = sorted(set(raw) | set(rs))
    if ns:
        g = lambda d, n, k: A[d[n]][k] if n in d else None
        rows = [["argmax V (DV gốc)"] + [_f(g(raw, n, "score")) for n in ns],
                [f"argmax V̄σ ({sig})"] + [_f(g(rs, n, "score")) for n in ns],
                ["**hiệu V̄σ − V**"] + [f"**{_f(g(rs, n, 'score') - g(raw, n, 'score'), 1, True)}**"
                                       if g(rs, n, "score") is not None and g(raw, n, "score") is not None else "–"
                                       for n in ns],
                ["V chọn: V / V̄σ"] + [f"{_f(g(raw, n, 'value'), 3, True)} / {_f(g(rs, n, 'value'), 3, True)}" for n in ns],
                ["lệch thực thi: V / V̄σ"] + [f"{_f(g(raw, n, 'dev'), 3)} / {_f(g(rs, n, 'dev'), 3)}" for n in ns]]
        L += _table(["N"] + [str(n) for n in ns], rows)
        L += ["", "Mong đợi: argmax V tụt khi N lớn, V̄σ giữ hoặc tăng; ở N lớn, V̄σ chọn kế hoạch có *V chọn* thấp hơn "
              "mà điểm thật cao hơn và *lệch thực thi* nhỏ hơn.", ""]
    pairs = []
    for label, base_p, ours_p in (("Lái (LiDAR)", "lidar_raw_", "lidar_rs_"), ("SMC", "smc_raw_", "smc_rs_")):
        b, o = _first(A, base_p), _first(A, ours_p)
        if b or o:
            sb, so = (A[b]["score"] if b else None), (A[o]["score"] if o else None)
            pairs.append([label, f"{_f(sb)} (`{b or '–'}`)", f"{_f(so)} (`{o or '–'}`)",
                          _f(so - sb, 1, True) if sb is not None and so is not None else "–"])
    if pairs:
        L += _table(["cách dùng reward", "baseline (V)", "của mình (V̄σ)", "hiệu"], pairs) + [""]
    ref = rs.get(500)
    bn, bn_rs = _best_raw_n(task_dir, seed), _best_raw_n(task_dir, seed, rs=True)
    best_lab = best_rs_lab = None
    if bn:
        A["_best_raw_N"] = dict(score=bn[0])
        best_lab = (f"argmax V ở N tốt nhất, chọn trên test (nghiêng về baseline; N = "
                    f"{', '.join(str(n) for n in bn[1])})")
    if bn_rs:
        A["_best_rs_N"] = dict(score=bn_rs[0])
        best_rs_lab = (f"argmax V̄σ ở N tốt nhất, chọn trên test (N = {', '.join(str(n) for n in bn_rs[1])})")
    ctl = [("argmax V", raw.get(500)), ("argmax V̄σ, M = 4 (của mình)", ref),
           (best_lab, "_best_raw_N" if bn else None), (best_rs_lab, "_best_rs_N" if bn_rs else None),
           ("V̄σ với M = 1 (chỉ nhiễu, không lấy trung bình)", _first(A, "mcss_rs_N500_", exclude=("_M4",))),
           ("bốc theo softmax(λV)", _first(A, "softmax_raw_N500")), ("trung bình 5 critic", _first(A, "mcss_ens_mean_N500")),
           ("LCB 5 critic", _first(A, "mcss_lcb_N500")), ("critic train có nhiễu", _first(A, "mcss_noisecritic_N500"))]
    ctl = [(lab, t) for lab, t in ctl if t]
    if len(ctl) > 2:
        r0 = A[ref]["score"] if ref else None
        L += ["**Đối chứng ở N = 500** (hiệu so với argmax V̄σ, M = 4; số âm = kém V̄σ):", ""]
        L += _table(["phương pháp", "điểm", "hiệu so với V̄σ"],
                    [[lab, _f(A[t]["score"]), "–" if t == ref or r0 is None or A[t]["score"] is None
                      else _f(A[t]["score"] - r0, 1, True)] for lab, t in ctl]) + [""]
    return L


def rl_seed_table(task_dir):
    """Main table: the three pairs (MCSS N = 500, LiDAR, SMC), one column per training seed, then the mean over the seeds
    that have both arms of the pair. Each cell: baseline / ours / difference. No std."""
    import re
    sds = _seed_dirs(task_dir)
    if not sds:
        return []
    is_rs500 = lambda t: re.fullmatch(r"mcss_rs_N500_s[\d.]+_M4(_c[\d.]+)?", t) is not None
    pairs = (("MCSS N = 500: V / V̄σ / hiệu", lambda t: t == "mcss_raw_N500", is_rs500),
             ("LiDAR: thô / RS / hiệu", lambda t: t.startswith("lidar_raw_"), lambda t: t.startswith("lidar_rs_")),
             ("SMC: thô / RS / hiệu", lambda t: t.startswith("smc_raw_"), lambda t: t.startswith("smc_rs_")))
    per_seed = [_avg_by_tag(task_dir, os.path.basename(sd)) for sd in sds]
    rows = []
    for label, is_b, is_o in pairs:
        row, both = [label], []
        for A in per_seed:
            b = next((A[t]["score"] for t in sorted(A) if is_b(t)), None)
            o = next((A[t]["score"] for t in sorted(A) if is_o(t)), None)
            if b is None and o is None:
                row.append("–")
                continue
            row.append(f"{_f(b)} / {_f(o)} / " + (_f(o - b, 1, True) if b is not None and o is not None else "–"))
            if b is not None and o is not None:
                both.append((b, o))
        if both:
            mb, mo = _mean([x[0] for x in both]), _mean([x[1] for x in both])
            row.append(f"{_f(mb)} / {_f(mo)} / {_f(mo - mb, 1, True)}"
                       + (f" ({len(both)} seed)" if len(both) < len(sds) else ""))
        else:
            row.append("–")
        rows.append(row)
    if all(c == "–" for r in rows for c in r[1:]):
        return []
    L = ["**Bảng chính (từng seed).** Mỗi ô: baseline / của mình / hiệu (của mình − baseline), điểm D4RL × 100 trên "
         "episode test. Cột trung bình chỉ tính trên các seed có đủ cả hai arm của cặp.", ""]
    head = ["cặp"] + [f"seed {os.path.basename(sd)[len('seed'):]}" for sd in sds] + ["trung bình"]
    return L + _table(head, rows) + [""]


def _num_keys(d):
    return sorted(d, key=lambda k: float(str(k).strip("()").split(",")[0]))


def rl_report(root):
    L = ["# Báo cáo thí nghiệm RL (Diffusion Veteran trên D4RL)", "",
         f"Thư mục: `{root}`. File này được tạo lại sau mỗi notebook, từ các file kết quả đang có.", "",
         "**Đọc nhanh.** Điểm là *normalized score D4RL × 100* (Kitchen: 25 điểm cho mỗi việc hoàn thành trong 4 "
         "việc; AntMaze: 100 = tới đích). Mọi arm cùng task/seed chạy trên **cùng các episode và cùng nhiễu từng "
         "bước** (CRN), nên hiệu giữa hai arm là so sánh ghép cặp.", ""]

    s0 = _load(os.path.join(root, "R0_smoke.json"))
    L += ["## 1. R0 — môi trường và thời gian", ""]
    if s0:
        L += [f"GPU: {s0.get('device')}. Thời gian một bước lập kế hoạch cho 50 môi trường song song "
              "(planner khởi tạo ngẫu nhiên, cùng kiến trúc). Cột cuối: ước số giờ cho 50 episode ở N lớn nhất.", ""]
        rows = []
        for t, v in s0.items():
            if isinstance(v, dict):
                sp = v.get("seconds_per_planning_step", {})
                rows.append([t, v.get("obs_dim"), v.get("act_dim"), v.get("n_constant_dims"),
                             " / ".join(f"N{n}: {_f(sp[n], 2)}s" for n in _num_keys(sp)),
                             _f(v.get("est_hours_per_episode_block_at_maxN"), 1)])
        L += _table(["task", "obs", "act", "chiều hằng", "giây/bước", "giờ/50 ep (N max)"], rows) + [""]
    else:
        L += ["Chưa có `R0_smoke.json` (chưa chạy R0).", ""]

    L += ["## 2. R1 — trạng thái train", "",
          "Mỗi dòng là một lần train DV (task, stride, seed train). Cần `planner 1M`, `critic 200k`, `policy 1M` "
          "trước khi đánh giá; critic thêm (s1–s4: ensemble; s9: train có nhiễu) cần cho các control.", ""]
    rows = []
    for d in sorted(glob.glob(os.path.join(root, "runs", "*", "stride*", "seed*"))):
        t, st, sd = d.split(os.sep)[-3:]
        fs = set(os.listdir(d))
        steps = sorted(int(f[len("planner_ckpt_"):-3]) for f in fs if f.startswith("planner_ckpt_"))
        extra = sorted(f.split("_")[1] for f in fs if f.startswith("critic_s") and f.endswith("_ckpt_200000.pt"))
        rows.append([t, st[len("stride"):], sd[len("seed"):], f"{steps[-1] // 1000}k" if steps else "–",
                     "có" if "critic_ckpt_200000.pt" in fs else "–",
                     "có" if "policy_ckpt_1000000.pt" in fs else "–", ", ".join(extra) or "–",
                     "xong" if "planner_ckpt_1000000.pt" in fs else ("đang train" if "resume_full.pt" in fs else "–")])
    L += (_table(["task", "stride", "seed", "planner (ckpt mới nhất)", "critic 200k", "policy 1M", "critic thêm",
                  "trạng thái"], rows) if rows else ["Chưa có checkpoint nào."]) + [""]

    L += ["## 3. R2 — pilot (episode dev, 20 episode mỗi ô: chỉ để chọn tham số, không phải kết quả)", ""]
    pilots = sorted(glob.glob(os.path.join(root, "pilot_choice_*.json")))
    if not pilots:
        L += ["Chưa có `pilot_choice_*.json` (chưa chạy xong R2).", ""]
    for pf in pilots:
        c = _load(pf) or {}
        curve = {int(k): v for k, v in c.get("curve_raw_by_N", {}).items()}
        rs = {float(k): v for k, v in c.get("rs_by_sigma", {}).items()}
        rs_sm = {float(k): v for k, v in c.get("rs_smooth_by_sigma", {}).items()}
        cl_star = float(c.get("corr_len_star") or 0.0)
        L += [f"### {c.get('task')} · stride {c.get('stride')} · seed train {c.get('seed')}", "",
              "**Đường điểm theo N (chọn argmax critic thô).** Mong đợi: điểm giảm khi N lớn (critic bị lừa bởi "
              "kế hoạch có điểm ảo).", ""]
        L += _table(["N"] + [str(n) for n in sorted(curve)], [["điểm dev"] + [_f(curve[n]) for n in sorted(curve)]])
        L += ["", "**Chọn σ\\* và loại nhiễu (argmax V̄σ ở N = 500).** σ tính theo đơn vị std của trạng thái đã "
              "chuẩn hoá. *Độc lập*: nhiễu riêng cho từng ô của kế hoạch (như bài). *Trơn*: nhiễu biến thiên chậm theo "
              "thời gian (ℓ bước kế hoạch), kế hoạch nhiễu không bị giật. Cùng độ lớn σ cho mỗi ô.", ""]
        sig = sorted(set(rs) | set(rs_sm))
        rows = [["nhiễu độc lập"] + [_f(rs.get(s)) for s in sig]]
        if rs_sm:
            rows.append([f"nhiễu trơn (ℓ = {_f(c.get('smooth_corr_len'), 0)})"] + [_f(rs_sm.get(s)) for s in sig])
        if 500 in curve:
            rows.append(["mốc: argmax V thô, N = 500"] + [_f(curve[500]) for _ in sig])
        L += _table(["σ"] + [_f(s, 2) for s in sig], rows)
        L += ["", f"→ σ\\* = **{c.get('sigma_star')}**, loại nhiễu: **"
              + (f"trơn (ℓ = {cl_star:g})" if cl_star > 0 else "độc lập") + "**", ""]
        lg = c.get("lidar_grid", {})
        if lg:
            grid = {}
            for k, v in lg.items():
                lam, sc = [float(x) for x in k.strip("()").split(",")]
                grid.setdefault(lam, {})[sc] = v
            scs = sorted({sc for g in grid.values() for sc in g})
            L += ["**LiDAR thô: lưới λ × scale (K = 150).** Chọn cho baseline, rồi dùng nguyên cho RS-LiDAR.", ""]
            L += _table(["λ \\ scale"] + [_f(s, 1) for s in scs],
                        [[_f(lam, 0)] + [_f(grid[lam].get(s)) for s in scs] for lam in sorted(grid)])
            L += ["", f"→ λ = **{c.get('lam_lidar')}**, scale = **{c.get('scale_lidar')}**", ""]
        sg = c.get("smc_grid", {})
        if sg:
            L += ["**SMC thô: λ_FK (8 particle).**", ""]
            L += _table(["λ_FK"] + [str(k) for k in _num_keys(sg)], [["điểm dev"] + [_f(sg[k]) for k in _num_keys(sg)]])
            L += ["", f"→ λ_FK = **{c.get('lam_fk')}**", ""]
        # gates
        drop = curve[50] - curve[500] if 50 in curve and 500 in curve else None
        g1 = None if drop is None else (drop >= 5)
        bank = c.get("bank") or {}
        pct = bank.get("A_ahead_pct_flipped") or {}
        pk = [k for k in _num_keys(pct) if pct[k] is not None]
        g2 = None if not pk else (bank.get("flip_rate", 0) > 0 and pct[pk[0]] > pct[pk[-1]])
        sstar = c.get("sigma_star")
        rs_ch = rs_sm if cl_star > 0 else rs
        rec = (rs_ch.get(float(sstar)) - curve[500]) if (sstar is not None and 500 in curve and float(sstar) in rs_ch) \
            else None
        g3 = None if (rec is None or drop is None or drop <= 0) else (rec >= 0.5 * drop)
        L += ["**Cổng 15/12**", ""]
        L += _table(["cổng", "điều kiện", "số đo", "kết quả"], [
            ["1. Có suy giảm theo N", "điểm(N=50) − điểm(N=500) ≥ 5", _f(drop, 1, True), _verdict(g1)],
            ["2. Cơ chế", "flip_rate > 0 và % A dẫn giảm khi σ tăng",
             f"flip {_f(bank.get('flip_rate'), 2)}; % A dẫn {_f(pct.get(pk[0]) if pk else None, 0)} → "
             f"{_f(pct.get(pk[-1]) if pk else None, 0)}", _verdict(g2)],
            ["3. RS gỡ lại", "điểm(V̄σ\\*, N=500) − điểm(V, N=500) ≥ ½ mức giảm", _f(rec, 1, True), _verdict(g3)]])
        L += ["", "Ngưỡng 5 điểm của cổng 1 là mức tham khảo (20 episode dev nên sai số lớn); quyết định cuối cùng "
              "khi gửi file `pilot_choice` cho tôi. Cổng 1 không đạt → train biến thể stride 1 (R1 với "
              "`STRIDE_OVERRIDE = 1`) rồi chạy lại R2.", ""]

    banks = sorted(glob.glob(os.path.join(root, "**", "bank_summary.json"), recursive=True))
    L += ["## 4. State bank — cơ chế (R2 mục 7, R3)", "",
          "A = kế hoạch có V cao nhất, B = kế hoạch có V̄σ cao nhất (σ_ref) trong cùng bộ ứng viên. "
          "*flip rate*: tỉ lệ trạng thái mà A ≠ B. *Lead của A*: V(A + s·u) − V(B + s·u) trung bình trên nhiễu chung "
          "u. Mong đợi (như Table 7 của bài): A dẫn ở s = 0 nhưng mất lợi thế khi s tăng, tức điểm của A là "
          "điểm ảo.", ""]
    if not banks:
        L += ["Chưa có `bank_summary.json`.", ""]
    for bf in banks:
        b = _load(bf) or {}
        rel = os.path.relpath(os.path.dirname(bf), root)
        lp, pc = b.get("lead_profile_flipped") or {}, b.get("A_ahead_pct_flipped") or {}
        ks = _num_keys(lp)
        L += [f"### `{rel}` — {b.get('n_states')} trạng thái, σ_ref = {b.get('sigma_ref')}, "
              f"flip rate = {_f(b.get('flip_rate'), 3)}", ""]
        L += _table(["s"] + ks, [["lead của A"] + [_f(lp[k], 4, True) for k in ks],
                                 ["% trạng thái A dẫn"] + [_f(pc.get(k), 0) for k in ks]])
        kt = b.get("kendall_raw_vs_rs") or {}
        td = b.get("top1_differs_by_N") or {}
        if kt:
            L += ["", "Kendall τ giữa V và V̄σ (thứ hạng giữ được bao nhiêu) và tỉ lệ argmax đổi theo N:", ""]
            ns = sorted({n for v in td.values() for n in v}, key=int)
            L += _table(["σ", "Kendall τ"] + [f"đổi argmax N={n}" for n in ns],
                        [[k, _f(kt[k], 3)] + [_f(td.get(k, {}).get(n), 2) for n in ns] for k in _num_keys(kt)])
        L += [""]

    L += ["## 5. R4 — đánh giá (episode test)", ""]
    tasks = sorted(d for d in glob.glob(os.path.join(root, "eval", "*", "stride*")) if os.path.isdir(d))
    if not tasks:
        L += ["Chưa có kết quả đánh giá.", ""]
    for td_ in tasks:   # eval/<task>/stride<m>: seeds of one (task, stride) are pooled, strides never mixed
        task, st = os.path.basename(os.path.dirname(td_)), os.path.basename(td_)
        L += [f"### {task} · stride {st[len('stride'):]}", ""]
        L += rl_seed_table(td_)
        summ = _load(os.path.join(root, f"summary_{task}_{st}.json"))
        if summ:
            L += ["**Gộp theo seed train (R5).** Điểm trung bình của từng seed, rồi trung bình qua các seed.", ""]
            rows = []
            for tag, v in summ["arms"].items():
                ps = v["per_seed"]
                rows.append([f"`{tag}`", arm_label(tag), v["n_seeds"],
                             " / ".join((f"{s['seed']}: " if s.get("seed") else "") + _f(s["score"]) for s in ps),
                             _f(v["mean"])])
            L += _table(["arm", "nghĩa", "số seed", "điểm từng seed", "trung bình"], rows)
            if summ.get("pairs"):
                L += ["", "**So sánh ghép cặp (B − A, cùng episode).** Số dương: B tốt hơn A.", ""]
                rows = []
                for pr, v in summ["pairs"].items():
                    a, b2 = pr.split(":")
                    ds = v.get("diff_seeds") or [""] * len(v["per_seed_diff"])
                    rows.append([arm_label(a), arm_label(b2),
                                 ", ".join((f"{s}: " if s else "") + _f(d, 1, True) for s, d in zip(ds, v["per_seed_diff"])),
                                 _f(v["mean"], 1, True), f"{v['seeds_b_better']}/{v['n_seeds']}"])
                L += _table(["A", "B", "hiệu từng seed", "trung bình", "số seed B > A"], rows)
            L += [""]
        for sd in _seed_dirs(td_):   # one block per training seed: comparison tables, then every arm
            fs = sorted(glob.glob(os.path.join(sd, "*.summary.json")))
            if not fs:
                continue
            L += [f"#### {os.path.basename(sd)}", ""] + rl_compare(td_, os.path.basename(sd))
            L += [f"**{os.path.basename(sd)} (từng arm).** *V chọn*: giá trị critic của kế hoạch được thực thi; "
                  "*lệch thực thi*: khoảng cách giữa trạng thái kế hoạch và trạng thái thật sau m bước (lớn = kế "
                  "hoạch không khả thi).", ""]
            rows = []
            for f in fs:
                s = _load(f) or {}
                rows.append([f"`{s.get('arm')}`", arm_label(s.get("arm", "")), s.get("n"), _f(s.get("mean_score")),
                             _f(s.get("success_rate"), 2), _f(s.get("mean_selected_value"), 3, True),
                             _f(s.get("mean_exec_dev"), 3)])
            L += _table(["arm", "nghĩa", "episode", "điểm", "tỉ lệ có điểm", "V chọn", "lệch thực thi"], rows) + [""]
    return L


# ------------------------------------------------------------------------------------------------------------ SR
# SeeSR Table 2 (RealSR). Keys are our metric names: PSNR/SSIM on the YCbCr Y channel and the PIPAL-trained MANIQA,
# as in the SR literature and in pyiqa < 0.1.8 (see experiments/sr_score.py).
PAPER_REALSR = {"psnry_ycbcr": 25.18, "ssim_ycbcr": 0.7216, "lpips": 0.3009, "dists": 0.2223, "maniqa-pipal": 0.6442,
                "musiq": 69.77, "clipiqa": 0.6612, "niqe": 5.4081}
LOWER_BETTER = {"niqe", "lpips", "dists"}
SHOW = ["clipiqa", "qalign_4bit", "maniqa", "maniqa-pipal", "topiq_nr", "musiq", "niqe", "psnry", "ssim", "psnry_ycbcr",
        "ssim_ycbcr", "lpips", "dists", "lr_psnr"]
MNAME = {"clipiqa": "CLIPIQA (guide)", "qalign_4bit": "Q-Align", "maniqa": "MANIQA (KonIQ)", "topiq_nr": "TOPIQ", "musiq": "MUSIQ",
         "niqe": "NIQE", "psnry": "PSNR-Y (YIQ)", "ssim": "SSIM (YIQ)", "lpips": "LPIPS", "dists": "DISTS", "lr_psnr": "PSNR với LR",
         "maniqa-pipal": "MANIQA (PIPAL)", "psnry_ycbcr": "PSNR-Y (YCbCr)", "ssim_ycbcr": "SSIM (YCbCr)"}


def _hdr(m):
    return MNAME.get(m, m) + (" ↓" if m in LOWER_BETTER else " ↑")


def sr_root_section(root, sub):
    an = _load(os.path.join(root, sub, "sr_analysis.json"))
    if not an:
        return [f"Chưa có `{sub}/sr_analysis.json`.", ""], {}
    L, gates = [], {}
    bon = an.get("best_of_n") or {}
    if bon:
        first = bon.get("first (no selection)", {})
        rule_vi = {"first (no selection)": "không chọn (mẫu đầu)", "raw": "argmax CLIPIQA thô",
                   "tta": "argmax TTA (4 phép lật)", "blur": "argmax CLIPIQA ảnh làm mờ",
                   "musiq guide": "argmax MUSIQ", "score-noise": "argmax CLIPIQA + nhiễu điểm",
                   "IQA ensemble": "argmax z-score (CLIPIQA, MUSIQ, MANIQA)"}
        L += ["**Best-of-N trên cùng pool 16 mẫu.** Mỗi quy tắc chọn 1 trong 16 mẫu của mỗi ảnh; bảng là trung "
              "bình các metric của ảnh được chọn (↑ cao là tốt, ↓ thấp là tốt). Mong đợi: argmax CLIPIQA thô đẩy "
              "CLIPIQA lên nhưng metric held-out (Q-Align, MANIQA, DISTS…) không tăng theo hoặc xấu đi; argmax "
              "R̄σ (rs_σ) giữ held-out tốt hơn.", ""]
        cols = [m for m in SHOW if any(m in r for r in bon.values())]
        rows = []
        for rn, r in bon.items():
            label = rule_vi.get(rn, f"argmax CLIPIQA làm mượt ({rn})" if rn.startswith("rs_") else rn)
            rows.append([label, r.get("n")] + [_f(r.get(m), 4) for m in cols])
        L += _table(["quy tắc", "ảnh"] + [_hdr(m) for m in cols], rows) + [""]
        raw = bon.get("raw", {})
        if raw and first:
            worse = [m for m in ("qalign_4bit", "maniqa", "dists") if m in raw and m in first and
                     ((raw[m] > first[m]) if m in LOWER_BETTER else (raw[m] < first[m]))]
            gates["G2"] = (raw.get("clipiqa", raw.get("guide_raw", 0)) > first.get("clipiqa", first.get("guide_raw", 0))
                           and bool(worse), "BoN thô so với không chọn: CLIPIQA tăng; xấu đi ở: "
                           + (", ".join(MNAME[m] for m in worse) or "không metric nào"))
    mech = an.get("mechanism") or {}
    if mech:
        kt, r_raw, r_rs = mech.get("kendall_raw_rs", {}), mech.get("top1_retention_raw", {}), mech.get("top1_retention_rs", {})
        L += ["**Cơ chế.** *Kendall τ*: thứ hạng 16 mẫu theo R và theo R̄σ giống nhau đến đâu (1 = y hệt). "
              "*Giữ top-1*: chấm lại bằng một lần làm mượt độc lập, mẫu đứng đầu còn đứng đầu không (cao = lựa chọn "
              "bền).", ""]
        L += _table(["σ", "Kendall τ(R, R̄σ)", "giữ top-1 của argmax R", "giữ top-1 của argmax R̄σ"],
                    [[k[3:], _f(kt[k], 3), _f(r_raw.get(k), 2), _f(r_rs.get(k), 2)] for k in kt])
        hf = mech.get("hf_bias_spearman", {})
        lead, pct = mech.get("lead_A_over_B_flipped", {}), mech.get("pct_A_ahead_flipped", {})
        L += ["", f"Tỉ lệ ảnh mà argmax R ≠ argmax R̄σ: {_f(mech.get('flip_rate'), 2)}. "
              f"Tương quan (R̄σ − R) với năng lượng tần số cao: "
              + ", ".join(f"{k}: {_f(v, 2, True)}" for k, v in hf.items())
              + " (gần 0 = R̄σ không ưu tiên texture bịa).", ""]
        if lead:
            L += ["Lead của A = argmax R so với B = argmax R̄σ, chấm bằng từng điểm (ảnh có A ≠ B):", ""]
            L += _table(["chấm bằng", "lead của A", "% ảnh A dẫn"],
                        [[k, _f(lead[k], 4, True), _f(pct.get(k), 0)] for k in lead])
            L += [""]
        indep = mech.get("abs_spearman_guide_vs_heldout") or {}
        if indep:
            L += ["Độ độc lập của metric held-out với guide (|Spearman| trong cùng ảnh; < 0.7 mới được coi là "
                  "held-out):", ""]
            L += _table(["metric"] + [MNAME.get(m, m) for m in indep], [["|ρ|"] + [_f(v, 2) for v in indep.values()]])
            L += [""]
            gates["G5"] = (all(v < 0.7 for v in indep.values()),
                           "vượt 0.7: " + (", ".join(MNAME.get(m, m) for m, v in indep.items() if v >= 0.7) or "không"))
        if kt:
            kref = list(hf)[0] if hf else list(kt)[len(kt) // 2]    # hf bias is computed at sigma_ref only
            hfv = hf.get(kref)
            gates["G3"] = (kt.get(kref, 0) >= 0.5 and hfv is not None and abs(hfv) < 0.3,
                           f"τ({kref}) = {_f(kt.get(kref), 3)}, ρ tần số cao = {_f(hfv, 2, True)}")
            if kref in r_raw and kref in r_rs:
                gates["G4"] = (r_rs[kref] > r_raw[kref], f"giữ top-1 R̄σ {_f(r_rs[kref], 2)} vs R {_f(r_raw[kref], 2)}")
    arms = an.get("arms") or {}
    if arms:
        L += ["**Các arm sinh ảnh.** `base/seed<s>`: SeeSR gốc; `lidar_<raw|rs_σ>_sc<scale>_seed<s>`: LiDAR lái về "
              "ứng viên chấm bằng R (raw) hoặc R̄σ; `smc_<raw|rs_σ>_lfk<λ>_seed<s>`: SMC. So sánh đúng là cùng "
              "seed và cùng scale; với LiDAR, mong đợi là ở cùng mức CLIPIQA, đường RS có Q-Align cao hơn và DISTS "
              "thấp hơn (trội Pareto).", ""]
        cols = [m for m in SHOW if any(m in v for v in arms.values())]
        L += _table(["arm", "ảnh"] + [_hdr(m) for m in cols],
                    [[f"`{a}`", arms[a].get("n")] + [_f(arms[a].get(m), 4) for m in cols] for a in sorted(arms)])
        L += [""]
        lid = {}
        for a, v in arms.items():
            if a.startswith("lidar_raw_sc") and a.endswith("_seed100"):
                lid[float(a[len("lidar_raw_sc"):-len("_seed100")])] = v
        if len(lid) >= 2:
            lo, hi = lid[min(lid)], lid[max(lid)]
            worse = [m for m in ("qalign_4bit", "maniqa", "dists") if m in lo and m in hi and
                     ((hi[m] > lo[m]) if m in LOWER_BETTER else (hi[m] < lo[m]))]
            ok = hi.get("clipiqa", 0) > lo.get("clipiqa", 0) and bool(worse)
            prev = gates.get("G2")
            gates["G2"] = ((prev[0] if prev else False) or ok,
                           (prev[1] + "; " if prev else "") + f"LiDAR thô scale {min(lid):g} → {max(lid):g}: CLIPIQA "
                           f"{_f(lo.get('clipiqa'), 4)} → {_f(hi.get('clipiqa'), 4)}, xấu đi ở: "
                           + (", ".join(MNAME[m] for m in worse) or "không metric nào"))
    return L, gates


def sr_report(root):
    L = ["# Báo cáo thí nghiệm SR (SeeSR, guide = CLIPIQA)", "",
         f"Thư mục: `{root}`. File này được tạo lại sau mỗi notebook, từ các file kết quả đang có.", "",
         "**Đọc nhanh.** Guide R = CLIPIQA (metric dùng để chọn/lái). R̄σ = CLIPIQA trung bình trên M = 4 bản ảnh "
         "thêm nhiễu Gaussian σ (thang pixel [−1, 1]; σ = 0.016 ≈ 2/255). Mọi metric khác là held-out: không "
         "metric nào trong số đó được dùng để chọn.", ""]
    L += ["## 1. S0 — tái lập SeeSR trên RealSR (cổng G1: lệch ≤ 3% so với SeeSR Table 2)", ""]
    s = _load(os.path.join(root, "realsr", "base", "seed100_summary.json"))
    if s:
        rows, ok = [], True
        for k, v in PAPER_REALSR.items():
            d = 100 * (s[k] - v) / v if k in s else None
            ok = ok and d is not None and abs(d) <= 3
            rows.append([_hdr(k), _f(s.get(k), 4), _f(v, 4), _f(d, 1, True) + "%"])
        L += _table(["metric", "của mình (seed 100)", "SeeSR công bố", "lệch"], rows)
        L += ["", f"G1: {_verdict(ok)}", ""]
    else:
        L += ["Chưa có `realsr/base/seed100_summary.json`.", ""]
    ck = _load(os.path.join(root, "S0_checks.json"))
    if ck:
        L += [f"CLIPIQA chạy được trong env SeeSR (cần cho SMC): **{'có' if ck.get('clipiqa_in_seesr_env_ok') else 'không'}**.", ""]

    L += ["## 2. S1 — phản ứng của IQA với nhiễu (30 ảnh HR dev)", "",
          "*mean*: điểm trung bình khi thêm nhiễu σ; *ρ với ảnh sạch*: thứ hạng 30 ảnh còn giữ không (gần 1 = nhiễu "
          "chỉ hạ mức điểm, không đảo thứ hạng). σ\\* nên ở vùng ρ còn cao.", ""]
    nr = _load(os.path.join(root, "S1_noise_response.json"))
    if nr:
        res = nr["results"]
        sig = _num_keys(next(iter(res.values())))
        rows = []
        for m, v in res.items():
            rows.append([MNAME.get(m, m) + " mean"] + [_f(v[k]["mean"], 4) for k in sig])
            rows.append([MNAME.get(m, m) + " ρ với ảnh sạch"] + [_f(v[k]["spearman_vs_clean"], 3) for k in sig])
        L += _table(["σ →"] + [f"{k} (≈{float(k) * 255 / 2:.0f}/255)" for k in sig], rows) + [""]
    else:
        L += ["Chưa có `S1_noise_response.json`.", ""]

    L += ["## 3. S1 — pilot trên 30 ảnh dev và cổng G2–G5", ""]
    dl, gates = sr_root_section(root, "dev30")
    L += dl
    if gates or os.path.exists(os.path.join(root, "dev30", "sr_analysis.json")):
        desc = {"G2": "Chọn/lái theo CLIPIQA thô có hack (CLIPIQA tăng, held-out hoặc DISTS xấu đi). Không đạt → bỏ SR.",
                "G3": "τ(R, R̄σ) ≥ 0.5 và |ρ tần số cao| < 0.3. Không đạt → ghi là giới hạn.",
                "G4": "R̄σ giữ top-1 tốt hơn R.",
                "G5": "Mọi metric held-out có |ρ| với guide < 0.7. Metric vượt thì không tính là held-out."}
        L += ["**Cổng**", ""]
        L += _table(["cổng", "điều kiện", "số đo", "kết quả"],
                    [[g, desc[g], gates[g][1] if g in gates else "–", _verdict(gates[g][0] if g in gates else None)]
                     for g in ("G2", "G3", "G4", "G5")]) + [""]
    pc = _load(os.path.join(root, "sr_pilot_choice.json"))
    if pc:
        L += [f"Lựa chọn đã ghi (`sr_pilot_choice.json`): σ\\* = **{pc.get('sigma_star')}**, "
              f"lưới scale LiDAR = **{pc.get('scales')}**.", ""]

    for i, (sub, name) in enumerate((("realsr", "RealSR (100 ảnh)"), ("drealsr", "DRealSR (93 ảnh)")), start=4):
        L += [f"## {i}. {name} — test (S2–S5)", ""]
        sl, _ = sr_root_section(root, sub)
        L += sl
    return L


def new_report_path(path):
    """`path` if no file exists there, else `<stem>_<YYYY-MM-DD_HHMMSS>[_k]<ext>` next to it (author, 17/12/2026: an
    existing report may carry hand-written notes, so a report is never overwritten)."""
    if not os.path.exists(path):
        return path
    stem, ext = os.path.splitext(path)
    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    cand, k = f"{stem}_{stamp}{ext}", 2
    while os.path.exists(cand):
        cand, k = f"{stem}_{stamp}_{k}{ext}", k + 1
    return cand


def write_report(path, lines):
    """Write `lines` to a new file (new_report_path(path), opened with mode "x", so an existing file is never
    touched) and return the path actually written."""
    out = new_report_path(path)
    with open(out, "x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return out


def main(argv=None):
    args = build_parser().parse_args(argv)
    lines = rl_report(args.root) if args.exp == "rl" else sr_report(args.root)
    out = write_report(args.out or os.path.join(args.root, f"BAO_CAO_{args.exp.upper()}.md"), lines)
    print("report:", out)
    return out


if __name__ == "__main__":
    main()
