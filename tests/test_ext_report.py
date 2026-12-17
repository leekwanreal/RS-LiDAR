"""experiments.ext_report: readable Markdown reports from fake RL / SR result folders (CPU, standard library)."""
import json
import os

from experiments import ext_report


def _w(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f)


def test_arm_label():
    assert ext_report.arm_label("mcss_rs_N500_s0.2_M4") == "chọn argmax · critic làm mượt V̄σ · N=500, σ=0.2, M=4"
    assert "trung bình 5 critic" in ext_report.arm_label("mcss_ens_mean_N500")
    lab = ext_report.arm_label("lidar_raw_N1_K150_lam100_sc0.3_te0.2")
    assert "K=150" in lab and "scale=0.3" in lab and "N=" not in lab
    assert "λ_FK=10" in ext_report.arm_label("smc_rs_N8_s0.2_M4_lfk10")
    assert "nhiễu trơn ℓ=3" in ext_report.arm_label("mcss_rs_N500_s0.2_M4_c3")


def test_rl_report(tmp_path):
    root = str(tmp_path)
    _w(f"{root}/R0_smoke.json", {"device": "L4", "kitchen-partial-v0": {
        "obs_dim": 60, "act_dim": 9, "n_constant_dims": 30, "seconds_per_planning_step": {"50": 0.2, "500": 1.5},
        "est_hours_per_episode_block_at_maxN": 0.12}})
    run = f"{root}/runs/kitchen-partial-v0/stride4/seed100"
    os.makedirs(run)
    for f in ("planner_ckpt_1000000.pt", "critic_ckpt_200000.pt", "policy_ckpt_1000000.pt", "critic_s1_ckpt_200000.pt"):
        open(os.path.join(run, f), "w").close()
    bank = {"n_states": 500, "sigma_ref": 0.2, "flip_rate": 0.4,
            "lead_profile_flipped": {"0": 0.05, "0.2": -0.01}, "A_ahead_pct_flipped": {"0": 100.0, "0.2": 40.0},
            "kendall_raw_vs_rs": {"0.2": 0.7}, "top1_differs_by_N": {"0.2": {"5": 0.1, "500": 0.5}}}
    _w(f"{root}/pilot_choice_kitchen-partial-v0_stride4.json", dict(
        task="kitchen-partial-v0", seed=0, stride=4, curve_raw_by_N={"5": 60, "50": 70, "150": 65, "500": 50},
        rs_by_sigma={"0.1": 55, "0.2": 64}, rs_smooth_by_sigma={"0.1": 50, "0.2": 61}, smooth_corr_len=3.0,
        corr_len_star=0.0, sigma_star=0.2, lidar_grid={"(10, 0.1)": 50, "(100, 0.3)": 60},
        lam_lidar=100, scale_lidar=0.3, smc_grid={"1": 40, "10": 55}, lam_fk=10, bank=bank))
    _w(f"{root}/pilot/kitchen-partial-v0/stride4/seed100/bank/bank_summary.json", bank)
    _w(f"{root}/eval/kitchen-partial-v0/stride4/seed100/mcss_raw_N500.summary.json", dict(
        arm="mcss_raw_N500", n=100, mean_score=50.0, success_rate=0.8, mean_selected_value=0.3, mean_exec_dev=0.4))
    _w(f"{root}/summary_kitchen-partial-v0_stride4.json", {"arms": {"mcss_raw_N500": {
        "per_seed": [{"score": 50.0}, {"score": 52.0}], "mean": 51.0, "std": 1.4, "n_seeds": 2}},
        "pairs": {"mcss_raw_N500:mcss_rs_N500_s0.2_M4": {"per_seed_diff": [5.0, 3.0], "mean": 4.0,
                                                         "seeds_b_better": 2, "n_seeds": 2}}})
    ext_report.main(["--exp", "rl", "--root", root])
    md = open(f"{root}/BAO_CAO_RL.md", encoding="utf-8").read()
    assert "1000k" in md and "s1" in md
    assert "+20.0" in md                                  # gate 1: 70 - 50
    assert md.count("**ĐẠT**") == 3                       # gates 1, 2, 3 (64 - 50 >= 10)
    assert "nhiễu trơn (ℓ = 3)" in md and "loại nhiễu: **độc lập**" in md
    assert "mốc: argmax V thô, N = 500 | 50.0 | 50.0" in md
    assert "| 50.0 / 52.0 | 51.0 |" in md and "2/2" in md and "±" not in md    # R5: per-seed scores and mean, no std
    assert "### kitchen-partial-v0 · stride 4" in md


def test_report_never_overwrites(tmp_path):
    root = str(tmp_path)
    old = f"{root}/BAO_CAO_RL.md"
    with open(old, "w", encoding="utf-8") as f:
        f.write("ghi chú tay\n")
    p1 = ext_report.main(["--exp", "rl", "--root", root])
    p2 = ext_report.main(["--exp", "rl", "--root", root])
    assert open(old, encoding="utf-8").read() == "ghi chú tay\n"           # the annotated report is untouched
    assert p1 != old and p2 not in (old, p1) and os.path.exists(p1) and os.path.exists(p2)
    assert os.path.basename(p1).startswith("BAO_CAO_RL_") and p1.endswith(".md")
    q = ext_report.write_report(f"{root}/rieng.md", ["a"])
    assert q == f"{root}/rieng.md" and ext_report.write_report(q, ["b"]) != q
    assert open(q, encoding="utf-8").read() == "a\n"


def test_rl_compare_tables(tmp_path):
    root = str(tmp_path)
    ev = f"{root}/eval/kitchen-partial-v0/stride1"
    arms = {"mcss_raw_N5": 60, "mcss_raw_N500": 50, "mcss_rs_N5_s0.2_M4": 61, "mcss_rs_N500_s0.2_M4": 70,
            "mcss_rs_N500_s0.2_M1": 52, "softmax_raw_N500_lam100": 55, "mcss_ens_mean_N500": 58,
            "lidar_raw_N1_K150_lam100_sc0.3_te0.2": 62, "lidar_rs_N1_K150_lam100_sc0.3_te0.2_s0.2_M4": 66,
            "smc_raw_N8_lfk10": 57, "smc_rs_N8_s0.2_M4_lfk10": 59}
    for seed, shift in (("seed100", 0.0), ("seed50", 2.0)):
        for tag, sc in arms.items():
            _w(f"{ev}/{seed}/{tag}.summary.json", dict(arm=tag, n=100, mean_score=sc + shift, success_rate=0.5,
                                                         mean_selected_value=0.4 if "raw" in tag else 0.2,
                                                         mean_exec_dev=0.5 if "raw" in tag else 0.3))
    md = "\n".join(ext_report.rl_compare(ev))
    assert "trung bình 2 seed" in md and "σ = 0.2, M = 4" in md
    assert "**+20.0**" in md and "**+1.0**" in md                     # V̄σ − V at N = 500 and N = 5
    assert "+0.400 / +0.200" in md and "0.500 / 0.300" in md
    assert "| Lái (LiDAR) | 63.0" in md and "| +4.0 |" in md and "| +2.0 |" in md
    assert "V̄σ với M = 1" in md and "-18.0" in md and "trung bình 5 critic" in md
    # pre-registered control: argmax V at the best N per seed, chosen on test (N = 5 in both seeds: 60, 62 -> 61)
    assert "| argmax V ở N tốt nhất, chọn trên test (nghiêng về baseline; N = 5, 5) | 61.0 | -10.0 |" in md
    ext_report.main(["--exp", "rl", "--root", root])
    rep = open(f"{root}/BAO_CAO_RL.md", encoding="utf-8").read()
    assert "So sánh trực tiếp V và V̄σ" in rep and "### kitchen-partial-v0 · stride 1" in rep


def test_rl_report_keeps_strides_apart(tmp_path):
    root = str(tmp_path)
    for st, sc in (("stride1", 80.0), ("stride4", 100.0)):
        _w(f"{root}/eval/kitchen-partial-v0/{st}/seed100/mcss_raw_N500.summary.json",
           dict(arm="mcss_raw_N500", n=100, mean_score=sc))
    ext_report.main(["--exp", "rl", "--root", root])
    md = open(f"{root}/BAO_CAO_RL.md", encoding="utf-8").read()
    s1, s4 = md.index("· stride 1"), md.index("· stride 4")
    assert "#### seed100" in md[s1:s4] and "80.0" in md[s1:s4] and "100.0" not in md[s1:s4]
    assert "100.0" in md[s4:]


def test_rl_seed_table_with_core_seeds(tmp_path):
    """Seed 100 has every arm; seeds 50 and 150 only the six main arms (PART = "core")."""
    root = str(tmp_path)
    ev = f"{root}/eval/kitchen-partial-v0/stride1"
    full = {"mcss_raw_N10": 80.8, "mcss_raw_N500": 69.2, "mcss_rs_N10_s0.05_M4": 81.8, "mcss_rs_N500_s0.05_M4": 71.5,
            "mcss_rs_N500_s0.05_M1": 70.0, "lidar_raw_N1_K150_lam1000_sc1_te0.2": 60.0,
            "lidar_rs_N1_K150_lam1000_sc1_te0.2_s0.05_M4": 64.0, "smc_raw_N8_lfk100": 50.0, "smc_rs_N8_s0.05_M4_lfk100": 55.0}
    core = ("mcss_raw_N500", "mcss_rs_N500_s0.05_M4", "lidar_raw_N1_K150_lam1000_sc1_te0.2",
            "lidar_rs_N1_K150_lam1000_sc1_te0.2_s0.05_M4", "smc_raw_N8_lfk100", "smc_rs_N8_s0.05_M4_lfk100")
    for seed, tags, shift in (("seed100", full, 0.0), ("seed50", core, 2.0), ("seed150", core[:4], -2.0)):
        for tag in tags:
            _w(f"{ev}/{seed}/{tag}.summary.json", dict(arm=tag, n=100, mean_score=full[tag] + shift))
    md = "\n".join(ext_report.rl_seed_table(ev))
    assert "| cặp | seed 50 | seed 100 | seed 150 | trung bình |" in md
    # MCSS: seeds 71.2/73.5, 69.2/71.5, 67.2/69.5 -> mean 69.2 / 71.5 / +2.3 (rounded from 2.3)
    assert "| MCSS N = 500: V / V̄σ / hiệu | 71.2 / 73.5 / +2.3 | 69.2 / 71.5 / +2.3 | 67.2 / 69.5 / +2.3 | 69.2 / 71.5 / +2.3 |" in md
    # SMC is missing in seed 150: the mean uses the 2 seeds that have both arms
    assert "| SMC: thô / RS / hiệu | 52.0 / 57.0 / +5.0 | 50.0 / 55.0 / +5.0 | – | 51.0 / 56.0 / +5.0 (2 seed) |" in md
    ext_report.main(["--exp", "rl", "--root", root])
    rep = open(f"{root}/BAO_CAO_RL.md", encoding="utf-8").read()
    assert "±" not in rep
    assert rep.index("Bảng chính (từng seed)") < rep.index("#### seed50") < rep.index("#### seed100") < rep.index("#### seed150")
    s100 = rep[rep.index("#### seed100"):rep.index("#### seed150")]
    assert "| argmax V ở N tốt nhất, chọn trên test (nghiêng về baseline; N = 10) | 80.8 | +9.3 |" in s100
    assert "| argmax V̄σ ở N tốt nhất, chọn trên test (N = 10) | 81.8 | +10.3 |" in s100
    s50 = rep[rep.index("#### seed50"):rep.index("#### seed100")]
    assert "(seed50;" in s50 and "Đối chứng ở N = 500" not in s50 and "N tốt nhất" not in s50


def test_sr_report(tmp_path):
    root = str(tmp_path)
    _w(f"{root}/realsr/base/seed100_summary.json", dict(n=100, **ext_report.PAPER_REALSR))
    _w(f"{root}/S0_checks.json", {"clipiqa_in_seesr_env_ok": True})
    _w(f"{root}/S1_noise_response.json", {"results": {"clipiqa": {
        "0": {"mean": 0.7, "spearman_vs_clean": 1.0}, "0.016": {"mean": 0.6, "spearman_vs_clean": 0.9}}}})
    _w(f"{root}/dev30/sr_analysis.json", {
        "best_of_n": {"first (no selection)": {"n": 30, "guide_raw": 0.6, "clipiqa": 0.6, "qalign_4bit": 3.5, "dists": 0.2},
                      "raw": {"n": 30, "guide_raw": 0.8, "clipiqa": 0.8, "qalign_4bit": 3.4, "dists": 0.22},
                      "rs_0.016": {"n": 30, "guide_raw": 0.75, "clipiqa": 0.75, "qalign_4bit": 3.6, "dists": 0.2}},
        "mechanism": {"kendall_raw_rs": {"rs_0.008": 0.8, "rs_0.016": 0.6}, "top1_retention_raw": {"rs_0.016": 0.3},
                      "top1_retention_rs": {"rs_0.016": 0.5}, "hf_bias_spearman": {"rs_0.016": 0.1}, "flip_rate": 0.5,
                      "lead_A_over_B_flipped": {"raw": 0.02}, "pct_A_ahead_flipped": {"raw": 100.0},
                      "abs_spearman_guide_vs_heldout": {"maniqa": 0.5, "musiq": 0.8}},
        "arms": {"lidar_raw_sc3_seed100": {"n": 10, "clipiqa": 0.7, "dists": 0.2},
                 "lidar_raw_sc12.5_seed100": {"n": 10, "clipiqa": 0.85, "dists": 0.25}}})
    ext_report.main(["--exp", "sr", "--root", root])
    md = open(f"{root}/BAO_CAO_SR.md", encoding="utf-8").read()
    assert "G1: **ĐẠT**" in md
    assert "≈2/255" in md
    rows = {l.split("|")[1].strip(): l for l in md.splitlines() if l.startswith("| G")}
    assert "**ĐẠT**" in rows["G2"] and "**ĐẠT**" in rows["G3"] and "**ĐẠT**" in rows["G4"]
    assert "KHÔNG ĐẠT" in rows["G5"] and "MUSIQ" in rows["G5"]
    assert "Chưa có `realsr/sr_analysis.json`" in md


def test_empty_roots(tmp_path):
    for exp in ("rl", "sr"):
        ext_report.main(["--exp", exp, "--root", str(tmp_path)])
    assert os.path.exists(tmp_path / "BAO_CAO_RL.md") and os.path.exists(tmp_path / "BAO_CAO_SR.md")
