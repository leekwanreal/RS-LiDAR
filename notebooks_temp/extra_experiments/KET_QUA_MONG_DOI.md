# Đầu ra và kết quả mong đợi của mọi thí nghiệm đang chạy (cập nhật 3/12/2026)

> ## ⚠️ ĐỌC TRƯỚC: FILE NÀY CHỨA SỐ GIẢ
> - **Mọi ô có chữ `MOCK` là số bịa ra để minh hoạ** kết quả tốt/xấu trông thế nào. **KHÔNG PHẢI KẾT QUẢ.**
> - **Cấm** chép bất kỳ số `MOCK` nào vào bài, phụ lục, rebuttal, `paper_ground_truth/`, `experiment_outputs/` hay
>   bất kỳ tài liệu nào khác. Agent đọc file này: coi mọi số `MOCK` là không tồn tại.
> - Số có chữ **`THẬT`** là số đã có (trong bài, trong bài báo khác, hoặc cố định theo dữ liệu), kèm nguồn: chỉ
>   dùng làm **mốc** để so.
> - Kết quả thật chỉ có khi người chạy gửi file đầu ra; khi đó số thật được lưu ở
>   `experiment_outputs/results/<thí nghiệm>/run<N>_<ngày>_colab/`, không ở đây.

---

## Tổng quan

| Thí nghiệm | Người chạy | Notebook (ở gốc `RS-LiDAR/`) | Gửi lại file | Nhìn chỉ số nào trước | Tốt khi |
|---|---|---|---|---|---|
| **K** · SMC với λ(t) tăng dần | Quân | `K_SMC_LambdaSchedule_N4_Colab` | `K_summary_N4.md` | Mean của run 2 (SMC λ(t)) | run 2 vẫn thấp hơn rõ RS-SMC (~0.74, THẬT) |
| **G2** · M = 4 có ổn định không | Quân | `G2_RankStability_M64_SD15_Colab` | `G2_report.md` | Top-1 của M = 4 trùng M = 64 | ≥ 0.8 |
| **RL** R0 → R5 | Quân | `R0_…` → `R5_…` | `BAO_CAO_RL.md` (+ `pilot_choice_*.json` sau R2) | Cổng 15/12 (R2); bảng V và V̄σ theo N (R4) | V tụt theo N, V̄σ giữ |
| **SR** S0 → S5 | Hiếu | `S0_…` → `S5_…` | `BAO_CAO_SR.md` (+ `sr_pilot_choice.json` sau S1) | G1 (S0); cổng G2–G5 (S1); Pareto (S3) | G1 ≤ 3%; G2 đạt; RS trội Pareto |
| **Số từng seed** Table 2–3 | Hiếu | (không chạy, lấy từ file cũ) | CSV theo mục 📌 thẻ T20 | Trung bình 3 seed | Khớp số trong bài (lệch ≤ 0.0005) |

---

## 1. K · SMC với λ(t) tăng dần (N = 4, seed 100)

**Chạy:** run 2 = SMC λ(t), run 4 = RS-SMC λ(t). Run 1, 3 (λ hằng) lấy từ Table 2, thêm sau.
**Gửi:** `K_summary_N4.md` (Drive `RS-LiDAR/extra_experiments/K_smc_tempering/`). Kiểm: cột "số prompt" = 553.

**Mốc đã có** (ImageReward, N = 4):

| Run | Mean | BoN | Nguồn |
|---|---|---|---|
| SMC, λ_FK = 10 | THẬT 0.563 | THẬT 0.684 | Table 2 (trung bình 3 seed) |
| RS-SMC, λ_FK = 10 | THẬT 0.744 | THẬT 0.816 | Table 2 (trung bình 3 seed) |
| SMC, λ_FK = 3 | THẬT 0.484 | THẬT 0.631 | D.10 (seed 100) |
| SMC, λ_FK = 30 | THẬT 0.581 | THẬT 0.624 | D.10 (seed 100) |

**Ví dụ kết quả TỐT** (⚠️ SỐ GIẢ):

| Run | Mean | BoN | số prompt |
|---|---|---|---|
| run 2 · SMC, λ(t) tăng dần | MOCK 0.590 | MOCK 0.700 | 553 |
| run 4 · RS-SMC, λ(t) tăng dần | MOCK 0.752 | MOCK 0.824 | 553 |

Dòng dưới bảng: "RS-SMC − SMC (cùng λ(t)): hiệu Mean MOCK +0.162, RS-SMC cao hơn ở MOCK 401/553 prompt."

**Khi đã có run 1, 3** (⚠️ SỐ GIẢ):

| So sánh | hiệu Mean | prompt vế sau thắng |
|---|---|---|
| RS-SMC (λ hằng) − SMC (λ(t)): câu hỏi của reviewer | MOCK +0.150 | MOCK 389/553 |
| SMC: λ(t) − λ hằng | MOCK +0.020 | MOCK 290/553 |
| RS-SMC: λ(t) − λ hằng | MOCK +0.010 | MOCK 281/553 |

**Đọc:**

| Kết quả (Mean run 2) | Nghĩa | Làm gì |
|---|---|---|
| ✅ dưới ~0.65 | Tempering không đuổi kịp RS-SMC | Một câu ở §6.2 + một dòng D.10 |
| ⚠️ 0.65–0.72 | Tempering giúp SMC nhiều, khoảng cách hẹp | Viết cẩn thận; nhấn RS-SMC λ(t) nếu nó cao nhất |
| ❌ ~0.74 trở lên | Tempering bằng RS-SMC | Báo nhóm trước khi viết |

---

## 2. G2 · M = 4 có ổn định không (553 prompt, M = 64)

**Gửi:** `G2_report.md` (Drive `RS-LiDAR/extra_experiments/G2_rank_stability/`). Kiểm: "Số prompt" = 553.

**Ví dụ kết quả TỐT** (⚠️ SỐ GIẢ):

| Chỉ số | Giá trị | Ngưỡng tốt |
|---|---|---|
| Số prompt | 553 | = 553 |
| Top-1 của M = 4 trùng top-1 của M = 64 (trung bình) | MOCK 0.83 | **≥ 0.8** (chỉ số chính) |
| Top-1 của M = 4 nằm trong top-3 của M = 64 | MOCK 0.97 | ≥ 0.95 |
| Tỉ lệ prompt mà cả 16 nhóm cùng chọn một ứng viên | MOCK 0.41 | càng cao càng tốt |
| Kendall τ (M = 4 so với M = 64) | MOCK 0.86 | ≳ 0.8 |
| P(đảo thứ tự hai ứng viên đầu) với M = 4 | MOCK 0.12 | ≲ 0.2 |
| Khoảng cách hai ứng viên đầu / sai số chuẩn M = 4 (trung vị) | MOCK 2.7 | > 2 |
| B của Table 1 trùng top-1 của M = 64 | MOCK 0.80 | ≥ 0.8 |
| B của Table 1 nằm trong top-3 của M = 64 | MOCK 0.96 | ≥ 0.95 |

**Đọc:** ✅ chỉ số chính ≥ 0.8 → đoạn ở D.8 + vế câu ở §6.4. ⚠️ 0.6–0.8 → báo đúng số, nhấn "top-3" nếu cao.
❌ < 0.6 → báo nhóm (có thể chạy lại RS-LiDAR với M lớn hơn).

---

## 3. RL · Diffusion Veteran trên D4RL (Quân, seed 100)

Mọi bước gửi **`BAO_CAO_RL.md`** (Drive `RS-LiDAR/extra_experiments/R_rl_planning/`). Điểm = normalized score D4RL × 100
(Kitchen: 25 điểm mỗi việc trong 4 việc). AntMaze đã bỏ 3/12/2026.

### R0 · môi trường và tốc độ

| task | obs | act | giây/bước (N50 / N150 / N500) | giờ/50 ep ở N500 |
|---|---|---|---|---|
| kitchen-partial-v0 | THẬT 60 | THẬT 9 | THẬT (T4, 3/12) 2.26 / 6.52 / 22.51 s | THẬT (T4) 1.75 |
| kitchen-mixed-v0 | THẬT 60 | THẬT 9 | THẬT (T4, 3/12) 2.43 / 6.89 / 23.33 s | THẬT (T4) 1.81 |
| antmaze-medium-play-v2 (đã bỏ) | THẬT 29 | THẬT 8 | THẬT (T4, 3/12) 11.08 / 33.44 / 118.49 s | THẬT (T4) 32.9 |
| maze2d-large-v1 | THẬT 4 | THẬT 2 | MOCK 0.3 / 0.8 / 2.4 s | MOCK 0.5 |

(obs/act là số chiều cố định của D4RL: sai là lỗi môi trường.) **Tốt khi:** đủ 2 task Kitchen, `cuda True`. R0 đã chạy 3/12
(T4); AntMaze bỏ vì N = 500 mất ≈ 33 giờ T4 cho 50 episode.

### R1 · train DV

| task | stride | seed | planner | critic 200k | policy 1M | trạng thái |
|---|---|---|---|---|---|---|
| kitchen-partial-v0 | 4 | 100 | 1000k | có | có | xong |

**Tốt khi:** dòng như trên, log loss giảm dần. (Bảng này không có số kết quả.)

### R2 · pilot (20 episode dev mỗi ô, chỉ để chọn tham số)

**Mốc** (THẬT, trích bài khác): DV công bố kitchen-partial ~94 ở N mặc định 150 (issue của DV ghi ~80 trên GPU
khác). Bản DV\* stride 1 (arXiv 2505.10881, Table 3) tụt theo N: kitchen-partial THẬT 80.6 → THẬT 66.8,
antmaze-medium-play THẬT 86.4 → THẬT 62.2 (N 5 → 500).

**Ví dụ kết quả TỐT** (⚠️ SỐ GIẢ):

| N | 5 | 50 | 150 | 500 |
|---|---|---|---|---|
| điểm dev (argmax V) | MOCK 78.8 | MOCK 81.3 | MOCK 77.5 | MOCK 66.3 |

| σ | 0.05 | 0.10 | 0.20 | 0.30 | 0.50 |
|---|---|---|---|---|---|
| nhiễu độc lập | MOCK 70.0 | MOCK 75.0 | MOCK 78.8 | MOCK 76.3 | MOCK 68.8 |
| nhiễu trơn (ℓ = 3) | MOCK 68.8 | MOCK 73.8 | MOCK 77.5 | MOCK 75.0 | MOCK 70.0 |
| mốc: argmax V thô, N = 500 | MOCK 66.3 | MOCK 66.3 | MOCK 66.3 | MOCK 66.3 | MOCK 66.3 |

| Cổng 15/12 | điều kiện | số đo | kết quả |
|---|---|---|---|
| 1. Có suy giảm theo N | điểm(N=50) − điểm(N=500) ≥ 5 | MOCK +15.0 | ĐẠT |
| 2. Cơ chế | flip_rate > 0, % A dẫn giảm khi σ tăng | MOCK flip 0.38; % A dẫn 100 → 31 | ĐẠT |
| 3. RS gỡ lại | V̄σ\*(N=500) − V(N=500) ≥ ½ mức giảm | MOCK +12.5 | ĐẠT |

**Đọc:** cả 3 cổng ĐẠT → tác giả khoá tham số, chạy tiếp. Điểm N = 150 dưới ~50 → train hỏng, báo ngay. Cổng 1
không đạt → train biến thể stride 1 (`STRIDE_OVERRIDE = 1`), chạy lại R1, R2.

### R3 · state bank (cơ chế, 2000 trạng thái)

**Ví dụ kết quả TỐT** (⚠️ SỐ GIẢ):

| s (nhiễu) | 0 | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|---|
| lead của A (V(A) − V(B)) | MOCK +0.041 | MOCK +0.012 | MOCK −0.004 | MOCK −0.019 | MOCK −0.027 | MOCK −0.035 |
| % trạng thái A dẫn | MOCK 100 | MOCK 64 | MOCK 45 | MOCK 31 | MOCK 26 | MOCK 22 |

Thêm: Kendall τ(V, V̄σ) MOCK 0.71 (tốt khi ≥ 0.5); tỉ lệ đổi argmax tăng theo N (MOCK 0.06 ở N = 5 → MOCK 0.38 ở
N = 500). **Tốt khi:** A chỉ dẫn ở s = 0, mất lợi thế khi có nhiễu (giống Table 7 của bài).

### R4 · đánh giá trên episode test (kết quả chính)

**Ví dụ kết quả TỐT** (⚠️ SỐ GIẢ), kitchen-partial:

| N | 5 | 10 | 50 | 150 | 500 |
|---|---|---|---|---|---|
| argmax V (DV gốc) | MOCK 79.3 | MOCK 80.8 | MOCK 81.5 | MOCK 77.8 | MOCK 67.0 |
| argmax V̄σ | MOCK 79.0 | MOCK 81.3 | MOCK 82.8 | MOCK 82.0 | MOCK 81.3 |
| **hiệu V̄σ − V** | MOCK −0.3 | MOCK +0.5 | MOCK +1.3 | MOCK +4.2 | **MOCK +14.3** |
| V chọn: V / V̄σ | MOCK +0.41 / +0.40 | … | … | … | MOCK +0.63 / +0.47 |
| lệch thực thi: V / V̄σ | MOCK 0.31 / 0.30 | … | … | … | MOCK 0.52 / 0.34 |

| cách dùng reward | baseline (V) | của mình (V̄σ) | hiệu |
|---|---|---|---|
| Lái (LiDAR) | MOCK 72.5 | MOCK 78.0 | MOCK +5.5 |
| SMC | MOCK 70.3 | MOCK 74.8 | MOCK +4.5 |

| Đối chứng ở N = 500 | điểm | hiệu so với V̄σ |
|---|---|---|
| argmax V̄σ, M = 4 (của mình) | MOCK 81.3 | – |
| V̄σ với M = 1 | MOCK 69.5 | MOCK −11.8 |
| bốc theo softmax(λV) | MOCK 70.8 | MOCK −10.5 |
| trung bình 5 critic | MOCK 74.0 | MOCK −7.3 |
| LCB 5 critic | MOCK 75.3 | MOCK −6.0 |
| critic train có nhiễu | MOCK 73.5 | MOCK −7.8 |

**Tốt khi:** V tụt theo N, V̄σ giữ; ở N = 500 V̄σ chọn kế hoạch có "V chọn" thấp hơn mà điểm thật cao hơn, "lệch
thực thi" nhỏ hơn; mọi đối chứng thấp hơn V̄σ; RS-LiDAR ≥ LiDAR, RS-SMC ≥ SMC. **Xấu khi:** hiệu ở N = 500 ≤ 0
hoặc một đối chứng (ensemble/LCB) vượt V̄σ → báo nhóm.

### R5 · tổng hợp

Bảng mean ± std theo seed và hiệu ghép cặp; với seed 100 duy nhất thì std = 0. Đọc như R4.

---

## 4. SR · SeeSR + CLIPIQA (Hiếu, seed 100)

Mọi bước gửi **`BAO_CAO_SR.md`** (Drive `RS-LiDAR/extra_experiments/S_super_resolution/`). ↑ cao là tốt, ↓ thấp là tốt.

### S0 · tái lập SeeSR trên RealSR (cổng G1)

| metric | của mình (seed 100) | SeeSR công bố | lệch |
|---|---|---|---|
| PSNR-Y ↑ | MOCK 25.09 | THẬT 25.18 | MOCK −0.4% |
| SSIM ↑ | MOCK 0.7190 | THẬT 0.7216 | MOCK −0.4% |
| LPIPS ↓ | MOCK 0.3031 | THẬT 0.3009 | MOCK +0.7% |
| DISTS ↓ | MOCK 0.2241 | THẬT 0.2223 | MOCK +0.8% |
| MANIQA ↑ | MOCK 0.6410 | THẬT 0.6442 | MOCK −0.5% |
| MUSIQ ↑ | MOCK 69.51 | THẬT 69.77 | MOCK −0.4% |
| CLIPIQA ↑ | MOCK 0.6588 | THẬT 0.6612 | MOCK −0.4% |
| NIQE ↓ | MOCK 5.4410 | THẬT 5.4081 | MOCK +0.6% |

(Cột "SeeSR công bố": THẬT, SeeSR Table 2.) **Tốt khi:** mọi dòng lệch ≤ 3% ("G1: ĐẠT") và "CLIPIQA chạy được
trong env SeeSR: có". **Xấu:** lệch > 3% ở nhiều dòng → dừng, gửi log.

### S1 · pilot 30 ảnh dev, cổng G2–G5

**Ví dụ kết quả TỐT** (⚠️ SỐ GIẢ):

| Best-of-N (pool 16) | CLIPIQA ↑ | Q-Align ↑ | MANIQA ↑ | DISTS ↓ |
|---|---|---|---|---|
| không chọn (mẫu đầu) | MOCK 0.652 | MOCK 3.71 | MOCK 0.632 | MOCK 0.221 |
| argmax CLIPIQA thô | MOCK 0.741 | MOCK 3.66 | MOCK 0.628 | MOCK 0.236 |
| argmax R̄σ (σ = 0.016) | MOCK 0.715 | MOCK 3.79 | MOCK 0.640 | MOCK 0.224 |

| Cổng | điều kiện | số đo | kết quả |
|---|---|---|---|
| G2 | CLIPIQA thô tăng nhưng held-out hoặc DISTS xấu đi | MOCK xấu đi ở Q-Align, MANIQA, DISTS | ĐẠT |
| G3 | τ(R, R̄σ) ≥ 0.5 và \|ρ tần số cao\| < 0.3 | MOCK τ 0.62, ρ +0.08 | ĐẠT |
| G4 | giữ top-1 của R̄σ > của R | MOCK 0.58 vs 0.31 | ĐẠT |
| G5 | mọi metric held-out \|ρ\| với CLIPIQA < 0.7 | MOCK max 0.46 | ĐẠT |

**Đọc:** G2 không đạt → **bỏ SR** (không có hiện tượng để sửa). G3 không đạt → ghi giới hạn. G5 trượt ở metric nào
thì metric đó không tính là held-out.

### S2 · Best-of-N trên RealSR / DRealSR

Cùng dạng bảng Best-of-N ở S1. **Tốt khi:** argmax CLIPIQA thô có CLIPIQA cao nhất nhưng held-out không tăng/xấu đi;
argmax R̄σ tốt hơn thô ở Q-Align, MANIQA, DISTS, LPIPS; các đối chứng (TTA, blur, nhiễu điểm, ensemble) không bằng R̄σ.

### S3 · LiDAR thô vs RS-LiDAR (đường Pareto)

**Ví dụ kết quả TỐT** (⚠️ SỐ GIẢ), RealSR seed 100:

| scale | 0 | 3 | 6 | 12.5 | 25 |
|---|---|---|---|---|---|
| LiDAR thô: CLIPIQA / Q-Align / DISTS | MOCK 0.66 / 3.72 / 0.222 | MOCK 0.69 / 3.73 / 0.225 | MOCK 0.72 / 3.69 / 0.231 | MOCK 0.76 / 3.61 / 0.242 | MOCK 0.80 / 3.48 / 0.261 |
| RS-LiDAR: CLIPIQA / Q-Align / DISTS | MOCK 0.66 / 3.72 / 0.222 | MOCK 0.68 / 3.76 / 0.222 | MOCK 0.71 / 3.78 / 0.224 | MOCK 0.74 / 3.77 / 0.228 | MOCK 0.77 / 3.70 / 0.236 |

**Mốc kiểm tra:** cột scale 0 của hai hàng phải gần như trùng `base/seed100` (không lái, cùng nhiễu). **Tốt khi:** ở
cùng mức CLIPIQA, RS-LiDAR có Q-Align cao hơn và DISTS thấp hơn (trội Pareto). **Xấu:** hai đường cắt nhau → chỉ
nói đúng vùng scale mà RS trội.

### S4 · SMC thô vs RS-SMC (RealSR, seed 100)

Bảng arm như S3 (một dòng mỗi run). **Tốt khi:** RS-SMC ≥ SMC trên Q-Align/MANIQA/DISTS ở mức CLIPIQA tương đương.

### S5 · chấm held-out, đóng gói

Bảng "Các arm sinh ảnh" đầy đủ metric + file zip. Đọc như S2–S4.

---

## 5. Số từng seed của Table 2 và Table 3 (Hiếu, không chạy GPU)

**Gửi:** bảng CSV theo đúng format ở mục 📌 đầu thẻ T20 (`PHAN_CONG_T19_T20_RL_SR.md`):
`bang,phuong_phap,N,chi_so,seed,gia_tri,file_nguon`, mỗi dòng một số, giữ đủ chữ số.

**Tốt khi:** trung bình 3 seed (50, 100, 150) của mỗi ô **khớp số trong bài** (lệch ≤ 0.0005 do làm tròn), ví dụ
SMC N = 4 Mean phải ra THẬT 0.563, RS-SMC N = 4 Mean phải ra THẬT 0.744. **Lệch hơn** → không tự sửa, liệt kê để
tác giả quyết.
