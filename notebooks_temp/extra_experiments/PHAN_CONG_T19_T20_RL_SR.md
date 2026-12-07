# Phân công mở rộng miền mới: T19 (Quân · RL) và T20 (Hiếu · super-resolution)

> Thầy yêu cầu 2/12: bài phải có thí nghiệm **ngoài text-to-image**. Bản phân công 3/12/2026. Code đã có trên `main`; notebook trong `R_rl_planning/` và `S_super_resolution/` (bản sao ở gốc `RS-LiDAR/`).

**Mục lục:** [T19 · Quân · RL](#t19) · [T20 · Hiếu · SR](#t20) · [Vào bài như thế nào](#vào-bài-như-thế-nào). Cách chạy notebook chung: [mục 3 của README](README.md#3-cách-chạy-một-notebook).

**Ý tưởng chung.** Bài chỉ ra: khi chọn hoặc lái mẫu theo một reward **học được**, phương pháp hay chọn trúng mẫu có **điểm ảo** (cao đúng tại chỗ đó, xê dịch một chút là tụt). R̄σ = trung bình reward trên M = 4 bản nhiễu sửa được lỗi này. T19 và T20 kiểm tra điều đó ở miền khác, và **chấm bằng ground truth**, không chấm bằng reward đã dùng để chọn:

| | T19 · RL · **Quân** | T20 · Super-resolution · **Hiếu** |
|---|---|---|
| Mô hình | Diffusion Veteran (DV): sinh **kế hoạch** (chuỗi trạng thái tương lai của robot) | SeeSR: phóng ảnh 128 → 512 |
| Reward dùng để chọn/lái | critic V của DV | CLIPIQA |
| Ground truth để chấm | **return thật của môi trường** (điểm D4RL) | **ảnh HR gốc** (PSNR, SSIM, LPIPS, DISTS) + metric khác họ (Q-Align, MANIQA…) |
| Hiện tượng cần thấy | N càng lớn, argmax V càng chọn kế hoạch V ảo → điểm thật **giảm** | Chọn/lái theo CLIPIQA đẩy CLIPIQA lên nhưng ảnh không tốt hơn thật |
| Mong đợi với R̄σ | Điểm không giảm theo N (hoặc giảm ít hơn hẳn) | Ở cùng mức CLIPIQA: Q-Align cao hơn, DISTS thấp hơn |

**Seed: hướng dẫn này chỉ cho seed 100.** Seed 50 và 150 mỗi người tự chạy sau, khi seed 100 đã xong.

**Hạn:** cổng RL **15/12/2026**; chốt số **12/1/2027** (đăng ký abstract 14/1, nộp bài 22/1).

**Báo cáo dễ đọc.** Cuối mọi notebook có cell **"Báo cáo dễ đọc"**: tạo lại `BAO_CAO_RL.md` (trong `MyDrive/RS-LiDAR/extra_experiments/R_rl_planning/`) hoặc `BAO_CAO_SR.md` (trong `.../S_super_resolution/`) và hiện ngay trong notebook. Báo cáo gom mọi kết quả đã có, giải thích từng bảng, ghi rõ metric nào cao là tốt và **tự chấm các cổng** (ĐẠT / KHÔNG ĐẠT / chưa đủ dữ liệu). **Sau mỗi bước, gửi nhóm file báo cáo này** (thay cho ảnh chụp từng JSON).

**Pre-registration.** Tham số chọn ở pilot (R2, S1) phải được ghi và khoá vào `experiment_outputs/results/{R_rl_planning,S_super_resolution}/*_preregistration.json` **trước** khi chạy phần test (R4; S2–S5). Người khoá: tác giả, ngay khi nhận báo cáo pilot. **Không chạy phần test trước khi được báo "đã khoá".**

**Chuẩn bị chung (một lần).** Như [mục 2.1 của README](README.md#21-dùng-chung-google-drive-bắt-buộc): lối tắt `RS-LiDAR` trong Drive của mình. Không cần HF token. Lần đầu mỗi notebook tự dựng môi trường riêng (RL: Python 3.9 + MuJoCo; SR: Python 3.10 + SeeSR) rồi nén lưu lên `RS-LiDAR/envs/`; các lần sau chỉ giải nén vài phút.

| Người | GPU | Giờ GPU (ước, đo lại ở R0/S0) | Unit (L4 1.94/giờ) | Drive |
|---|---|---|---|---|
| Quân (T19) | L4 | ~40–60 h: train 3 lần (3 task, seed 100) + critic phụ + pilot + đánh giá | ~80–120 | ~5–10 GB |
| Hiếu (T20) | L4 | ~15–25 h | ~30–50 | ~20–25 GB (trọng số SeeSR/RAM ~12 GB + ảnh) |

T19 tốn nhiều giờ GPU hơn. Nếu tài khoản mở được 2 phiên cùng lúc thì Quân chạy song song: một phiên train (R1) task tiếp theo trong khi phiên kia chạy pilot/đánh giá.

---

<a id="t19"></a>
## T19 · Quân · RL: Diffusion Veteran trên D4RL

| | |
|---|---|
| 👤 Người chạy | **Quân** |
| 🧪 Thí nghiệm | RS cho lập kế hoạch bằng diffusion (Diffusion Veteran), chấm bằng điểm D4RL |
| 📓 Notebook | [`R_rl_planning/`](R_rl_planning/): R0 → R1 → R2 → (khoá) → R1 critic phụ → R3 → R4 → (lặp cho 2 task còn lại) → R5 |
| 🖥️ GPU | **L4** |
| ⏱️ Thời gian | Xem từng bước; tổng ~40–60 h L4 |
| 🔗 Cần xong trước | — |
| 📤 Nộp lại | `BAO_CAO_RL.md` sau **mỗi** bước Q1–Q7; sau Q3 thêm file `pilot_choice_kitchen-partial-v0_stride<m>.json` |

**🎯 Mục tiêu.** Mỗi bước, DV sinh N kế hoạch, critic V chấm, chọn kế hoạch V cao nhất, thực hiện một hành động rồi lập lại. V là mạng học được nên **có thể bị lừa**: N càng lớn càng dễ gặp kế hoạch vô lý mà V chấm cao. Câu hỏi: (1) điểm thật có giảm khi N tăng không; (2) chọn bằng V̄σ có giữ được điểm không; (3) vì sao (cơ chế); (4) các cách "chữa" khác (ensemble, pessimism, train có nhiễu, chỉnh nhiệt độ) có làm được như vậy không.

**Task:** `kitchen-partial-v0`, `kitchen-mixed-v0` (robot làm 4 việc trong bếp, mỗi việc 25 điểm). AntMaze đã bỏ (3/12/2026): R0 đo N = 500 mất ≈ 33 giờ T4 cho 50 episode. Điểm là normalized score D4RL × 100.

**Tham số (đã đặt sẵn trong notebook):**

| Thành phần | Giá trị |
|---|---|
| DV | cấu hình gốc; planner DDIM 20 bước; train 1M bước, critic lấy checkpoint 200k |
| N (số kế hoạch ứng viên) | mặc định DV 150 (Kitchen); lưới {5, 10, 50, 150, 500} |
| R̄σ | M = 4; σ theo đơn vị std của trạng thái chuẩn hoá; pilot σ ∈ {0.05, 0.1, 0.2, 0.3, 0.5} cho **hai loại nhiễu**: độc lập từng ô (như bài) và trơn theo thời gian (ℓ = 3 bước kế hoạch, kế hoạch nhiễu không bị giật). Pilot tự chọn loại tốt hơn trên dev (hoà thì giữ độc lập); R3, R4 tự đọc lựa chọn này |
| LiDAR | K = 150 kế hoạch lookahead (DDIM 5 bước); pilot λ ∈ {10, 100, 1000} × scale ∈ {0.1, 0.3, 1}; lái khi t > 0.2 |
| SMC | 8 particle, resample bước 4, 8, 12, 16 + cuối; pilot λ_FK ∈ {1, 10, 100} |
| Episode | dev (chọn tham số): id 900000–900019, 20 episode mỗi ô; test: id 0–99 (Kitchen) |
| Seed | train **100**; seed đánh giá cố định 100 (mọi phương pháp chạy trên **đúng cùng** các episode → so sánh ghép cặp) |

λ, scale, λ_FK được chọn sao cho **baseline thô** tốt nhất, rồi RS dùng nguyên: baseline được lợi thế.

**▶ Các bước**

Mọi notebook: upload lên Colab, **L4**, **Run all**. Bị ngắt thì Run all lại: train lưu mỗi 10k bước, đánh giá lưu theo episode, phần đã xong tự bỏ qua. Chỉ sửa các biến ghi trong bảng.

| Bước | Notebook | Sửa gì | Làm gì | Thời gian (ước) |
|---|---|---|---|---|
| **Q1** | `R0_EnvSetup_Smoke_Colab` | — | Dựng môi trường D4RL, chạy thử 4 task, đo thời gian lập kế hoạch ở N = 50/150/500 | ~30 phút lần đầu |
| **Q2** | `R1_TrainDV_Colab` | (mặc định) `TASK = "kitchen-partial-v0"`, `SEED = 100` | Train DV: planner + critic V + inverse dynamics | 4–8 h |
| **Q3** | `R2_Pilot_Params_Colab` | — | Pilot trên episode dev: điểm theo N, state bank, chọn σ\* và loại nhiễu (độc lập / trơn), λ/scale LiDAR, λ_FK SMC. **Cổng 15/12** | vài giờ (thêm 5 cấu hình nhiễu trơn ở N = 500) |
| ⏸ | — | — | **Gửi `BAO_CAO_RL.md` + `pilot_choice_*.json`, chờ tác giả khoá pre-registration** | — |
| **Q4** | `R1_TrainDV_Colab` | `TRAIN_MAIN = False`, `TRAIN_EXTRA_CRITICS = True` (σ\* tự lấy từ `pilot_choice` cùng stride) | Train 5 critic phụ (4 ensemble + 1 có nhiễu) cho các đối chứng | ~5 × 30–60 phút |
| **Q5** | `R3_StateBank_Colab` rồi `R4_FullEval_Colab` | `TASK`, `SEED = 100`; R4 thêm `PART` (`"A"` và `"B"` ở 2 phiên song song, hoặc `"all"`) | R3: cơ chế trên ≤ ~560 trạng thái (20 episode dev). R4: mọi phương pháp trên episode test; phần A (MCSS theo N, RS M = 1, softmax) chạy được trước Q4 | R3 15–60 phút; R4 mỗi phần ~17 h T4 |
| **Q6** | lặp Q2 → Q4 → Q5 | `kitchen-mixed-v0` (`SEED = 100`) | Đủ seed 100 của cả 2 task | |
| **Q7** | `R5_Analyze_Colab` | — | Tổng hợp mọi task-seed đã có, nén lưu trữ | CPU, vài phút |

Nếu cổng 15/12 chọn biến thể stride 1 (xem bảng 📊): đặt `STRIDE_OVERRIDE = 1` ở **mọi** notebook R1–R4 từ đó về sau.

**⏸ Chỗ cần xem sau mỗi bước** (đều có trong `BAO_CAO_RL.md`):
- **Q1:** mục 1 của báo cáo: bảng `task · obs · act · chiều hằng · giây/bước · giờ/50 ep`. Đã chạy 3/12 (T4): đủ 2 task Kitchen, obs 60 / act 9.
- **Q2, Q4:** mục 2: dòng của task-seed vừa train có `planner 1000k`, `critic 200k: có`, `policy 1M: có`, trạng thái `xong`; sau Q4 cột `critic thêm` = `s1, s2, s3, s4, s9`. Log train in loss giảm dần.
- **Q3:** mục 3 (bảng điểm theo N, bảng σ, lưới LiDAR, bảng SMC, **bảng Cổng 15/12**) và mục 4 (state bank).
- **Q5, Q6:** mục 4 (state bank của task-seed) và mục 5 (bảng từng phương pháp).
- **Q7:** mục 5: bảng tổng hợp theo task và bảng so sánh ghép cặp.

**📦 Đầu ra** (trên Drive, `extra_experiments/R_rl_planning/`)

| File | Ý nghĩa |
|---|---|
| `R0_smoke.json` | Số chiều, thời gian lập kế hoạch theo N |
| `runs/<task>/stride<m>/seed<k>/` | Checkpoint DV (`planner_ckpt_*.pt`, `critic_ckpt_200000.pt`, `policy_ckpt_*.pt`, `critic_s*_ckpt_200000.pt`) |
| `pilot_choice_<task>_stride<m>.json` | Kết quả pilot và tham số đã chọn (σ\*, λ, scale, λ_FK) |
| `bank/<task>/stride<m>/seed<k>/bank_summary.json` | Cơ chế: flip rate, lead của A dưới nhiễu, Kendall τ |
| `eval/<task>/stride<m>/seed<k>/<phương pháp>.jsonl` + `.summary.json` | Từng episode và trung bình: điểm, tỉ lệ có điểm, V của kế hoạch được chọn, độ lệch thực thi |
| `summary_<task>_stride<m>.md/.json` | Tổng hợp theo task và stride (R5) |
| `BAO_CAO_RL.md` | Tất cả những thứ trên, giải thích bằng tiếng Việt |

Tên phương pháp đọc thế nào (báo cáo có cột "nghĩa"): `mcss_raw_N500` = chọn argmax V thô trong 500 kế hoạch; `mcss_rs_N500_s0.2_M4` = chọn argmax V̄σ (σ = 0.2, M = 4); `mcss_ens_mean_N500` / `mcss_lcb_N500_k1` = trung bình / LCB của 5 critic; `mcss_noisecritic_N500` = critic train có nhiễu; `softmax_raw_N500_lam…` = bốc ngẫu nhiên theo softmax(λV); `lidar_raw_…` / `lidar_rs_…` = LiDAR / RS-LiDAR; `smc_raw_N8_…` / `smc_rs_N8_…` = SMC / RS-SMC.

**🌟 Kết quả lý tưởng**

- **Q1:** cả 2 task Kitchen in đủ thông số; điểm của hành động ngẫu nhiên ≈ 0.
- **Q3 (pilot), mốc kiểm tra tái lập:** điểm dev kitchen-partial ở **N = 150** (mặc định DV) khoảng **70–95** (DV công bố khoảng 94; issue của DV ghi khoảng 80 trên GPU khác). **Dưới 50 gần như chắc chắn train hoặc nạp checkpoint sai → báo nhóm trước khi làm tiếp.**
- **Q3, cổng:** (1) điểm ở N = 500 thấp hơn N = 50 ít nhất 5 điểm; (2) flip rate > 0 và tỉ lệ "A dẫn" giảm khi s tăng (ví dụ 100% ở s = 0 xuống dưới 50% ở s ≥ σ\*); (3) argmax V̄σ\* ở N = 500 gỡ lại ít nhất một nửa mức giảm.
- **R3 (cơ chế):** lead của A **dương ở s = 0 nhưng về 0 hoặc âm khi s > 0** (A chỉ dẫn khi không bị xê dịch = điểm ảo); tỉ lệ "đổi argmax" tăng theo N; Kendall τ giữa V và V̄σ **dương rõ** (≥ 0.5: R̄σ không chấm ngẫu nhiên).
- **R4 (kết quả chính):**
  - argmax V **giảm** theo N, argmax V̄σ **phẳng hoặc tăng**; ở N = 500, V̄σ hơn V rõ rệt.
  - Cột `V chọn` của V̄σ **thấp hơn** V (nó không đuổi theo điểm ảo) trong khi điểm thật cao hơn; cột `lệch thực thi` của V̄σ **thấp hơn** (kế hoạch khả thi hơn). Đây là chẩn đoán đẹp nhất cho bài.
  - Đối chứng: RS với M = 1 không bằng M = 4 (lấy trung bình mới là phần quan trọng); softmax không bằng; ensemble/LCB/critic có nhiễu có thể đỡ một phần nhưng không vượt V̄σ.
  - RS-LiDAR ≥ LiDAR, RS-SMC ≥ SMC.

**⚠️ Lưu ý**

- **Q1 lỗi `import mujoco_py` / `d4rl`:** gửi log cell 3. Có thể xoá `RS-LiDAR/envs/rlenv_py39_d4rl_v1.tar.gz` rồi Run all để dựng lại.
- **Hết RAM/VRAM khi đánh giá N = 500:** giảm `--block 50` thành `--block 25` trong cell cấu hình của R4.
- **R3/R4 báo `Chưa train xong (R1)`:** task-seed đó chưa có `planner_ckpt_1000000.pt`; chạy xong R1.
- **Không** chạy R4 trước khi pre-registration được khoá. Không đổi tham số pilot sau khi đã nhìn kết quả test.
- AntMaze (DiT depth 8, episode 1000 bước) đã bỏ 3/12/2026: R0 đo N = 500 mất ≈ 118 giây mỗi bước trên T4, tức ≈ 33 giờ cho 50 episode.

**📊 Đọc kết quả và làm gì tiếp**

| Kết quả | Nghĩa là | Làm gì tiếp |
|---|---|---|
| ✅ Cổng 1, 2, 3 đều ĐẠT | Có hiện tượng, có cơ chế, RS sửa được | Gửi báo cáo; tác giả khoá pre-registration; chạy Q4 → Q7 |
| ⚠️ Cổng 1 KHÔNG ĐẠT (điểm không giảm theo N) | DV gốc (stride 4) không bị lừa; bài trước chỉ ghi nhận suy giảm ở biến thể stride 1 | Chạy R1 với `STRIDE_OVERRIDE = 1` (kitchen-partial seed 100), rồi R2 với `STRIDE_OVERRIDE = 1`. Báo cả hai setting trong phụ lục |
| ⚠️ Cổng 1 ĐẠT nhưng cổng 3 KHÔNG ĐẠT | Có lỗi nhưng V̄σ không sửa được ở σ đã thử | Báo nhóm trước khi chạy tiếp; xem bảng σ (có thể cần σ lớn hơn) |
| ⚠️ Cổng 2 KHÔNG ĐẠT | Lỗi không do điểm ảo (A không mất lợi thế dưới nhiễu) | Báo nhóm; phần cơ chế không dùng được trong bài |
| ⚠️ Cả stride 1 cũng không suy giảm | Không thấy critic hack theo N; nhưng chỉ tiêu chính (so ở cùng N = 500) vẫn đo được | **Tác giả 7/12: tiếp tục** với stride 1, seed 100 trước (V̄σ\* 82.5 vs V 75.0 ở N = 500 trên dev); báo trung thực là không thấy suy giảm theo N |
| ❌ Điểm N = 150 dưới 50 | Tái lập DV hỏng | Dừng, gửi log train và báo cáo |
| ✅ R4: V̄σ > V ở N = 500, đối chứng không vượt | Kết quả chính | Gửi báo cáo sau Q7; số vào bảng RL của bài |

---

<a id="t20"></a>
## T20 · Hiếu · Super-resolution: SeeSR + CLIPIQA

> ### 📌 Việc trước tiên (không cần GPU): gửi số **từng seed** của Table 2 (SMC) và Table 3 (FLUX)
>
> Bài đang báo trung bình 3 seed (**50, 100, 150**) mà chưa có số từng seed để báo độ lệch chuẩn (std). Hiếu đã chạy các run này nên chỉ cần lấy lại số trong file kết quả trên Drive, **không chạy lại gì**.
>
> **Cần gửi, theo thứ tự ưu tiên:**
>
> 1. **SMC và RS-SMC, N = 2, seed 100:** Mean, BoN, Std.
> 2. **SMC và RS-SMC, N = 4, seed 100:** Mean, BoN, Std.
> 3. **Table 2 đầy đủ:** 4 phương pháp (SMC, RS-SMC, LiDAR+SMC, LiDAR+RS-SMC) × N = 2, 4, 8, 16 × seed 50, 100, 150; mỗi ô Mean, BoN (và Std nếu file có).
> 4. **Table 3 FLUX:** 3 phương pháp (Vanilla, LiDAR, RS-LiDAR) × seed 50, 100, 150; mỗi ô IR, CLIP, GenEval.
>
> **Ba câu cần trả lời kèm:**
>
> - (a) Ba seed của FLUX có **dùng chung một pool ứng viên** (một lần sinh Phase 1) không, hay mỗi seed sinh pool riêng?
> - (b) Bảng độ đa dạng SMC ở phụ lục D.9 được tính từ seed nào?
> - (c) Các run chỉ chạy một seed (lịch σ(t) static/cosine/linear ở N = 2; λ_FK = 3 và 30; σ_init = 0.5 ở N = 4) có đúng là seed 100 không?
>
> **Nghĩa các chỉ số của Table 2** (tính trên các particle cuối của mỗi prompt, rồi lấy trung bình 553 prompt):
>
> - `mean` = ImageReward trung bình của các particle;
> - `bon` = ImageReward của particle cao nhất (Best-of-N);
> - `std` = độ lệch chuẩn giữa các particle.
>
> **Format gửi:** một bảng CSV, **mỗi dòng một con số**, giữ **đủ chữ số như trong file** (không làm tròn). Dán vào Google Docs hoặc gửi file `.csv`, thứ tự dòng tuỳ ý:
>
> ```
> bang,phuong_phap,N,chi_so,seed,gia_tri,file_nguon
> T2,SMC,2,mean,100,0.41234567,<đường dẫn file trên Drive>
> T2,SMC,2,bon,100,0.71234567,<...>
> T2,SMC,2,std,100,0.18234567,<...>
> T2,RS-SMC,2,mean,100,...,<...>
> T2,LiDAR+RS-SMC,16,bon,150,...,<...>
> T3,RS-LiDAR,-,IR,50,...,<...>
> T3,Vanilla,-,GenEval,150,...,<...>
> ```
>
> **Giá trị hợp lệ của từng cột:**
>
> - `bang`: `T2` hoặc `T3`.
> - `phuong_phap`: một trong `SMC`, `RS-SMC`, `LiDAR+SMC`, `LiDAR+RS-SMC` (T2) hoặc `Vanilla`, `LiDAR`, `RS-LiDAR` (T3).
> - `N`: `2`, `4`, `8`, `16` (T2) hoặc `-` (T3).
> - `chi_so`: `mean`, `bon`, `std` (T2) hoặc `IR`, `CLIP`, `GenEval` (T3).
> - `seed`: `50`, `100` hoặc `150`.
> - `file_nguon`: file trên Drive lấy ra số đó.
>
> **Nếu được, gửi kèm luôn các file JSON gốc** của từng run (file có số, ví dụ `*final_metrics*.json`, `results.json`), nén thành một zip, tên thư mục có seed. Có file gốc thì tác giả tự đối chiếu được, ít phải hỏi lại.
>
> Tác giả sẽ kiểm trung bình 3 seed có khớp số trong bài không, rồi đưa std vào phụ lục. Số nào không tìm thấy thì ghi `thiếu`, **không ước lượng**.

| | |
|---|---|
| 👤 Người chạy | **Hiếu** |
| 🧪 Thí nghiệm | RS cho super-resolution: chọn/lái SeeSR theo CLIPIQA, chấm bằng ảnh HR gốc và metric khác họ |
| 📓 Notebook | [`S_super_resolution/`](S_super_resolution/): S0 → S1 → (khoá) → S2 → S3 → S4 → S5 |
| 🖥️ GPU | **L4** |
| ⏱️ Thời gian | ~15–25 h L4 tổng |
| 🔗 Cần xong trước | — (không phụ thuộc T19) |
| 📤 Nộp lại | Bảng số từng seed Table 2–3 (mục 📌 trên, gửi trước); `BAO_CAO_SR.md` sau **mỗi** bước H1–H6; sau H2 thêm `sr_pilot_choice.json`; sau H6 file zip lưu trữ |

**🎯 Mục tiêu.** SeeSR phóng ảnh mờ 128px thành 512px. Ta dùng **CLIPIQA** (metric "ảnh đẹp" không cần ảnh gốc) làm reward để chọn (Best-of-N) hoặc lái (LiDAR, SMC). Các bài trước ghi nhận tối ưu theo CLIPIQA dễ sinh **texture bịa**: CLIPIQA tăng mà ảnh xa ảnh gốc hơn. Câu hỏi: (1) hiện tượng đó có thật trên SeeSR không; (2) chọn/lái bằng R̄σ có cho ảnh **thật sự** tốt hơn ở cùng mức CLIPIQA không.

**Dữ liệu:** test = RealSR (100 ảnh) và DRealSR (93 ảnh) của StableSR-TestSets; dev = 30 ảnh DIV2K (chỉ dùng chọn tham số).

**Tham số (đã đặt sẵn):**

| Thành phần | Giá trị |
|---|---|
| SeeSR | cấu hình gốc: 50 bước DDPM, CFG 5.5 |
| R̄σ | M = 4; σ ∈ {0.008, 0.016, 0.031} trên thang pixel [−1, 1] (≈ 1, 2, 4 trên 255); mặc định σ\* = 0.016. σ nhỏ vì CLIPIQA tự nó phạt ảnh nhiễu |
| Best-of-N | 16 mẫu mỗi ảnh (một pool chung, seed 100); quy tắc chọn: CLIPIQA thô, R̄σ (3 σ); đối chứng: TTA lật 4 chiều, CLIPIQA ảnh làm mờ, nhiễu điểm, ensemble 3 IQA, MUSIQ |
| LiDAR | 50 ứng viên lookahead (DPM-Solver 5 bước, seed 100), λ = 5000, lái khi timestep > 200; quét scale `0,3,6,12.5,25`; scale chính `SCALE_MAIN` |
| SMC | 8 particle, resample bước 10, 15, …, 40, λ_FK = 10 |
| Held-out (không dùng để chọn) | Q-Align, MANIQA, TOPIQ, MUSIQ, NIQE; so với HR: PSNR-Y, SSIM, LPIPS, DISTS; PSNR giữa ảnh SR thu nhỏ và ảnh LR |
| Seed | **100** cho mọi bước |

**▶ Các bước**

Mọi notebook: upload lên Colab, **L4**, **Run all**. Bị ngắt thì Run all lại (resume theo ảnh).

| Bước | Notebook | Sửa gì | Làm gì | Thời gian (ước) |
|---|---|---|---|---|
| **H1** | `S0_SeeSR_Env_Repro_Colab` | — | Dựng môi trường, tải trọng số + dữ liệu (lưu Drive), tái lập SeeSR trên RealSR (**G1**), kiểm CLIPIQA chạy trong môi trường SeeSR (cần cho SMC) | 1–1.5 h (lần đầu thêm thời gian tải ~12 GB) |
| **H2** | `S1_Pilot_Params_Colab` | Không cần sửa gì: σ\* tự chọn theo luật đăng ký trước, `SCALES` mặc định (tác giả xem báo cáo trước S3). Cell kiểm tra metric chạy trước khi sinh ảnh: có FAIL thì dừng, gửi output | 30 ảnh dev: phản ứng IQA với nhiễu; pool 16 → **cổng G2–G5**; LiDAR 3 mức scale trên 10 ảnh | 2–3 h |
| ⏸ | — | — | **Gửi `BAO_CAO_SR.md` + `sr_pilot_choice.json`, chờ tác giả khoá pre-registration và báo `SCALE_MAIN`** | — |
| **H3** | `S2_BoN_Pool_Colab` | — | Best-of-N trên RealSR + DRealSR, mọi quy tắc chọn trên cùng pool | 4–8 h |
| **H4** | `S3_LiDAR_Colab` | `SCALE_MAIN` (tác giả báo) | Seed 100: SeeSR gốc, ứng viên lookahead, quét 5 scale (RealSR), LiDAR thô + RS-LiDAR ở scale chính trên RealSR và DRealSR | 5–10 h (có thể nhiều phiên; resume) |
| **H5** | `S4_SMC_Colab` | — | SMC thô vs RS-SMC, RealSR, seed 100 (tự dừng nếu H1 báo CLIPIQA không chạy trong môi trường SeeSR) | 3–6 h |
| **H6** | `S5_Score_HeldOut_Colab` | — | Chấm held-out mọi đầu ra, phân tích, nén `S_super_resolution` thành zip | 2–4 h |

**⏸ Chỗ cần xem sau mỗi bước** (trong `BAO_CAO_SR.md`):
- **H1:** mục 1: bảng `metric · của mình (seed 100) · SeeSR công bố · lệch` và dòng `G1: ĐẠT`; dòng `CLIPIQA chạy được trong env SeeSR: có`.
- **H2:** mục 2 (bảng phản ứng với nhiễu), mục 3 (bảng Best-of-N, bảng cơ chế, **bảng cổng G2–G5**, các arm LiDAR 3 scale).
- **H3:** mục 4–5: bảng Best-of-N trên RealSR / DRealSR.
- **H4, H5, H6:** mục 4–5: bảng "Các arm sinh ảnh".

**📦 Đầu ra** (trên Drive, `extra_experiments/S_super_resolution/`)

| File / thư mục | Ý nghĩa |
|---|---|
| `realsr/base/seed100/`, `seed100_summary.json` | SeeSR gốc và điểm tái lập (G1) |
| `S0_checks.json` | CLIPIQA chạy được trong môi trường SeeSR hay không |
| `S1_noise_response.json` | Điểm IQA khi thêm nhiễu σ, và thứ hạng ảnh còn giữ không (ρ) |
| `dev30/`, `realsr/`, `drealsr/`: `pool/`, `pool_scores/`, `pool_metrics.json` | Pool 16 mẫu, điểm guide (thô, làm mượt, đối chứng), điểm held-out từng mẫu |
| `.../lookahead/`, `lookahead_scores/` | 50 ứng viên LiDAR mỗi ảnh và điểm của chúng |
| `.../lidar_<raw\|rs_σ>_sc<scale>_seed<s>/` | Ảnh LiDAR thô / RS-LiDAR |
| `.../smc_<raw\|rs_σ>_lfk10_seed100/` | Ảnh SMC / RS-SMC |
| `*_metrics.json`, `*_summary.json` | Metric từng ảnh và trung bình |
| `sr_analysis.md/.json`, `sr_pilot_choice.json` | Phân tích; lựa chọn pilot |
| `BAO_CAO_SR.md` | Tất cả những thứ trên, giải thích bằng tiếng Việt |

**🌟 Kết quả lý tưởng**

- **H1, mốc kiểm tra tái lập (SeeSR Table 2, RealSR):** PSNR-Y 25.18 · SSIM 0.7216 · LPIPS 0.3009 · DISTS 0.2223 · MANIQA 0.6442 · MUSIQ 69.77 · CLIPIQA 0.6612 · NIQE 5.4081. Mỗi số lệch ≤ 3%. **Lệch nhiều hơn ở nhiều metric gần như chắc chắn là sai cấu hình hoặc sai dữ liệu → báo nhóm trước khi làm tiếp.**
- **H2:**
  - Phản ứng với nhiễu: CLIPIQA giảm dần khi σ tăng; ρ với ảnh sạch vẫn cao (≥ 0.8) ở σ ≤ 0.016.
  - **G2:** argmax CLIPIQA thô có CLIPIQA cao nhất nhưng Q-Align / MANIQA **không tăng hoặc giảm**, hoặc DISTS **tăng**, so với "không chọn". LiDAR thô: scale càng lớn, CLIPIQA càng tăng mà Q-Align / DISTS xấu đi.
  - **G3:** Kendall τ(R, R̄σ) ≥ 0.5; |ρ tần số cao| < 0.3. **G4:** "giữ top-1" của R̄σ cao hơn của R. **G5:** mọi |ρ| < 0.7.
- **H3:** quy tắc R̄σ có CLIPIQA thấp hơn thô một chút nhưng Q-Align, MANIQA, DISTS, LPIPS **tốt hơn** thô; các đối chứng (TTA, blur, nhiễu điểm) không bằng R̄σ.
- **H4:**
  - **Mốc kiểm tra:** `lidar_raw_sc0_seed100` và `lidar_rs_…_sc0_seed100` gần như **trùng** `base/seed100` (scale 0 = không lái, cùng nhiễu khởi tạo). Lệch rõ → báo nhóm.
  - **Đường Pareto:** vẽ CLIPIQA (ngang) với Q-Align hoặc DISTS (dọc) theo 5 scale: ở cùng mức CLIPIQA, đường RS-LiDAR **cao hơn** (Q-Align) / **thấp hơn** (DISTS) đường LiDAR thô.
  - Ở `SCALE_MAIN`: RS-LiDAR tốt hơn LiDAR thô trên held-out ở cả RealSR và DRealSR, CLIPIQA chênh không nhiều.
- **H5:** RS-SMC ≥ SMC trên held-out ở mức CLIPIQA tương đương.

**⚠️ Lưu ý**

- **H1 lỗi khi nạp SeeSR (transformers / diffusers):** xoá `RS-LiDAR/envs/srenv_py310_seesr_v1.tar.gz` rồi Run all; vẫn lỗi thì gửi log.
- **H2 báo `Không thấy DIV2K`:** dừng, báo nhóm để chọn tập dev khác (không được trùng RealSR/DRealSR).
- **Không** chạy H3–H6 trước khi pre-registration được khoá. Không chọn σ, scale bằng kết quả trên RealSR/DRealSR.
- H4 dài nhất: chạy nhiều phiên, mỗi lần Run all là tiếp tục từ ảnh đang dở.
- Drive cần trống ~25–30 GB.

**📊 Đọc kết quả và làm gì tiếp**

| Kết quả | Nghĩa là | Làm gì tiếp |
|---|---|---|
| ✅ G1 ĐẠT | Tái lập đúng | Chạy H2 |
| ❌ G1 KHÔNG ĐẠT | Cấu hình/dữ liệu lệch; mọi so sánh sau mất giá trị | Dừng, gửi báo cáo + log |
| ✅ G2–G5 ĐẠT | Có hiện tượng hack, R̄σ ổn định và không ưu tiên texture bịa, metric chấm độc lập | Gửi báo cáo; tác giả khoá pre-registration; chạy H3 → H6 |
| ❌ G2 KHÔNG ĐẠT | Chọn theo CLIPIQA không hack trên SeeSR: không có gì để sửa | **Dừng T20**, báo nhóm; bỏ SR khỏi bài |
| ⚠️ G3 KHÔNG ĐẠT | R̄σ đổi thứ hạng quá nhiều hoặc ưu tiên tần số cao | Vẫn chạy tiếp, ghi là giới hạn trong bài |
| ⚠️ G5: một metric |ρ| ≥ 0.7 | Metric đó quá giống CLIPIQA | Metric đó không được tính là held-out |
| ✅ H4: Pareto của RS trội, cùng chiều trên RealSR và DRealSR | Kết quả chính của SR | Gửi báo cáo sau H6; số vào bảng SR của bài |
| ⚠️ H4: hai đường Pareto cắt nhau | RS chỉ tốt hơn ở một vùng scale | Báo nhóm; bài chỉ nói đúng vùng đó |

---

## Vào bài như thế nào

Nếu các cổng đạt: **một bảng gọn** ở Section 6 (RL: điểm D4RL theo N, RS so với baseline; SR: Best-of-N và LiDAR ở cùng mức CLIPIQA) và **một câu** ở Intro; đối chứng, cơ chế (R3, G3–G5) và chi tiết ở phụ lục. Mọi kết quả, kể cả cổng không đạt, được lưu đầy đủ trong `experiment_outputs/results/{R_rl_planning,S_super_resolution}/run<N>_<ngày>_colab/`.
