# Kế hoạch thí nghiệm bổ sung: BoNG vs RS-BoNG

> Thư mục tạm cho cộng tác (`notebooks_temp/extra_experiments/B_bong/`). Sẽ được tách riêng khi đóng gói code nộp kèm bài.
> Bản lập kế hoạch: **22/12/2026** · Phiên bản: v1.1 (**đã hoàn thiện code, unit tests và 6 Colab notebooks trong `B_bong/`**).

> ## ⚠️ CẢNH BÁO QUAN TRỌNG: PHÂN BIỆT SỐ `THẬT` VÀ SỐ `MOCK`
> - **Mọi ô có nhãn `THẬT`** là số đã công bố hoặc đã có trong repo kèm nguồn trích dẫn rõ ràng (paper **BoNG** NeurIPS 2026 `arXiv:2610.05108`, hoặc bản thảo hiện tại `Local_Temp/paper_draft_latex/latex/main.tex`): dùng làm **mốc kiểm chứng** và so sánh.
> - **Mọi ô có nhãn `MOCK`** là **số minh họa bịa ra** để hình dung bảng kết quả tốt trông như thế nào. **KHÔNG PHẢI KẾT QUẢ THẬT.**
> - **Cấm tuyệt đối** chép bất kỳ số `MOCK` nào vào paper, appendix, rebuttal, slide, hoặc báo cáo kết quả. Kết quả thật chỉ lấy từ output JSON/CSV do `run_bong.py` và `eval_bong.py` sinh ra trên Google Drive.

---

## Thông tin chung

| Hạng mục | Nội dung |
|---|---|
| **Mục tiêu** | Kiểm chứng giả thuyết *"Which Rewards Survive Generation?"* trên **Best-of-$N$ Guidance (BoNG)** bằng cách so sánh trực tiếp **BoNG gốc** vs **RS-BoNG** (thêm Randomized Smoothing vào bước chọn anchor của BoNG) |
| **Hạn chót (AoE)** | Đăng ký abstract **14/01/2027** · Nộp full paper **22/01/2027** (ICML 2027) |
| **Nguyên tắc tích hợp code** | **Zero-touch repo gốc**: sửa **0 dòng** trong `LiDAR_sampling.py`, `fkd_diffusers/fkd_pipeline_sd.py`, `fkd_diffusers/fkd_pipeline_sdxl.py`, `fkd_diffusers/fkd_class.py`, và mọi script/test sẵn có. Toàn bộ code, test, notebook và báo cáo mới nằm gọn trong `notebooks_temp/extra_experiments/B_bong/` |
| **Nơi lưu kết quả trên Drive** | `MyDrive/RS-LiDAR/extra_experiments/B_bong/` |
| **Tài liệu & mã nguồn tham chiếu** | Paper BoNG (NeurIPS 2026): `Local_Temp/Best-of-N Guidance for Test-time Diffusion Alignment.pdf` (`arXiv:2610.05108v3`) · Repo gốc: `https://github.com/aailab-kaist/BoNG` · Bản thảo hiện tại: `Local_Temp/paper_draft_latex/latex/main.tex` |
| **Tài liệu quy ước nhóm** | [`../README.md`](../README.md) · [`../PHAN_CONG_T19_T20_RL_SR.md`](../PHAN_CONG_T19_T20_RL_SR.md) · [`../KET_QUA_MONG_DOI.md`](../KET_QUA_MONG_DOI.md) |

---

## Mục lục

1. [Động cơ khoa học, Câu hỏi nghiên cứu & Vị trí trong Narrative](#1-động-cơ-khoa-học-câu-hỏi-nghiên-cứu--vị-trí-trong-narrative)
2. [Thiết kế toán học & Nguyên tắc kiểm soát thực nghiệm](#2-thiết-kế-toán-học--nguyên-tắc-kiểm-soát-thực-nghiệm)
3. [Kiến trúc Code (Zero-Touch Repo Gốc)](#3-kiến-trúc-code-zero-touch-repo-gốc)
4. [Thiết kế chi tiết các giai đoạn thí nghiệm (B0 → B4), Cách chạy & Ngân sách GPU](#4-thiết-kế-chi-tiết-các-giai-đoạn-thí-nghiệm-b0--b4-cách-chạy--ngân-sách-gpu)
5. [Expected Output, Mốc `THẬT` & Cổng quyết định (Gates)](#5-expected-output-mốc-thật--cổng-quyết-định-gates)
6. [Giao thức đánh giá thống kê & Kế hoạch đưa vào `main.tex`](#6-giao-thức-đánh-giá-thống-kê--kế-hoạch-đưa-vào-maintex)
7. [Lộ trình thực thi đề xuất (22/12/2026 → 22/01/2027)](#7-lộ-trình-thực-thi-đề-xuất-22122026--22012027)

---

## 1. Động cơ khoa học, Câu hỏi nghiên cứu & Vị trí trong Narrative

### 1.1. Ba lý do chiến lược ưu tiên BoNG vs RS-BoNG trước deadline ICML 2027

1. **Chặn đòn tấn công nguy hiểm nhất của reviewer ("outdated baseline"):** Bản thảo [`main.tex`](../../../Local_Temp/paper_draft_latex/latex/main.tex) đã cite **BoNG** (NeurIPS 2026). Trên cùng thiết lập SD 1.5 DDPM-100 ($N=4$, GenEval 553 prompts):
   - **RS-LiDAR** (`main.tex` Table 1): `THẬT` Mean IR = **0.376**, GenEval = **0.492**, Time = **15.36 s**.
   - **BoNG** (BoNG Table 1–2): `THẬT` Mean IR = **0.506**, GenEval = **0.511**, Time = **8.06 s** (nhanh gần gấp đôi và điểm cao hơn hẳn).
   Nếu bài chỉ cải thiện LiDAR và SMC mà bỏ qua BoNG, reviewer có thể đặt câu hỏi: *"RS-LiDAR vẫn thua xa BoNG, vậy Randomized Smoothing còn giá trị thực tiễn không?"* Có RS-BoNG, câu chuyện đảo ngược hoàn toàn: **RS-TTA không đối đầu với BoNG, mà là lớp chọn ứng viên nâng cấp trực tiếp SOTA mới nhất.**
2. **BoNG là phép thử thuần khiết nhất cho luận điểm *"Which Rewards Survive Generation?"*:** Theo Theorem 4.3 của BoNG, hard-selection BoNG là giới hạn $\lambda \to \infty$ (hard `argmax`) trên tập ứng viên là **ước lượng Tweedie 1-step** $\hat{\mathbf{x}}_0^i$ ở giữa quá trình khử nhiễu (ví dụ bước $[40, 44)$ trên 100 bước). Một hạt ăn điểm ảo duy nhất ($i^*$) sẽ kéo cả $N-1$ hạt còn lại lệch theo với hệ số mạnh ($s = 6$ trên SD 1.5). Hơn nữa, giống RS-SMC (nơi RS đạt `+0.181` IR ở $N=4$), BoNG chấm điểm trên ảnh Tweedie mờ/nhiễu hơn ảnh lookahead của LiDAR — nhưng lại **không bị particle collapse** như SMC.
3. **Chi phí bổ sung cực nhỏ (điểm cộng lớn cho bảng Efficiency):** Theo Table 9–10 của bài BoNG (SD 1.5, $N=16$, A100), một lần chấm `ImageReward` tốn **`14.43 ms/particle`** (trên tổng `UNet + CFG = 14.93 ms`, `VAE decode = 32.69 ms`, `postprocess = 10.50 ms`). BoNG chỉ chấm reward ở $K = 4$ bước ($N \cdot K = 16$ lần decode & chấm). RS-BoNG:
   - **+0** UNet NFEs, **+0** VAE decodes, **+0** peak VRAM (nhờ vòng lặp tuần tự theo $M$);
   - Chỉ thêm $(M-1) \cdot N \cdot K = 3 \times 4 \times 4 = 48$ lần ImageReward forward $\approx 48 \times 14.43\text{ ms} \approx \mathbf{+0.69\text{ s}}$ trên A100 — chỉ tăng **~8.6% wall-clock time** (`8.06 s → ~8.75 s`), rẻ hơn nhiều so với tăng $N=4 \to 5$ (tốn ~`+25%` thời gian).

### 1.2. Năm câu hỏi nghiên cứu (RQ1–RQ5)

| Mã | Câu hỏi nghiên cứu | Giai đoạn trả lời | Bằng chứng cần có |
|---|---|---|---|
| **RQ1** | RS-BoNG có cải thiện BoNG gốc trên **cả Mean (multi-output) lẫn BoN (single-output)** ở IR và các metric held-out (GenEval, CLIP, HPS) mà **không làm giảm Diversity** không? | B2 (SD 1.5, $N=4$, 3 seeds) | Mean & BoN đều tăng ở IR + GenEval qua 3 seeds; Vendi / LPIPS / CLIP dist chênh trong khoảng $\pm 5\%$ |
| **RQ2** | Lợi ích của RS-BoNG có thực sự đến từ **đổi anchor (`anchor flip`)** sang ứng viên có reward bền vững hơn, chứ không phải do nhiễu ngẫu nhiên lên DDPM? | B1, B2 (`--bong_log_diagnostics`) | Nhờ isolated RNG, prompt **không đổi anchor** có $\Delta \equiv 0.000$ tuyệt đối; toàn bộ gain tập trung ở nhóm **có đổi anchor** |
| **RQ3** | Hiệu ứng của RS-BoNG có **giữ vững hoặc mạnh hơn khi $N$ tăng** ($N \in \{2, 4, 8\}$), nơi hiệu ứng *winner's curse* nặng hơn? | B1 (probe $N=8$), B3 ($N=2, 8$ + ghép $N=4$ từ B2) | $\Delta(\text{RS-BoNG} - \text{BoNG})$ dương across $N$ và có xu hướng tăng khi $N$ lớn |
| **RQ4** | RS-BoNG có vượt các **compute-matched baselines** (BoNG $N=5$, BoNG $K=5$ ở `[40,45)`) và **noise control** (RS-BoNG $M=1$) không? | B3 | RS-BoNG ($N=4, M=4$) nằm trên Pareto frontier (tốt hơn ở cùng/ít thời gian hơn); $M=4$ hơn $M=1$ rõ rệt |
| **RQ5** | RS-BoNG có tổng quát sang **deterministic ODE sampler (DDIM-50)** và **backbone lớn hơn (SDXL)** (cũng như cửa sổ sớm `[20,24)` như stress test)? | B4a (DDIM-50), B4b (SDXL), B3 optional (`[20,24)`) | Giữ hướng cải thiện dương trên DDIM-50 và (nếu đủ ngân sách A100) SDXL |

---

## 2. Thiết kế toán học & Nguyên tắc kiểm soát thực nghiệm

### 2.1. Công thức BoNG gốc (khớp Algorithm 3 & repo `aailab-kaist/BoNG`)

Tại bước khử nhiễu thứ $i \in \{0, 1, \dots, T-1\}$ (chỉ số **0-based** theo vòng lặp `for i, t in enumerate(timesteps)` của `DDIMScheduler`), sau khi đã tính `noise_pred` ($\boldsymbol{\epsilon}^i$) qua CFG (và `guidance_rescale` nếu có), **ngay trước** `scheduler.step(...)`:

Nếu `use_bong` bật, `bong_scale > 0`, và `bong_t_start <= i < bong_t_end` (đúng $K = t_{\text{end}} - t_{\text{start}}$ bước):

1. **Ước lượng Tweedie 1-step** (chỉ hỗ trợ `prediction_type == "epsilon"`):
   $$\hat{\mathbf{x}}_0^n = \frac{\mathbf{x}_t^n - \sigma_t \boldsymbol{\epsilon}^n}{\sqrt{\bar{\alpha}_t}}, \qquad \sigma_t = \sqrt{1 - \bar{\alpha}_t}, \quad \forall n \in \{1, \dots, N\}.$$
2. **Decode & chấm điểm từng hạt** (BoNG gốc dùng raw reward $R$):
   $$r_n = R\big(\mathcal{D}(\hat{\mathbf{x}}_0^n),\, c\big), \qquad i^* = \arg\max_{1 \le n \le N} r_n.$$
3. **Cập nhật asymmetric guidance kéo mọi hạt về hạt tốt nhất** (hạt $i^*$ có $\Delta \hat{\mathbf{x}}_0^{i^*} = \mathbf{0}$):
   $$\Delta \hat{\mathbf{x}}_0^n = \hat{\mathbf{x}}_0^{i^*} - \hat{\mathbf{x}}_0^n, \qquad \boldsymbol{\epsilon}^n \leftarrow \boldsymbol{\epsilon}^n - \sqrt{\bar{\alpha}_t} \cdot s \cdot \frac{\Delta \hat{\mathbf{x}}_0^n}{\sigma_t},$$
   trong đó $s$ là `bong_scale`.

### 2.2. Công thức RS-BoNG

RS-BoNG **giữ nguyên tuyệt đối** bước (1), bước (3), cửa sổ `[t_start, t_end)`, scale $s$, và toàn bộ `scheduler.step(...)` của BoNG gốc. Thay đổi **duy nhất** nằm ở bước (2) — thay $R$ bằng ước lượng Monte Carlo của reward làm trơn trên không gian pixel:

$$\bar{R}_{\sigma, M}\big(\mathcal{D}(\hat{\mathbf{x}}_0^n),\, c\big) = \frac{1}{M} \sum_{m=1}^{M} R\Big(\Pi_{[-1, 1]}\big(\mathcal{D}(\hat{\mathbf{x}}_0^n) + \sigma \mathbf{u}_{n, m}\big),\, c\Big), \qquad \mathbf{u}_{n, m} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_D).$$

**Vì sao dùng $\sigma$ hằng số thay vì lịch annealing $\sigma(t)$ của RS-SMC?**
- Trên SD 1.5 DDPM-100, cửa sổ BoNG chỉ gồm **4 bước liên tiếp** `[40, 44)` (trên SDXL `[24, 28)`, trên DDIM-50 chỉ 2 bước `[21, 23)`), nên độ bất định Tweedie $\psi(t)$ gần như không đổi trong cửa sổ. Dùng một hằng số $\sigma$ duy nhất tránh thêm hyperparameter thừa.
- **Lưu ý không bê nguyên $\sigma = 1.0$ của RS-LiDAR:** ảnh Tweedie $\hat{\mathbf{x}}_0$ ở bước $40/100$ mờ hơn ảnh lookahead 5-step của LiDAR. Để tham chiếu, lịch `tweedie_analytical` của RS-SMC ($\sigma_{\text{init}} = 0.25$ từ bước $20 \to 0$ ở bước $80$) có $\sigma(40) \approx 0.10$. Do đó pilot B1 bắt buộc quét $\sigma \in \{0.10, 0.25, 0.50, 1.0\}$.

**Ghi chú về lý thuyết:**
- **Thin-spike / fragile-reward rejection (Proposition 2):** vì RS-BoNG dùng đúng hàm $\bar{R}_{\sigma, M}$ trên $N$ ứng viên ở mỗi bước guided, kết quả bác bỏ thành phần reward cục bộ áp dụng nguyên xi (thay $K \to N$, union bound qua $K_{\text{win}}$ bước guided).
- **Monte Carlo ranking (Proposition 3):** vì BoNG là hard `argmax` (không làm mềm bằng softmax), xác suất chọn sai anchor $\hat{i}^* \neq i^*$ giảm theo hàm mũ của $M$ thông qua union bound trên $N-1$ đối thủ.

### 2.3. Bốn nguyên tắc kiểm soát bắt buộc

1. **Isolated `torch.Generator` cho nhiễu smoothing (bắt buộc):**
   Mọi nhiễu $\mathbf{u}_{n, m}$ trong `compute_bong_rewards` **phải** được rút từ một `torch.Generator(device=device)` riêng (seeded xác định bằng hàm băm của `(seed, prompt_idx, "bong_rs")`), tuyệt đối không dùng `torch.randn_like` chạm vào global RNG stream. Nhờ vậy trong DDPM (`eta = 1.0`):
   - Nếu một prompt có `anchor_idx` giống hệt giữa BoNG và RS-BoNG ở mọi bước guided, **ảnh đầu ra giống nhau bit-for-bit** ($\Delta \equiv 0.000$).
   - Bảng **Gain-by-Flip** hoàn toàn sạch nhiễu, cô lập 100% tác động nhân quả của việc đổi anchor.
2. **Per-prompt deterministic seeding:**
   Dùng lại `prompt_seed(args.seed, real_idx)` từ [`rslidar_utils.py`](../../../rslidar_utils.py) để seed global RNG trước mỗi prompt. Đảm bảo BoNG và RS-BoNG ghép cặp 1-1 theo từng prompt, đồng thời `--resume` sau khi Colab ngắt kết nối vẫn sinh ra đúng cùng chuỗi nhiễu như chạy liên tục.
3. **Zero-leakage pre-registration (không tune $\sigma$ trên tập test):**
   Cố định `noise_mode = independent_iid` và `M = 4` (theo kết quả ablation của bài gốc `main.tex` Table `tab:noise_mode_ablation`, nơi I.I.D. thắng Coupled CRN). Chỉ quét $\sigma \in \{0.10, 0.25, 0.50, 1.0\}$ trên `stratified_100` (100 prompt cố định từ `rslidar_utils.STRATIFIED_100`), khóa cứng `sigma_star` vào file `pilot_choice.json` **trước khi** chạy B2/B3/B4a. Khi xuất báo cáo B2 trên 553 prompts, luôn báo cáo song song **cả 453 held-out prompts lẫn toàn bộ 553 prompts** để triệt tiêu cáo buộc overfit hyperparameter.
4. **Công bằng đánh giá (Evaluation parity):**
   - **BoN (single-output)** luôn chọn hạt có **raw ImageReward** cao nhất trong $N$ ảnh cuối cùng (giống hệt Table 1 bài BoNG và Table 2 `main.tex` của RS-SMC), không chọn bằng $\bar{R}_\sigma$.
   - **GenEval** chấm bằng cùng **Hugging Face Mask2Former Swin-S** (`facebook/mask2former-swin-small-coco-instance`, shorter side 800, threshold 0.9 cho counting và 0.3 cho các task còn lại) như toàn bộ `main.tex` (Appendix C.2).

---

## 3. Kiến trúc Code (Zero-Touch Repo Gốc)

### 3.1. Tại sao dùng `BoNGDDIMScheduler(DDIMScheduler)` thay vì sửa pipeline gốc?

Trong cả [`fkd_pipeline_sd.py`](../../../fkd_diffusers/fkd_pipeline_sd.py#L623-L635) và [`fkd_pipeline_sdxl.py`](../../../fkd_diffusers/fkd_pipeline_sdxl.py#L794-L814), lời gọi `self.scheduler.step(noise_pred, t, latents, **extra_step_kwargs, return_dict=True)` diễn ra **ngay sát sau** CFG + `rescale_noise_cfg` và **không có phép toán nào chen giữa**. `DDIMScheduler` là first-order scheduler nên `.step()` được gọi đúng 1 lần mỗi bước `i = 0, ..., T-1`.

Do đó, bằng cách **subclass `DDIMScheduler`** rồi gán `pipe.scheduler = BoNGDDIMScheduler.from_config(pipe.scheduler.config)`:
- **Sửa 0 dòng** vào toàn bộ code gốc (`git diff` trên mọi file đã tracked phải rỗng).
- **Không copy-paste** ~1,700 dòng pipeline SD / SDXL.
- **Một implementation duy nhất** chạy cho cả **SD 1.5** và **SDXL** (và tương thích sẵn nếu sau này muốn ghép thêm `use_smc=True` như Table 16 bài BoNG).
- Tái dùng trực tiếp các tiện ích chuẩn của repo: `setup_runtime`, `load_geneval_metadata`, `parse_prompt_indices`, `prompt_seed` (`rslidar_utils.py`), `do_eval` (`fks_utils.py`), `get_reward_function` (`fkd_diffusers/rewards.py`), `compute_diversity_metrics.py`.

### 3.2. Cây thư mục trong `notebooks_temp/extra_experiments/B_bong/`

```text
notebooks_temp/extra_experiments/B_bong/
├── PLAN_BONG_VS_RSBONG.md                  # Tài liệu kế hoạch này
├── bong_core.py                            # BoNGConfig, BoNGDiagnostics, compute_bong_rewards,
│                                           # decode_x0_latents, BoNGDDIMScheduler
├── run_bong.py                             # CLI runner độc lập cho SD 1.5 & SDXL (BoNG & RS-BoNG)
├── eval_bong.py                            # Chấm GenEval (HF Mask2Former), Diversity, bootstrap CI,
│                                           # Gain-by-Flip, 453 held-out vs 553 full, BAO_CAO_BONG.md
├── test_bong.py                            # 6 unit tests CPU + kiểm chứng RNG isolation & fp32 VAE
├── B0_BoNG_Repro_Smoke_Colab.ipynb         # Giai đoạn B0: Smoke 5 prompt + repro BoNG stratified_100
├── B1_RSBoNG_Pilot_Sigma_SD15_Colab.ipynb  # Giai đoạn B1: Quét sigma (fixed IID) + probe N=8
├── B2_BoNG_vs_RSBoNG_SD15_N4_Colab.ipynb   # Giai đoạn B2: Main 553, SD 1.5 DDPM-100, N=4, 3 seeds
├── B3_RSBoNG_Scaling_Controls_SD15_Colab.ipynb # Giai đoạn B3: N=2,8 + compute-matched + M=1 (+ [20,24))
├── B4a_BoNG_vs_RSBoNG_SD15_DDIM50_Colab.ipynb  # Giai đoạn B4a: SD 1.5 DDIM-50 (ODE)
└── B4b_BoNG_vs_RSBoNG_SDXL_Colab.ipynb         # Giai đoạn B4b (tùy ngân sách A100): SDXL
```

### 3.3. Đặc tả kỹ thuật từng module

#### A. `bong_core.py`
- **`make_bong_generator(seed, prompt_idx, device)`:** tạo `torch.Generator` độc lập, tất định theo `(seed, prompt_idx)`, không bao giờ chạm global RNG.
- **`default_bong_hparams(model_name, num_inference_steps, eta)`:** trả `(bong_scale, bong_t_start, bong_t_end)` khớp Section B.2 bài BoNG.
- **`BoNGConfig` (dataclass):**
  `enabled`, `scale`, `t_start`, `t_end`, `use_smoothing`, `sigma`, `num_mc_samples` ($M$), `noise_mode` (`"independent_iid"` hoặc `"coupled_crn"`), `log_diagnostics` (`bool`), `guidance_reward_fn` (mặc định `"ImageReward"`).
- **`BoNGDiagnostics` (dataclass / dict serializer):**
  Theo từng prompt, lưu danh sách các bản ghi cho mỗi bước guided $i \in [t_{\text{start}}, t_{\text{end}})$:
  - `step_idx`: chỉ số 0-based `i` và timestep `t` thực;
  - `used_rewards`: list $N$ điểm reward thực dùng để chọn anchor (raw nếu BoNG, $\bar{R}_{\sigma,M}$ nếu RS-BoNG);
  - `raw_rewards`: list $N$ điểm raw reward $R$ (tính khi `log_diagnostics=True` — **chỉ tốn thêm 1 lần gọi reward, không đổi global RNG, không ảnh hưởng chọn anchor**; đặt `log_diagnostics=False` khi đo wall-clock benchmark!);
  - `best_idx`: `argmax(used_rewards)` (anchor thực tế được theo);
  - `raw_best_idx`: `argmax(raw_rewards)` (anchor mà BoNG gốc sẽ chọn tại cùng trạng thái);
  - `anchor_flipped`: `best_idx != raw_best_idx` (chỉ có nghĩa cho phân tích online flip);
  - `anchor_switched_from_prev`: `best_idx != prev_best_idx` (tương đương Table 11 bài BoNG).
  - Thêm cờ tóm tắt cấp prompt: `any_step_flipped` (bool), `flip_count` (int), `switch_count` (int), `mean_raw_gap_at_flip` (float).
  - *Lưu ý đo thời gian:* Khi chạy benchmark wall-clock time chuẩn xác, phải tắt `log_diagnostics` (vì khi bật ở chế độ RS-BoNG có thêm 1 lần chấm `raw_rewards` cho mục đích chẩn đoán).
- **`compute_bong_rewards(x_img, reward_fn, sigma, M, noise_mode, generator)`:**
  - Nếu `not use_smoothing` hoặc `sigma <= 0`: gọi `reward_fn(x_img.clamp(-1.0, 1.0))` **đúng 1 lần** (khớp BoNG gốc). Lưu ý kiểm chứng xem `aailab-kaist/BoNG` có clamp `[-1, 1]` trong `postprocess` hay không khi chạy smoke B0.
  - Nếu bật smoothing: vòng lặp **tuần tự theo $m = 1 \dots M$** dưới `torch.inference_mode()` (**không** cấp phát tensor `[M*N, C, H, W]` → **+0 peak VRAM**):
    - `noise_mode == "independent_iid"`: `u = torch.randn(x_img.shape, generator=generator, device=x_img.device, dtype=x_img.dtype)`
    - `noise_mode == "coupled_crn"`: `u = torch.randn((1, *x_img.shape[1:]), generator=generator, device=x_img.device, dtype=x_img.dtype)` (broadcast trên $N$ hạt)
    - `noisy = (x_img + sigma * u).clamp(-1.0, 1.0)`
    - `r_m = reward_fn(noisy)` (chuyển về `float32`)
    - Trả về `torch.stack(rows, dim=0).mean(dim=0)`.
- **`decode_x0_latents(pipe, x0_hat)`:**
  - SD 1.5 (`fp16`): unscale `x0_hat / pipe.vae.config.scaling_factor`, decode với `vae_slicing` (hoặc từng chunk nhỏ), trả tensor `[N, 3, H, W]` trong khoảng `[-1, 1]`.
  - SDXL (`force_upcast=True`, `fp32` VAE): kiểm tra `needs_upcasting = (pipe.vae.dtype == torch.float16 and pipe.vae.config.force_upcast)`, gọi `pipe.upcast_vae()` an toàn (hoặc giữ VAE ở `fp32` để tránh tràn số `fp16` giống `fkd_pipeline_sdxl.py` dòng 862–875), unscale theo `scaling_factor` (và `latents_mean`/`latents_std` nếu có), decode **từng ảnh một** (`chunk_size=1`) để giữ VRAM thấp trên SDXL.
  - Chú ý: **không** làm rò rỉ hoặc thay đổi global RNG state và `pipe.vae` dtype sau khi gọi (nếu chỉ gọi trong `torch.inference_mode()` thì giữ nguyên state nhất quán).
- **`make_bong_ddim_scheduler_cls(base_cls)` & `BoNGDDIMScheduler`:** factory tạo subclass của mọi scheduler tương thích DDIM (giúp unit test chạy được trên máy CPU không cài `diffusers`); khi có `diffusers`, `BoNGDDIMScheduler = make_bong_ddim_scheduler_cls(DDIMScheduler)` (ngược lại là `None`).
- **`BoNGDDIMScheduler(DDIMScheduler)`:**
  - Gắn config qua phương thức `attach_bong(config, decode_fn, reward_fn, generator, diagnostics)`.
  - Override `set_timesteps(...)`: gọi `super().set_timesteps(...)` và đặt lại `self._step_idx = 0` (đồng thời reset diagnostics cho prompt mới).
  - Override `step(model_output, timestep, sample, **kwargs)`:
    1. `i = self._step_idx`; `self._step_idx += 1`.
    2. Kiểm tra điều kiện: `config.enabled and config.scale > 0.0 and config.t_start <= i < config.t_end`.
    3. Nếu thỏa:
       - Assert `getattr(self.config, "prediction_type", "epsilon") == "epsilon"` (khớp BoNG gốc).
       - Tính `alpha_prod_t = self.alphas_cumprod[timestep].to(sample.device)`, `beta_prod_t = 1 - alpha_prod_t`, `sqrt_alpha = torch.sqrt(alpha_prod_t)`, `sigma_t = torch.sqrt(beta_prod_t)`.
       - `x0_hat = (sample - sigma_t * model_output) / sqrt_alpha` (khuyến nghị tính `x0_hat` và `delta_x0 / sigma_t` an toàn với dtype, cast lại về `model_output.dtype` khi cập nhật `model_output`).
       - `x_img = decode_fn(x0_hat)` → tính `used_rewards` (và `raw_rewards` nếu `log_diagnostics`).
       - `best_idx = int(torch.argmax(used_rewards))`.
       - `delta_x0 = x0_hat[best_idx:best_idx+1] - x0_hat`.
       - `model_output = model_output - (sqrt_alpha * config.scale * (delta_x0 / sigma_t)).to(model_output.dtype)`.
       - Ghi log vào `diagnostics` nếu có.
    4. Trả về `super().step(model_output, timestep, sample, **kwargs)`.
  - Thêm cờ bảo vệ trong `attach_bong` / `reset_for_prompt(prompt_seed_val)` để đảm bảo `generator` luôn được seed lại sạch sẽ ở đầu mỗi prompt.

#### B. `run_bong.py`
- Tái dùng `setup_runtime()` (gọi trước khi import `diffusers` / `ImageReward`), `load_geneval_metadata`, `parse_prompt_indices`, `prompt_seed` từ `rslidar_utils.py`, `do_eval` từ `fks_utils.py`, và `get_reward_function` từ `fkd_diffusers/rewards.py`.
- Load `FKDStableDiffusion` (hoặc `FKDStableDiffusionXL` nếu tên model chứa `"xl"`) với `torch_dtype=torch.float16`, thay scheduler bằng `BoNGDDIMScheduler.from_config(pipe.scheduler.config)`.
- **Bảng tham số CLI chính của `run_bong.py`:**

| Cờ CLI | Kiểu | Mặc định (SD 1.5 / SDXL) | Mô tả |
|---|---|---|---|
| `--model_name` | `str` | `"runwayml/stable-diffusion-v1-5"` | Backbone (SD 1.5 hoặc `"stabilityai/stable-diffusion-xl-base-1.0"`) |
| `--prompt_path` | `str` | `"prompt_files/geneval_metadata.jsonl"` | File prompt GenEval (553 prompts) |
| `--prompt_indices` | `str` | `None` (tất cả) | `"stratified_100"`, `"0-4"`, `"1,5,9"`, hoặc path JSON |
| `--num_particles` | `int` | `4` | Số hạt $N$ |
| `--num_inference_steps` | `int` | `100` | Số bước denoise $T$ (`100` cho DDPM, `50` cho DDIM) |
| `--eta` | `float` | `1.0` | `1.0` (DDPM stochastic), `0.0` (DDIM ODE) |
| `--guidance_scale` | `float` | `7.5` | CFG scale (khớp Section B.1 BoNG) |
| `--use_bong` | `str2bool` | `True` | Bật BoNG (đặt `False` để chạy Vanilla đối chứng nếu cần) |
| `--bong_scale` | `float` | `None` → auto (`6.0` SD 1.5 / `4.0` SDXL) | Hệ số dẫn hướng $s$ (khớp Section B.2 BoNG) |
| `--bong_t_start` | `int` | `None` → auto (DDPM-100: `40`/`24`; DDIM-50: `21`/`20`) | Chỉ số bước 0-based bắt đầu áp dụng BoNG |
| `--bong_t_end` | `int` | `None` → auto (DDPM-100: `44`/`28`; DDIM-50: `23`/`22`) | Chỉ số bước 0-based kết thúc (nửa mở `[t_start, t_end)`) |
| `--vae_chunk_size` | `int` | `None` → auto (`1` SDXL, `N` SD 1.5) | Kích thước batch decode VAE cho ước lượng Tweedie |
| `--use_bong_smoothing` | `str2bool` | `False` | Bật RS-BoNG |
| `--bong_sigma` | `float` | `0.25` | Bán kính nhiễu pixel $\sigma$ (cần quét ở pilot B1) |
| `--bong_num_mc_samples` (`--bong_M`) | `int` | `4` | Số mẫu Monte Carlo $M$ |
| `--bong_noise_mode` | `str` | `"independent_iid"` | `"independent_iid"` hoặc `"coupled_crn"` |
| `--guidance_reward_fn` | `str` | `"ImageReward"` | Hàm reward dùng khi hướng dẫn |
| `--metrics_to_compute` | `str` | `"ImageReward#Clip-Score#HumanPreference"` | Các metric chấm ngay trên ảnh cuối |
| `--seed` | `int` | `100` | Base seed |
| `--per_prompt_seed` | `str2bool` | `True` | Re-seed theo `prompt_seed(seed, real_idx)` trước mỗi prompt |
| `--bong_log_diagnostics` | `str2bool` | `False` | Ghi `raw_rewards`, `used_rewards`, `best_idx`, `flip`/`switch` vào `results.json` |
| `--save_individual_images` | `flag` | `True` | Lưu `samples/*.png` và `best_of_n_samples/00000.png` (top-1 theo **raw** `guidance_reward_fn`) |
| `--resume` / `--overwrite` | `flag` | `--resume` bật sẵn | Bỏ qua prompt đã có `results.json` hợp lệ |
| `--num_shards` / `--shard_id` | `int` | `1` / `0` | Chia shard chạy song song nhiều phiên Colab |
| `--output_dir` / `--run_name` | `str` | `.../B_bong/runs` / tự sinh | Thư mục lưu kết quả |

- **Định dạng đầu ra mỗi run** (tương thích 100% với `compute_diversity_metrics.py` và các script đánh giá GenEval của repo):
  ```text
  MyDrive/RS-LiDAR/extra_experiments/B_bong/runs/<run_name>/
  ├── args.json                         # Toàn bộ cấu hình + git commit + torch/diffusers versions
  ├── final_metrics.json                # Mean / Max / Min / Std (tổng hợp qua prompts đã chạy)
  └── <real_idx:05d>/
      ├── metadata.jsonl                # Metadata gốc của GenEval prompt
      ├── results.json                  # Điểm từng hạt (sorted theo raw guidance_reward_fn giảm dần),
      │                                 # time_taken, peak_mem_gib, bong_diagnostics (nếu bật)
      ├── samples/00000.png ...         # N ảnh cuối (00000.png = BoN theo raw IR)
      ├── best_of_n_samples/00000.png   # Bản sao ảnh BoN
      └── grid.png                      # Lưới xem nhanh N ảnh
  ```

#### C. `eval_bong.py`
Script tổng hợp và chấm điểm độc lập (chạy sau khi sinh ảnh xong, không làm chậm/nặng VRAM quá trình sinh ảnh). Cờ CLI: `--root`, `--runs` (lọc run cách nhau bởi dấu phẩy), `--score_geneval`, `--score_diversity`, `--overwrite_cache`, `--select_pilot`, `--pilot_baseline`, `--out`:
1. **GenEval (HF Mask2Former Swin-S + OpenCLIP ViT-L-14):** chấm cả **Mean** (trung bình trên đủ $N$ ảnh `samples/*.png`) lẫn **BoN** (ảnh `00000.png` có raw IR cao nhất), cache danh sách điểm từng ảnh `[0.0/1.0, ...]` vào `<root>/geneval_cache/<run_name>.json` (kèm `backend: "open_clip"` và `stamp` mtime của `args.json`) để không phải chấm lại.
2. **Diversity:** tái dùng hàm từ [`compute_diversity_metrics.py`](../../../compute_diversity_metrics.py) để tính **Vendi score**, **LPIPS (AlexNet)**, và **CLIP pairwise cosine distance** (`openai/clip-vit-base-patch32`, khớp `main.tex` Appendix D.13 / FK-Steering), cache vào `<root>/diversity_cache/<run_name>.json`.
3. **Thống kê ghép cặp & Cổng quyết định:**
   - Paired **bootstrap 95% CI** (10,000 resamples theo prompt) cho mọi $\Delta = \text{RS-BoNG} - \text{BoNG}$ (Mean & BoN, tất cả metric).
   - **Win-rate / Tie / Loss** theo prompt.
   - **Gain-by-Flip table:** tách các prompt thành nhóm `any_step_flipped == True` vs `False` (và phân tích phụ theo số bước flip: 1, 2, 3, 4; cũng như `anchor_changed_final` thực tế giữa ảnh BoNG và RS-BoNG khi cả hai chạy cùng `--per_prompt_seed True`). Xác minh sanity check: trên nhóm không đổi anchor ở bất kỳ bước nào, $|\Delta \text{IR}| \approx 0$.
   - **Anchor-switching rate:** báo Mean / Median / Std (so sánh với Table 11 BoNG `0.2656`).
   - **Split báo cáo `453 held-out` vs `553 full`** (loại 100 prompt `stratified_100` đã dùng ở pilot B1).
4. **Xuất `BAO_CAO_BONG.md`** (theo chuẩn `experiments/ext_report.py`): **không bao giờ ghi đè** file báo cáo đã có — nếu trùng tên thì tự thêm hậu tố ngày giờ `_YYYYMMDD-HHMMSS.md`.

#### D. `test_bong.py` (9 Unit Tests CPU — chạy không cần `diffusers`/`pytest`)
1. **`test_sigma_zero_equivalence`:** với UNet/VAE mock xác định, BoNG gốc (`use_smoothing=False`) và RS-BoNG (`use_smoothing=True, sigma=0.0`) cho latents, `model_output`, và `best_idx` **khớp bit-for-bit**.
2. **`test_rng_isolation`:** chạy RS-BoNG (`sigma=0.35, M=4`) với reward hằng (cố định `best_idx=0`) so với BoNG gốc trong chế độ DDPM (`eta=1.0`). Kiểm tra **`torch.get_rng_state()`** và tensor `latents` cuối cùng **trùng khớp tuyệt đối** (đảm bảo smoothing noise không làm lệch global DDPM noise stream).
3. **`test_guidance_math_and_anchor_zero`:** kiểm tra giải tích `delta_x0[best_idx] == 0` (hạt thắng không bị dịch chuyển), các hạt $n \neq i^*$ dịch đúng dấu về phía `x0_hat[best_idx]`, và `model_output` được cast lại đúng dtype (`float16`/`float32`).
4. **`test_window_indexing_and_reset`:** kiểm tra `BoNGDDIMScheduler` gọi callback đúng $K = t_{\text{end}} - t_{\text{start}}$ lần ở các chỉ số `i` 0-based trong `[t_start, t_end)`, và reset `_bong_step_idx = 0` đúng khi gọi `set_timesteps()` cho prompt tiếp theo.
5. **`test_noise_modes_determinism_iid_and_crn`:** kiểm tra `independent_iid` tạo nhiễu khác nhau giữa các hạt trong khi `coupled_crn` dùng chung cùng tensor nhiễu cho cả $N$ hạt; chạy lại cùng `(seed, prompt_idx)` cho kết quả hoàn toàn tất định.
6. **`test_sdxl_fp32_vae_cast`:** kiểm tra `decode_x0_latents` xử lý đúng nhánh `force_upcast=True` (`fp16` latents → `fp32` VAE decode, `chunk_size=1`, khôi phục `vae.dtype=float16`) mà không lỗi dtype.
7. **`test_diagnostics_flip_and_switch`:** kiểm tra `BoNGDiagnostics` tính chính xác `flip_count`, `any_step_flipped`, `flip_rate`, `mean_raw_gap_at_flip`, `switch_rate`, và `default_bong_hparams`.
8. **`test_eval_stats_and_pilot_selection`:** kiểm tra `paired_bootstrap_ci`, `geneval_overall` (macro-average 6 task), `compute_gain_by_flip` (nhóm `unchanged` $\Delta = 0.0$), `anchor_switch_stats`, `split_heldout_and_full` (`453/553`), `select_pilot_choice` (quy tắc IID vs CRN + guardrail Diversity), `non_overwriting_path`, và `build_markdown_report`.
9. **`test_real_diffusers_ddim_scheduler`:** tự skip trên máy local nếu thiếu `diffusers`; chạy tự động ở Cell 4 trên mọi Colab notebook để xác nhận tương thích thật với `diffusers.DDIMScheduler`.
- **Trạng thái kiểm thử local (22/12/2026):** `python notebooks_temp/extra_experiments/B_bong/test_bong.py` → **`8/8 OK, 1 skipped (diffusers not installed)`**.
- **Lưu ý trước khi chạy Colab:** push thư mục `notebooks_temp/extra_experiments/B_bong/` lên nhánh `main` của repo (vì Cell 2 của các notebook thực hiện `git pull origin main`).
- **Regression check:** repo gốc hoàn toàn không bị chỉnh sửa (`git diff` rỗng trên các file tracked).

---

## 4. Thiết kế chi tiết các giai đoạn thí nghiệm (B0 → B4), Cách chạy & Ngân sách GPU

### 4.1. Bảng tổng quan các giai đoạn & Ngân sách ước lượng

Cơ sở ước lượng thời gian: tốc độ đo thực tế trên Colab từ [`../README.md`](../README.md) (`L4 = 1.94 unit/giờ`, `A100 = 6.5 unit/giờ`); trên A100 BoNG SD 1.5 DDPM-100 $N=4$ tốn `8.06 s/prompt`, L4 chậm hơn khoảng `2.2–2.8×` (`~18–22 s/prompt`, tức **~2.8–3.4 h L4** cho 1 run 553 prompts). *Sẽ cập nhật lại ước lượng ngay sau khi đo thực tế ở B0.*

| Giai đoạn | Notebook (`B_bong/`) | Mô hình & Thiết lập | Prompts × Seeds | GPU | Giờ ước lượng | Colab Units ước lượng | Dung lượng Drive | Phụ thuộc |
|---|---|---|---|---|---:|---:|---:|---|
| **B0 · Smoke & Repro** | `B0_BoNG_Repro_Smoke_Colab.ipynb` | SD 1.5 DDPM-100, $N=4$, `[40,44)`, $s=6$ (5 smoke + repro BoNG) | `5` + `stratified_100` × 1 (`100`) | **L4** | ~1.0 h | ~2 units | < 0.5 GB | `test_bong.py` xanh |
| **B1 · Pilot $\sigma$ & Probe** | `B1_RSBoNG_Pilot_Sigma_SD15_Colab.ipynb` | SD 1.5 DDPM-100: quét $\sigma \in \{0.10, 0.25, 0.50, 1.0\}$ ($M=4$, cố định IID) + probe $N=8$ (BoNG vs RS-BoNG) | `stratified_100` × 1 (`100`) | **L4** | ~3.5–4.5 h | ~7–9 units | ~1.5 GB | Gate B0 ĐẠT |
| **B2 · Main 553 ($N=4$)** | `B2_BoNG_vs_RSBoNG_SD15_N4_Colab.ipynb` | SD 1.5 DDPM-100, $N=4$, BoNG vs RS-BoNG ($\sigma^*, M=4$) | **553** × 3 (`50, 100, 150`) | **L4** | ~18–21 h | ~35–41 units | ~4 GB | Gate B1 + khóa `pilot_choice.json` |
| **B3 · Scaling $N$ & Controls** | `B3_RSBoNG_Scaling_Controls_SD15_Colab.ipynb` | SD 1.5 DDPM-100: $N=2, 8$ (BoNG vs RS) + BoNG $N=5$ + BoNG $K=5$ `[40,45)` + RS-BoNG $M=1$ *(+ optional `[20,24)`)* | **553** × 1 (`100`) | **L4** | ~18–22 h | ~35–43 units | ~5 GB | B2 xong (hoặc chạy song song với B2) |
| **B4a · Cross-sampler (ưu tiên cao)** | `B4a_BoNG_vs_RSBoNG_SD15_DDIM50_Colab.ipynb` | SD 1.5 **DDIM-50** (`eta=0`), $N=4$, `[21,23)`, $s=6$ | **553** × 1 (mở rộng 3 nếu dư) | **L4** | ~3–4 h (1 seed) | ~6–8 units | ~1.5 GB | Gate B1 |
| **B4b · Cross-backbone (tùy chọn)** | `B4b_BoNG_vs_RSBoNG_SDXL_Colab.ipynb` | **SDXL** DDIM-50 (`[20,22)`, $s=4$) hoặc DDPM-100 (`[24,28)`, $s=4$) | pilot `50` + **553** × 1 (`100`) | **A100** | ~6–12 h | ~39–78 units | ~8–10 GB | B2 đạt & dư A100 |

- **Tổng bộ cốt lõi đủ mạnh cho ICML 2027 (B0 + B1 + B2 + B3 + B4a):** **~44–53 giờ L4 (~86–104 Colab units)** — **hoàn toàn không cần A100**, chạy gọn trong 5–7 ngày nếu chia 2–3 người giống đợt E1–E4.

### 4.2. Chi tiết từng giai đoạn & Lệnh CLI dự kiến

*(Tất cả notebook đặt `AUTO_DISCONNECT = True` ở cell cuối, tự tải code mới từ repo, dùng `--per_prompt_seed True --resume`, và tự xuất/cập nhật `BAO_CAO_BONG.md`.)*

#### Giai đoạn B0 — Smoke Test & Tái lập BoNG gốc
- **Mục tiêu:** (1) xác nhận `run_bong.py` chạy đúng VRAM (~8.9 GiB), đo thời gian thật trên L4 (`s/prompt` cho BoNG và RS-BoNG), xác nhận `sigma=0` bit-exact với BoNG gốc và RNG isolation hoạt động đúng trên GPU; (2) tái lập **BoNG gốc** trên `stratified_100` để chắc chắn implementation không sai khác so với `aailab-kaist/BoNG`.
- **Cấu hình:**
  1. Smoke 5 prompts (`--prompt_indices 0-4`): BoNG, RS-BoNG (`sigma=0.0`), RS-BoNG (`sigma=0.25, M=4`, bật/tắt `log_diagnostics` để đo overhead thật).
  2. Repro BoNG gốc trên `stratified_100`:
     ```bash
     python notebooks_temp/extra_experiments/B_bong/run_bong.py \
       --model_name runwayml/stable-diffusion-v1-5 \
       --prompt_indices stratified_100 \
       --num_particles 4 --num_inference_steps 100 --eta 1.0 --guidance_scale 7.5 \
       --bong_t_start 40 --bong_t_end 44 --bong_scale 6.0 \
       --use_bong_smoothing False --bong_log_diagnostics True \
       --seed 100 --per_prompt_seed True --save_individual_images \
       --output_dir /content/drive/MyDrive/RS-LiDAR/extra_experiments/B_bong/runs \
       --run_name B0_BoNG_SD15_DDPM100_N4_s100_strat100
     ```
- **Cách chạy:** upload `B0_BoNG_Repro_Smoke_Colab.ipynb` → chọn **L4** → **Run all**.
- **Đầu ra cần gửi:** `BAO_CAO_BONG.md` (phần B0) + log thời gian `s/prompt` & peak VRAM.

#### Giai đoạn B1 — Pilot chọn $\sigma$ & Probe $N=8$ (cố định `independent_iid`)
- **Mục tiêu:** Cố định `noise_mode = independent_iid` và `M = 4` (nhất quán với `main.tex` Table `tab:noise_mode_ablation`, nơi I.I.D. thắng Coupled CRN; cờ `--bong_noise_mode` vẫn giữ trong `bong_core.py`/`run_bong.py` để phòng khi cần kiểm tra lại sau). Chọn cố định **$\sigma^*$ duy nhất** trên `stratified_100` trước khi chạm vào 453 prompts held-out; đồng thời probe nhanh xem hiệu ứng ở $N=8$ có mạnh hơn $N=4$ không.
- **Danh sách run (tất cả `stratified_100`, `seed=100`, `--per_prompt_seed True`, `--bong_log_diagnostics True`):**
  1. Baseline BoNG ($N=4$) — **dùng lại từ B0**, không chạy lại.
  2. RS-BoNG ($N=4, M=4$, `independent_iid`) với **$\sigma \in \{0.10, 0.25, 0.50, 1.0\}$** (4 run).
  3. Probe $N=8$: BoNG ($N=8$) vs RS-BoNG ($N=8, M=4$, `independent_iid`, $\sigma_{\text{best}}$) (2 run).
- **Quy tắc khóa tham số (`pilot_choice.json` — xác định trước, không sửa sau khi xem test):**
  - Chỉ giữ các ứng viên $\sigma$ có **Diversity drop ≤ 5%** (hoặc không thấp hơn BoNG > 0.015 CLIP distance) và **held-out CLIP không giảm** quá 0.002.
  - Chọn $\sigma^*$ tối đa hóa `Mean IR` trên `stratified_100` (nếu hai $\sigma$ chênh `< 0.010` Mean IR thì ưu tiên cái có **GenEval** cao hơn, tiếp theo là `BoN IR` cao hơn).
  - `noise_mode_star` mặc định là `"independent_iid"` (do không chạy CRN ở B1; `eval_bong.py` tự giữ `"independent_iid"` khi không có run `coupled_crn`).
- **Đầu ra:** `pilot_choice.json` + `BAO_CAO_BONG.md`. **Dừng chờ tác giả duyệt & khóa `pilot_choice.json` trước khi chạy B2.**

#### Giai đoạn B2 — Main Benchmark 553 Prompts (SD 1.5, DDPM-100, $N=4$, 3 seeds)
- **Mục tiêu:** Trả lời dứt điểm **RQ1** và **RQ2** bằng kết quả chuẩn ICML trên toàn bộ **553 GenEval prompts × 3 seeds (`50, 100, 150`)**.
- **Danh sách run (6 run, mỗi run 553 prompts):**
  - `BoNG`: `seed ∈ {50, 100, 150}` (3 run).
  - `RS-BoNG` ($\sigma^*, M=4$, `noise_mode*` từ `pilot_choice.json`): `seed ∈ {50, 100, 150}` (3 run).
  - Chỉ bật `--bong_log_diagnostics True` ở `seed=100` (phục vụ bảng Gain-by-Flip & Anchor Switching); ở `seed=50, 150` tắt diagnostics để giữ tốc độ tối đa và ghi **wall-clock time chuẩn xác** (có thể chạy thêm 1 micro-benchmark 50 prompt tắt diagnostics cho seed 100 nếu cần số Time đồng nhất tuyệt đối).
- **Lệnh CLI mẫu (RS-BoNG, seed 100):**
  ```bash
  python notebooks_temp/extra_experiments/B_bong/run_bong.py \
    --model_name runwayml/stable-diffusion-v1-5 \
    --num_particles 4 --num_inference_steps 100 --eta 1.0 --guidance_scale 7.5 \
    --bong_t_start 40 --bong_t_end 44 --bong_scale 6.0 \
    --use_bong_smoothing True --bong_sigma <SIGMA_STAR> --bong_M 4 \
    --bong_noise_mode <MODE_STAR> --bong_log_diagnostics True \
    --seed 100 --per_prompt_seed True --save_individual_images \
    --output_dir /content/drive/MyDrive/RS-LiDAR/extra_experiments/B_bong/runs \
    --run_name B2_RSBoNG_SD15_DDPM100_N4_sig<SIGMA_STAR>_M4_s100
  ```
- **Ghi chú:** Dùng `--num_shards` / `--shard_id` hoặc chia mỗi run 1 phiên Colab nếu chạy song song nhiều tài khoản. Khi xong, chạy `eval_bong.py` để chấm GenEval (Mean & BoN), Diversity, và sinh `BAO_CAO_BONG.md`.

#### Giai đoạn B3 — Scaling theo $N$, Compute-Matched & Noise Controls (553 prompts, seed 100)
- **Mục tiêu:** Trả lời **RQ3** và **RQ4**.
- **Danh sách run (tất cả `seed=100`, 553 prompts, `--per_prompt_seed True`, dùng lại $\sigma^*$ đã khóa):**
  1. **Scaling $N$:** `BoNG` & `RS-BoNG` ở **$N = 2$** (2 run nhỏ) và **$N = 8$** (2 run lớn). Ghép với $N = 4$ từ B2 tạo đường cong $N \in \{2, 4, 8\}$.
  2. **Compute-matched:**
     - `BoNG` ($N = 5$, trả top-4 hoặc báo trung bình 5) — chi phí cao hơn RS-BoNG (`~+25%` thời gian so với `~+8.6%` của RS-BoNG).
     - `BoNG` ($N = 4, K = 5$, cửa sổ `[40, 45)`) — thêm 1 bước decode + reward (`~+7–8%` thời gian, gần bằng nhất với RS-BoNG $M=4$).
  3. **Noise control:** `RS-BoNG` ($N = 4, M = 1$, cùng $\sigma^*$) — kiểm tra xem nhiễu đơn lẻ có giúp không hay bắt buộc phải **lấy trung bình $M=4$** như RS-LiDAR (đối chiếu với RS-SMC nơi $M=1$ đã đạt phần lớn gain).
  4. **Optional diagnostic (chỉ chạy nếu dư giờ L4):** early-window `[20, 24)` (`BoNG` vs `RS-BoNG`, trước hết trên `stratified_100` ~1h) để kiểm chứng xem smoothing có cứu được vùng mà Tweedie quá nhiễu không (nơi Table 6 bài BoNG thất bại trên GenEval: `0.523` vs Vanilla `0.532`).

#### Giai đoạn B4a — Cross-Sampler: SD 1.5 DDIM-50 (ưu tiên cao, rẻ)
- **Mục tiêu:** Kiểm tra RS-BoNG trên **deterministic ODE sampler** (`eta = 0.0`, 50 bước, cửa sổ `[21, 23)`, $s = 6.0$ theo Section B.2 bài BoNG).
- **Lợi thế:** Chỉ 50 bước UNet và $K = 2$ bước BoNG nên nhanh gấp đôi DDPM-100 (~3–4 giờ L4 cho cả cặp BoNG + RS-BoNG trên 553 prompts, seed 100). Lưu ý trên DDIM-50 có thể kiểm tra nhanh $\sigma \in \{0.10, 0.25, \sigma^*\}$ trên `stratified_100` nếu $\sigma^*$ từ DDPM-100 khác biệt.

#### Giai đoạn B4b — Cross-Backbone: SDXL (chỉ chạy khi dư ngân sách A100)
- **Mục tiêu:** Xác nhận tổng quát sang **SDXL (2.6B)** với cấu hình BoNG chuẩn:
  - Ưu tiên **DDIM-50** (`eta=0.0`, `[20, 22)`, $s=4.0$, ~6–8 h A100 cho cả cặp 553 prompts) vì tiết kiệm unit A100 hơn DDPM-100 (`[24, 28)`, $s=4.0$, ~12–16 h A100).
- Chạy pilot nhỏ 50 prompts chọn $\sigma \in \{0.10, 0.25\}$ (tham chiếu SDXL của RS-LiDAR dùng `0.25` và RS-SMC dùng `0.15`), sau đó chạy full 553 prompts, 1 seed (`100`).

### 4.3. Gợi ý phân công song song (nếu chia 2–3 người)

- **Người 1 (Lead / code + B0 → B1 → B2 seed 100):** chạy B0, B1, duyệt `pilot_choice.json`, chạy B2 `seed=100` + B4a (DDIM-50).
- **Người 2 (B2 seeds 50 & 150):** sau khi `pilot_choice.json` khóa, chạy 2 cặp `BoNG` / `RS-BoNG` cho `seed=50, 150` (~12–14 h L4).
- **Người 3 (B3 scaling & controls):** sau khi `pilot_choice.json` khóa, chạy `N=2, 8`, compute-matched (`N=5` / `K=5`), và `M=1` (~18–22 h L4).
- Nhờ `--resume` và thư mục dùng chung `MyDrive/RS-LiDAR/extra_experiments/B_bong/runs/`, ba người không giẫm chân nhau (mỗi run một `run_name` duy nhất).

---

## 5. Expected Output, Mốc `THẬT` & Cổng quyết định (Gates)

### 5.1. Bảng mốc `THẬT` để đối chiếu và kiểm tra tái lập

**A. SD 1.5, DDPM-100, $N = 4$, 553 GenEval prompts (ImageReward là reward tối ưu):**

| Phương pháp | Nguồn | Mean IR | Mean CLIP | Mean GenEval | BoN IR | BoN CLIP | BoN GenEval | Diversity ↑ | Time (s) | VRAM (GiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla | `THẬT` BoNG T1, T2, T13 | `-0.001` | `0.271` | `0.426` | `0.742` | `0.284` | `0.525` | `0.313` | `7.07` | `8.90` |
| LiDAR | `THẬT` `main.tex` T1 | `0.341` | `0.277` | `0.475` | – | – | – | – | `13.41` | `8.90` |
| RS-LiDAR (của mình) | `THẬT` `main.tex` T1 | `0.376` | `0.278` | `0.492` | – | – | – | – | `15.36` | `8.90` |
| SMC (FK-Steering) | `THẬT` `main.tex` T2 / `tab:smc_heldout`* | `0.563` | `0.282`* | `0.507`* | `0.684` | `0.282`* | `0.510`* | – | – | – |
| SMC (FK-Steering) | `THẬT` BoNG T1, T13 | `0.641` | `0.283` | `0.517` | `0.826` | `0.286` | `0.529` | `0.155` | `8.23` | `8.90` |
| RS-SMC (của mình) | `THẬT` `main.tex` T2 / `tab:smc_heldout`* | `0.744` | `0.284`* | `0.525`* | `0.816` | `0.284`* | `0.533`* | – | – | – |
| **BoNG (mốc chính)** | **`THẬT` BoNG T1, T2, T13** | **`0.506`** | **`0.280`** | **`0.511`** | **`0.894`** | **`0.286`** | **`0.555`** | **`0.224`** | **`8.06`** | **`8.90`** |

*(Ghi chú: `*` là số từ 1 seed `tab:smc_heldout` trong `main.tex`; BoNG paper dùng MMDetection GenEval còn `main.tex` dùng HF Mask2Former Swin-S nên giá trị tuyệt đối GenEval có thể lệch nhỏ ~0.005–0.015 — **so sánh chính luôn là cặp BoNG vs RS-BoNG chạy trong cùng pipeline này**.)*

**B. Các mốc `THẬT` phụ (dùng để kiểm tra tái lập B0, B3, B4a, B4b):**
- **BoNG Anchor-switching rate** (BoNG Table 11, 553 prompts, 3 runs): `THẬT` Mean = **`0.2656`**, Median = **`0.2737`**, Std = **`0.0161`**.
- **BoNG Window ablation `[20, 24]`** (BoNG Table 6, 1 seed, BoN): `THẬT` IR = `0.753`, CLIP = `0.282`, GenEval = `0.523` (so với `[40, 44]`: IR `0.875`, GenEval `0.559`, Vanilla: IR `0.713`, GenEval `0.532`).
- **BoNG SD 1.5 DDPM-100, $N = 2$** (BoNG Table 1, BoN): `THẬT` IR = `0.511`, CLIP = `0.280`, GenEval = `0.491`.
- **BoNG SD 1.5 DDIM-50, $N = 4$** (BoNG Table 1, BoN): `THẬT` IR = `0.793`, CLIP = `0.285`, GenEval = `0.535`.
- **BoNG SDXL DDIM-50, $N = 4$** (BoNG Table 1, BoN): `THẬT` IR = `1.149`, CLIP = `0.292`, GenEval = `0.606`.
- **BoNG SDXL DDPM-100, $N = 4$** (BoNG Table 1, BoN): `THẬT` IR = `1.259`, CLIP = `0.290`, GenEval = `0.648`.
- **BoNG Cost breakdown (A100)** (BoNG Table 10, $N=16$): `THẬT` UNet `14.93 ms`, VAE `32.69 ms`, Postproc `10.50 ms`, ImageReward `14.43 ms` per particle → RS-BoNG $M=4, N=4, K=4$ dự kiến thêm ~`+0.69 s` (`8.06 s → ~8.75 s`).

---

### 5.2. Ví dụ bảng đầu ra mong đợi (⚠️ TOÀN BỘ SỐ DƯỚI ĐÂY LÀ `MOCK`)

#### B0 · Smoke & Repro (`stratified_100`, SD 1.5 DDPM-100, $N=4$, seed 100)

| Run | Mean IR | BoN IR | BoN GenEval | CLIP dist | Switch rate | Peak VRAM | Thời gian L4 / prompt |
|---|---:|---:|---:|---:|---:|---:|---:|
| BoNG (của mình) | MOCK `0.502` | MOCK `0.886` | MOCK `0.548` | MOCK `0.221` | MOCK `0.26` | MOCK `8.9 GiB` | MOCK `~19 s` |
| *Đối chiếu BoNG paper* | *`THẬT 0.506`* | *`THẬT 0.894`* | *`THẬT 0.555`* | *`THẬT 0.224`* | *`THẬT 0.266`* | *`THẬT 8.90 GiB`* | *`THẬT 8.06 s (A100)`* |

#### B1 · Pilot quét $\sigma$ (`stratified_100`, $N=4$, $M=4$, IID)

| Phương pháp | $\sigma$ | Flip rate (prompt) | Mean IR | BoN IR | Mean GenEval | Mean CLIP | Diversity |
|---|---:|---:|---:|---:|---:|---:|---:|
| BoNG (mốc) | `0.00` | `0%` | MOCK `0.502` | MOCK `0.886` | MOCK `0.509` | MOCK `0.280` | MOCK `0.221` |
| RS-BoNG | `0.10` | MOCK `11%` | MOCK `0.514` | MOCK `0.893` | MOCK `0.513` | MOCK `0.280` | MOCK `0.222` |
| **RS-BoNG** | **`0.25`** | **MOCK `24%`** | **MOCK `0.538`** | **MOCK `0.918`** | **MOCK `0.521`** | **MOCK `0.281`** | **MOCK `0.224`** |
| RS-BoNG | `0.50` | MOCK `37%` | MOCK `0.529` | MOCK `0.909` | MOCK `0.518` | MOCK `0.281` | MOCK `0.229` |
| RS-BoNG | `1.00` | MOCK `51%` | MOCK `0.491` | MOCK `0.879` | MOCK `0.505` | MOCK `0.279` | MOCK `0.238` |

#### B2 · Kết quả chính (`553` prompts, SD 1.5 DDPM-100, $N=4$, mean ± std qua 3 seeds)

| Phương pháp | Mean IR | BoN IR | Mean GenEval | BoN GenEval | Mean CLIP | Mean HPS | Diversity (CLIP dist) | Time (s, A100 est.) | VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BoNG | MOCK `0.505 ± 0.008` | MOCK `0.891 ± 0.009` | MOCK `0.510 ± 0.004` | MOCK `0.552 ± 0.006` | MOCK `0.280` | MOCK `0.273` | MOCK `0.223` | `THẬT 8.06` | `THẬT 8.90` |
| **RS-BoNG ($\sigma^*, M=4$)** | **MOCK `0.542 ± 0.006`** | **MOCK `0.924 ± 0.007`** | **MOCK `0.523 ± 0.004`** | **MOCK `0.566 ± 0.005`** | **MOCK `0.281`** | **MOCK `0.275`** | **MOCK `0.225`** | **MOCK `~8.75`** | **MOCK `8.90`** |
| $\Delta$ [95% CI] | MOCK `+0.037 [+0.021, +0.052]*` | MOCK `+0.033 [+0.014, +0.051]*` | MOCK `+0.013 [+0.004, +0.022]*` | MOCK `+0.014 [+0.002, +0.026]*` | MOCK `+0.001` | MOCK `+0.002` | MOCK `+0.002` | MOCK `+0.69` | `0.00` |

#### B2 · Gain-by-Flip (kiểm chứng cơ chế, `seed=100`, 553 prompts, isolated RNG)

| Nhóm prompt | Số prompt $n$ | $\Delta$ Mean IR | $\Delta$ BoN IR | $\Delta$ Mean GenEval | Ghi chú kiểm chứng |
|---|---:|---:|---:|---:|---|
| **Có đổi anchor** (`any_step_flipped = True`) | MOCK `135` (`24%`) | MOCK `+0.151` | MOCK `+0.135` | MOCK `+0.053` | Toàn bộ cải thiện tập trung ở đây |
| **Không đổi anchor** (`any_step_flipped = False`) | MOCK `418` (`76%`) | **`0.000`** | **`0.000`** | **`0.000`** | **Bắt buộc bằng 0** nhờ isolated RNG |

#### B3 · Scaling $N$, Compute-Matched & Noise Control (553 prompts, `seed=100`)

| Cấu hình | Time est. (A100) | Mean IR (BoNG → RS-BoNG) | BoN IR (BoNG → RS-BoNG) | $\Delta$ Mean IR |
|---|---:|---:|---:|---:|
| $N = 2$ | MOCK `~4.1 s → ~4.4 s` | MOCK `0.270 → 0.292` | MOCK `0.508 → 0.525` | MOCK `+0.022` |
| $N = 4$ (từ B2) | MOCK `8.06 s → ~8.75 s` | MOCK `0.505 → 0.542` | MOCK `0.891 → 0.924` | MOCK `+0.037` |
| $N = 8$ | MOCK `~16.1 s → ~17.5 s` | MOCK `0.730 → 0.785` | MOCK `1.120 → 1.168` | MOCK `+0.055` |
| BoNG $N = 5$ (compute-matched, chậm hơn) | MOCK `~10.1 s` | MOCK `0.560` (chi phí `+25%`) | MOCK `0.945` | — (so trên đường Pareto) |
| BoNG $N = 4, K = 5$ `[40,45)` | MOCK `~8.7 s` | MOCK `0.520` | MOCK `0.902` | RS-BoNG $K=4$ hơn MOCK `+0.022` |
| RS-BoNG $N = 4, M = 1$ (noise control) | `~8.06 s` | MOCK `0.488` | MOCK `0.875` | Thấp hơn BoNG (giống RS-LiDAR) |

---

### 5.3. Cổng quyết định (Gates)

| Cổng | Trạng thái | Tiêu chí | Hành động tiếp theo |
|---|---|---|---|
| **Gate B0** (Repro BoNG) | ✅ ĐẠT | `sigma=0` bit-exact, RNG isolation pass, Mean IR nằm trong `[0.46, 0.55]` & BoN IR trong `[0.85, 0.93]` (lệch ≤ `0.04` so với bài BoNG) | Chạy ngay B1 |
| | ❌ TRƯỢT | Lệch > `0.04` hoặc `sigma=0` / RNG test fail | **Dừng hoàn toàn.** So từng dòng `BoNGDDIMScheduler` với `aailab-kaist/BoNG` (check `sigma_t`, `sqrt_alpha`, 0-based `i`, `clamp(-1,1)`, `prediction_type`) |
| **Gate B1** (Pilot $\sigma$ & $N=8$) | ✅ **Kịch bản A** | Có $\sigma^*$ tăng rõ `Mean IR` (≥ `+0.020`) **và** `GenEval` không giảm (hoặc tăng), Diversity tụt ≤ 5% ở $N=4$ | Khóa `pilot_choice.json`, chạy full **B2 → B3 → B4a** |
| | ⚠️ **Kịch bản B** | Gain nhỏ ở $N=4$ (`0.005–0.019`) nhưng rõ hơn ở **$N=8$** (≥ `+0.025`) | Khóa `pilot_choice.json`, vẫn chạy B2 ($N=4$, 3 seeds) **và ưu tiên cao nhất cho $N=8$ (hoặc thêm $N=16$ trên 200 prompts)** — framing nhấn mạnh scaling với $N$ |
| | ❌ **Kịch bản C** | Mọi $\sigma \in \{0.10, 0.25, 0.50, 1.0\}$ đều ≤ BoNG trên cả $N=4$ lẫn $N=8$ | **Không đốt GPU chạy B2!** Chẩn đoán ngay bằng `bong_diagnostics`: (i) flip rate quá thấp/quá cao? (ii) ở `anchor_flipped`, reward thô của anchor mới giảm quá mạnh? (iii) thử thêm $\sigma$ nhỏ hơn `{0.03, 0.05}` hoặc `s` nhẹ hơn. Nếu bản chất BoNG không có gain → báo trung thực như một finding về *tính tương tác động học giữa các hạt* thay vì cố ép |
| **Gate B2** (Main 553) | ✅ ĐẠT | RS-BoNG > BoNG trên **tất cả 3 seeds** ở Mean IR, BoN IR; GenEval CI dương hoặc không âm; Diversity giữ trong $\pm 5\%$; `unchanged` $\Delta = 0.000$ | Đưa RS-BoNG vào **main text** (Table chính + Gain-by-Flip + Figure 2) |
| | ⚠️ LẪN LỘN | IR tăng rõ có ý nghĩa, GenEval tăng nhỏ (CI chạm 0) hoặc ngược lại | Báo trung thực số + 95% CI, tách rõ phân tích `453 held-out` vs `553 full`, kiểm tra **B3 ($N=8$)** và **B4a (DDIM-50)** |
| **Gate B3** (Controls) | ✅ ĐẠT | $M=4 > M=1$; RS-BoNG tốt hơn BoNG $K=5$ và nằm trên đường Pareto của BoNG $N=5$ | Đủ mạnh để phản biện mọi câu hỏi về compute-budget & "noise vs smoothing" |
| | ⚠️ M=1 ≈ M=4 | Giống kết quả RS-SMC ($M=1$ đạt phần lớn gain ở Tweedie) | Ghi nhận rõ **cùng quy luật với RS-SMC** (khi chấm trên Tweedie mờ, bản thân nhiễu đã có tác dụng regularization; $M=4$ vẫn giảm phương sai và cho kết quả tốt nhất) |

---

## 6. Giao thức đánh giá thống kê & Kế hoạch đưa vào `main.tex`

### 6.1. Giao thức đánh giá & Checklist báo cáo
- **Đủ 2 chế độ của BoNG:** luôn báo song song **Mean** (trung bình trên $N$ ảnh, multi-output) và **BoN** (ảnh có raw ImageReward cao nhất, single-output).
- **Chống reward hacking:** tối ưu `ImageReward`, giữ held-out **GenEval** (HF Mask2Former), **CLIPScore**, **HPSv2.1**.
- **Diversity bắt buộc:** Vendi score (CLIP ViT-B/32), mean pairwise LPIPS (AlexNet), và mean pairwise CLIP cosine distance.
- **Chi phí thực tế:** tách riêng thời gian UNet, VAE decode, `ImageReward` scoring (tắt `log_diagnostics`), và peak GPU VRAM (`torch.cuda.max_memory_allocated`).
- **Thống kê:** mean ± std qua 3 seeds (`50, 100, 150`) + paired bootstrap 95% CI (10,000 resamples theo prompt) + win/tie/loss rate + báo song song **453 held-out prompts** và **553 full prompts**.

### 6.2. Kế hoạch cập nhật `main.tex` (chỉ sau khi có kết quả thật)

1. **Title & Abstract:** cân nhắc chuyển sang framing của thầy:
   *"Which Rewards Survive Generation? Smoothed Candidate Selection for Test-Time Alignment of Diffusion Models"* (hoặc *"Rethinking Candidate Selection..."*).
2. **Figure 2 (Overview):** mở rộng từ 2 nhánh (**LiDAR**, **SMC**) thành **3 nhánh derivative-free samplers** (**LiDAR**, **SMC**, **BoNG**) dùng chung duy nhất khối $\bar{R}_{\sigma,M}$.
3. **Section 4 (Method):** thêm **Section 4.4 `RS-BoNG: Smoothed Best-of-N Guidance`** (~0.3 trang) mô tả thay duy nhất bước chấm điểm $\hat{\mathbf{x}}_0^n$ của BoNG.
4. **Section 5 (Theoretical Analysis):**
   - Rút gọn **Section 5.1 (Proposition 1)** xuống vài dòng nhắc lại bound không giải thích cơ chế (lấy diện tích cho RS-BoNG trong giới hạn 8 trang ICML).
   - Đổi tên **Section 5.2** từ *"Thin-Spike Rejection"* sang ***"Local / Fragile-Reward Rejection"*** để khớp với thực nghiệm Appendix D.12 (lợi thế của A không rơi về nửa ở $\sigma=0.1$ mà đảo chiều ở $\sigma \in [0.25, 0.5]$ cùng quy mô L2 ảnh cuối $\approx 555$).
   - Bổ sung hệ quả 2 câu áp dụng Proposition 2 và Proposition 3 cho hard-`argmax` của BoNG.
5. **Section 6 (Experimental Evaluation):**
   - Thêm bảng chính **BoNG vs RS-BoNG** (Mean + BoN, IR / CLIP / HPS / GenEval / Diversity / Time / VRAM) + **bảng Gain-by-Flip** ngay cạnh `tab:flip_reversal`.
   - Thêm 1 câu cầu nối cho đoạn **Offline planning (RL)**: *"Here, a selected plan must survive closed-loop execution through the inverse dynamics model, just as an image candidate must survive guided denoising."*
6. **Appendix:** thêm bảng đầy đủ 3 seeds, `453 held-out` vs `553 full`, scaling $N \in \{2,4,8\}$, compute-matched ($N=5, K=5$), $M=1$ control, DDIM-50 (và SDXL nếu có), cùng figure minh họa 4 hạt BoNG vs RS-BoNG trên prompt có đổi anchor.

---

## 7. Lộ trình thực thi đề xuất (22/12/2026 → 22/01/2027)

| Khoảng thời gian | Công việc chính | Mốc hoàn thành |
|---|---|---|
| **22/12 – 23/12/2026** | Code `bong_core.py`, `run_bong.py`, `eval_bong.py`, `test_bong.py`, 6 notebooks `B0`–`B4b` trong `B_bong/` | **✅ Hoàn tất 22/12/2026** (`test_bong.py` 8/8 local OK, 6 `.ipynb` valid, 0 sửa file gốc; cần push `B_bong/` lên GitHub trước khi chạy Colab) |
| **24/12 – 25/12/2026** | Chạy **B0** (~1h L4) và **B1** (~4–5h L4) | Qua Gate B0 & Gate B1, **khóa `pilot_choice.json`** |
| **26/12 – 31/12/2026** | Chạy song song **B2** (553 × 3 seeds), **B3** (scaling $N$ + controls), và **B4a** (DDIM-50) | Đủ toàn bộ số thật trong `MyDrive/RS-LiDAR/extra_experiments/B_bong/` |
| **01/01 – 03/01/2027** | Chạy `eval_bong.py` (GenEval, Diversity, bootstrap CI, Gain-by-Flip, `453 held-out` vs `553 full`); tùy chọn chạy **B4b (SDXL)** nếu dư A100 | `BAO_CAO_BONG.md` chốt toàn bộ bảng & figure |
| **04/01 – 12/01/2027** | Viết lại `main.tex` (Title, Fig 2, Sec 4.4, Sec 5, Sec 6, Appendix) & vẽ figure chất lượng cao | Khóa toàn bộ số liệu trước **12/01/2027** |
| **14/01/2027 (AoE)** | **Đăng ký Abstract ICML 2027** | — |
| **15/01 – 22/01/2027 (AoE)** | Chỉnh sửa văn phong, rà checklist ICML, kiểm chứng từng số với raw JSON, **nộp full paper** | **Submit ICML 2027** |
