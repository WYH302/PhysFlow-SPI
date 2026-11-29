# PhysFlow-SPI

**PhysFlow: Factorized Physics-Aware Pixel-Space Flow Matching for Extreme-Compression Single-Pixel Face Reconstruction**

*Yonghao Wu, Jiayang Wu, Wensheng Gan (Corresponding Author, Member, IEEE), and Philip S. Yu (Life Fellow, IEEE)*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-green.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c.svg)](https://pytorch.org/)
[![Venue](https://img.shields.io/badge/IEEE%20T--CI-Submitted-1b4f72.svg)](#citation)

[English](#english) | [中文说明](#中文说明)

---

<p align="center">
  <img src="assets/teaser_m64.png" width="98%" alt="PhysFlow Standard-to-Extreme Single-Pixel Face Reconstruction, Background-Photon OOD Discovery, and RTX 3090 Frontier" />
</p>

## English

### Overview

**PhysFlow** is an open-source PyTorch research codebase for variable-rate single-pixel face reconstruction and reconstruction-free facial analysis spanning standard sub-Nyquist rates ($1.56\%$–$12.5\%$, $M = 1{,}024$–$8{,}192$) down to extreme compression ($0.02\%$–$0.39\%$, $M \in \{16, 32, 64, 128, 256\}$ over a $256 \times 256$ binary digital micromirror device [DMD] aperture, down to $1{:}1024$ compression at $M = 64$).

Rather than hiding optical linearity behind a fixed-rate nonlinear latent decoder or fighting non-negative binary masks with speckle-prone Euclidean adjoints, PhysFlow preserves **exact pixel-space optical linearity end-to-end inside one frozen VAE-free `MiniT2I-B/16` flow transformer** while decoupling range-space consistency from null-space synthesis through three cohesive pillars:

<p align="center">
  <img src="assets/architecture.png" width="98%" alt="PhysFlow Three-Pillar Pure-Vector Architecture: SD-DDF, LP-Flow, and BCM-Solver" />
</p>

1. **SD-DDF (Spectral-Decoupled Dual-Domain Factorizer)**: Pairs zero-parameter Wiener-LMMSE spatial lifting ($\mathbf{x}_{\mathrm{wiener}}$) with subset-adaptive ZCA whitening ($\mathbf{u}_{\mathcal{S}}$) to resolve the $\kappa(\mathbf{\Sigma}_y) \approx 2.38 \times 10^8$ spectral ill-conditioning of non-negative binary DMD masks. A single variable-rate `DINOv2-Small` encoder (`32.1M`) extracts continuous semantic tokens ($\mathbf{C}_{\mathrm{sem}}$), identity ($\mathbf{c}_{\mathrm{id}}$), and 106-point canonical geometry ($\mathbf{c}_{\mathrm{geo}}$) while directly enabling `55.9 FPS` reconstruction-free facial analytics.
2. **LP-Flow (Linear-Coupled Pixel-Space Flow Backbone)**: Adapts one frozen VAE-free pixel-space flow transformer (`MiniT2I-B/16`) via RMSNorm-safe zero-initialized trailing-slot residuals (`[224:240]` for $\mathbf{c}_{\mathrm{id}}$, `[240:256]` for $\mathbf{c}_{\mathrm{geo}}$) and rank-16 $\mathbf{Q}/\mathbf{K}/\mathbf{V}/\mathbf{O}$ attention LoRA (`2.51M` params). The same frozen prior unifies direct standard-rate synthesis (`0.57–0.66 s/img`), 4-step rectified reflow (`PhysFlow-Fast`, `0.355 s/img`, `2.81 FPS`, `7.2x` faster than LSI), and adapter-free ($\gamma_l = 0$) blind-noise-gated null-space self-refinement (`PhysFlow Full`, `0.922 s/img`).
3. **BCM-Solver (Blind Covariance-Manifold Proximal and Pullback Solver)**: Replaces Euclidean back-projection with a closed-form $\mathbf{\Sigma}_x$-metric Kalman-Wiener proximal step (Prior-Covariance Proximal MAP optimality, Proposition 1) governed by an unbiased trailing-quarter noise variance estimator (Laurent–Massart concentration bound, Proposition 2). Exploiting linear RGB warp duality ($\tilde{\mathbf{H}}_{\mathcal{S}}(\mathbf{p}) = \mathbf{H}_{\mathcal{S}}\mathbf{W}_{\mathbf{p}}^{\mathrm{rgb}}$), a lightweight `1.32M` measurement-domain localizer (`MD-FaceLoc`, `0.053 ms`, `18,868 FPS`) extends the frozen prior to arbitrary unaligned apertures with zero extra training images and zero generator retraining.

<p align="center">
  <img src="assets/real_dmd_and_unaligned.png" width="98%" alt="Real European Laboratory DMD Hardware Validation and Real Uncropped Unaligned Arbitrary-FOV Face Recovery" />
</p>

> We share this codebase humbly for reproducible research and community discussion. Suggestions, critiques, issue reports, and pull requests are warmly welcome!

---

### Research Journey & Practical Pitfalls We Encountered

1. **Pitfall 1 — Naive 1D SPI encoders stall near the mean face**: Non-negative binary `{0,1}` DMD patterns couple every scalar measurement to a large DC floor, producing an empirical covariance condition number of $\kappa(\mathbf{\Sigma}_y) \approx 2.38 \times 10^8$ (spanning eight orders of magnitude from top eigenvalues `238.5, 15.8` down to `~1e-6`). Feeding raw 1D measurements into an MLP barely moved past the population mean (`NME@64 = 0.0971` vs. `0.0975`). Equalizing the spectrum via closed-form ZCA whitening + Wiener spatial lifting cut landmark error by `35.2%` immediately with zero extra trainable parameters.
2. **Pitfall 2 — Background-photon OOD collapse in nonlinear latent inversion**: Because unipolar binary masks integrate ambient background light into every bucket, brightening *only* the background outside a portrait pushes bucket readings off a dark-studio StyleGAN-XL manifold (`24.2 -> 13.4 dB`, `-99.4%` AdaFace on controlled scenes; `r = -0.570` PSNR across `N = 479` portraits). Mean-centered pixel-space linear PhysFlow remains invariant (`r = -0.024`).
3. **Pitfall 3 — Bigger vision-language backbones do not automatically win on smooth Wiener lifts**: Replacing `DINOv2-Small` (`32.1M`) with `3.3x` larger `SigLIP2-Base` (`106.7M`) under the identical Stage 1A protocol showed `DINOv2-Small` leading in identity (`+23.4%` at $M=64$, `+18.9%` at $M=256$), landmarks (`0.0568` vs. `0.0580`), and 69-ID 5-fold CV Macro-F1 (`+14.2%`) while running `22.3%` faster.
4. **Pitfall 4 — Decoupling range anchoring from null-space synthesis**: At $1{:}256$–$1{:}1024$ compression, $>99.6\%$ of pixel degrees of freedom lie in the null space $\mathcal{N}(\mathbf{H}_{\mathcal{S}})$, where pixelwise $L_1$ updates pull textures toward oversmoothed MMSE averages. Anchoring geometry via $R_{\phi}$ (`2.27M`) and closing adapter gates ($\gamma_l = 0$) on the same frozen `MiniT2I-B/16` prior under blind-noise-gated orthogonal range projection sharply cuts FID (`119.29 -> 72.83`) and LPIPS (`0.5340 -> 0.4701`) while keeping optical residual $\le 0.46\%$.
5. **Pitfall 5 — Classical spectral GCV under-regularizes under $\kappa \approx 2.38 \times 10^8$**: Estimating noise variance strictly from the trailing-quarter eigenmodes (Proposition 2, calibrated slope $\alpha = 8.0$) raised 6-axis mean PSNR to `14.76 dB` (`+1.39 dB` over GCV, `+3.79 dB` on combined drift N4) and preserved `100%` face detectability under compound 5-effect optical benchtop distortions.

---

### Summary of Main Results (Single NVIDIA RTX 3090 24 GB)

- **Training Footprint**: `1.39` GPU-hours core training (`2.80 GB` peak VRAM via BF16 + block activation checkpointing); `1.85` GPU-hours including refiner, 4-step reflow, attribute head, and optional `MD-FaceLoc`.
- **Standard-Rate 2D Walsh-Hadamard `{0,1}` Recovery (`N = 45` CelebA-HQ, Zero Generator Retraining)**: Outperforms eight baselines (`Pinv`, `TV-FISTA`, `Wiener-LMMSE`, `DDNM`, `OT-ODE`, `FlowDPS`, `PnP-Flow`, `ZS-FLOWER`) at both `6.25%` (`23.49 dB`, `0.339` LPIPS, `0.772` AdaFace, `0.0164` NME, `0.66 s/img`) and `12.5%` (`24.21 dB`, `0.299` LPIPS, `0.876` AdaFace, `0.0124` NME, `0.57 s/img`, `1.8x–4.0x` faster).
- **Full-Cohort CelebA-HQ (`N = 479` Strictly Identity-Disjoint Portraits)**:

| Method | $M=64$ FID $\downarrow$ | $M=64$ AdaFace $\uparrow$ | $M=64$ NME106 $\downarrow$ | $M=64$ LPIPS $\downarrow$ | $M=64$ PSNR $\uparrow$ | $M=256$ FID $\downarrow$ | $M=256$ AdaFace $\uparrow$ | $M=256$ LPIPS $\downarrow$ | $M=256$ PSNR $\uparrow$ | $M=256$ RelRes $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TV-FISTA* | 373.91 | 0.0137 | -- | 0.8561 | 13.74 | 349.62 | 0.0236 | 0.8471 | 14.08 | 0.0100 |
| Wiener-LMMSE | 200.17 | 0.0295 | 0.0869 | 0.7276 | 17.30 | 175.28 | 0.1485 | 0.6921 | 19.46 | **0.0034** |
| PnP-Flow (ICLR 2025) | 138.57 | 0.0065 | 0.4251 | 0.6848 | 11.56 | 135.23 | 0.0093 | 0.6670 | 12.68 | 0.0327 |
| ZS-FLOWER (ICLR 2026) | 155.47 | 0.0070 | 0.4143 | 0.7088 | 11.04 | 151.04 | 0.0110 | 0.7019 | 11.76 | 0.0571 |
| LSI (CVPR 2025) | 167.03 | -0.0067 | 0.1365 | 0.7253 | 7.70 | 119.29 | 0.1462 | 0.5340 | 16.74 | 0.0382 |
| **PhysFlow-Fast (Ours, 0.36 s)** | 92.36 | **0.0501** | **0.0717** | **0.5190** | **17.67** | 79.70 | **0.1709** | **0.4701** | **19.89** | 0.0043 |
| **PhysFlow Full (Ours, 0.92 s)** | **79.08** | 0.0439 | 0.0744 | 0.5195 | 17.36 | **72.83** | 0.1637 | 0.4735 | 19.60 | 0.0046 |

*\*TV-FISTA yields 0/479 face detections.*
- **Real European Laboratory DMD Hardware (CREATIS SPIHIM & ONE-PIX 2026 RGB, Zero Generator Retraining)**: `PhysFlow-ZS` leads all four differential and unipolar `{0,1}` laboratory benchmarks (`15.67 / 18.06 / 21.17 dB` differential and `17.86 dB` unipolar vs. `10.44 dB` PnP-Flow and `13.16 dB` TV-FISTA) and matches TV-FISTA on the ONE-PIX RGB ColorChecker (`22.67` vs. `22.71 dB`) while outperforming all generative baselines.
- **Real Uncropped Unaligned Arbitrary-FOV Recovery (`N = 45` External LaPa, $M=256$, Zero Extra Training Images)**: `PhysFlow + MD-FaceLoc` (`0.053 ms`) achieves **`19.78 dB` PSNR** (`+2.99 dB` vs. LSI), **`0.1297` Buffalo\_L** (`3.29x` LSI, `97.8%` of oracle pose), and `99.0%` of oracle AdaFace.

---

### Installation & Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/WYH302/PhysFlow-SPI.git
cd PhysFlow-SPI

# 2. Create a clean Python 3.12 environment
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1

# 3. Install PyTorch matching your CUDA version, then project dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# 4. Run unit tests and module smoke checks
pytest -q
python scripts/check_gpu.py
python scripts/smoke_modules.py
```

Place public datasets (`FFHQ`, `CelebA`, `CelebA-HQ`, `LaPa`, `WFLW`) under `data/raw/`, official LSI optical mask/baseline assets under `third_party/latent-imaging/paper_checkpoints/`, and pretrained weights (`MiniT2I-B/16`, `FLAN-T5-Large`, `DINOv2-Small`, `InsightFace`, `AdaFace`) under `checkpoints/` (all excluded from version control via `.gitignore`).

### Reproducing Experiments & Figures

```bash
# Data preparation & forward operator check
python scripts/build_real_dataset_cache.py
python scripts/assert_phi_official.py

# Core three-stage training (1.39 GPU-h) & primary benchmarks
python scripts/run_phase1a_real.py
python scripts/run_phase1b_oracle_real.py
python scripts/run_phase2_e2e_physflow.py
python scripts/run_phase3_downstream_and_paper.py
python scripts/eval_lapa_wflw.py
python scripts/run_journal_audit_extras.py
python scripts/run_reviewer_shield_suite.py
python scripts/finish_module_e_full479.py

# Calibration, benchtop twin, SigLIP2 ablation, pixel refiner & 4-step Fast mode
python scripts/run_v3_step1_inference_upgrade.py
python scripts/run_v3_step2_benchtop_twin.py
python scripts/run_v3_step3_siglip2.py
python scripts/run_v3_step4_pixel_refiner.py
python scripts/run_v3_step5_fast4step.py
python scripts/run_v3_step6_final_full479.py
python scripts/run_v3_step6b_quick_checks.py

# Literature protocol anchor, real CREATIS/ONE-PIX DMD hardware & unaligned FOV
python scripts/run_v4_knife1_lsi_protocol.py
python scripts/run_v4_knife2_real_dmd_hardware.py
python scripts/run_v4_knife3_unaligned_fov.py
python scripts/run_v4_knife4_refiner_tv_and_figs.py

# Regenerate publication vector figures
python scripts/generate_fig2_architecture.py
python scripts/generate_journal_figures.py
python scripts/generate_fig7_shield.py
```

### Citation

```bibtex
@article{wu2026physflow,
  author  = {Wu, Yonghao and Wu, Jiayang and Gan, Wensheng and Yu, Philip S.},
  title   = {PhysFlow: Factorized Physics-Aware Pixel-Space Flow Matching for Extreme-Compression Single-Pixel Face Reconstruction},
  journal = {Submitted to IEEE Transactions on Computational Imaging},
  year    = {2026}
}
```

### Acknowledgements

This work was supported in part by the National Natural Science Foundation of China (NSFC) under Grant 62272196 and in part by the Guangzhou Basic and Applied Basic Research Foundation under Grant 2024A04J9971. We sincerely thank the authors and open-source communities behind MiniT2I, Latent Space Imaging (LSI), FLOWER, PnP-Flow, OpenSpyrit/CREATIS, ONE-PIX/Photonics Bretagne, DINOv2, SigLIP 2, InsightFace, and AdaFace.

---

## 中文说明

### 项目简介

**PhysFlow** 是面向单像素人脸重建与免重建视觉分析的开源 PyTorch 实现，覆盖标准亚奈奎斯特采样率（$1.56\%$–$12.5\%$，$M = 1{,}024$–$8{,}192$）至极端压缩采样率（$256 \times 256$ 二值 DMD 光学口径下 $M \in \{16, 32, 64, 128, 256\}$，对应 $0.02\%$–$0.39\%$ 采样率，$M = 64$ 达 $1{:}1024$ 压缩比）。

不同于将光学测量塞入固定采样率非线性潜空间解码器、或在推理端用欧氏伴随矩阵硬投影导致棋盘散斑的做法，PhysFlow 在单一冻结的无 VAE 像素空间流匹配主干（`MiniT2I-B/16`）中**端到端保留单像素成像的精确像素空间线性几何**，并将值域光学一致性与零空间纹理合成解耦为三大协同模块：

1. **SD-DDF（谱解耦双域分解器）**：并行结合零参数闭式 Wiener-LMMSE 空间提升（$\mathbf{x}_{\mathrm{wiener}}$）与子集自适应 ZCA 白化（$\mathbf{u}_{\mathcal{S}}$），破解非负二值 DMD 掩膜导致的 $\kappa(\mathbf{\Sigma}_y) \approx 2.38 \times 10^8$（跨越八个数量级）极端谱病态；单一可变采样率 `DINOv2-Small`（`32.1M`）输出语义矩阵 $\mathbf{C}_{\mathrm{sem}}$、身份向量 $\mathbf{c}_{\mathrm{id}}$ 与 106 点几何向量 $\mathbf{c}_{\mathrm{geo}}$，并直接支持 `55.9 FPS` 免重建属性与关键点分析。
2. **LP-Flow（线性耦合像素空间流主干）**：通过 RMSNorm 安全的零初始化尾槽残差（`[224:240]` 与 `[240:256]`）和秩-16 注意力 LoRA（`2.51M` 参数）微调冻结的 `MiniT2I-B/16`，在单卡 RTX 3090 上仅需 `1.39 GPU-h`（`2.80 GB` 峰值显存）即可统一支持标准采样率无重训重建（`0.57–0.66 s/图`）、4 步校正流蒸馏极速模式（`PhysFlow-Fast`，`0.355 s/图`，`2.81 FPS`，较 LSI 提速 `7.2 倍`）及关闭适配器门控（$\gamma_l = 0$）后的盲噪声门控零空间自精修（`PhysFlow Full`，`0.922 s/图`）。
3. **BCM-Solver（盲协方差流形近端与算子拉回求解器）**：以先验协方差 $\mathbf{\Sigma}_x$ 度量下的严格近端 MAP 更新（Proposition 1）替代欧氏投影，配合无偏尾谱噪声方差估计器（Laurent–Massart 集中界，Proposition 2）实现未知漂移下的盲自适应阻尼 $\lambda_{\mathrm{adapt}}$；针对任意非对齐视场，利用精确线性 RGB 算子拉回对偶性（$\tilde{\mathbf{H}}_{\mathcal{S}}(\mathbf{p}) = \mathbf{H}_{\mathcal{S}}\mathbf{W}_{\mathbf{p}}^{\mathrm{rgb}}$）与 `0.053 ms` 测量域定位器 `MD-FaceLoc`，在零新增训练图像、零重训生成器的前提下实现真实无裁剪非对齐人像高精度恢复（`19.78 dB`，达 Oracle 上界 `97.8%` Buffalo\_L 与 `99.0%` AdaFace）。

### 核心实验结论一览
- **标准采样率零重训（2D Walsh-Hadamard `{0,1}`，$6.25\% / 12.5\%$）**：全面超越 Pinv、TV-FISTA、Wiener-LMMSE、DDNM、OT-ODE、FlowDPS、PnP-Flow 与 ZS-FLOWER 共 8 类基线（`23.49 / 24.21 dB`、`0.339 / 0.299` LPIPS、`0.772 / 0.876` AdaFace，单图仅 `0.57–0.66 s`）。
- **全量 479 张身份不重叠 CelebA-HQ 人像（$M=256$）**：`PhysFlow Full` 达 `72.83 FID`（对比 LSI `119.29`，单图 `0.92 s`）；`PhysFlow-Fast` 达 `0.4701 LPIPS`、`19.89 dB PSNR`、`0.1709 AdaFace`（单图 `0.36 s`，提速 `7.2x`），且在亮背景场景下保持背景亮度不变性（$r = -0.024$，对比 LSI 的 $r = -0.570$ 背景光子崩溃）。
- **真实欧洲实验室 DMD 硬件（CREATIS SPIHIM 与 ONE-PIX 2026 RGB，零生成器重训）**：`PhysFlow-ZS` 在全部 4 组差分与单极性 `{0,1}` 基准上均位列第一（`15.67 / 18.06 / 21.17 dB` 差分，`17.86 dB` 单极性对比 PnP-Flow `10.44 dB` 与 TV-FISTA `13.16 dB`），并在 RGB ColorChecker 上与 TV-FISTA 持平（`22.67` vs. `22.71 dB`）且领先全部生成式基线。

---

### 诚恳致谢与交流欢迎

本仓库旨在分享我们在极端压缩单像素成像上的一些探索与完整可复现代码。**非常欢迎各位老师与同行通过 Issue、PR 或邮件（第一作者 `yonghaowu369@gmail.com` / 通讯作者 `wsgan001@gmail.com`）批评指正与交流探讨！**

本项目基于 [MIT License](LICENSE) 开源。
