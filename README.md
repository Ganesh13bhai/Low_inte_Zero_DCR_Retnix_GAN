# ULLSE: Low-Light Image Enhancement & Statistical Benchmarking Framework

A comparative deep learning study and end-to-end benchmarking pipeline for **Low-Light Image Enhancement**, uniting **Zero-Reference CNNs**, **Supervised Encoder-Decoder CNNs**, **Frequency-Guided Retinex Networks**, and **Conditional GANs** under a unified reproducible evaluation and statistical validation suite.

---

## 1. Project Overview & Core Idea

Low-light images commonly suffer from severe underexposure, poor dynamic contrast, color casts, and amplified sensor noise. This project builds and evaluates a rigorous comparative academic pipeline across four distinct deep learning enhancement paradigms trained on **MIT-Adobe FiveK** and **LOL (Low-Light)** datasets using local Apple Silicon (**MPS**), **CUDA**, or **CPU** acceleration.

Rather than relying solely on visual inspection, performance is quantified using full-reference metrics (**PSNR**, **SSIM**, **MAE**) and non-reference image quality diagnostics, validated through formal hypothesis testing (**95% bootstrap confidence intervals**, **paired Student's t-test**, **Holm-Bonferroni adjusted Wilcoxon signed-rank test**, and **Cohen's $d_z$ effect size**).

---

## 2. Core Deep Learning Concepts Used

### Convolutional Neural Networks (CNN)
A **Convolutional Neural Network (CNN)** processes grid-structured image data by sliding learnable convolutional kernels across spatial regions to extract local features such as edges, textures, and illumination gradients while sharing parameters across the image.
* **Zero-DCE (`DCENet`):** Uses a 7-layer symmetrical CNN with skip concatenations to estimate 24 pixel-wise curve parameter maps ($\alpha$) across 8 iterative quadratic enhancement steps without requiring paired ground-truth images.
* **Supervised U-Net (`UNet`):** Uses a 4-level encoder-decoder CNN with max-pooling, bilinear upsampling, and skip connections to map dark inputs directly to well-lit targets.
* **Frequency-Retinex / Retinexformer (`FrequencyRetinexNet` & `FrequencyRetinexformer`):** Combines convolutional feature blocks with low-pass/high-pass frequency decomposition and channel attention to separate smooth illumination from reflectance/detail and predict an additive residual.

### Generative Adversarial Networks (GAN)
A **Generative Adversarial Network (GAN)** trains two networks in competition: a **Generator ($G$)** that synthesizes enhanced images and a **Discriminator ($D$)** that attempts to distinguish real ground-truth targets from generated outputs.
* **Retinex-GAN (`final/gan_pipeline.py`):** Initializes its generator from the trained `FrequencyRetinexNet` (`retinex_lol_best.pth`) and trains it against a 6-channel conditional **PatchGAN** discriminator (`PatchDiscriminator`) that evaluates `(low_light_input, candidate_image)` pairs at the local patch level.
* **Training Stabilization:** Employs **Spectral Normalization** in the discriminator and a **Least-Squares GAN (LSGAN)** adversarial objective combined with Charbonnier and SSIM reconstruction losses to balance perceptual sharpness with structural fidelity.

### CNN vs. GAN Trade-Off Summary

| Aspect | CNN Models (Zero-DCE, U-Net, Retinex) | GAN Model (Retinex-GAN) |
| :--- | :--- | :--- |
| **Networks Trained** | Single enhancement network | Generator ($G$) + Conditional PatchGAN Discriminator ($D$) |
| **Primary Objective** | Curve estimation (zero-reference) or pixel/SSIM/frequency reconstruction | Reconstruction **plus** adversarial realism via patch-level discrimination |
| **Key Trade-off** | Fast, stable convergence; high pixel and structural fidelity (PSNR/SSIM) | Sharper local textures and higher perceptual realism; does not always maximize pixel-level PSNR/SSIM |

---

## 3. Model Architectures & Comparative Breakdown

| Feature | Model 1: Zero-DCE (`DCENet`) | Supervised Baseline: U-Net (`UNet`) | Model 2: Frequency-Retinex (`FrequencyRetinexNet` / `FrequencyRetinexformer`) | Model 3: Retinex-GAN (`FrequencyRetinexNet` + `PatchDiscriminator`) |
| :--- | :--- | :--- | :--- | :--- |
| **Core Scripts** | `zero_dce.py`, `train.py`, `train_model1_fivek_tensor.py` | `trained_supervised.py`, `final/unet_model.py` | `final/retinex_model.py`, `final/train_model2.py`, `model2/train_model2_retinexformer.py` | `final/gan_pipeline.py`, `final/app_gan.py` |
| **Saved Weights** | `zero_dce_fivek_perfected.pth`, `zero_dce_baseline.pth`, `zero_dce_v2.pth` | `unet_lol_best.pth` | `retinex_lol_best.pth`, `frequency_retinexformer_fivek_13ep.pth` | `retinex_gan_best.pth` |
| **Learning Paradigm** | **Zero-Reference (Unsupervised)** — requires only low-light inputs | **Supervised** — requires paired `(low, high)` images | **Supervised / Frequency-Guided** | **Conditional Adversarial + Supervised** (pix2pix / LSGAN) |
| **Architecture** | 7-layer CNN predicting 24 curve maps ($\alpha$) applied over 8 iterations | 4-level Encoder-Decoder CNN with skip connections | Gaussian / 2D FFT low-pass illumination & high-pass reflectance split + Channel Attention | `FrequencyRetinexNet` Generator + 6-channel Spectral-Normalized PatchGAN Discriminator |
| **Loss Functions** | Spatial Consistency ($L_{spa}$), Exposure Control ($L_{exp}$), Color Constancy ($L_{col}$), Illumination Smoothness ($L_{tv}$) | L1 pixel loss + differentiable $(1 - \text{SSIM})$ | Charbonnier loss + $(1 - \text{SSIM})$ + FFT Frequency L1 | Charbonnier + $(1 - \text{SSIM})$ + weighted LSGAN adversarial loss |
| **Strengths** | Extremely lightweight, fast, native-resolution curve application, works on unpaired datasets | Direct pixel and structural optimization; strong PSNR/SSIM on paired sets | Explicitly separates smooth lighting from edges/noise; preserves frequency structure | Produces crisper textures and realistic local contrast |
| **Limitations** | Can amplify sensor noise on extreme dark scenes without clean references | Can produce slightly smoother textures; needs paired data | Heavier than Zero-DCE; requires paired data for supervised variants | More sensitive training; adversarial loss trades some pixel-exact fidelity for realism |

### Key Conceptual Differences
1. **Zero-Reference Curve Estimation vs. Direct Restoration:** Zero-DCE applies the iterative quadratic curve equation directly to original pixels:
   $$LE(I) = I + \alpha I (1 - I)$$
   Because curve maps are spatially smooth, they are estimated at $256 \times 256$ and upsampled to the photo's full native resolution before applying the 8 iterations. By contrast, U-Net, Frequency-Retinex, and Retinex-GAN directly predict pixel/residual values to actively denoise dark regions.
2. **Spatial-Only vs. Frequency-Aware Processing:** U-Net operates purely in the spatial domain across pooling scales, whereas Frequency-Retinex explicitly isolates low-frequency illumination from high-frequency noise and edges using separable Gaussian filtering (`retinex_model.py`) or 2D `rfft2`/`irfft2` Gaussian low-pass masks (`train_model2_retinexformer.py`).
3. **Pixel Fidelity vs. Perceptual Realism:** U-Net and Frequency-Retinex optimize pixel/structural losses (maximizing PSNR and SSIM), while Retinex-GAN introduces patch-level adversarial feedback to sharpen textures.

---

## 4. Training Workflow & Engineering Optimizations

### Phase 1: Model 1 (Zero-DCE) & Hardware Optimization
1. **Initial Baseline (`train_zero_dce.py`):** Trained on the LOL dataset for 100 epochs (`batch_size=8`, Adam `lr=1e-4`). Average loss dropped from `0.5649` (Epoch 1) to `0.2103` (Epoch 100), producing `zero_dce_baseline.pth`.
2. **Scaling to MIT-Adobe FiveK:** Split the 5,000-image FiveK dataset strictly into **4,500 training images** and **500 unseen held-out test images**.
3. **Solving the 34-Hour Bottleneck via Contiguous RAM Caching (`cache_data.py`):**
   * Decoding $512 \times 512$ PNGs on the fly or reading thousands of separate `.pt` files caused severe disk/CPU overhead on Apple Silicon MPS (estimating 31 to 34 hours for 100 epochs).
   * Following the official Zero-DCE training resolution ($256 \times 256$) and storing pixels as `uint8`, all 4,500 images were packed into a single contiguous ~884 MB tensor (`data/fivek/fivek_256_packed.pt`) in **26 seconds** (`169.85 it/s`).
4. **In-Memory Perfected Training (`train_model1_fivek_tensor.py`):**
   * Loaded the packed tensor directly into RAM (`num_workers=0`, `batch_size=8`), boosting throughput nearly $14\times$ to `3.19 it/s` (~2.9 minutes per epoch).
   * Completed all 100 epochs in under **3 hours**, converging to an average loss of **`0.1833`** and saving `zero_dce_fivek_perfected.pth`.
5. **Interactive Visual Verification (`app_predict.py`):** Verified on raw low-light scenes, boosting mean brightness dynamically (e.g., from **21.2% to 62.1%**, matching the $0.60$ exposure target) while the learned alpha curve map masked bright sky regions (`0.0` adjustment) and targeted dark shadow regions.

### Phase 2: Supervised U-Net, Frequency-Retinex, & Retinex-GAN
* **Supervised U-Net (`trained_supervised.py`):** Trained on paired LOL images (first 435 pairs for training, last 50 sorted pairs for validation, `data/lol_eval15` strictly reserved for final testing) to produce `unet_lol_best.pth`.
* **Frequency-RetinexNet (`final/train_model2.py`):** Trained on the identical LOL paired split using Charbonnier + $(1 - \text{SSIM})$ + FFT Frequency L1 loss to produce `retinex_lol_best.pth`.
* **Frequency-Retinexformer (`model2/train_model2_retinexformer.py`):** Trained on 1,000 RAM-cached FiveK tensors on MPS across 13 epochs (`125 batches/epoch`), converging smoothly from `0.0121` to **`0.0020`** (`frequency_retinexformer_fivek_13ep.pth`).
* **Retinex-GAN (`final/gan_pipeline.py`):** Fine-tuned adversarially from `retinex_lol_best.pth` against `PatchDiscriminator` on the identical LOL split to produce `retinex_gan_best.pth`.

---

## 5. Statistical Validation & Evaluation Framework

All evaluation scripts test models on identical held-out splits:
* **Paired Evaluation (`LOL eval15` & `LOL val50`):**
  * **PSNR (dB):** Pixel reconstruction fidelity (higher is better).
  * **SSIM (0 to 1 / %):** Perceptual structural, luminance, and contrast similarity (higher is better).
  * **MAE (0 to 255):** Mean Absolute Error (lower is better).
  * **Relative Gains & Win Rates:** Percentage improvement over the unenhanced dark input and percentage of images where the enhanced output outperforms the raw input.
* **Unpaired Evaluation (`FiveK last-500`):**
  * Mean Brightness, Shannon Entropy, Immerkaer Noise Estimate ($\sigma$), Gray-World Color Cast, and Highlight Clipping (`> 0.98`).
* **Statistical Rigor (`stats_compare.py`, `accuracy_report.py`, `gan_pipeline.py`):**
  * **95% Bootstrap Confidence Intervals** (10,000 resamples) for means and paired differences.
  * **Wilson Score 95% Confidence Intervals** for per-image win-rate percentages.
  * **Paired Student's t-test** and **Wilcoxon Signed-Rank Test** with **Holm-Bonferroni correction** for multiple comparisons.
  * **Cohen's $d_z$** paired effect size to measure practical significance alongside $p$-values.

---

## 6. Repository Structure

```text
ULLSE/
├── .gitignore                        # Excludes datasets, venv, checkpoints, and large artifacts
├── README.md                         # Project documentation
├── cache_data.py                     # Packs 4,500 FiveK images into data/fivek/fivek_256_packed.pt
├── sanity_check.py                   # Verifies LOL (RGB) and SID (.ARW RAW) data pipelines
├── zero_dce.py                       # Shared Zero-DCE architecture, official losses, and inference helpers
├── train.py                          # Configurable Zero-DCE training with checkpoint resume & CSV logging
├── train_zero_dce.py                 # Initial Zero-DCE baseline training on LOL
├── train_model1_fivek.py             # Disk-based FiveK Zero-DCE training script
├── train_model1_fivek_tensor.py      # Fast in-memory Zero-DCE training on FiveK (100 epochs)
├── trained_supervised.py             # Supervised U-Net training on paired LOL dataset
├── test_model1.py                    # Batch inference script for Model 1 predictions
├── evaluate.py                       # Held-out FiveK & LOL evaluation script
├── ssim_ci.py                        # Standalone SSIM % + 95% bootstrap CI script on LOL eval15
├── app.py / app_predict.py           # Gradio web UI for interactive low-light enhancement
├── model2/
│   └── train_model2_retinexformer.py # 2D FFT Gaussian Low-Pass Frequency-Retinexformer training script
└── final/
    ├── models_io.py                  # Unified loader/inference wrapper (Zero-DCE, U-Net, Retinex, GAN)
    ├── zero_dce.py                   # Zero-DCE module
    ├── unet_model.py                 # Supervised U-Net module
    ├── retinex_model.py              # Separable Gaussian Frequency-RetinexNet architecture
    ├── train_model2.py               # Supervised Frequency-RetinexNet training on LOL
    ├── gan_pipeline.py               # End-to-end Retinex-GAN training, comparison panels & stats
    ├── generate_project_static.py    # Clean tabular summary & project_static.csv generator
    ├── stats_compare.py              # Paired hypothesis testing (t-test, Wilcoxon + Holm, Cohen's d_z)
    ├── accuracy_report.py            # SSIM %, PSNR gains, and win-rate reporting with CIs
    ├── app.py                        # Multi-model Gradio UI (Port 7860)
    └── app_gan.py                    # Dedicated Retinex-GAN Gradio UI (Port 7861)
```

---

## 7. Datasets Layout

Place datasets under `data/` (excluded from Git via `.gitignore`):

```text
data/
├── fivek/
│   └── input/*.png          # 5,000 images (first 4,500 train, last 500 held-out test)
├── lol/
│   ├── low/*.png            # 485 paired images (435 train / last 50 val)
│   └── high/*.png
├── lol_eval15/
│   ├── low/*.png            # Standard 15-image held-out paired test set
│   └── high/*.png
└── sid/
    └── short/*.ARW          # Optional Sony RAW low-light images for sanity_check.py
```

---

## 8. Installation & Setup

```bash
git clone https://github.com/Ganesh13Bhai/<YOUR-REPO-NAME>.git
cd ULLSE
python3 -m venv venv
source venv/bin/activate
pip install torch torchvision pillow numpy scipy scikit-image tqdm gradio matplotlib rawpy
```

Recommended `.gitignore` before pushing updates to GitHub:

```gitignore
venv/
__pycache__/
*.py[cod]
.DS_Store

data/
predictions/
custom_uploads_output/
generated_images/
checkpoints/

*.pth
*.pt
```

---

## 9. Usage Commands

### Step 1: Build the FiveK In-Memory Cache
```bash
python3 cache_data.py
```

### Step 2: Train Models
* **Model 1 — Zero-DCE (In-Memory FiveK, 100 epochs):**
  ```bash
  python3 train_model1_fivek_tensor.py
  # Or configurable run with resume and CSV logging:
  python3 train.py --epochs 100 --out zero_dce_v2.pth
  ```
* **Supervised U-Net Baseline (Paired LOL):**
  ```bash
  python3 trained_supervised.py --epochs 200 --out unet_lol_best.pth
  ```
* **Model 2 — Frequency-RetinexNet (Paired LOL):**
  ```bash
  python3 final/train_model2.py --epochs 60 --out retinex_lol_best.pth
  ```
* **Model 2 Variant — Frequency-Retinexformer (2D FFT):**
  ```bash
  python3 model2/train_model2_retinexformer.py
  ```
* **Model 3 — Retinex-GAN (Adversarial Fine-Tuning & Full Pipeline):**
  ```bash
  python3 final/gan_pipeline.py train --epochs 40
  # Or train and immediately run full evaluation + panel generation:
  python3 final/gan_pipeline.py all
  ```

### Step 3: Run Benchmarking & Statistical Evaluation
* **Formatted Console Table & `project_static.csv`:**
  ```bash
  python3 final/generate_project_static.py
  ```
* **Full Evaluation, Comparison Panels & Summary CSVs (`generated_images/`):**
  ```bash
  python3 final/gan_pipeline.py evaluate
  ```
* **Paired Hypothesis Tests (t-test, Holm-adjusted Wilcoxon, Cohen's $d_z$):**
  ```bash
  python3 final/stats_compare.py
  ```
* **SSIM %, PSNR Gains & Win Rates (`accuracy_report.csv`):**
  ```bash
  python3 final/accuracy_report.py
  ```

### Step 4: Launch Interactive Gradio Web Apps
* **Multi-Model Comparison Dashboard (`http://127.0.0.1:7860`):**
  ```bash
  python3 final/app.py
  ```
* **Dedicated Retinex-GAN App (`http://127.0.0.1:7861`):**
  ```bash
  python3 final/app_gan.py
  ```

---

## 10. Academic References (IEEE Format) & Links

1. C. Guo, C. Li, J. Guo, C. C. Loy, J. Hou, S. Kwong, and R. Cong, "Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Seattle, WA, USA, Jun. 2020, pp. 1780–1789, doi: 10.1109/CVPR42600.2020.00185. ([DOI](https://doi.org/10.1109/CVPR42600.2020.00185) | [arXiv](https://arxiv.org/abs/2001.06826))
2. C. Li, C. Guo, and C. C. Loy, "Learning to Enhance Low-Light Image via Zero-Reference Deep Curve Estimation," *IEEE Trans. Pattern Anal. Mach. Intell. (TPAMI)*, vol. 44, no. 8, pp. 4225–4238, Aug. 2022, doi: 10.1109/TPAMI.2021.3063604. ([IEEE Xplore](https://ieeexplore.ieee.org/document/9369102) | [arXiv](https://arxiv.org/abs/2103.00860))
3. C. Chen, Q. Chen, J. Xu, and V. Koltun, "Learning to See in the Dark," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Salt Lake City, UT, USA, Jun. 2018, pp. 3291–3300, doi: 10.1109/CVPR.2018.00347. ([DOI](https://doi.org/10.1109/CVPR.2018.00347) | [arXiv](https://arxiv.org/abs/1805.01934))
4. C. Wei, W. Wang, W. Yang, and J. Liu, "Deep Retinex Decomposition for Low-Light Enhancement," in *Proc. Brit. Mach. Vis. Conf. (BMVC)*, 2018. ([arXiv](https://arxiv.org/abs/1808.04560))
5. Y. Cai, H. Bian, J. Lin, H. Wang, R. Timofte, and Y. Zhang, "Retinexformer: One-Stage Retinex-Based Transformer for Low-Light Image Enhancement," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, Paris, France, Oct. 2023, pp. 12504–12513, doi: 10.1109/ICCV51070.2023.01149. ([DOI](https://doi.org/10.1109/ICCV51070.2023.01149) | [arXiv](https://arxiv.org/abs/2303.06705))
6. P. Isola, J.-Y. Zhu, T. Zhou, and A. A. Efros, "Image-to-Image Translation with Conditional Adversarial Networks," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Honolulu, HI, USA, Jul. 2017, pp. 5967–5976, doi: 10.1109/CVPR.2017.632. ([DOI](https://doi.org/10.1109/CVPR.2017.632) | [arXiv](https://arxiv.org/abs/1611.07004))
7. Y. Jiang, X. Gong, D. Liu, Y. Cheng, C. Fang, X. Shen, J. Yang, P. Zhou, and Z. Wang, "EnlightenGAN: Deep Light Enhancement Without Paired Supervision," *IEEE Trans. Image Process. (TIP)*, vol. 30, pp. 2340–2349, 2021, doi: 10.1109/TIP.2021.3051462. ([DOI](https://doi.org/10.1109/TIP.2021.3051462) | [arXiv](https://arxiv.org/abs/1906.06972))
8. C. Li et al., "Low-Light Image and Video Enhancement Using Deep Learning: A Survey," *IEEE Trans. Pattern Anal. Mach. Intell. (TPAMI)*, vol. 44, no. 12, pp. 9396–9416, Dec. 2022, doi: 10.1109/TPAMI.2021.3126387. ([DOI](https://doi.org/10.1109/TPAMI.2021.3126387))

### Official Repositories & Dataset Resources
* **Zero-DCE GitHub:** https://github.com/Li-Chongyi/Zero-DCE
* **Zero-DCE++ Extension GitHub:** https://github.com/Li-Chongyi/Zero-DCE_extension
* **MIT-Adobe FiveK Dataset:** https://data.csail.mit.edu/graphics/fivek/