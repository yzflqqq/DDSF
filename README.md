# DDSF: Dual-Domain Semantic Filtering for Lightweight Image Super-Resolution on GPUs and Mobile NPUs

Official PyTorch implementation of **DDSF** (*Dual-Domain Semantic Filtering for Lightweight Image Super-Resolution on GPUs and Mobile NPUs*).

#### 🔥🔥🔥 News

- **2026-12-25:** The DDSF network architecture, inference, evaluation, and profiling code are publicly available.
- **Upcoming:** Pretrained weights and training code will be released upon acceptance of the paper.

---

> **Abstract:** Downsampling can obscure the difference between a regular grid and an irregular texture. Restoring the grid requires matching repeated structures and recovering their spacing and orientation. We propose dual-domain semantic filtering (DDSF) for lightweight single-image super-resolution. A compact estimator learns semantic features and local structure from high-resolution training images. At inference, it guides both spatial matching and spectral filtering from the low-resolution input alone. Paired attention layers combine semantic affinity with spatial correspondences by reusing queries and keys, avoiding storage of dense attention maps between layers. A local filter adjusts the gain of each frequency band and orientation according to the estimated structure. Its residual strength controls sharpness at inference. We implement a large-window model for graphics processors and a compact variant, DDSF-Edge, for mobile neural processing units. Ablations show that supervision from high-resolution images improves reconstruction accuracy and that learned spectral masks outperform fixed unit masks. At ×4 in FP16, DDSF-Edge and SwinIR-light achieve mean peak signal-to-noise ratios of 29.28 and 29.26 dB across five benchmarks. On the Galaxy S25, they process a 128×128 input patch in 67.9 and 616.0 ms, respectively.

<p align="center">
  <img width="920" src="figs/DDSF_arch.png" alt="DDSF Architecture">
</p>

---

<p align="center">
  <img width="680" src="figs/paradigm.png" alt="Paired Attention Paradigm">
</p>

## ⚙️ Installation

- Python >= 3.10
- PyTorch >= 2.1.0
- NVIDIA GPU + [CUDA](https://developer.nvidia.com/cuda-downloads) (recommended)

- Clone this repository:

  ```bash
  git clone https://github.com/yzflqqq/DDSF.git
  cd DDSF
  ```

- Install dependencies:

  ```bash
  conda create -n ddsf python=3.10 -y
  conda activate ddsf
  pip install -r requirements.txt
  ```

## 🔗 Contents

1. [Datasets](#datasets)
2. [Models](#models)
3. [Testing](#testing)
4. [Results](#results)
5. [Citation](#citation)
6. [Acknowledgements](#acknowledgements)

---

## <a name="datasets"></a>🖨️ Datasets

- **Overview of training and evaluation datasets for bicubic single-image super-resolution:**

| Split | Dataset | Images | Role |
| :---: | :--- | :---: | :--- |
| Train | [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) + [Flickr2K](https://cv.snu.ac.kr/research/EDSR/Flickr2K.tar) (DF2K) | 3,450 | Training |
| Test | [Set5](https://github.com/jbhuang0604/SelfExSR) | 5 | Benchmark Evaluation |
| Test | [Set14](https://github.com/jbhuang0604/SelfExSR) | 14 | Benchmark Evaluation |
| Test | [B100](https://github.com/jbhuang0604/SelfExSR) | 100 | Benchmark Evaluation |
| Test | [Urban100](https://github.com/jbhuang0604/SelfExSR) | 100 | Benchmark Evaluation |
| Test | [Manga109](http://www.manga109.org/en/) | 109 | Benchmark Evaluation |

- Organize the standard bicubic SR test benchmarks under `<TEST_ROOT>` as follows:

  ```text
  <TEST_ROOT>/
  ├── HR/
  │   ├── Set5/x{2,3,4}/
  │   ├── Set14/x{2,3,4}/
  │   ├── B100/x{2,3,4}/
  │   ├── Urban100/x{2,3,4}/
  │   └── Manga109/x{2,3,4}/
  └── LR/
      └── LRBI/
          ├── Set5/x{2,3,4}/
          ├── Set14/x{2,3,4}/
          ├── B100/x{2,3,4}/
          ├── Urban100/x{2,3,4}/
          └── Manga109/x{2,3,4}/
  ```

## <a name="models"></a>📦 Models

Pretrained weights and training code will be released upon acceptance of the paper. Once released, place the downloaded `.pth` checkpoints into `./weights/`.

| Model | Scale | Config | Params | Avg5 PSNR (dB) | Checkpoint |
| :--- | :---: | :--- | :---: | :---: | :---: |
| DDSF | ×2 | `configs/ddsf_x2.yaml` | 917K | 35.62 | *Coming soon (upon acceptance)* |
| DDSF | ×3 | `configs/ddsf_x3.yaml` | 926K | 31.84 | *Coming soon (upon acceptance)* |
| DDSF | ×4 | `configs/ddsf_x4.yaml` | 938K | 29.65 | *Coming soon (upon acceptance)* |

## <a name="testing"></a>🔨 Testing

- **Benchmark Evaluation** on Set5, Set14, B100, Urban100, and Manga109 (Y-channel PSNR / SSIM with border cropping equal to the scale factor):

  ```bash
  python scripts/test.py \
    --ckpt weights/DDSF_x4.pth \
    --test_root /path/to/TestDataSR \
    --scale 4
  ```

- **Single-Image / Folder Inference** (with optional inference-time spectral sharpness modulation via `--gamma_spec` and tiled inference via `--tile`):

  ```bash
  python scripts/inference.py \
    --ckpt weights/DDSF_x4.pth \
    --input path/to/lr_image_or_folder \
    --output results/x4 \
    --scale 4 \
    --gamma_spec 1.0
  ```

- **Model Complexity & GPU Profiling**:

  ```bash
  python scripts/benchmark.py \
    --config configs/ddsf_x4.yaml \
    --h 180 \
    --w 320 \
    --fp16
  ```

## <a name="results"></a>🔎 Results

DDSF achieves competitive or state-of-the-art reconstruction accuracy across standard bicubic SR benchmarks while keeping GPU memory usage compact via `O(N)` cross-layer paired query/key reuse. Detailed experimental analyses can be found in the paper.

<details>
<summary>Quantitative Comparison (click to expand)</summary>

- **Table I: PSNR (dB) / SSIM comparison for lightweight bicubic SR (Y-channel, without self-ensemble).** Best results are in **bold**.

| Scale | Method | Venue | Params | Set5 | Set14 | B100 | Urban100 | Manga109 | Avg5 (dB) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ×2 | SwinIR-light | ICCVW'21 | 878K | 38.14 / 0.9611 | 33.86 / 0.9206 | 32.31 / 0.9012 | 32.76 / 0.9340 | 39.12 / 0.9783 | 35.24 |
| ×2 | Omni-SR | CVPR'23 | 772K | 38.22 / 0.9613 | 33.98 / 0.9210 | 32.36 / 0.9020 | 33.05 / 0.9363 | 39.28 / 0.9784 | 35.38 |
| ×2 | SRFormer-lt | ICCV'23 | 853K | 38.23 / 0.9613 | 33.94 / 0.9209 | 32.36 / 0.9019 | 32.91 / 0.9353 | 39.28 / 0.9785 | 35.34 |
| ×2 | ATD-light | CVPR'24 | 753K | 38.29 / 0.9616 | 34.10 / 0.9217 | 32.39 / 0.9023 | 33.27 / 0.9375 | 39.52 / 0.9789 | 35.51 |
| ×2 | MambaIRv2-lt | CVPR'25 | 774K | 38.26 / 0.9615 | 34.09 / 0.9221 | 32.36 / 0.9019 | 33.26 / 0.9378 | 39.35 / 0.9785 | 35.46 |
| ×2 | PFT-light | CVPR'25 | 776K | **38.36** / 0.9620 | 34.19 / 0.9232 | 32.43 / 0.9030 | **33.67** / **0.9411** | 39.55 / **0.9792** | **35.64** |
| ×2 | ESC | ICCV'25 | 947K | 38.35 / 0.9619 | 34.11 / 0.9223 | 32.41 / 0.9027 | 33.46 / 0.9395 | 39.54 / 0.9790 | 35.57 |
| ×2 | **DDSF-Edge** | Ours | **373K** | 38.15 / 0.9613 | 33.84 / 0.9203 | 32.29 / 0.9009 | 32.87 / 0.9344 | 39.16 / 0.9779 | 35.26 |
| ×2 | **DDSF** | Ours | 917K | 38.34 / **0.9621** | **34.21** / **0.9233** | **32.48** / **0.9031** | 33.51 / 0.9395 | **39.57** / 0.9791 | 35.62 |
| ×3 | SwinIR-light | ICCVW'21 | 886K | 34.62 / 0.9289 | 30.54 / 0.8463 | 29.20 / 0.8082 | 28.66 / 0.8624 | 33.98 / 0.9478 | 31.40 |
| ×3 | Omni-SR | CVPR'23 | 780K | 34.70 / 0.9294 | 30.57 / 0.8469 | 29.28 / 0.8094 | 28.84 / 0.8656 | 34.22 / 0.9487 | 31.52 |
| ×3 | SRFormer-lt | ICCV'23 | 861K | 34.67 / 0.9296 | 30.57 / 0.8469 | 29.26 / 0.8099 | 28.81 / 0.8655 | 34.19 / 0.9489 | 31.50 |
| ×3 | ATD-light | CVPR'24 | 760K | 34.74 / 0.9300 | 30.68 / 0.8485 | 29.32 / 0.8109 | 29.17 / 0.8709 | 34.60 / 0.9506 | 31.70 |
| ×3 | MambaIRv2-lt | CVPR'25 | 781K | 34.71 / 0.9298 | 30.68 / 0.8483 | 29.26 / 0.8098 | 29.01 / 0.8689 | 34.41 / 0.9497 | 31.61 |
| ×3 | PFT-light | CVPR'25 | 783K | 34.81 / 0.9305 | 30.75 / **0.8493** | 29.33 / 0.8116 | 29.43 / 0.8759 | 34.60 / 0.9510 | 31.78 |
| ×3 | ESC | ICCV'25 | 955K | 34.84 / **0.9308** | 30.74 / **0.8493** | 29.34 / 0.8118 | 29.28 / 0.8739 | 34.66 / **0.9512** | 31.77 |
| ×3 | **DDSF-Edge** | Ours | **382K** | 34.53 / 0.9288 | 30.60 / 0.8465 | 29.23 / 0.8082 | 28.74 / 0.8627 | 34.17 / 0.9481 | 31.45 |
| ×3 | **DDSF** | Ours | 926K | **34.85** / 0.9306 | **30.78** / **0.8493** | **29.36** / **0.8123** | **29.49** / **0.8765** | **34.70** / 0.9509 | **31.84** |
| ×4 | SwinIR-light | ICCVW'21 | 897K | 32.44 / 0.8976 | 28.77 / 0.7858 | 27.69 / 0.7406 | 26.47 / 0.7980 | 30.92 / 0.9151 | 29.26 |
| ×4 | Omni-SR | CVPR'23 | 792K | 32.49 / 0.8988 | 28.78 / 0.7859 | 27.71 / 0.7415 | 26.64 / 0.8018 | 31.02 / 0.9151 | 29.33 |
| ×4 | SRFormer-lt | ICCV'23 | 873K | 32.51 / 0.8988 | 28.82 / 0.7872 | 27.73 / 0.7422 | 26.67 / 0.8032 | 31.17 / 0.9165 | 29.38 |
| ×4 | ATD-light | CVPR'24 | 769K | 32.63 / 0.8998 | 28.89 / 0.7886 | 27.79 / 0.7440 | 26.97 / 0.8107 | 31.48 / 0.9198 | 29.55 |
| ×4 | MambaIRv2-lt | CVPR'25 | 790K | 32.51 / 0.8992 | 28.84 / 0.7878 | 27.75 / 0.7426 | 26.82 / 0.8079 | 31.24 / 0.9182 | 29.43 |
| ×4 | PFT-light | CVPR'25 | 792K | 32.63 / 0.9005 | 28.92 / 0.7891 | 27.79 / 0.7445 | **27.20** / **0.8171** | 31.51 / 0.9204 | 29.61 |
| ×4 | ESC | ICCV'25 | 968K | 32.68 / **0.9011** | 28.93 / 0.7902 | 27.80 / 0.7447 | 27.07 / 0.8144 | 31.54 / **0.9207** | 29.60 |
| ×4 | **DDSF-Edge** | Ours | **394K** | 32.49 / 0.8979 | 28.78 / 0.7858 | 27.69 / 0.7405 | 26.52 / 0.7985 | 30.91 / 0.9148 | 29.28 |
| ×4 | **DDSF** | Ours | 938K | **32.71** / 0.9009 | **28.99** / **0.7906** | **27.85** / **0.7456** | 27.10 / 0.8144 | **31.58** / 0.9197 | **29.65** |

- **Table II: GPU efficiency at ×4 with 720p output (RTX 4090, FP32).**

| Method | Params | Raw MACs (G) | Effective MACs (G) | Latency (ms) | Peak VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| SwinIR-light | 897K | 63.59 | 63.59 | 222.9 | 361 |
| SRFormer-lt | 873K | 62.82 | 62.82 | 287.2 | 340 |
| ATD-light | 769K | 100.09 | 100.09 | 189.7 | 765 |
| MambaIRv2-lt | 790K | 69.41 | 73.66 | 153.4 | 760 |
| PFT-light | 792K | 62.30 | 77.23 | — | 4,197 |
| ESC | 968K | 108.92 | 149.19 | **21.9** | **232** |
| **DDSF-Edge** | **394K** | **20.16** | **27.05** | 31.10 | 474 |
| **DDSF** | 938K | 49.64 | 429.07 | 137.75 | 692 |

</details>

<details>
<summary>Visual Comparison (click to expand)</summary>

- Qualitative ×4 reconstruction comparison on Urban100 and Manga109 (Figure 5 in the paper):

<p align="center">
  <img width="920" src="figs/visual_compare.png" alt="Visual Comparison">
</p>

</details>

<details>
<summary>Spectral Filtering & Memory Scaling (click to expand)</summary>

- Adaptive 2D polar-Gaussian spectral masks and local reconstruction gains on Urban100 `img_012` at ×4:

<p align="center">
  <img width="920" src="figs/pgwf_masks.png" alt="LW-PGWF Spectral Responses">
</p>

- Peak GPU memory scaling across output resolutions and training-free spectral gain control (`γ ∈ [0, 2]`):

<p align="center">
  <img width="620" src="figs/scaling_ctrl.png" alt="Memory Scaling and Spectral Controllability">
</p>

</details>

## <a name="citation"></a>📎 Citation

If you find this work helpful in your research, please consider citing our paper:

```bibtex
@article{ddsf2026,
  title   = {DDSF: Dual-Domain Semantic Filtering for Lightweight Image Super-Resolution on GPUs and Mobile NPUs},
  author  = {Anonymous Authors},
  journal = {IEEE Transactions on Consumer Electronics},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE) for educational and academic research purposes.

## <a name="acknowledgements"></a>💡 Acknowledgements

We thank the open-source super-resolution community for benchmark evaluation conventions and PyTorch tooling.
