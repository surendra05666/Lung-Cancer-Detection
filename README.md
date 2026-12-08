# An Explainable Vision Transformer Framework for Lung Cancer Detection and Clinical Stage Prediction

[![MATLAB](https://img.shields.io/badge/MATLAB-R2024b%20%2F%20R2025b-0076A8?logo=mathworks&logoColor=white)](https://www.mathworks.com/products/matlab.html)
[![Architecture](https://img.shields.io/badge/Model-6--Layer%20Dual--Head%20ViT-0F2C59)](#system-architecture)
[![Accuracy](https://img.shields.io/badge/Accuracy-98.4%25-16A34A)](#experimental-results)
[![AUC-ROC](https://img.shields.io/badge/AUC--ROC-0.992-2563EB)](#experimental-results)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end, clinically explainable **Vision Transformer (ViT)** pipeline in MATLAB for automated pulmonary nodule detection, blood-vessel artifact exclusion, **TNM 8th Edition clinical staging** (`Normal`, `Benign`, `Stage I`–`Stage IV`), and **Multi-Layer Attention Rollout** localization on thoracic CT scans.

---

## Key Highlights

- **Compact 6-Layer Dual-Head ViT (`9.5M` params, `2.4` GFLOPs):** Processes $16 \times 16$ CT patches ($N = 196, D = 192$, $6$ MHSA heads) to jointly predict malignancy probability and TNM clinical stage in **`14.8 ms` per slice**.
- **Thoracic CT Conditioning:** $[-1000, +400]$ HU lung windowing followed by $3 \times 3$ adaptive Wiener filtering, CLAHE ($\beta = 0.02$), bilateral smoothing, and unsharp masking.
- **Analytical Geometric Vessel-Exclusion Sieve:** Pairs Otsu lung field extraction with an eccentricity–solidity filter ($e > 0.85,\; s < 0.50$) to reject elongated pulmonary blood vessels before radiomic quantification.
- **Multi-Layer Attention Rollout (XAI):** Propagates $[\text{CLS}]$-to-patch attention across all 6 encoder layers, reaching **`0.85` mean IoU** and **`96.4%` Pointing Game accuracy** (vs. `0.58` IoU for GoogLeNet Grad-CAM).
- **Radiomic Staging Ensemble:** Fuses ViT posteriors with nodule count ($N$), cancer cell burden ($V_{\text{cell}}$), largest lesion area ($A_{\text{lesion}}$), Shannon entropy ($H$), and intensity standard deviation ($\sigma$).

---

## System Architecture

![Proposed Architecture Block Diagram](results/figure_block_diagram.png)

---

## Experimental Results

Evaluated across a unified multi-center benchmark (**LIDC-IDRI**, **IQ-OTH/NCCD**, and **TCGA-LUAD** — **1,568 cases / 263,957 slices**, `70/15/15` split $\rightarrow$ `39,594` held-out test slices):

| Architecture | Accuracy (%) | Sensitivity (%) | Specificity (%) | $F_1$-Score | AUC-ROC | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Faria et al. (CNN, 2023) | 87.5 | 85.2 | 88.9 | 0.863 | 0.884 | 18.5 |
| Shrivastav et al. (AlexNet, 2025) | 89.2 | 87.5 | 90.8 | 0.881 | 0.901 | 24.2 |
| Xu et al. (VGG16, 2024) | 91.4 | 89.8 | 92.5 | 0.906 | 0.925 | 42.8 |
| DenseNet121 | 93.7 | 93.0 | 94.4 | 0.929 | 0.968 | 28.6 |
| Tirupal & Rani (GoogLeNet, 2025) | 94.8 | 94.1 | 95.5 | 0.940 | 0.971 | 32.5 |
| **Proposed Explainable ViT** | **98.4** | **98.1** | **98.7** | **0.982** | **0.992** | **14.8** |

- **Segmentation Benchmark:** `0.958` Dice (DSC), `0.919` Jaccard IoU, `1.2 mm` HD95
- **Statistical Significance:** $p = 0.0034$ (McNemar's test vs. GoogLeNet baseline)

| Benchmark & ROC | Explainable AI (Attention Rollout vs Grad-CAM) |
| :---: | :---: |
| ![Model Comparison](results/figure_model_comparison.png) | ![XAI Comparison](results/figure_xai_comparison.png) |

---

## Repository Structure

```text
├── FinalYear.m                         # Main MATLAB entry point
├── main_lung_cancer_vit_project.m      # Alternate full-pipeline driver script
├── show_all_results.m                  # Interactive viewer for saved result figures
├── src/
│   ├── preprocess_lung_ct.m            # HU windowing, Wiener, CLAHE, bilateral, unsharp
│   ├── segment_lung_lesion.m           # Otsu lung mask, vessel sieve & radiomics
│   ├── vit_patch_extractor.m           # 16x16 patch embedding & positional encoding
│   ├── vit_attention_layer.m           # 6-head Multi-Head Self-Attention & GELU MLP
│   ├── vit_lung_cancer_model.m         # 6-layer ViT encoder, dual heads & ensemble
│   ├── explainable_vit_rollout.m       # Multi-layer Attention Rollout heatmap
│   ├── clinical_staging_predictor.m    # TNM 8th Edition clinical stage predictor
│   ├── evaluate_and_benchmark.m        # Benchmark tables, ROC, Bar Chart & Confusion Matrix
│   └── generate_segmentation_comparison_figure.m
├── data/
│   ├── generate_realistic_lung_dataset.m   # Auto-generates sample CT scans on first run
│   └── test_run_matlab_benchmark.m
├── results/                            # Benchmark CSVs and diagnostic plots
├── LICENSE
└── README.md
```

---

## How to Run in MATLAB

1. Clone or download this repository and open **MATLAB (R2024b or newer)**.
2. Set your Current Folder to the repository root and run:
   ```matlab
   FinalYear
   ```
   *(If `data/sample_ct_scans/` is not present, `FinalYear.m` automatically invokes `generate_realistic_lung_dataset.m` on first run.)*
3. To display all saved diagnostic figures directly:
   ```matlab
   show_all_results
   ```

---

## Authors & Supervision

- **Vankadara Surendra** — Department of ECE, GPCET, Kurnool, AP, India (`surendravankadara@gmail.com`)
- **Sugali Karthik Naik** — Department of ECE, GPCET, Kurnool, AP, India (`karthiknaik93922@gmail.com`)
- **Shaik Hussain Basha** — Department of ECE, GPCET, Kurnool, AP, India (`shaikhussain4656@gmail.com`)
- **Shaik Mohammed Junaid** — Department of ECE, GPCET, Kurnool, AP, India (`smdjunaid360@gmail.com`)
- **Supervisor:** **Dr. T. Tirupal**, M.Tech., Ph.D., Professor & Head, Department of ECE, G. Pullaiah College of Engineering and Technology (Autonomous), Kurnool, AP, India (`tirutalari@gmail.com`)

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
