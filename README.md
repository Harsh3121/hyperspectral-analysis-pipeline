# Hyperspectral Satellite Data Processing & Crop Mapping Pipeline

An end-to-end Python pipeline for processing, cleaning, and classifying hyperspectral Earth-observation data using the **220-band NASA AVIRIS Indian Pines dataset** (400–2500 nm VNIR + SWIR).

## Pipeline Overview

1. **Stage 1 — Data Cube Exploration (`stage1_explore.py`)**
   * Loaded the `145 × 145 × 220` hyperspectral cube and 16-class ground truth map.
   * Generated a False-Color Composite (Bands 50, 27, 17) and extracted mean spectral signatures across major land-cover classes.

   ![False-Color and Ground Truth Maps](stage1_maps.png)
   ![Mean Spectral Signatures](stage1_spectra.png)

2. **Stage 2 — Radiometric Preprocessing (`stage2_preprocess.py`)**
   * Removed 20 noisy atmospheric water-absorption bands (`104–108`, `150–163`, `220`), retaining 200 clean spectral bands.
   * Applied **Savitzky-Golay spectral smoothing** (`window=7, polyorder=2`) to reduce per-pixel sensor noise while preserving sharp spectral features like the Red-Edge.

   ![Preprocessing Before vs After](stage2_preprocessing.png)

3. **Stage 3 — Crop Health Mapping (`stage3_crop_health.py`)**
   * Computed narrow-band **NDVI** and **Red-Edge (NDRE)** vegetation indices to separate dense canopy (Woods: 0.495 NDVI) from early-stage crops and exposed soil.

   ![NDVI and NDRE Maps](stage3_crop_health.png)

4. **Stage 4 — Automated Crop Classification (`stage4_classify.py`)**
   * Reduced dimensionality from 200 bands to **30 Principal Components (PCA)** and trained a **Random Forest** classifier (30% train / 70% test split) across 16 crop classes.
   * **Results:** **80.2% Overall Accuracy** | **0.772 Cohen's Kappa**.

   ![Predicted Crop Classification Map](stage4_classification.png)

## Tech Stack
* Python, NumPy, SciPy, Matplotlib, Scikit-learn

## Dataset
* NASA AVIRIS Indian Pines (`Indian_pines.mat` & `Indian_pines_gt.mat`), available via [Figshare](https://figshare.com/articles/dataset/Hyperspectral_dataset/29371889).
