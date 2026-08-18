# Algerian Forest Fires Binary ML Classification Task

Machine Learning project for binary classification of wildfire occurrences using the Algerian Forest Fires Dataset.

## Overview

This project aims to build a machine learning model capable of predicting wildfire occurrences (`fire` vs `not fire`) in two Algerian regions (Bejaia and Sidi-Bel Abbes).

The problem is formulated as a **binary classification task**:
- **fire** (1) → Wildfire occurrence detected
- **not fire** (0) → No wildfire occurrence

---

## Analysis of Model Accuracy & Feature Leakage

A key question when analyzing this dataset is: **"Why are accuracy values high (~97.8%) when using all features?"**

1. **Fire Weather Index (FWI) Components**:
   The attributes `FFMC`, `DMC`, `DC`, `ISI`, `BUI`, and `FWI` are synthetic composite indices computed from weather observations specifically to signal wildfire danger. In the ground-truth dataset, `fire` events are directly defined when the FWI index crosses critical risk thresholds.
2. **Feature Leakage**:
   Including `FWI` indices as features gives the model a direct surrogate of the target variable, leading to near-perfect accuracy (**~97.8%**).
3. **Dual Scenario Evaluation**:
   To address this, the codebase evaluates two distinct scenarios:
   - **Scenario A (All 14 Features)**: Evaluates classification performance when synthetic FWI indices are available.
   - **Scenario B (Raw Weather Features Only)**: Uses only `Temperature`, `RH`, `Ws`, `Rain`, and `Region`. This represents real-time operational forecasting from daily weather observations alone, yielding realistic test accuracy (**~90.16%**).

---

## Dataset & Features

The project uses the **Algerian Forest Fires Dataset** (UCI Machine Learning Repository):
- 243 valid samples (122 from Bejaia Region, 121 from Sidi-Bel Abbes Region)
- 14 input features (13 numerical attributes + 1 binary Region indicator)
- 1 binary target variable (`Classes`)

| Feature | Description | Type / Unit |
| :--- | :--- | :--- |
| **Temperature** | Maximum daily temperature | Integer (°C) |
| **RH** | Relative Humidity | Integer (%) |
| **Ws** | Wind speed | Integer (km/h) |
| **Rain** | Total daily rainfall | Continuous (mm) |
| **FFMC** | Fine Fuel Moisture Code | Continuous |
| **DMC** | Duff Moisture Code | Continuous |
| **DC** | Drought Code | Continuous |
| **ISI** | Initial Spread Index | Continuous |
| **BUI** | Buildup Index | Continuous |
| **FWI** | Fire Weather Index | Continuous |
| **Region** | Regional origin (0 = Bejaia, 1 = Sidi-Bel Abbes) | Binary (0, 1) |

---

## Dual-Scenario Benchmark Results

Four models were compared using 5-Fold Stratified Cross Validation (`cv=5`) optimizing `balanced_accuracy`:

| Modello | Scenario A CV (Tutte le feature) | Scenario B CV (Solo Meteo Grezzo) | Best Test Accuracy (A) | Best Test Accuracy (B) |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 97.30% | 81.56% | 91.80% | 80.33% |
| **Support Vector Machine (SVM)** | 95.77% | 86.01% | 93.44% | 85.25% |
| **Random Forest Classifier** | **97.80% (Best A)** | 85.40% | **93.44% (Best A)** | 83.61% |
| **Multi-Layer Perceptron (MLP)** | 96.01% | **86.73% (Best B)** | 91.80% | **90.16% (Best B)** |

---

## Project Deliverables

- **`ML_Algerian_Forest_Fires_Report.tex`**: Complete LaTeX report source file matching UNIMORE template (`\documentclass{article}`, `amsmath`, `booktabs`, `geometry`, etc.).
- **`train_algerian_forest_fires.py`**: Italian Python script evaluating both Scenario A and Scenario B.
- **`correlation_matrix.png`**: Correlation heatmap image.
- **`Algerian_forest_fires_dataset_UPDATE.csv`**: Raw dataset file.

---

## How to Run & Compile Report

1. **Run Dual-Scenario Evaluation**:
   ```bash
   python train_algerian_forest_fires.py
   ```

2. **Compile LaTeX Report**:
   ```bash
   pdflatex ML_Algerian_Forest_Fires_Report.tex
   ```