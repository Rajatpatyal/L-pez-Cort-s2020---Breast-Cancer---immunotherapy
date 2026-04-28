# 🧬 Breast Cancer Protein Prediction (ONNX + AUROC Demo)

## 📌 Overview

This project demonstrates a **machine learning pipeline** for predicting **breast cancer (BC)-related proteins** using:

* Protein sequence-derived descriptors
* A trained **Multi-Layer Perceptron (MLP)** model
* Deployment via **ONNX Runtime**
* Evaluation using **AUROC (Area Under ROC Curve)**

The pipeline includes:

* Data preprocessing (scaling + feature selection)
* Model inference (ONNX)
* Performance evaluation (AUROC + ROC curve)
* Feature importance analysis (Top 30 descriptors)

---

## 🧠 Model Summary

* Algorithm: Multi-Layer Perceptron (MLP)
* Features: Top 300 selected descriptors
* Validation: 3-fold cross-validation
* Performance: **AUROC ≈ 0.98**

### Output Meaning

* `0` → Non breast cancer-related protein
* `1` → Breast cancer-related protein

---

## 📊 Example Output

### AUROC Score

```
AUROC Score: 0.984
```

### ROC Curve

* Displays model performance across thresholds
* Curve near top-left → strong classifier

### Top Features (Clean Output)

```
Protein Descriptor   Impact Score   Interpretation
SFE                  0.0134         Tri-peptide pattern influencing prediction
TMS                  0.0091         Tri-peptide pattern influencing prediction
```

---

## 📥 Input Data

### Required File

`Mix_BreastCancer.csv`

### Format

* Numerical protein descriptors (features)
* Last column: `Class`

⚠️ Note:

* Raw protein sequences are **not supported directly**
* Input must be **numeric features only**

---

## ⚙️ Installation

### 1. Create Environment (Recommended)

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install numpy pandas matplotlib scikit-learn onnxruntime
```

---

## 🚀 How to Run

```bash
python3 final_protein_demo.py
```

---

## 🔄 Pipeline

```
Input CSV
   ↓
Remove non-numeric columns
   ↓
Scaling (MinMaxScaler)
   ↓
Feature Selection (Top 300)
   ↓
ONNX Model Inference
   ↓
AUROC Evaluation
   ↓
ROC Curve + Feature Importance
```

---

## 📁 Output Files

| File                     | Description                  |
| ------------------------ | ---------------------------- |
| `roc_curve_pretty.png`   | ROC curve visualization      |
| `Top30_Clean.csv`        | Top 30 important descriptors |
| `All_Features_Clean.csv` | Full feature importance      |
| `Predictions.csv`        | Model predictions            |

---

## 🔍 Feature Interpretation

The model uses **tri-peptide descriptors** such as:

* SFE → Serine–Phenylalanine–Glutamate
* TMS → Threonine–Methionine–Serine

These represent:

* Local sequence patterns
* Structural/biochemical signals

👉 They are **not direct protein names**, but derived features.

---

## 📚 Citation

If you use this work, please cite:

**López-Cortés et al. (2020)**
*Prediction of breast cancer proteins involved in immunotherapy, metastasis, and RNA-binding using molecular descriptors and artificial neural networks*
Scientific Reports

PubMed: https://identifiers.org/pubmed/32444848

---

## ⚖️ Disclaimer

* This project is for **research and educational purposes only**
* It is **NOT a medical diagnostic tool**
* Predictions are based on computational models and require:

  * Experimental validation
  * Clinical validation

The author assumes **no responsibility for medical use or interpretation**

---

## 🧾 Outcome Summary

| Component      | Result                             |
| -------------- | ---------------------------------- |
| Model Type     | MLP (Neural Network)               |
| Input          | 300 protein descriptors            |
| Output         | Binary classification (0/1)        |
| Performance    | AUROC ≈ 0.98                       |
| Interpretation | Feature importance via permutation |

---

## 🚀 Future Improvements

* Add SHAP-based explainability
* Map descriptors to biological pathways
* Build web UI (Streamlit / API)
* Integrate real proteomics datasets

---

## 👤 Author

**Rajat Patyal**
(Modified implementation & ONNX deployment)

---

## ⭐ Support

If you found this useful:

* Star the repo ⭐
* Share your feedback
* Contribute improvements

---
