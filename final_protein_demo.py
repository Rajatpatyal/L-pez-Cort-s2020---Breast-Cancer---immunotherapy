import onnxruntime as ort
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectKBest, chi2
import os

# =========================
# 0. FILE PATHS
# =========================
DATA_PATH = "/home/rajat/Documents/López-Cortés2020 -  Breast Cancer -immunotherapy/working/aaj/MODEL2309220001/1/docker_train/docker_train/Mix_BreastCancer.csv"

ANNOT_PATH = "/home/rajat/Documents/López-Cortés2020 -  Breast Cancer -immunotherapy/working/aaj/MODEL2309220001/1/MLP_BC_annotation.csv"

MODEL_PATH = "/home/rajat/Documents/López-Cortés2020 -  Breast Cancer -immunotherapy/working/aaj/MODEL2309220001/1/MLP_model3.onnx"

# =========================
# 1. LOAD DATA
# =========================
print("\n📥 Loading data...")
df = pd.read_csv(DATA_PATH)
annot = pd.read_csv(ANNOT_PATH)

# =========================
# 2. CLEAN DATA
# =========================
df_numeric = df.select_dtypes(include=[np.number])

if df_numeric.shape[1] < 2:
    raise ValueError("❌ No numeric features found.")

y = df_numeric.iloc[:, -1].values
X = df_numeric.iloc[:, :-1].values

# =========================
# 3. PREPROCESSING
# =========================
print("\n⚙️ Preprocessing...")

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

selector = SelectKBest(chi2, k=300)
X_selected = selector.fit_transform(X_scaled, y)

X = X_selected.astype(np.float32)

selected_indices = selector.get_support(indices=True)
feature_names = df_numeric.columns[:-1][selected_indices]

# =========================
# 4. LOAD MODEL
# =========================
session = ort.InferenceSession(MODEL_PATH)
input_name = session.get_inputs()[0].name

# =========================
# 5. PREDICTION
# =========================
y_pred = session.run(None, {input_name: X})[0].ravel()

# =========================
# 6. AUROC
# =========================
auroc = roc_auc_score(y, y_pred)

print("\n🎯 MODEL PERFORMANCE")
print(f"AUROC Score: {auroc:.4f}\n")

# =========================
# 7. ROC CURVE
# =========================
fpr, tpr, _ = roc_curve(y, y_pred)

plt.figure(figsize=(6,6))
plt.plot(fpr, tpr)
plt.plot([0,1], [0,1], linestyle='--')
plt.title(f"ROC Curve (AUROC = {auroc:.4f})")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.grid()
plt.savefig("roc_curve_pretty.png", dpi=300)
plt.show()

# =========================
# 8. FEATURE IMPORTANCE
# =========================
print("🔍 Calculating feature importance...")

baseline_auc = auroc
importances = []

for i in range(X.shape[1]):
    X_perm = X.copy()
    np.random.shuffle(X_perm[:, i])

    y_perm = session.run(None, {input_name: X_perm})[0].ravel()
    perm_auc = roc_auc_score(y, y_perm)

    importances.append(baseline_auc - perm_auc)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

# =========================
# 9. CLEAN OUTPUT (FIX NaNs)
# =========================
print("\n✨ Cleaning output...")

# Merge (optional)
merged = importance_df.merge(
    annot,
    left_on="Feature",
    right_on=annot.columns[0],
    how="left"
)

# Remove empty columns
cleaned = merged.dropna(axis=1, how='all')

# Fill remaining NaN
cleaned = cleaned.fillna("Not Available")

# Keep only meaningful columns
cleaned = cleaned[["Feature", "Importance"]]

# Rename nicely
cleaned.rename(columns={
    "Feature": "Protein Descriptor",
    "Importance": "Impact Score"
}, inplace=True)

# Add interpretation
cleaned["Interpretation"] = "Tri-peptide pattern influencing prediction"

# Top 30
top30 = cleaned.head(30)

# =========================
# 10. DISPLAY CLEAN OUTPUT
# =========================
print("\n🔥 TOP 30 IMPORTANT FEATURES\n")
print(top30.to_string(index=False))

# =========================
# 11. SAVE FILES
# =========================
top30.to_csv("Top30_Clean.csv", index=False)
cleaned.to_csv("All_Features_Clean.csv", index=False)

pred_df = pd.DataFrame({
    "Actual": y,
    "Predicted_Probability": y_pred,
    "Predicted_Class": (y_pred > 0.5).astype(int)
})

pred_df.to_csv("Predictions.csv", index=False)

print("\n📁 Files Generated:")
print(" - roc_curve_pretty.png")
print(" - Top30_Clean.csv")
print(" - All_Features_Clean.csv")
print(" - Predictions.csv")