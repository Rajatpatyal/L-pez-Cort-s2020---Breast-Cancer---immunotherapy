import onnxruntime as ort
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectKBest, chi2

# =========================
# 0. CONFIG (STABILITY)
# =========================
np.random.seed(42)

DATA_PATH = "/home/rajat/Documents/López-Cortés2020 -  Breast Cancer -immunotherapy/working/aaj/MODEL2309220001/1/docker_train/docker_train/Mix_BreastCancer.csv"
ANNOT_PATH = "/home/rajat/Documents/López-Cortés2020 -  Breast Cancer -immunotherapy/working/aaj/MODEL2309220001/1/MLP_BC_annotation.csv"
MODEL_PATH = "/home/rajat/Documents/López-Cortés2020 -  Breast Cancer -immunotherapy/working/aaj/MODEL2309220001/1/MLP_model3.onnx"

# =========================
# 1. LOAD DATA
# =========================
print("\n📥 Loading data...")
df = pd.read_csv(DATA_PATH)
annot = pd.read_csv(ANNOT_PATH)

df_numeric = df.select_dtypes(include=[np.number])

if df_numeric.shape[1] < 2:
    raise ValueError("❌ No numeric features found.")

y = df_numeric.iloc[:, -1].values
X = df_numeric.iloc[:, :-1].values

# =========================
# 2. PREPROCESSING
# =========================
print("\n⚙️ Preprocessing...")

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

selector = SelectKBest(chi2, k=300)
X_selected = selector.fit_transform(X_scaled, y)

X = X_selected.astype(np.float32)

selected_indices = selector.get_support(indices=True)
feature_names = df_numeric.columns[:-1][selected_indices]

print("Shape after preprocessing:", X.shape)

# =========================
# 3. LOAD MODEL
# =========================
session = ort.InferenceSession(MODEL_PATH)
input_name = session.get_inputs()[0].name

# =========================
# 4. PREDICTION
# =========================
y_pred = session.run(None, {input_name: X})[0].ravel()

# =========================
# 5. AUROC
# =========================
auroc = roc_auc_score(y, y_pred)

print("\n🎯 MODEL PERFORMANCE")
print(f"AUROC Score: {auroc:.4f}\n")

# =========================
# 6. ROC CURVE
# =========================
fpr, tpr, _ = roc_curve(y, y_pred)

plt.figure(figsize=(6,6))
plt.plot(fpr, tpr, linewidth=2, label=f'AUROC = {auroc:.4f}')
plt.plot([0,1], [0,1], linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid()
plt.savefig("roc_curve_pretty.png", dpi=300)
plt.show()

# =========================
# 7. STABLE FEATURE IMPORTANCE
# =========================
print("🔍 Calculating stable feature importance...")

baseline_auc = auroc
n_repeats = 5
rng = np.random.RandomState(42)

importances_mean = []
importances_std = []

for i in range(X.shape[1]):
    scores = []

    for _ in range(n_repeats):
        X_perm = X.copy()
        rng.shuffle(X_perm[:, i])

        y_perm = session.run(None, {input_name: X_perm})[0].ravel()
        perm_auc = roc_auc_score(y, y_perm)

        scores.append(baseline_auc - perm_auc)

    importances_mean.append(np.mean(scores))
    importances_std.append(np.std(scores))

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Impact Score": importances_mean,
    "Std Dev": importances_std
}).sort_values(by="Impact Score", ascending=False)

# =========================
# 8. CLEAN OUTPUT
# =========================
cleaned = importance_df.copy()

cleaned.rename(columns={
    "Feature": "Protein Descriptor"
}, inplace=True)

cleaned["Interpretation"] = "Tri-peptide pattern influencing prediction"

# Top 30
top30 = cleaned.head(30)

# =========================
# 9. DISPLAY
# =========================
print("\n🔥 TOP 30 STABLE FEATURES\n")
print(top30.to_string(index=False))

# =========================
# 10. FEATURE IMPORTANCE PLOT
# =========================
plt.figure(figsize=(10,6))
plt.barh(top30["Protein Descriptor"], top30["Impact Score"],
         xerr=top30["Std Dev"])
plt.gca().invert_yaxis()
plt.xlabel("Impact Score")
plt.title("Top 30 Feature Importance (Stable)")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300)
plt.show()

# =========================
# 11. SAVE FILES
# =========================
top30.to_csv("Top30_Stable.csv", index=False)
cleaned.to_csv("All_Features_Stable.csv", index=False)

pred_df = pd.DataFrame({
    "Actual": y,
    "Predicted_Probability": y_pred,
    "Predicted_Class": (y_pred > 0.5).astype(int)
})

pred_df.to_csv("Predictions.csv", index=False)

print("\n📁 Files Generated:")
print(" - roc_curve_pretty.png")
print(" - feature_importance.png")
print(" - Top30_Stable.csv")
print(" - All_Features_Stable.csv")
print(" - Predictions.csv")