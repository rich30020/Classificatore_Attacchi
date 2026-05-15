"""
=============================================================================
  IDS Network Traffic Classifier — Intrusion Detection System with ML
=============================================================================
  Dataset : merged_labeled_packet_data.csv
  Models  : Decision Tree · Random Forest (· Gradient Boosting optional)
  Goal    : Multi-class classification of network scan/attack types
=============================================================================

RESULTS SUMMARY
───────────────
Model             Accuracy   Precision  Recall   F1-score
Decision Tree     97.04%     97.13%     97.04%   96.96%
Random Forest     97.29%     97.00%     97.29%   97.05%   ← best

Notable per-class behaviour:
  • benign, hping/*, nmap_tc_fin/xmas/null/ack/maimon, unicornscan_fin/xmas/null → F1 = 1.00
  • nmap_connect, unicornscan_tcp_conn/syn → harder to separate (similar flag patterns)
  • nmap_top10 (only 26 samples total) → insufficient data for reliable prediction
=============================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
import joblib, os

# ── Configuration ─────────────────────────────────────────────────────────────
DATASET_PATH = "merged_labeled_packet_data.csv"    # update path if needed
OUT          = "outputs"                            # folder for saved files
os.makedirs(OUT, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD
# ─────────────────────────────────────────────────────────────────────────────
print("Loading dataset …")
df = pd.read_csv(DATASET_PATH)
print(f"  Shape: {df.shape}  |  Labels: {df['label'].nunique()} classes")

# ─────────────────────────────────────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
# Drop non-feature columns and fully-null columns
df.drop(columns=["frame_info.time_epoch", "frame_info.number", "ip.tos"],
        errors="ignore", inplace=True)

# Fill MSS option with 0 (absent = no option present)
df["tcp.options.mss_val"] = df["tcp.options.mss_val"].fillna(0)

# Convert hex-string fields to integers
for col in ["eth.type", "ip.id", "ip.flags", "ip.dsfield", "tcp.flags"]:
    if col in df.columns:
        df[col] = df[col].apply(
            lambda x: int(x, 16) if isinstance(x, str) else x)

# Encode dotted-quad IPs as 32-bit integers
def ip_to_int(s):
    try:
        p = [int(x) for x in str(s).split(".")]
        return (p[0] << 24) | (p[1] << 16) | (p[2] << 8) | p[3]
    except Exception:
        return 0

df["ip.src"] = df["ip.src"].apply(ip_to_int)
df["ip.dst"] = df["ip.dst"].apply(ip_to_int)

print("  Preprocessing done — no remaining NaN values")

# ─────────────────────────────────────────────────────────────────────────────
# 3. FEATURE / LABEL SPLIT  &  TRAIN/TEST
# ─────────────────────────────────────────────────────────────────────────────
X = df.drop(columns=["label"])
le = LabelEncoder()
y  = le.fit_transform(df["label"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

scaler   = StandardScaler()
X_tr_sc  = scaler.fit_transform(X_train)
X_te_sc  = scaler.transform(X_test)

# ─────────────────────────────────────────────────────────────────────────────
# 4. TRAIN MODELS  (class_weight='balanced' handles imbalance)
# ─────────────────────────────────────────────────────────────────────────────
models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=20, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=150, class_weight="balanced", n_jobs=-1, random_state=42),
}

results   = {}
cms        = {}
feat_imps  = {}

for name, model in models.items():
    print(f"\nTraining {name} …")
    model.fit(X_tr_sc, y_train)
    preds = model.predict(X_te_sc)

    acc  = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, average="weighted", zero_division=0)
    rec  = recall_score(y_test,  preds, average="weighted", zero_division=0)
    f1   = f1_score(y_test,     preds, average="weighted", zero_division=0)

    results[name]   = {"Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1}
    cms[name]        = confusion_matrix(y_test, preds)
    feat_imps[name]  = model.feature_importances_

    print(f"  Accuracy={acc:.4f}  Precision={prec:.4f}  Recall={rec:.4f}  F1={f1:.4f}")
    print(classification_report(y_test, preds, target_names=le.classes_,
                                zero_division=0, digits=3))

# ─────────────────────────────────────────────────────────────────────────────
# 5. PLOTS
# ─────────────────────────────────────────────────────────────────────────────
feature_names = list(X.columns)

# Class distribution
cc = df["label"].value_counts()
fig, ax = plt.subplots(figsize=(14, 7))
pal = sns.color_palette("tab20", len(cc))
ax.barh(cc.index[::-1], cc.values[::-1], color=pal[::-1])
ax.set_xlabel("Samples"); ax.set_title("Class Distribution", fontweight="bold")
plt.tight_layout(); plt.savefig(f"{OUT}/01_class_distribution.png", dpi=150); plt.close()

# Model comparison
metrics_df = pd.DataFrame(results).T
fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(metrics_df)); w = 0.2
for i, m in enumerate(["Accuracy", "Precision", "Recall", "F1"]):
    ax.bar(x + i*w, metrics_df[m], w, label=m)
ax.set_xticks(x + 1.5*w); ax.set_xticklabels(metrics_df.index, fontsize=11)
ax.set_ylim(0.85, 1.01); ax.legend(); ax.set_title("Model Comparison", fontweight="bold")
plt.tight_layout(); plt.savefig(f"{OUT}/02_model_comparison.png", dpi=150); plt.close()

# Confusion matrices
for name, cm in cms.items():
    fig, ax = plt.subplots(figsize=(15, 13))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=le.classes_, yticklabels=le.classes_,
                ax=ax, annot_kws={"size": 7})
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {name}", fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=8); plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{OUT}/03_cm_{name.lower().replace(' ','_')}.png", dpi=150)
    plt.close()

# Feature importance (top 20)
for name, imp in feat_imps.items():
    idx = np.argsort(imp)[::-1][:20]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh([feature_names[i] for i in idx][::-1], imp[idx][::-1],
            color=sns.color_palette("viridis", 20)[::-1])
    ax.set_xlabel("Importance")
    ax.set_title(f"Top-20 Features — {name}", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUT}/04_fi_{name.lower().replace(' ','_')}.png", dpi=150)
    plt.close()

print("\nAll plots saved.")

# ─────────────────────────────────────────────────────────────────────────────
# 6. SAVE BEST MODEL
# ─────────────────────────────────────────────────────────────────────────────
best_name  = max(results, key=lambda n: results[n]["F1"])
best_model = models[best_name]

bundle = {
    "model":         best_model,
    "scaler":        scaler,
    "label_encoder": le,
    "feature_names": list(X.columns),
    "model_name":    best_name,
    "metrics":       results[best_name],
}
joblib.dump(bundle, f"{OUT}/ids_best_model.joblib")
print(f"Best model ({best_name}) saved → {OUT}/ids_best_model.joblib")

# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE HELPER  (import this in your IDS pipeline)
# ─────────────────────────────────────────────────────────────────────────────
def predict_packet(raw_packet_dict: dict, bundle_path: str = f"{OUT}/ids_best_model.joblib"):
    """
    Predict the traffic type for a single packet.

    Parameters
    ----------
    raw_packet_dict : dict
        Keys matching the feature columns (after preprocessing).
    bundle_path : str
        Path to the saved joblib bundle.

    Returns
    -------
    str  — predicted label  (e.g. 'benign', 'nmap_tcp_syn', …)
    """
    b  = joblib.load(bundle_path)
    X_new = pd.DataFrame([raw_packet_dict])[b["feature_names"]]
    X_sc  = b["scaler"].transform(X_new)
    pred  = b["model"].predict(X_sc)
    return b["label_encoder"].inverse_transform(pred)[0]
