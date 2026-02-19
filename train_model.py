"""
ml/train_model.py
Train on your llm_synthetic.csv → save model + feature importances.

Usage:
    python -m ml.train_model --data llmsynthetic.csv

Outputs:
    models/insider_threat_model.pkl
    models/feature_importance.json
"""
import argparse
import json
import os
import sys

# Path fix — works whether called as script or module
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, accuracy_score
)

from ml.feature_engineering import FEATURE_COLUMNS, build_training_dataframe

os.makedirs(os.path.join(_ROOT, "models"), exist_ok=True)
MODEL_PATH      = os.path.join(_ROOT, "models", "insider_threat_model.pkl")
IMPORTANCE_PATH = os.path.join(_ROOT, "models", "feature_importance.json")


def train(csv_path: str):
    print(f"\n{'='*55}")
    print(f"  SentinelIQ ML Training")
    print(f"{'='*55}")

    df = build_training_dataframe(csv_path)

    print(f"\n[+] Scenarios loaded : {len(df)}")
    print(f"[+] Label distribution:")
    print(df["label"].value_counts().rename({0: "normal", 1: "insider"}).to_string())

    # ── Guard: need both classes ───────────────────────────────
    if df["label"].nunique() < 2:
        print("\n[!] ERROR: Only one class found in dataset.")
        print("    Check that your CSV has both insider and normal rows.")
        print("    Your 'final_label' column values found:")
        raw = pd.read_csv(csv_path)
        print(raw["final_label"].value_counts().to_string())
        print("\n    Accepted label values:")
        print("      insider / threat / 1  → threat class")
        print("      normal  / 0           → normal class")
        return None, {}

    X = df[FEATURE_COLUMNS].fillna(0).values
    y = df["label"].values

    n_insider = int(y.sum())
    n_normal  = int((y == 0).sum())
    print(f"\n[+] Insider: {n_insider}, Normal: {n_normal}, Total: {len(y)}")

    # ── Choose model based on dataset size ────────────────────
    if len(df) < 50:
        print("[+] Small dataset → Logistic Regression")
        clf = LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        )
    else:
        print("[+] Dataset size OK → Random Forest")
        clf = RandomForestClassifier(
            n_estimators=200, max_depth=6, min_samples_leaf=1,
            class_weight="balanced", random_state=42, n_jobs=-1
        )

    model = Pipeline([("scaler", StandardScaler()), ("clf", clf)])

    # ── Cross-validation ──────────────────────────────────────
    # Use min(5, n_minority_class) folds to avoid empty test folds
    n_folds = min(5, n_insider, n_normal)
    if n_folds < 2:
        print(f"[!] Too few samples for CV (need ≥ 2 per class). Training on full data.")
        model.fit(X, y)
    else:
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        cv_auc = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
        cv_f1  = cross_val_score(model, X, y, cv=cv, scoring="f1")
        print(f"\n[Cross-Validation — {n_folds} folds]")
        print(f"  ROC-AUC : {cv_auc.mean():.4f} ± {cv_auc.std():.4f}")
        print(f"  F1      : {cv_f1.mean():.4f}  ± {cv_f1.std():.4f}")

        # Train/test split for final evaluation
        test_size = 0.2 if len(df) >= 20 else 0.1
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=42
        )
        model.fit(X_tr, y_tr)
        y_pred  = model.predict(X_te)
        y_proba = model.predict_proba(X_te)[:, 1]

        print(f"\n[Hold-out Results]")
        print(f"  Accuracy : {accuracy_score(y_te, y_pred):.4f}")
        try:
            print(f"  ROC-AUC  : {roc_auc_score(y_te, y_proba):.4f}")
        except Exception:
            pass
        print(f"\n{classification_report(y_te, y_pred, target_names=['Normal','Insider'])}")
        print(f"Confusion Matrix:\n{confusion_matrix(y_te, y_pred)}")

        # Refit on full data for deployment
        model.fit(X, y)

    # ── Feature importances ───────────────────────────────────
    inner_clf = model.named_steps["clf"]
    if hasattr(inner_clf, "feature_importances_"):
        importances = inner_clf.feature_importances_
    elif hasattr(inner_clf, "coef_"):
        importances = np.abs(inner_clf.coef_[0])
        importances = importances / importances.sum()
    else:
        importances = np.ones(len(FEATURE_COLUMNS)) / len(FEATURE_COLUMNS)

    feat_imp = dict(sorted(
        {f: round(float(i), 6) for f, i in zip(FEATURE_COLUMNS, importances)}.items(),
        key=lambda x: x[1], reverse=True
    ))

    print(f"\n[Top 10 Feature Importances]")
    for feat, imp in list(feat_imp.items())[:10]:
        bar = "█" * max(1, int(imp * 60))
        print(f"  {feat:<35} {imp:.4f}  {bar}")

    # ── Save ──────────────────────────────────────────────────
    joblib.dump(model, MODEL_PATH)
    with open(IMPORTANCE_PATH, "w") as f:
        json.dump(feat_imp, f, indent=2)

    print(f"\n[✓] Model saved    → {MODEL_PATH}")
    print(f"[✓] Importances    → {IMPORTANCE_PATH}")
    print(f"\n    Backend will auto-load this model on next /analyze call.")
    print(f"    No restart needed.")
    return model, feat_imp


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to your llm_synthetic CSV")
    args = parser.parse_args()
    train(args.data)