"""
ml/predict.py
Load trained model + score any user's events.
Used by the FastAPI backend for /analyze/{user_id}
"""
import json
import os
import joblib
import numpy as np
from ml.feature_engineering import extract_features_from_events, FEATURE_COLUMNS

MODEL_PATH      = os.path.join(os.path.dirname(__file__), "../models/insider_threat_model.pkl")
IMPORTANCE_PATH = os.path.join(os.path.dirname(__file__), "../models/feature_importance.json")
THRESHOLD       = float(os.getenv("RISK_THRESHOLD", "0.45"))

_model       = None
_importances = None


def _load():
    global _model, _importances
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. "
                "Run: python ml/train_model.py --data llm_synthetic.csv"
            )
        _model = joblib.load(MODEL_PATH)
    if _importances is None:
        if os.path.exists(IMPORTANCE_PATH):
            with open(IMPORTANCE_PATH) as f:
                _importances = json.load(f)
        else:
            _importances = {}
    return _model, _importances


def score_user(events: list[dict]) -> dict:
    """
    Given a list of event dicts, return:
    {
        risk_score: float [0-1],
        risk_level: str,
        features: dict,
        feature_importance: dict,
        is_threat: bool,
    }
    """
    model, importances = _load()

    features = extract_features_from_events(events)
    X = np.array([[features.get(f, 0) for f in FEATURE_COLUMNS]])

    risk_score = float(model.predict_proba(X)[0][1])

    # Per-user feature contribution = feature_value * global_importance
    raw_feat = {f: features.get(f, 0) for f in FEATURE_COLUMNS}
    contribution = {}
    for feat, val in raw_feat.items():
        imp = importances.get(feat, 0)
        contribution[feat] = round(float(val) * imp, 6)

    if risk_score >= 0.80:
        level = "critical"
    elif risk_score >= 0.65:
        level = "high"
    elif risk_score >= THRESHOLD:
        level = "medium"
    else:
        level = "low"

    return {
        "risk_score":          risk_score,
        "risk_level":          level,
        "is_threat":           risk_score >= THRESHOLD,
        "features":            raw_feat,
        "feature_importance":  importances,
        "feature_contribution": contribution,
    }


def get_top_risk_reasons(events: list[dict], top_n: int = 5) -> list[str]:
    """Human-readable top risk factors for the LLM agent."""
    result   = score_user(events)
    contrib  = result["feature_contribution"]
    features = result["features"]

    sorted_contrib = sorted(contrib.items(), key=lambda x: x[1], reverse=True)
    reasons = []
    for feat, weight in sorted_contrib[:top_n]:
        val = features[feat]
        if val > 0:
            reasons.append(f"{feat.replace('_',' ').title()}: {val} (risk weight: {weight:.3f})")
    return reasons


# ── Fallback mock model (used when model file missing) ────────
class MockModel:
    """Used during development when no trained model exists yet."""
    def predict_proba(self, X):
        # Simple heuristic score from raw features
        x = X[0]
        feat_dict = dict(zip(FEATURE_COLUMNS, x))
        score = (
            feat_dict.get("usb_mount_count", 0) * 0.15 +
            feat_dict.get("files_copied", 0)    * 0.10 +
            feat_dict.get("suspicious_domain_visits", 0) * 0.20 +
            feat_dict.get("night_login_count", 0) * 0.10 +
            feat_dict.get("remote_login_count", 0) * 0.08 +
            feat_dict.get("negative_sentiment_emails", 0) * 0.12 +
            feat_dict.get("sensitive_folder_access", 0) * 0.15 +
            feat_dict.get("copy_to_read_ratio", 0) * 0.10
        )
        score = min(score, 1.0)
        return np.array([[1 - score, score]])


def score_user_mock(events: list[dict]) -> dict:
    """Use when no trained model — falls back to heuristic."""
    global _model, _importances
    _model = MockModel()
    _importances = {f: 1 / len(FEATURE_COLUMNS) for f in FEATURE_COLUMNS}
    return score_user(events)


if __name__ == "__main__":
    # Quick test
    test_events = [
        {"action": "logon",  "detail_json": {"location": "Remote"}, "timestamp": "2024-01-01 02:30:00"},
        {"action": "file",   "detail_json": {"file_path": "/confidential/salary.xlsx", "action": "copy"}, "timestamp": "2024-01-01 02:32:00"},
        {"action": "device", "detail_json": {"action": "mount"}, "timestamp": "2024-01-01 02:33:00"},
        {"action": "email",  "detail_json": {"email": {"subject": "backup", "email_sentiment": -0.8}}, "timestamp": "2024-01-01 02:35:00"},
    ]
    try:
        result = score_user(test_events)
    except FileNotFoundError:
        result = score_user_mock(test_events)

    print(f"Risk Score : {result['risk_score']:.4f}")
    print(f"Risk Level : {result['risk_level']}")
    print(f"Is Threat  : {result['is_threat']}")
