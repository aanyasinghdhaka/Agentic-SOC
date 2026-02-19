"""
ml/feature_engineering.py
Converts llm_synthetic.csv → 19-feature behavioral vector for ML training.
Also used live by predict.py for DB events.
"""
import json
import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

FEATURE_COLUMNS = [
    "login_count", "remote_login_count", "night_login_count",
    "files_read", "files_copied", "sensitive_folder_access",
    "usb_mount_count",
    "external_http_visits", "suspicious_domain_visits",
    "emails_sent", "avg_email_sentiment", "negative_sentiment_emails",
    "actions_per_hour",
    "copy_to_read_ratio", "remote_night_combo",
    "usb_after_file_copy", "high_volume_flag",
    "unique_action_types", "after_hours_ratio",
]

SUSPICIOUS_DOMAINS = {
    "pastebin", "mega.nz", "anonfiles", "datamarket", "wetransfer",
    "tor", "onion", "dropmefiles", "rival-corp", "competitor",
    "198.51", "192.0", "dropbox.com/upload", "upload",
}

SENSITIVE_PATHS = {
    "finance", "hr", "legal", "confidential", "customers",
    "netops", "salary", "wire_transfer", "export", "pii",
    "algocore", "crm", "projectx", "specs", "algorithm",
    "source", "database", "backup",
}

# ── Label normalizer ──────────────────────────────────────────
THREAT_LABELS = {"insider", "threat", "malicious", "1", "true", "yes"}

def parse_label(raw) -> int:
    """Convert any label format → 0 or 1."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return 0
    s = str(raw).strip().lower()
    return 1 if s in THREAT_LABELS else 0


# ── Feature extractor ─────────────────────────────────────────

def extract_features_from_events(events: list) -> dict:
    """
    Accept events from DB or CSV.
    Keys accepted: "action" OR "action_type" (your CSV uses action_type)
    detail_json can be a dict or JSON string.
    """
    if not events:
        return {f: 0.0 for f in FEATURE_COLUMNS}

    feat       = {f: 0.0 for f in FEATURE_COLUMNS}
    timestamps = []

    for ev in events:
        action = str(ev.get("action") or ev.get("action_type") or "").lower().strip()

        detail = ev.get("detail_json", {})
        if isinstance(detail, str):
            try:
                detail = json.loads(detail)
            except Exception:
                detail = {}

        ts = ev.get("timestamp", datetime.utcnow())
        if isinstance(ts, str):
            try:
                ts = datetime.fromisoformat(ts.replace(" ", "T"))
            except Exception:
                ts = datetime.utcnow()
        timestamps.append(ts)
        hour = ts.hour

        # ── logon ─────────────────────────────────────────────
        if action == "logon":
            feat["login_count"] += 1
            # location can be nested under "logon" key or flat
            loc = (
                detail.get("location")
                or detail.get("logon", {}).get("location", "HQ")
                or "HQ"
            )
            if str(loc).lower() in ("remote", "vpn"):
                feat["remote_login_count"] += 1
            if hour < 7 or hour >= 20:
                feat["night_login_count"] += 1

        # ── file ──────────────────────────────────────────────
        elif action == "file":
            f_info   = detail.get("file", detail)
            f_action = str(f_info.get("action", detail.get("action", "read"))).lower()
            f_path   = str(f_info.get("file", f_info.get("file_path", ""))).lower()

            if f_action in ("read",):
                feat["files_read"] += 1
            elif f_action in ("copy", "write", "download", "exfiltrate"):
                feat["files_copied"] += 1

            if any(s in f_path for s in SENSITIVE_PATHS):
                feat["sensitive_folder_access"] += 1

        # ── device ────────────────────────────────────────────
        elif action == "device":
            d_info   = detail.get("device", detail)
            d_action = str(d_info.get("action", detail.get("action", ""))).lower()
            if d_action == "mount":
                feat["usb_mount_count"] += 1
            elif d_action == "copy":
                feat["usb_mount_count"] += 1
                feat["files_copied"]    += 1

        # ── http ──────────────────────────────────────────────
        elif action == "http":
            h_info = detail.get("http", detail)
            url    = str(h_info.get("url", detail.get("http_url", ""))).lower()
            feat["external_http_visits"] += 1
            if any(d in url for d in SUSPICIOUS_DOMAINS):
                feat["suspicious_domain_visits"] += 1

        # ── email ─────────────────────────────────────────────
        elif action == "email":
            e_info    = detail.get("email", detail)
            sentiment = e_info.get("sentiment", e_info.get("email_sentiment", 0))
            try:
                sentiment = float(sentiment or 0)
            except Exception:
                sentiment = 0.0
            feat["emails_sent"]         += 1
            feat["avg_email_sentiment"] += sentiment
            if sentiment < -0.3:
                feat["negative_sentiment_emails"] += 1

    # averages
    if feat["emails_sent"] > 0:
        feat["avg_email_sentiment"] = round(
            feat["avg_email_sentiment"] / feat["emails_sent"], 4
        )

    # temporal
    if len(timestamps) >= 2:
        span = max((max(timestamps) - min(timestamps)).total_seconds() / 3600, 0.1)
        feat["actions_per_hour"] = round(len(events) / span, 4)
    else:
        feat["actions_per_hour"] = float(len(events))

    after_h = sum(1 for t in timestamps if t.hour < 7 or t.hour >= 20)
    feat["after_hours_ratio"] = round(after_h / max(len(timestamps), 1), 4)

    # derived
    total_f = feat["files_read"] + feat["files_copied"]
    feat["copy_to_read_ratio"]  = round(feat["files_copied"] / max(feat["files_read"], 1), 4) if total_f > 0 else 0.0
    feat["remote_night_combo"]  = min(feat["remote_login_count"], feat["night_login_count"])
    feat["usb_after_file_copy"] = min(feat["usb_mount_count"],    feat["files_copied"])
    feat["high_volume_flag"]    = float(feat["files_copied"] > 2 or feat["suspicious_domain_visits"] >= 1)
    feat["unique_action_types"] = float(len({
        str(ev.get("action") or ev.get("action_type", "")).lower()
        for ev in events if ev.get("action") or ev.get("action_type")
    }))

    return {k: round(float(v), 6) for k, v in feat.items()}


# ── CSV Parser ────────────────────────────────────────────────

def build_training_dataframe(csv_path: str) -> pd.DataFrame:
    """
    Parse your llm_synthetic.csv → feature DataFrame.

    Handles your actual column structure:
      scenario_id, final_label, motivation
      steps/N/action_type  (NOT steps/N/action)
      steps/N/structured_data/email/sentiment
      steps/N/structured_data/logon/location
      steps/N/structured_data/file/file + file/action
      steps/N/structured_data/device/action
      steps/N/structured_data/http/url
    """
    df_raw = pd.read_csv(csv_path)
    print(f"[FE] CSV loaded: {df_raw.shape[0]} rows × {df_raw.shape[1]} columns")

    # Show actual label values so we can debug
    if "final_label" in df_raw.columns:
        print(f"[FE] final_label values: {df_raw['final_label'].value_counts().to_dict()}")
    else:
        print(f"[FE] WARNING: 'final_label' column not found!")
        print(f"[FE] Columns: {list(df_raw.columns[:10])}")

    records = []

    for scenario_id, group in df_raw.groupby("scenario_id"):
        row        = group.iloc[0]
        label      = parse_label(row.get("final_label"))
        motivation = str(row.get("motivation", ""))

        events = []
        for step in range(20):   # max 20 steps per scenario
            action_col = f"steps/{step}/action_type"
            if action_col not in df_raw.columns:
                break

            action_val = row.get(action_col)
            if pd.isna(action_val) or str(action_val).strip() in ("", "nan"):
                continue

            action   = str(action_val).lower().strip()
            ts_val   = str(row.get(f"steps/{step}/timestamp", "2024-01-01 09:00:00"))
            desc_val = str(row.get(f"steps/{step}/description", ""))

            # Build nested detail dict from all structured_data columns for this step
            detail = {}
            prefix = f"steps/{step}/structured_data/"
            for col in df_raw.columns:
                if not col.startswith(prefix):
                    continue
                val = row.get(col)
                if pd.isna(val) or str(val).strip() in ("", "nan"):
                    continue
                # e.g. "steps/0/structured_data/email/sentiment" → ["email","sentiment"]
                sub = col[len(prefix):].split("/")
                d = detail
                for part in sub[:-1]:
                    d = d.setdefault(part, {})
                try:
                    d[sub[-1]] = float(val) if str(val).replace(".", "").replace("-", "").isdigit() else str(val)
                except Exception:
                    d[sub[-1]] = str(val)

            events.append({
                "action_type": action,
                "action":      action,
                "description": desc_val,
                "detail_json": detail,
                "timestamp":   ts_val,
            })

        if not events:
            continue

        feat = extract_features_from_events(events)
        feat["scenario_id"] = scenario_id
        feat["label"]       = label
        feat["motivation"]  = motivation
        records.append(feat)

    df = pd.DataFrame(records)
    print(f"[FE] Scenarios parsed: {len(df)} | Insider: {df['label'].sum()} | Normal: {(df['label']==0).sum()}")
    return df


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        df = build_training_dataframe(sys.argv[1])
        print("\nFeature sample (insider rows):")
        insider = df[df["label"] == 1]
        if len(insider) > 0:
            print(insider[FEATURE_COLUMNS].head(5).to_string())
        print("\nMean features by class:")
        print(df.groupby("label")[FEATURE_COLUMNS].mean().round(3).T.to_string())
    else:
        print("Usage: python -m ml.feature_engineering <csv_path>")