"""
simulator/simulator.py
Realistic employee behavior simulator.
Sends events to FastAPI /api/event endpoint every few seconds.

Run: python simulator/simulator.py

Detail format matches feature_engineering.py expectations:
  - file events:   {"file": {"file": "<path>", "action": "copy/read"}}
  - logon events:  {"location": "HQ/Remote"}
  - device events: {"device": {"action": "mount/unmount"}}
  - http events:   {"http_url": "<url>"}
  - email events:  {"email": {"subject": "...", "email_sentiment": -0.9}}
"""
import time
import random
import requests
import os
import sys
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

BASE_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
API      = f"{BASE_URL}/api"


# ═══════════════════════════════════════════════════════════════
# EMPLOYEES
# ═══════════════════════════════════════════════════════════════

EMPLOYEES = [
    # ── Normal ────────────────────────────────────────────────
    {
        "id": "EMP_001", "name": "Sarah Chen",
        "department": "Finance", "role": "Senior Analyst",
        "persona": "normal",
        "behavior_weights": {"logon":30,"file":35,"email":25,"http":10,"device":0},
    },
    {
        "id": "EMP_003", "name": "Priya Nair",
        "department": "HR", "role": "HR Business Partner",
        "persona": "normal",
        "behavior_weights": {"logon":25,"file":20,"email":45,"http":10,"device":0},
    },
    {
        "id": "EMP_005", "name": "Lisa Huang",
        "department": "Engineering", "role": "Lead Developer",
        "persona": "normal",
        "behavior_weights": {"logon":20,"file":45,"email":15,"http":20,"device":0},
    },
    {
        "id": "EMP_007", "name": "Aisha Patel",
        "department": "Legal", "role": "Compliance Officer",
        "persona": "normal",
        "behavior_weights": {"logon":25,"file":40,"email":30,"http":5,"device":0},
    },
    {
        "id": "EMP_009", "name": "Tom Bradley",
        "department": "Sales", "role": "Sales Manager",
        "persona": "normal",
        "behavior_weights": {"logon":20,"file":20,"email":50,"http":10,"device":0},
    },
    # ── Threat ────────────────────────────────────────────────
    {
        "id": "EMP_002", "name": "Marcus Webb",
        "department": "IT", "role": "Systems Admin",
        "persona": "threat",
        "motivation": "denied promotion, financial stress",
        "behavior_weights": {"logon":15,"file":25,"email":15,"http":20,"device":25},
    },
    {
        "id": "EMP_004", "name": "David Ortiz",
        "department": "Sales", "role": "Account Executive",
        "persona": "threat",
        "motivation": "leaving for competitor, exfiltrating client list",
        "behavior_weights": {"logon":15,"file":35,"email":25,"http":25,"device":0},
    },
    {
        "id": "EMP_006", "name": "James Thornton",
        "department": "Finance", "role": "CFO Assistant",
        "persona": "threat",
        "motivation": "financial stress, approached by external actor",
        "behavior_weights": {"logon":20,"file":30,"email":20,"http":15,"device":15},
    },
]


# ═══════════════════════════════════════════════════════════════
# EVENT TEMPLATES
# Note: detail format matches feature_engineering.py exactly
# ═══════════════════════════════════════════════════════════════

NORMAL_EVENTS = {
    "logon": [
        ({"location": "HQ"}, "Normal login at workstation"),
        ({"location": "HQ"}, "Start-of-day login"),
        ({"location": "HQ"}, "Post-meeting login"),
        ({"location": "HQ"}, "Returned from lunch, logged in"),
    ],
    "file": [
        ({"file": {"file": "/reports/quarterly_summary.pdf", "action": "read"}}, "Accessed quarterly report"),
        ({"file": {"file": "/docs/meeting_notes.docx",       "action": "read"}}, "Read meeting notes"),
        ({"file": {"file": "/hr/handbook.pdf",               "action": "read"}}, "Reviewed HR handbook"),
        ({"file": {"file": "/projects/roadmap.xlsx",         "action": "read"}}, "Checked project roadmap"),
        ({"file": {"file": "/shared/team_schedule.docx",     "action": "read"}}, "Checked team schedule"),
    ],
    "email": [
        ({"email": {"subject": "Team update",    "email_sentiment":  0.4}}, "Sent team update email"),
        ({"email": {"subject": "Meeting invite", "email_sentiment":  0.2}}, "Sent meeting invite"),
        ({"email": {"subject": "Report ready",   "email_sentiment":  0.3}}, "Emailed report to manager"),
        ({"email": {"subject": "Quick question", "email_sentiment":  0.1}}, "Asked colleague a question"),
    ],
    "http": [
        ({"http_url": "internal.wiki.corp/policies"},  "Accessed internal wiki"),
        ({"http_url": "mail.corp.internal"},           "Checked webmail"),
        ({"http_url": "confluence.corp/team"},         "Viewed team docs"),
        ({"http_url": "jira.corp.internal/board"},     "Checked Jira board"),
    ],
}

THREAT_EVENTS = {
    "EMP_002": [  # Marcus Webb — USB exfiltration
        ("file",   {"file": {"file": "/db/customers/full_export.sql",   "action": "copy"}}, "Mass copy of customer PII database"),
        ("device", {"device": {"action": "mount", "device_id": "USB-EXT-7842"}},            "USB drive mounted — 128GB unregistered"),
        ("file",   {"file": {"file": "/confidential/salary_data.zip",   "action": "copy"}}, "Copied salary and compensation data"),
        ("email",  {"email": {"subject": "backup files", "email_sentiment": -0.7}},         "Sent encrypted archive to personal email"),
        ("http",   {"http_url": "https://datamarket-external.io/upload"},                   "Visited data broker upload portal"),
        ("logon",  {"location": "Remote"},                                                   "Late-night remote login at 11:47 PM"),
        ("device", {"device": {"action": "unmount", "device_id": "USB-EXT-7842"}},          "USB device safely removed after copy"),
    ],
    "EMP_004": [  # David Ortiz — pre-departure exfiltration
        ("logon",  {"location": "HQ"},                                                                   "Unusually early login at 5:45 AM"),
        ("file",   {"file": {"file": "/sales/crm/all_clients_export.csv",             "action": "copy"}}, "Downloaded full CRM client database"),
        ("email",  {"email": {"subject": "contacts list", "email_sentiment": -0.4}},                     "Forwarded client list to personal Gmail"),
        ("http",   {"http_url": "https://rival-corp.com/careers/senior-ae"},                             "Visited competitor career page"),
        ("file",   {"file": {"file": "/sales/strategy/2025_pricing_confidential.pptx","action": "copy"}}, "Copied confidential pricing strategy"),
        ("http",   {"http_url": "https://wetransfer.com/upload"},                                        "Used personal file transfer service"),
    ],
    "EMP_006": [  # James Thornton — financial fraud
        ("logon",  {"location": "Remote"},                                                               "Remote VPN login at 2:13 AM"),
        ("file",   {"file": {"file": "/finance/wire_transfer/auth_portal",   "action": "read"}},         "Accessed wire transfer authorization portal"),
        ("file",   {"file": {"file": "/finance/ledger/q4_adjustments.xlsx",  "action": "copy"}},         "Copied quarterly ledger adjustments"),
        ("email",  {"email": {"subject": "re: arrangement", "email_sentiment": -0.9}},                   "Sent encrypted message to unknown external address"),
        ("http",   {"http_url": "https://185.220.101.22/relay"},                                         "Connected to suspicious external relay server"),
        ("device", {"device": {"action": "mount", "device_id": "USB-FIN-001"}},                          "USB device connected to finance workstation"),
    ],
}


# ═══════════════════════════════════════════════════════════════
# SIMULATOR CORE
# ═══════════════════════════════════════════════════════════════

def register_employees():
    print("[+] Registering employees...")
    for emp in EMPLOYEES:
        try:
            r = requests.post(f"{API}/users", json={
                "id":         emp["id"],
                "name":       emp["name"],
                "department": emp["department"],
                "role":       emp["role"],
            }, timeout=5)
            status = "OK" if r.status_code == 200 else "already exists"
            print(f"    {emp['name']:<20} ({emp['id']}) — {status}")
        except Exception as e:
            print(f"    [!] Could not register {emp['id']}: {e}")


def send_event(user_id: str, action: str, detail: dict, description: str) -> bool:
    try:
        r = requests.post(f"{API}/event", json={
            "user_id":     user_id,
            "action":      action,
            "description": description,
            "detail_json": detail,
            "timestamp":   datetime.utcnow().isoformat(),
        }, timeout=5)
        data = r.json()

        # Auto-trigger ML analysis every 5 events
        if data.get("auto_analyze"):
            requests.post(f"{API}/analyze/{user_id}", timeout=15)
            print(f"    [→] ML analysis triggered for {user_id}")

        return True
    except Exception as e:
        print(f"    [!] Event failed: {e}")
        return False


def pick_normal_event(emp: dict) -> tuple:
    weights = {k: v for k, v in emp["behavior_weights"].items() if v > 0 and k in NORMAL_EVENTS}
    if not weights:
        return "logon", {"location": "HQ"}, "Normal workstation activity"
    actions = list(weights.keys())
    probs   = [weights[a] / sum(weights.values()) for a in actions]
    action  = random.choices(actions, weights=probs)[0]
    t       = random.choice(NORMAL_EVENTS[action])
    return action, t[0], t[1]


def pick_threat_event(emp: dict) -> tuple:
    pool = THREAT_EVENTS.get(emp["id"], [])
    # 70% chance of threat event, 30% normal-looking to avoid obvious pattern
    if pool and random.random() < 0.70:
        ev = random.choice(pool)
        return ev[0], ev[1], ev[2]
    return pick_normal_event(emp)


def run_simulation():
    print("=" * 58)
    print("  SentinelIQ — Live Simulation Engine")
    print("=" * 58)
    print(f"  Backend  : {BASE_URL}")
    normal_count = sum(1 for e in EMPLOYEES if e["persona"] == "normal")
    threat_count = sum(1 for e in EMPLOYEES if e["persona"] == "threat")
    print(f"  Employees: {len(EMPLOYEES)} total ({normal_count} normal, {threat_count} threat)")
    print(f"  Analysis : every 5 events per user")
    print()

    # Wait for backend to be ready
    print("[+] Connecting to backend...")
    for attempt in range(15):
        try:
            r = requests.get(f"{BASE_URL}/", timeout=3)
            if r.status_code == 200:
                print("[+] Backend connected!\n")
                break
        except Exception:
            pass
        time.sleep(2)
    else:
        print("[!] Backend not reachable after 30s.")
        print("    Start it with: uvicorn backend.main:app --reload --port 8000")
        sys.exit(1)

    register_employees()
    print("\n[+] Streaming events... (Ctrl+C to stop)\n")

    icons = {"logon": "🔑", "file": "📄", "email": "📧", "device": "🔌", "http": "🌐"}

    while True:
        # Threat employees picked 3x more often (more active, more suspicious)
        weights = [3 if e["persona"] == "threat" else 1 for e in EMPLOYEES]
        emp     = random.choices(EMPLOYEES, weights=weights)[0]

        if emp["persona"] == "threat":
            action, detail, description = pick_threat_event(emp)
        else:
            action, detail, description = pick_normal_event(emp)

        ok = send_event(emp["id"], action, detail, description)
        if ok:
            tag  = "🔴" if emp["persona"] == "threat" else "🟢"
            icon = icons.get(action, "•")
            print(f"  {tag} {icon} [{emp['name']:<18}] {action:<7}  {description[:52]}")

        time.sleep(random.uniform(1.5, 4.0))


if __name__ == "__main__":
    run_simulation()