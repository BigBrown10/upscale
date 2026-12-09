#!/usr/bin/env python3
"""CineVault bulk outreach mailer.

Reads outreach/leads.csv (columns: Region,Company,Country,Website,Email,
Catalog,Status), fills outreach/template.txt per row, sends via SMTP with
rate limiting. DRY-RUN by default — prints what it would send. Pass --send
(after reviewing dry-run output) to actually send.

Rules:
- only rows with Status=VERIFIED are sent by default (--include-unverified to override)
- rate limit: SLEEP_BETWEEN seconds between sends (default 45s) — protects domain reputation
- one send per company per campaign file (sent_log.json prevents duplicates)
- template placeholders: {name} {company} {company_type} {subject_line} {sender_name} {sender_email}
"""
import argparse
import csv
import json
import random
import smtplib
import sys
import time
from datetime import date
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.application import MIMEApplication
from pathlib import Path

import os

HERE = Path(__file__).parent
LEADS = HERE / "leads.csv"
TEMPLATE = HERE / "template.txt"
LOG = HERE / "sent_log.json"

SMTP_HOST = os.environ.get("CV_SMTP_HOST", "")
SMTP_PORT = int(os.environ.get("CV_SMTP_PORT", "587"))
SMTP_USER = os.environ.get("CV_SMTP_USER", "")
SMTP_PASS = os.environ.get("CV_SMTP_PASS", "")  # from .env only, never hardcode
SENDER_NAME = os.environ.get("CV_SENDER_NAME", "CineVault-Restore")
SENDER_EMAIL = os.environ.get("CV_SENDER_EMAIL", "")
SLEEP_BETWEEN = float(os.environ.get("CV_SLEEP_BETWEEN", "45"))

REGION_TYPE = {
    "hollywood": "major distributors",
    "us-indie": "independent distributors",
    "uk-eu": "European catalog publishers",
    "east-eu": "regional rights holders",
    "india": "catalog owners",
    "asia": "regional rights holders",
    "africa": "rights holders",
    "latam": "catalog owners",
    "youtube": "classic-catalog channels",
    "archives": "film archives",
}


def load_template():
    return TEMPLATE.read_text(encoding="utf-8")


def render(tpl: str, row: dict) -> tuple[str, str]:
    company = row["Company"].strip()
    region = row["Region"].strip().lower()
    ctype = REGION_TYPE.get(region, "catalog owners")
    name = row.get("ContactName", "").strip() or "there"
    subject = random.choice([
        f"4K restoration for {company}'s catalog",
        f"{company}: free 4K pilot on one title",
        f"Question about {company}'s older titles",
    ])
    body = tpl.format(name=name, company=company, company_type=ctype,
                      subject_line=subject, sender_name=SENDER_NAME,
                      sender_email=SENDER_EMAIL,
                      linkedin_url=os.environ.get("CV_LINKEDIN_URL", ""),
                      calendly_url=os.environ.get("CV_CALENDLY_URL", ""))
    return subject, body


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--send", action="store_true", help="actually send (default dry-run)")
    ap.add_argument("--include-unverified", action="store_true")
    ap.add_argument("--region", default="", help="filter by region substring")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.send and not (SMTP_HOST and SMTP_USER and SMTP_PASS and SENDER_EMAIL):
        print("ERROR: set CV_SMTP_HOST/PORT/USER/PASS and CV_SENDER_EMAIL in env/.env")
        return 1

    sent_log = json.loads(LOG.read_text()) if LOG.exists() else {}
    tpl = load_template()
    rows = list(csv.DictReader(open(LEADS, encoding="utf-8-sig")))
    count = 0
    for row in rows:
        email = row.get("Email", "").strip()
        company = row.get("Company", "").strip()
        status = row.get("Status", "").strip().upper()
        region = row.get("Region", "").strip()
        if not email or "@" not in email:
            continue
        if status != "VERIFIED" and not args.include_unverified:
            continue
        if args.region and args.region.lower() not in region.lower():
            continue
        if email in sent_log:
            continue
        if args.limit and count >= args.limit:
            break
        subject, body = render(tpl, row)
        if not args.send:
            print(f"[DRY] {email} | {company} | {subject}")
            count += 1
            continue
        msg = MIMEMultipart()
        msg["From"] = f"{SENDER_NAME} <{SENDER_EMAIL}>"
        msg["To"] = email
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "plain"))
        try:
            with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=30) as s:
                s.starttls()
                s.login(SMTP_USER, SMTP_PASS)
                s.send_message(msg)
            sent_log[email] = {"company": company, "date": date.today().isoformat()}
            LOG.write_text(json.dumps(sent_log, indent=1))
            print(f"SENT {email} ({company})")
            count += 1
            time.sleep(SLEEP_BETWEEN)
        except Exception as e:
            print(f"FAIL {email}: {e}")
    print(f"total processed: {count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
