import argparse
import random
from pathlib import Path
import pandas as pd

TEMPLATES = {
    "INFO": [
        "User {u} logged in from 10.0.0.{ip}",
        "Health check passed in {ms}ms",
        "Scheduled job completed successfully",
    ],
    "WARN": [
        "Response time elevated: {ms}ms on /classify",
        "Retrying connection to cache node {ip}",
        "Disk usage at 82% on /var/log",
    ],
    "ERROR": [
        "Database timeout after {ms}ms on query",
        "Unhandled exception in worker thread",
        "Failed to write artifact to disk",
    ],
    "SECURITY": [
        "Multiple failed SSH login attempts from 192.168.1.{ip}",
        "Invalid API token presented for /classify",
        "Privilege escalation attempt blocked",
    ],
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    labels = list(TEMPLATES.keys())
    rows = []
    for _ in range(args.rows):
        label = rng.choice(labels)
        msg = rng.choice(TEMPLATES[label]).format(
            u=rng.randint(1, 50),
            ip=rng.randint(2, 250),
            ms=rng.randint(15, 2500),
        )
        rows.append({"message": msg, "label": label})

    out = Path("data/logs.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {len(rows)} rows to {out}")

if __name__ == "__main__":
    main()
