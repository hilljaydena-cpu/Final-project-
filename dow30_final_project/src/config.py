"""Load config.yaml, the ticker list, and the optional local .env file."""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_env():
    """Read KEY=VALUE lines from ROOT/.env into os.environ (never overrides real env vars)."""
    f = ROOT / ".env"
    if not f.exists():
        return
    for line in f.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_config(path="config.yaml"):
    load_env()
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    with open(p) as f:
        cfg = yaml.safe_load(f)
    cfg["root"] = str(ROOT)
    return cfg


def load_tickers(cfg):
    with open(ROOT / cfg["tickers_file"]) as f:
        return [line.strip() for line in f if line.strip()]
