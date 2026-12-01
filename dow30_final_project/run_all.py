"""Single command to run the whole project:   python run_all.py"""
import argparse
from src.config import load_config
from src.pipeline import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--synthetic", action="store_true", help="use fake data (offline testing only)")
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args()
    run(load_config(args.config), synthetic=args.synthetic, skip_ablation=args.skip_ablation)
