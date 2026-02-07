#!/usr/bin/env python3
"""Generate synthetic health insurance claims data."""
import argparse, sys
sys.path.insert(0, ".")
from src.pipeline.synthetic_data import SyntheticDataGenerator

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--num-claims", type=int, default=10000)
    p.add_argument("--output-dir", type=str, default="./data/raw")
    args = p.parse_args()

    gen = SyntheticDataGenerator()
    ds = gen.generate_all(num_claims=args.num_claims, output_dir=args.output_dir)
    print(f"\n✅ Generated: {len(ds['claims']):,} claims, {len(ds['members']):,} members")
