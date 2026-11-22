"""
make_dummy_data.py - Synthetic Benchmark Dataset Generator

Generates fake landmark dataset in dummy_data/ (dummy_a.csv and dummy_b.csv)
for automated pipeline testing and CI without requiring physical camera capture.
"""

import os
import argparse
import numpy as np
import pandas as pd

from common import SIGNS

FEATURE_COLS = [f"f{i}" for i in range(63)]
ALL_COLS = ["label"] + FEATURE_COLS


def generate_person_samples(signs: list, n_samples: int = 80, person_bias: float = 0.05, seed: int = 42) -> pd.DataFrame:
    """Generates synthetic 63-feature normalized landmark clusters per sign class."""
    rng = np.random.RandomState(seed)
    rows = []

    for i, sign in enumerate(signs):
        # Base cluster center unique to this sign class
        base_center = rng.uniform(-0.5, 0.5, size=63)
        # Person-specific anatomical variation
        person_center = base_center + rng.normal(0, person_bias, size=63)

        for _ in range(n_samples):
            # Intra-sample jitter
            sample = person_center + rng.normal(0, 0.03, size=63)
            # Normalize to roughly unit scale matching real extractor behavior
            norm_factor = np.max(np.abs(sample))
            if norm_factor > 0:
                sample = sample / norm_factor

            row = {"label": sign}
            for idx, val in enumerate(sample):
                row[f"f{idx}"] = float(val)
            rows.append(row)

    return pd.DataFrame(rows, columns=ALL_COLS)


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic ISL dummy data.")
    parser.add_argument("--out-dir", default="dummy_data", help="Target directory for synthetic CSVs")
    parser.add_argument("--samples", type=int, default=80, help="Samples per sign per person")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    df_a = generate_person_samples(SIGNS, n_samples=args.samples, person_bias=0.03, seed=101)
    df_b = generate_person_samples(SIGNS, n_samples=args.samples, person_bias=0.05, seed=202)

    path_a = os.path.join(args.out_dir, "dummy_a.csv")
    path_b = os.path.join(args.out_dir, "dummy_b.csv")

    df_a.to_csv(path_a, index=False)
    df_b.to_csv(path_b, index=False)

    print(f"Generated synthetic dataset in '{args.out_dir}':")
    print(f"  - {path_a} ({len(df_a)} rows, {len(SIGNS)} signs)")
    print(f"  - {path_b} ({len(df_b)} rows, {len(SIGNS)} signs)")
    print("WARNING: This dataset is purely synthetic for pipeline verification; never cite dummy metrics in project reports.")


if __name__ == "__main__":
    main()
