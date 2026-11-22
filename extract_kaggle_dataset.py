"""
extract_kaggle_dataset.py - 2-Hand MediaPipe Extractor for ISL-CSLRT Dataset

Extracts up to 2 hands (126 features) from Kaggle Frames_Word_Level images.
Partitions extracted vectors into per-signer CSV files in data/ for LOPO validation.
"""

import os
import re
import argparse
import glob
import cv2
import pandas as pd

from common import make_hands, extract, TOTAL_FEATURE_DIM

FEATURE_COLS = [f"f{i}" for i in range(TOTAL_FEATURE_DIM)]
ALL_COLS = ["label"] + FEATURE_COLS

DEFAULT_KAGGLE_PATH = r"C:\Users\srikar kulkarni\Downloads\archive1\ISL_CSLRT_Corpus\ISL_CSLRT_Corpus\Frames_Word_Level"


def clean_label(folder_name: str) -> str:
    """Standardizes folder names to clean lowercase snake_case labels."""
    folder = folder_name.strip().upper()
    mapping = {
        "I_ME_MINE_MY": "i_me",
        "YOU": "you",
        "WHAT": "what",
        "HELP": "help",
        "FOOD": "food",
        "WATER": "water",
        "THANK": "thank_you",
        "NICE": "nice",
        "NOT": "not",
        "HOW": "how",
        "HURT": "hurt",
        "CRYING": "crying",
        "GOOD": "good",
        "BAD": "bad",
        "PLEASE": "please",
        "WELCOME": "welcome",
        "AGREE": "agree",
        "COLLEGE_SCHOOL": "school",
        "DO": "do",
        "THAT": "that",
        "ANGRY": "angry",
        "OLD_AGE": "old_age",
        "REALLY": "really",
        "SOME ONE": "someone",
        "GO": "go",
        "TELL": "tell",
        "TAKE CARE": "take_care",
        "TODAY": "today",
        "WHERE": "where",
        "ROOM": "room"
    }
    if folder in mapping:
        return mapping[folder]
    return folder.lower().replace(" ", "_")


def parse_signer_id(filename: str) -> str:
    """Extracts signer index from filename patterns like 'WORD (1).jpg' or 'word 01.jpg'."""
    match = re.search(r"\((\d+)\)", filename)
    if match:
        return match.group(1)
    match_num = re.search(r"(\d+)\.jpg$", filename, re.IGNORECASE)
    if match_num:
        return str(int(match_num.group(1)))
    return "1"


def main():
    parser = argparse.ArgumentParser(description="Extract 2-hand MediaPipe landmarks from ISL-CSLRT Kaggle dataset.")
    parser.add_argument("--input-dir", default=DEFAULT_KAGGLE_PATH, help="Path to Frames_Word_Level directory")
    parser.add_argument("--out-dir", default="data", help="Output directory for generated CSVs")
    parser.add_argument("--min-samples", type=int, default=7, help="Minimum total image count to include a word category")
    args = parser.parse_args()

    if not os.path.exists(args.input_dir):
        raise FileNotFoundError(f"Kaggle directory not found at: '{args.input_dir}'")

    os.makedirs(args.out_dir, exist_ok=True)
    # Clear out older 63-feature CSVs
    for old_f in glob.glob(os.path.join(args.out_dir, "kaggle_signer_*.csv")):
        try:
            os.remove(old_f)
        except Exception:
            pass

    # Use max_num_hands=2 with robust confidence
    hands = make_hands(max_num_hands=2, min_detection_confidence=0.45, min_tracking_confidence=0.45)

    subdirs = [d for d in os.listdir(args.input_dir) if os.path.isdir(os.path.join(args.input_dir, d))]
    print(f"Found {len(subdirs)} word categories in {args.input_dir}")

    eligible_dirs = []
    for d in subdirs:
        img_files = glob.glob(os.path.join(args.input_dir, d, "*.jpg"))
        count = len(img_files)
        clean = clean_label(d)
        if count >= args.min_samples:
            eligible_dirs.append((d, clean, img_files))

    print(f"\nSelected {len(eligible_dirs)} categories with >= {args.min_samples} raw samples:")
    for d, clean, img_files in eligible_dirs:
        print(f"  - '{d}' -> label '{clean}' ({len(img_files)} images)")

    signer_data = {}
    stats = {"processed": 0, "detected": 0, "two_hands": 0, "missed": 0}

    print("\nStarting 2-hand MediaPipe feature extraction (126 dimensions)...")
    for folder_name, label, img_files in eligible_dirs:
        for img_path in img_files:
            stats["processed"] += 1
            frame = cv2.imread(img_path)
            if frame is None:
                stats["missed"] += 1
                continue

            features, multi_lm = extract(hands, frame)
            if features is None:
                stats["missed"] += 1
                continue

            stats["detected"] += 1
            if len(multi_lm) == 2:
                stats["two_hands"] += 1

            signer_id = parse_signer_id(os.path.basename(img_path))
            if signer_id not in signer_data:
                signer_data[signer_id] = []

            row = {"label": label}
            for i, val in enumerate(features):
                row[f"f{i}"] = float(val)
            signer_data[signer_id].append(row)

    print("\n--- Extraction Summary ---")
    print(f"Total Frames Processed : {stats['processed']}")
    print(f"Hands Detected         : {stats['detected']} ({stats['detected'] / max(1, stats['processed']) * 100:.1f}%)")
    print(f"Both Hands Detected    : {stats['two_hands']} ({stats['two_hands'] / max(1, stats['processed']) * 100:.1f}%)")
    print(f"Missed Frames          : {stats['missed']}")

    print(f"\nWriting per-signer CSV files into '{args.out_dir}':")
    for signer_id, rows in signer_data.items():
        csv_file = os.path.join(args.out_dir, f"kaggle_signer_{signer_id}.csv")
        df = pd.DataFrame(rows, columns=ALL_COLS)
        df.to_csv(csv_file, index=False)

    print(f"Saved {len(signer_data)} signer datasets with 126-dimensional features.")


if __name__ == "__main__":
    main()
