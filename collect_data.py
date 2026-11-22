"""
collect_data.py - Interactive 2-Hand ISL Data Collection Tool

Captures labeled hand landmarks (up to 2 hands: 126 floats) from webcam into data/<name>.csv.
Stores ONLY normalized landmark floats per sample (no video/images stored).
"""

import os
import time
import argparse
import cv2
import pandas as pd
import numpy as np

from common import SIGNS, open_camera, make_hands, extract, draw_hand, pretty, TOTAL_FEATURE_DIM

FEATURE_COLS = [f"f{i}" for i in range(TOTAL_FEATURE_DIM)]
ALL_COLS = ["label"] + FEATURE_COLS


def parse_args():
    parser = argparse.ArgumentParser(description="Collect 2-hand landmark samples for ISL training.")
    parser.add_argument("--name", required=True, help="Name of the person signing (used for data/<name>.csv)")
    parser.add_argument("--samples", type=int, default=80, help="Target samples per sign (default: 80)")
    parser.add_argument("--every", type=int, default=3, help="Capture one sample every N frames during recording (default: 3)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--data-dir", default="data", help="Output directory for CSV files (default: data)")
    return parser.parse_args()


def load_existing_data(csv_path: str):
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
            if list(df.columns) == ALL_COLS:
                samples = df.to_dict("records")
                counts = df["label"].value_counts().to_dict()
                print(f"Resuming {csv_path}: loaded {len(samples)} existing samples.")
                return samples, counts
        except Exception as e:
            print(f"Warning: could not read existing {csv_path}: {e}")
    return [], {}


def save_data(csv_path: str, samples: list):
    if not samples:
        return
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df = pd.DataFrame(samples, columns=ALL_COLS)
    df.to_csv(csv_path, index=False)
    print(f"Saved {len(samples)} total samples to {csv_path}")


def main():
    args = parse_args()
    os.makedirs(args.data_dir, exist_ok=True)
    csv_path = os.path.join(args.data_dir, f"{args.name}.csv")

    samples, counts = load_existing_data(csv_path)

    cap = open_camera(args.camera, width=800, height=600)
    # Support 2 hands
    hands = make_hands(max_num_hands=2)

    sign_idx = 0
    capturing = False
    countdown_start = None
    frame_counter = 0

    print("\n--- 2-Hand Collector Controls ---")
    print("  C          : Start/Stop capture (3-second countdown)")
    print("  N / P      : Next / Previous sign")
    print("  R          : Clear current sign samples")
    print("  Q / Esc    : Save & Quit\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            features, multi_lm = extract(hands, frame)
            num_hands = len(multi_lm) if multi_lm else 0
            if multi_lm is not None:
                draw_hand(frame, multi_lm)

            current_sign = SIGNS[sign_idx]
            current_count = sum(1 for s in samples if s["label"] == current_sign)

            # State handling
            status_text = "IDLE (Press 'C' to start)"
            status_color = (180, 190, 205)

            if countdown_start is not None:
                elapsed = time.time() - countdown_start
                remaining = 3.0 - elapsed
                if remaining > 0:
                    status_text = f"READY: {remaining:.1f}s"
                    status_color = (0, 220, 255)
                else:
                    countdown_start = None
                    capturing = True
            elif capturing:
                status_text = "RECORDING..."
                status_color = (0, 255, 140)
                frame_counter += 1

                if features is not None and (frame_counter % args.every == 0):
                    row = {"label": current_sign}
                    for i, val in enumerate(features):
                        row[f"f{i}"] = float(val)
                    samples.append(row)
                    current_count += 1

                if current_count >= args.samples:
                    capturing = False
                    save_data(csv_path, samples)
                    if sign_idx + 1 < len(SIGNS):
                        sign_idx += 1
                        print(f"Completed '{current_sign}'. Advancing to '{SIGNS[sign_idx]}'")
                    else:
                        print("All signs completed! Press Q to finish.")

            # Top overlay banner
            cv2.rectangle(frame, (12, 12), (w - 12, 85), (20, 24, 32), -1)
            cv2.rectangle(frame, (12, 12), (w - 12, 85), (55, 65, 85), 1)

            cv2.putText(
                frame,
                f"SIGN [{sign_idx + 1}/{len(SIGNS)}]: {pretty(current_sign).upper()}",
                (26, 42),
                cv2.FONT_HERSHEY_DUPLEX,
                0.78,
                (0, 230, 255),
                1
            )

            # Hands status
            hand_badge = f"{num_hands} HAND{'S' if num_hands != 1 else ''}"
            cv2.putText(frame, hand_badge, (w - 240, 42), cv2.FONT_HERSHEY_DUPLEX, 0.55, (0, 255, 140) if num_hands > 0 else (120, 130, 145), 1)

            # Progress bar
            prog_ratio = min(1.0, current_count / float(args.samples))
            bar_w = int(w * 0.42)
            cv2.rectangle(frame, (26, 56), (26 + bar_w, 72), (45, 50, 65), -1)
            cv2.rectangle(frame, (26, 56), (26 + int(bar_w * prog_ratio), 72), (0, 220, 120), -1)
            cv2.putText(
                frame,
                f"{current_count}/{args.samples} samples",
                (36 + bar_w, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (210, 220, 235),
                1
            )

            # Status banner
            cv2.putText(frame, status_text, (w - 240, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.58, status_color, 2)

            # Bottom help banner
            cv2.rectangle(frame, (12, h - 42), (w - 12, h - 12), (20, 24, 32), -1)
            cv2.rectangle(frame, (12, h - 42), (w - 12, h - 12), (55, 65, 85), 1)
            cv2.putText(
                frame,
                "C: Start/Stop | N/P: Next/Prev | R: Reset Sign | Q: Save & Quit",
                (24, h - 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (170, 185, 205),
                1
            )

            cv2.imshow("Collect 2-Hand ISL Data", frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), 27):
                break
            elif key == ord('c'):
                if capturing or countdown_start is not None:
                    capturing = False
                    countdown_start = None
                    save_data(csv_path, samples)
                else:
                    countdown_start = time.time()
                    frame_counter = 0
            elif key == ord('n'):
                if sign_idx + 1 < len(SIGNS):
                    sign_idx += 1
                    capturing = False
                    countdown_start = None
            elif key == ord('p'):
                if sign_idx > 0:
                    sign_idx -= 1
                    capturing = False
                    countdown_start = None
            elif key == ord('r'):
                samples = [s for s in samples if s["label"] != current_sign]
                save_data(csv_path, samples)
                print(f"Cleared samples for '{current_sign}'")

    finally:
        save_data(csv_path, samples)
        cap.release()
        cv2.destroyAllWindows()
        print("Collector session closed.")


if __name__ == "__main__":
    main()
