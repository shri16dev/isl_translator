"""
train_model.py - Enhanced 2-Hand Model Training & Evaluation Pipeline

Supports 126-dimensional features (up to 2 hands: left + right).
Applies jitter augmentation, trains & compares Random Forest, Extra Trees, and MLP,
performs LOPO cross-validation, and exports the top-performing model artifact.
"""

import os
import glob
import argparse
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

from common import TOTAL_FEATURE_DIM

FEATURE_COLS = [f"f{i}" for i in range(TOTAL_FEATURE_DIM)]


def parse_args():
    parser = argparse.ArgumentParser(description="Train 2-hand ISL landmark classifier.")
    parser.add_argument("--data-dir", default="data", help="Directory containing per-person landmark CSV files")
    parser.add_argument("--out", default="model/isl_model.pkl", help="Output path for serialized model artifact")
    parser.add_argument("--min-samples", type=int, default=7, help="Minimum sample count per class to include (default: 7)")
    parser.add_argument("--exclude", nargs="*", default=["what", "you"], help="Signs to temporarily exclude from training (default: what, you)")
    parser.add_argument("--no-augment", action="store_true", help="Disable Gaussian noise augmentation on training data")
    return parser.parse_args()


def load_dataset(data_dir: str):
    """Loads all CSV files in data_dir, mapping filename to person identifier."""
    csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in '{data_dir}'.")

    all_frames = []
    for f in csv_files:
        person_name = os.path.splitext(os.path.basename(f))[0]
        try:
            df = pd.read_csv(f)
            if "label" not in df.columns or not all(c in df.columns for c in FEATURE_COLS):
                continue
            df["person"] = person_name
            all_frames.append(df)
        except Exception as e:
            print(f"Error reading {f}: {e}")

    if not all_frames:
        raise ValueError("No valid sample data with 126 features could be loaded.")

    data = pd.concat(all_frames, ignore_index=True)
    return data


def augment(X: np.ndarray, y: np.ndarray, n_copies: int = 3, sigma: float = 0.012) -> tuple[np.ndarray, np.ndarray]:
    """
    Applies jitter augmentation to non-zero landmarks only, preserving zero-padded hands.
    """
    augmented_X = [X]
    augmented_y = [y]

    for _ in range(n_copies):
        noise = np.random.normal(0, sigma, size=X.shape).astype(np.float32)
        # Mask noise so absent hands remain zero
        mask = (X != 0.0).astype(np.float32)
        noisy_X = X + (noise * mask)
        augmented_X.append(noisy_X)
        augmented_y.append(y)

    return np.vstack(augmented_X), np.concatenate(augmented_y)


def save_confusion(y_true, y_pred, classes, out_path):
    """Generates and saves a readable confusion matrix PNG."""
    try:
        cm = confusion_matrix(y_true, y_pred, labels=classes)
        fig_dim = max(10, int(len(classes) * 0.55))
        fig, ax = plt.subplots(figsize=(fig_dim, fig_dim))
        cax = ax.matshow(cm, cmap=plt.cm.Blues)
        fig.colorbar(cax, fraction=0.046, pad=0.04)

        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=60, ha="left", fontsize=9)
        ax.set_yticklabels(classes, fontsize=9)
        ax.set_xlabel("Predicted Label", fontweight="bold", labelpad=10)
        ax.set_ylabel("True Label", fontweight="bold", labelpad=10)
        ax.set_title(f"ISL 2-Hand Confusion Matrix ({len(classes)} Classes)", pad=25, fontweight="bold", fontsize=12)

        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)

        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close()
        print(f"Saved confusion matrix plot: {out_path}")
    except Exception as e:
        print(f"Warning: could not save confusion matrix image: {e}")


def run_leave_one_person_out(data: pd.DataFrame, classes: list, use_augment: bool) -> tuple[dict, float]:
    """Evaluates cross-person generalizability across distinct signers."""
    unique_persons = data["person"].unique()
    scores = {}

    for person in unique_persons:
        train_df = data[data["person"] != person]
        test_df = data[data["person"] == person]

        if len(test_df) == 0 or len(train_df) == 0:
            continue

        X_train = train_df[FEATURE_COLS].to_numpy(dtype=np.float32)
        y_train = train_df["label"].to_numpy()
        X_test = test_df[FEATURE_COLS].to_numpy(dtype=np.float32)
        y_test = test_df["label"].to_numpy()

        if use_augment:
            X_train, y_train = augment(X_train, y_train, n_copies=2, sigma=0.01)

        clf = RandomForestClassifier(n_estimators=350, max_depth=25, random_state=42, n_jobs=-1)
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        acc = accuracy_score(y_test, preds)
        scores[person] = acc

    mean_acc = float(np.mean(list(scores.values()))) if scores else 0.0
    return scores, mean_acc


def main():
    args = parse_args()
    data = load_dataset(args.data_dir)

    print("\n--- Dataset Summary (2-Hand Landmark Engine) ---")
    print(f"Total raw samples: {len(data)}")
    print(f"Feature dimensions: {TOTAL_FEATURE_DIM} (2 hands x 63)")
    print(f"Signers ({len(data['person'].unique())}): {len(data['person'].unique())} individual partitions")

    if args.exclude:
        excluded_found = [s for s in args.exclude if s in data["label"].values]
        if excluded_found:
            print(f"\nExcluding signs as requested: {excluded_found}")
            data = data[~data["label"].isin(excluded_found)].copy()

    label_counts = data["label"].value_counts()
    print("\nSamples per sign:")
    for lbl, count in label_counts.items():
        print(f"  - {lbl:15s}: {count}")

    valid_classes = label_counts[label_counts >= args.min_samples].index.tolist()
    dropped_classes = label_counts[label_counts < args.min_samples].to_dict()

    if dropped_classes:
        print(f"\nExcluding classes with < {args.min_samples} samples: {list(dropped_classes.keys())}")

    if len(valid_classes) < 2:
        raise ValueError(f"Fewer than 2 classes have >= {args.min_samples} samples.")

    data = data[data["label"].isin(valid_classes)].copy()
    classes = sorted(valid_classes)
    print(f"\nProceeding with {len(data)} samples across {len(classes)} classes:")
    print(", ".join(classes))

    X_all = data[FEATURE_COLS].to_numpy(dtype=np.float32)
    y_all = data["label"].to_numpy()

    # Stratified 80/20 train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.20, random_state=42, stratify=y_all
    )

    if not args.no_augment:
        print("\nApplying Gaussian jitter data augmentation (sigma=0.012, 3 copies)...")
        X_train_aug, y_train_aug = augment(X_train, y_train, n_copies=3, sigma=0.012)
    else:
        print("\nAugmentation disabled by flag.")
        X_train_aug, y_train_aug = X_train, y_train

    # 1. Random Forest Classifier
    rf = RandomForestClassifier(n_estimators=350, max_depth=25, min_samples_split=2, random_state=42, n_jobs=-1)
    rf.fit(X_train_aug, y_train_aug)
    rf_preds = rf.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_preds)

    # 2. Extra Trees Classifier
    et = ExtraTreesClassifier(n_estimators=350, max_depth=25, random_state=42, n_jobs=-1)
    et.fit(X_train_aug, y_train_aug)
    et_preds = et.predict(X_test)
    et_acc = accuracy_score(y_test, et_preds)

    # 3. Multi-Layer Perceptron (MLP) Classifier
    mlp = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=700, random_state=42))
    ])
    mlp.fit(X_train_aug, y_train_aug)
    mlp_preds = mlp.predict(X_test)
    mlp_acc = accuracy_score(y_test, mlp_preds)

    print("\n--- Model Benchmark on 20% Held-out Split ---")
    print(f"  Random Forest Accuracy : {rf_acc * 100:.2f}%")
    print(f"  Extra Trees Accuracy   : {et_acc * 100:.2f}%")
    print(f"  MLP Classifier Accuracy: {mlp_acc * 100:.2f}%")

    # Pick the best classifier
    models = [
        ("RandomForest", rf, rf_acc, rf_preds, lambda: RandomForestClassifier(n_estimators=350, max_depth=25, random_state=42, n_jobs=-1)),
        ("ExtraTrees", et, et_acc, et_preds, lambda: ExtraTreesClassifier(n_estimators=350, max_depth=25, random_state=42, n_jobs=-1)),
        ("MLP", mlp, mlp_acc, mlp_preds, lambda: Pipeline([("scaler", StandardScaler()), ("mlp", MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=700, random_state=42))]))
    ]
    models.sort(key=lambda m: m[2], reverse=True)
    best_name, best_fitted, best_acc, best_preds, best_constructor = models[0]

    print(f"\nWinning architecture: {best_name} ({best_acc * 100:.2f}%)")
    rep = classification_report(y_test, best_preds, labels=classes, target_names=classes, zero_division=0)
    print("\nClassification Report:\n" + rep)

    # LOPO Evaluation
    lopo_scores = {}
    lopo_mean = None
    if len(data["person"].unique()) >= 2:
        print("Running Leave-One-Person-Out (LOPO) cross-validation across signers...")
        lopo_scores, lopo_mean = run_leave_one_person_out(data, classes, not args.no_augment)
        print(f"LOPO Mean Accuracy across signers: {lopo_mean * 100:.2f}%")

    # Refit winning architecture on 100% of data
    print(f"\nRefitting {best_name} on complete dataset...")
    if not args.no_augment:
        X_all_aug, y_all_aug = augment(X_all, y_all, n_copies=3, sigma=0.012)
    else:
        X_all_aug, y_all_aug = X_all, y_all

    final_model = best_constructor()
    final_model.fit(X_all_aug, y_all_aug)

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    artifact = {
        "model": final_model,
        "classes": classes,
        "model_name": best_name,
        "n_features": TOTAL_FEATURE_DIM,
        "num_hands": 2
    }
    joblib.dump(artifact, args.out)
    print(f"\nSaved 2-hand model artifact: {args.out}")

    # Save evaluation report text
    report_file = os.path.join(out_dir if out_dir else ".", "report.txt")
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("=== ISL 2-Hand Recognition Model Evaluation Report ===\n\n")
        f.write(f"Total samples: {len(data)}\n")
        f.write(f"Features: {TOTAL_FEATURE_DIM} (2-Hand: Left + Right)\n")
        f.write(f"Classes ({len(classes)}): {', '.join(classes)}\n\n")
        f.write(f"Random Forest Held-out Accuracy : {rf_acc * 100:.2f}%\n")
        f.write(f"Extra Trees Held-out Accuracy   : {et_acc * 100:.2f}%\n")
        f.write(f"MLP Classifier Held-out Accuracy: {mlp_acc * 100:.2f}%\n")
        f.write(f"Selected Model: {best_name} ({best_acc * 100:.2f}%)\n\n")
        f.write("Classification Report (Held-out 20%):\n")
        f.write(rep + "\n")
        if lopo_mean is not None:
            f.write(f"\nLeave-One-Person-Out (LOPO) Mean Accuracy: {lopo_mean * 100:.2f}%\n")

    print(f"Saved evaluation report: {report_file}")

    # Save confusion matrix plot
    cm_file = os.path.join(out_dir if out_dir else ".", "confusion_matrix.png")
    save_confusion(y_test, best_preds, classes, cm_file)


if __name__ == "__main__":
    main()
