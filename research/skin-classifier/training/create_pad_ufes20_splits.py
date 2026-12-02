from pathlib import Path
import argparse
import random

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets/PAD-UFES-20"
IMAGE_DIR = DATA_DIR / "images"
METADATA_PATH = DATA_DIR / "metadata.csv"

FRACTIONS = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15,
}

SEED = 42


def create_patient_splits(metadata):
    rng = random.Random(SEED)

    labels = sorted(metadata["diagnostic"].unique())

    patient_labels = (
        metadata.groupby("patient_id")["diagnostic"]
        .apply(lambda x: set(x))
        .to_dict()
    )

    patients = sorted(patient_labels)
    n = len(patients)

    y = np.array([
        [int(label in patient_labels[p]) for label in labels]
        for p in patients
    ])

    fractions = np.array(list(FRACTIONS.values()))
    raw_sizes = fractions * n
    sizes = np.floor(raw_sizes).astype(int)

    remainder = n - sizes.sum()
    fractional = raw_sizes - sizes

    for index in np.argsort(-fractional)[:remainder]:
        sizes[index] += 1

    split_names = list(FRACTIONS)
    class_totals = y.sum(axis=0)
    desired = fractions[:, None] * class_totals

    assigned_classes = np.zeros_like(desired)
    assigned_sizes = np.zeros(3, dtype=int)

    remaining = set(range(n))
    assignments = {}

    while remaining:
        remaining_indices = list(remaining)
        remaining_counts = y[remaining_indices].sum(axis=0)

        active = np.where(remaining_counts > 0)[0]
        rarest = remaining_counts[active].min()

        rare_labels = [
            int(j) for j in active
            if remaining_counts[j] == rarest
        ]

        selected_label = rng.choice(rare_labels)

        candidates = [
            i for i in remaining
            if y[i, selected_label] == 1
        ]

        def rarity_score(i):
            present = np.where(y[i] == 1)[0]
            return sum(
                1.0 / max(class_totals[j], 1)
                for j in present
            )

        rng.shuffle(candidates)
        candidates.sort(key=rarity_score, reverse=True)

        patient_index = candidates[0]
        patient_id = patients[patient_index]
        present = np.where(y[patient_index] == 1)[0]

        available = [
            s for s in range(3)
            if assigned_sizes[s] < sizes[s]
        ]

        scores = {}

        for s in available:
            class_deficit = sum(
                max(0.0, desired[s, j] - assigned_classes[s, j])
                / max(desired[s, j], 1.0)
                for j in present
            )

            size_deficit = (
                sizes[s] - assigned_sizes[s]
            ) / max(sizes[s], 1)

            scores[s] = class_deficit + 0.25 * size_deficit

        best = max(scores.values())

        best_splits = [
            s for s, score in scores.items()
            if abs(score - best) < 1e-12
        ]

        chosen = rng.choice(best_splits)

        assignments[patient_id] = split_names[chosen]
        assigned_sizes[chosen] += 1
        assigned_classes[chosen] += y[patient_index]

        remaining.remove(patient_index)

    return assignments, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save verified patient splits and image manifest.",
    )
    args = parser.parse_args()

    if not METADATA_PATH.exists():
        raise FileNotFoundError(METADATA_PATH)

    metadata = pd.read_csv(
        METADATA_PATH,
        dtype={
            "patient_id": str,
            "lesion_id": str,
            "img_id": str,
        },
    )

    required = {
        "patient_id", "lesion_id", "img_id",
        "diagnostic", "biopsed",
    }

    missing_columns = required - set(metadata.columns)
    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    if metadata[list(required)].isna().any().any():
        raise ValueError("Required metadata contains missing values.")

    if metadata["img_id"].duplicated().any():
        raise ValueError("Duplicate image IDs found.")

    assignments, labels = create_patient_splits(metadata)

    manifest = metadata.copy()
    manifest["split"] = manifest["patient_id"].map(assignments)
    manifest["image_path"] = (
        "images/" + manifest["img_id"].astype(str)
    )

    if manifest["split"].isna().any():
        raise ValueError("Some patients were not assigned a split.")

    # Every image must exist.
    missing_images = [
        p for p in manifest["image_path"]
        if not (DATA_DIR / p).is_file()
    ]

    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} images are missing."
        )

    # Patient leakage check.
    patient_splits = manifest.groupby("patient_id")[
        "split"
    ].nunique()

    if (patient_splits > 1).any():
        raise ValueError("Patient leakage detected.")

    # Patient-lesion combinations must not cross splits.
    lesion_splits = manifest.groupby(
        ["patient_id", "lesion_id"]
    )["split"].nunique()

    if (lesion_splits > 1).any():
        raise ValueError("Lesion leakage detected.")

    print("\nPAD-UFES-20 PATIENT-LEVEL SPLIT AUDIT")
    print("=" * 65)

    for split in FRACTIONS:
        subset = manifest[manifest["split"] == split]

        patients = subset["patient_id"].nunique()
        lesions = subset.drop_duplicates(
            ["patient_id", "lesion_id"]
        ).shape[0]

        print(f"\n{split.upper()}")
        print("Patients:", patients)
        print("Lesions:", lesions)
        print("Images:", len(subset))

        print("Patients per diagnostic:")
        for label in labels:
            count = subset.loc[
                subset["diagnostic"] == label,
                "patient_id",
            ].nunique()
            print(f"  {label}: {count}")

            if count == 0:
                print(f"  WARNING: {label} absent from {split}")

    print("\nVALIDATION CHECKS")
    print("Patient leakage: none")
    print("Patient-lesion leakage: none")
    print("Duplicate image IDs: none")
    print("Missing images: none")

    print("\nSplit seed:", SEED)
    print("Requested proportions:", FRACTIONS)

    if not args.save:
        print("\nDRY RUN COMPLETE — NOTHING SAVED.")
        print("Review the split distribution before saving.")
        return

    patient_path = DATA_DIR / "patient_splits.csv"
    manifest_path = DATA_DIR / "image_manifest.csv"

    if patient_path.exists() or manifest_path.exists():
        raise FileExistsError(
            "Output files already exist. Refusing to overwrite."
        )

    patient_frame = pd.DataFrame(
        list(assignments.items()),
        columns=["patient_id", "split"],
    )

    patient_frame.to_csv(patient_path, index=False)
    manifest.to_csv(manifest_path, index=False)

    print("\nSPLITS SAVED")
    print("Patient splits:", patient_path)
    print("Image manifest:", manifest_path)


if __name__ == "__main__":
    main()
