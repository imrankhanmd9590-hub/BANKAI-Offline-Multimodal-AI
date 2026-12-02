from pathlib import Path
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from training.pad_ufes20_dataset import (
    PADUFES20Dataset,
    CLASSES,
)
from training.pad_ufes20_model import build_pad_model


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CHECKPOINT = (
    ROOT / "models" / "pad_ufes20_mobilenetv3_small_best.pth"
)


def calculate_metrics(probabilities, targets):
    predictions = probabilities.argmax(axis=1)
    class_count = len(CLASSES)

    confusion = np.zeros(
        (class_count, class_count),
        dtype=np.int64,
    )

    for actual, predicted in zip(targets, predictions):
        confusion[int(actual), int(predicted)] += 1

    rows = []
    recalls = []
    f1_scores = []

    for index, class_name in enumerate(CLASSES):
        tp = int(confusion[index, index])
        support = int(confusion[index, :].sum())
        predicted_count = int(confusion[:, index].sum())

        fp = predicted_count - tp
        fn = support - tp

        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        if support:
            recalls.append(recall)

        f1_scores.append(f1)

        rows.append({
            "class": class_name,
            "support_lesions": support,
            "predicted_lesions": predicted_count,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

    accuracy = float(np.mean(predictions == targets))

    balanced_accuracy = (
        float(np.mean(recalls)) if recalls else 0.0
    )

    macro_f1 = float(np.mean(f1_scores))

    selected_probabilities = probabilities[
        np.arange(len(targets)),
        targets,
    ]

    lesion_ce = float(
        -np.log(np.clip(selected_probabilities, 1e-12, 1.0)).mean()
    )

    return {
        "confusion_matrix": confusion,
        "per_class": pd.DataFrame(rows),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "lesion_ce": lesion_ce,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a PAD-UFES-20 checkpoint by lesion."
    )
    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation",
        help="Dataset partition to evaluate. Defaults to validation.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}"
        )

    torch.set_num_threads(3)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("PAD-UFES-20 CHECKPOINT EVALUATION")
    print("=" * 65)
    print("Partition:", args.split)
    print("Checkpoint:", args.checkpoint)
    print("Device:", device)

    dataset = PADUFES20Dataset(
        split=args.split,
        augment=False,
    )

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    model = build_pad_model(
        pretrained=False,
        freeze_features=True,
    )

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=True,
    )

    if checkpoint.get("classes") != list(CLASSES):
        raise ValueError(
            "Checkpoint class order does not match dataset class order."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model = model.to(device)
    model.eval()

    lesion_data = defaultdict(
        lambda: {
            "probability_sum": None,
            "image_count": 0,
            "target": None,
            "img_ids": [],
        }
    )

    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)

            logits = model(images)
            probabilities = torch.softmax(
                logits,
                dim=1,
            ).cpu().numpy()

            targets = batch["target"].numpy()

            for probability, target, patient, lesion, img_id in zip(
                probabilities,
                targets,
                batch["patient_id"],
                batch["lesion_id"],
                batch["img_id"],
            ):
                key = (str(patient), str(lesion))
                entry = lesion_data[key]

                if entry["target"] is None:
                    entry["target"] = int(target)
                    entry["probability_sum"] = (
                        probability.astype(np.float64)
                    )
                else:
                    if entry["target"] != int(target):
                        raise ValueError(
                            f"Inconsistent target for lesion {key}."
                        )
                    entry["probability_sum"] += probability

                entry["image_count"] += 1
                entry["img_ids"].append(str(img_id))

    if not lesion_data:
        raise RuntimeError("No lesion predictions were generated.")

    prediction_rows = []

    for (patient, lesion), entry in lesion_data.items():
        mean_probability = (
            entry["probability_sum"] / entry["image_count"]
        )

        mean_probability = np.clip(
            mean_probability,
            1e-12,
            1.0,
        )
        mean_probability /= mean_probability.sum()

        target = entry["target"]
        predicted = int(np.argmax(mean_probability))

        row = {
            "patient_id": patient,
            "lesion_id": lesion,
            "image_count": entry["image_count"],
            "true_label": CLASSES[target],
            "predicted_label": CLASSES[predicted],
            "correct": target == predicted,
            "confidence": float(mean_probability[predicted]),
        }

        for index, class_name in enumerate(CLASSES):
            row[f"prob_{class_name}"] = float(
                mean_probability[index]
            )

        prediction_rows.append(row)

    predictions_df = pd.DataFrame(prediction_rows)

    targets = np.array([
        CLASSES.index(label)
        for label in predictions_df["true_label"]
    ])

    probabilities = predictions_df[
        [f"prob_{class_name}" for class_name in CLASSES]
    ].to_numpy(dtype=np.float64)

    metrics = calculate_metrics(
        probabilities,
        targets,
    )

    print("\nPARTITION SUMMARY")
    print("-" * 65)
    print("Images:", len(dataset))
    print("Patients:", dataset.patient_count)
    print("Lesions evaluated:", len(predictions_df))
    print("Checkpoint epoch:", checkpoint.get("epoch"))

    print("\nOVERALL LESION-LEVEL METRICS")
    print("-" * 65)
    print(f"Lesion cross-entropy: {metrics['lesion_ce']:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(
        "Balanced accuracy: "
        f"{metrics['balanced_accuracy']:.4f}"
    )
    print(f"Macro F1: {metrics['macro_f1']:.4f}")

    print("\nPER-CLASS METRICS")
    print("-" * 65)
    print(metrics["per_class"].to_string(index=False))

    print("\nCONFUSION MATRIX")
    print("Rows = actual class; columns = predicted class")
    print("-" * 65)

    confusion_df = pd.DataFrame(
        metrics["confusion_matrix"],
        index=CLASSES,
        columns=CLASSES,
    )
    print(confusion_df.to_string())

    output_path = args.output

    if output_path is None:
        output_path = (
            ROOT / "results"
            / f"pad_ufes20_{args.split}_predictions.csv"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing predictions: {output_path}"
        )

    predictions_df.to_csv(
        output_path,
        index=False,
    )

    print("\nPredictions saved:", output_path)
    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
