from pathlib import Path
from collections import defaultdict
import argparse
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from training.pad_ufes20_dataset import (
    PADUFES20Dataset,
    CLASSES,
)
from training.pad_ufes20_model import (
    build_pad_model,
    set_pad_training_mode,
)


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

DEFAULT_CHECKPOINT = (
    MODEL_DIR / "pad_ufes20_mobilenetv3_small_balanced_best.pth"
)
DEFAULT_HISTORY = (
    RESULTS_DIR / "pad_ufes20_balanced_training_history.csv"
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def lesion_metrics(probabilities, targets):
    """Calculate metrics after averaging photographs per lesion."""

    predictions = probabilities.argmax(axis=1)
    class_count = len(CLASSES)

    confusion = np.zeros(
        (class_count, class_count),
        dtype=np.int64,
    )

    for actual, predicted in zip(targets, predictions):
        confusion[int(actual), int(predicted)] += 1

    recalls = []
    f1_scores = []

    for index in range(class_count):
        true_positive = confusion[index, index]
        false_positive = confusion[:, index].sum() - true_positive
        false_negative = confusion[index, :].sum() - true_positive

        support = confusion[index, :].sum()

        if support > 0:
            recalls.append(true_positive / support)

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive > 0 else 0.0
        )

        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative > 0 else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0.0
        )
        f1_scores.append(f1)

    accuracy = float(np.mean(predictions == targets))
    balanced_accuracy = (
        float(np.mean(recalls)) if recalls else 0.0
    )
    macro_f1 = float(np.mean(f1_scores))

    return {
        "lesion_accuracy": accuracy,
        "lesion_balanced_accuracy": balanced_accuracy,
        "lesion_macro_f1": macro_f1,
        "confusion_matrix": confusion,
        "class_f1": dict(zip(CLASSES, f1_scores)),
    }


def validate(model, loader, criterion, device):
    """Evaluate validation images and aggregate probabilities by lesion."""

    model.eval()

    total_loss = 0.0
    total_images = 0

    lesion_data = defaultdict(
        lambda: {"probability_sum": None, "count": 0, "target": None}
    )

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            targets = batch["target"].to(device)

            logits = model(images)
            loss = criterion(logits, targets)

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_images += batch_size

            probabilities = torch.softmax(logits, dim=1).cpu().numpy()
            target_values = targets.cpu().numpy()

            for probability, target, patient, lesion in zip(
                probabilities,
                target_values,
                batch["patient_id"],
                batch["lesion_id"],
            ):
                key = (str(patient), str(lesion))
                entry = lesion_data[key]

                if entry["target"] is None:
                    entry["target"] = int(target)
                    entry["probability_sum"] = probability.astype(
                        np.float64
                    )
                elif entry["target"] != int(target):
                    raise ValueError(
                        f"Inconsistent labels for lesion {key}."
                    )
                else:
                    entry["probability_sum"] += probability

                entry["count"] += 1

    if total_images == 0 or not lesion_data:
        raise RuntimeError("Validation produced no predictions.")

    lesion_probabilities = []
    lesion_targets = []

    for entry in lesion_data.values():
        mean_probability = (
            entry["probability_sum"] / entry["count"]
        )
        lesion_probabilities.append(mean_probability)
        lesion_targets.append(entry["target"])

    lesion_probabilities = np.asarray(
        lesion_probabilities,
        dtype=np.float64,
    )
    lesion_targets = np.asarray(
        lesion_targets,
        dtype=np.int64,
    )

    lesion_probabilities = np.clip(
        lesion_probabilities,
        1e-12,
        1.0,
    )
    lesion_probabilities /= lesion_probabilities.sum(
        axis=1,
        keepdims=True,
    )

    lesion_ce = float(
        -np.log(
            lesion_probabilities[
                np.arange(len(lesion_targets)),
                lesion_targets,
            ]
        ).mean()
    )

    metrics = lesion_metrics(
        lesion_probabilities,
        lesion_targets,
    )

    return {
        "image_ce": total_loss / total_images,
        "lesion_ce": lesion_ce,
        "lesion_count": len(lesion_targets),
        **metrics,
    }


def train_one_epoch(model, loader, optimizer, criterion, device):
    model = set_pad_training_mode(model)

    total_loss = 0.0
    total_images = 0

    for batch in loader:
        images = batch["image"].to(device)
        targets = batch["target"].to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = criterion(logits, targets)

        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_images += batch_size

    if total_images == 0:
        raise RuntimeError("Training produced no batches.")

    return total_loss / total_images


def main():
    parser = argparse.ArgumentParser(
        description="Train the PAD-UFES-20 six-class image model."
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=DEFAULT_HISTORY,
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("Epochs, batch size and patience must be positive.")

    set_seed(args.seed)
    torch.set_num_threads(3)

    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("PAD-UFES-20 SIX-CLASS TRAINING")
    print("=" * 65)
    print("Device:", device)
    print("Classes:", list(CLASSES))
    print("Epoch limit:", args.epochs)
    print("Batch size:", args.batch_size)
    print("Learning rate:", args.learning_rate)
    print("Seed:", args.seed)

    # The test partition is deliberately not loaded in this script.
    train_dataset = PADUFES20Dataset(
        split="train",
        augment=True,
    )
    validation_dataset = PADUFES20Dataset(
        split="validation",
        augment=False,
    )

    print("\nTRAINING DATA")
    print("Images:", len(train_dataset))
    print("Patients:", train_dataset.patient_count)
    print("Lesions:", train_dataset.lesion_count)
    print("Patient counts:", train_dataset.patient_counts)

    print("\nVALIDATION DATA")
    print("Images:", len(validation_dataset))
    print("Patients:", validation_dataset.patient_count)
    print("Lesions:", validation_dataset.lesion_count)
    print("Patient counts:", validation_dataset.patient_counts)

    # Class-balanced lesion sampler.
    # Each diagnostic class receives equal total sampling probability.
    # Within a class, each patient receives equal total weight.
    # A patient's class-specific weight is divided between their
    # lesions and then between the images of each lesion.

    train_rows = train_dataset.manifest.copy()

    class_patient_counts = (
        train_rows.groupby("diagnostic")["patient_id"]
        .transform("nunique")
    )

    patient_class_lesion_counts = (
        train_rows.groupby(["diagnostic", "patient_id"])["lesion_id"]
        .transform("nunique")
    )

    lesion_image_counts = (
        train_rows.groupby(
            ["diagnostic", "patient_id", "lesion_id"]
        )["img_id"].transform("count")
    )

    weight_values = (
        1.0
        / class_patient_counts
        / patient_class_lesion_counts
        / lesion_image_counts
    )

    sample_weights = torch.as_tensor(
        weight_values.to_numpy(dtype="float64"),
        dtype=torch.double,
    )

    class_weight_totals = (
        train_rows.assign(sampling_weight=weight_values)
        .groupby("diagnostic")["sampling_weight"]
        .sum()
        .reindex(CLASSES)
    )

    if not np.allclose(
        class_weight_totals.to_numpy(),
        np.ones(len(CLASSES)),
        atol=1e-8,
    ):
        raise ValueError(
            "Class sampling weights do not have equal total mass."
        )

    print("\\nCLASS-BALANCED SAMPLING")
    print("Weight total by class:")
    print(class_weight_totals.to_string())
    print("Expected sampling probability per class: 1/6")

    sampler_generator = torch.Generator()
    sampler_generator.manual_seed(args.seed)

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_dataset),
        replacement=True,
        generator=sampler_generator,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=0,
        pin_memory=False,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    print("\nBUILDING PRETRAINED MODEL")
    try:
        model = build_pad_model(
            pretrained=True,
            freeze_features=True,
        )
    except Exception as exc:
        raise RuntimeError(
            "Could not initialise ImageNet-pretrained MobileNetV3-Small. "
            "Check the internet connection or torchvision weight cache. "
            "Do not silently switch to random initialisation."
        ) from exc

    model = model.to(device)

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    criterion = nn.CrossEntropyLoss()

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    args.history.parent.mkdir(parents=True, exist_ok=True)

    best_validation_loss = float("inf")
    epochs_without_improvement = 0
    history = []

    print("\nSTARTING TRAINING")
    print("=" * 65)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
        )

        validation = validate(
            model,
            validation_loader,
            criterion,
            device,
        )

        scheduler.step(validation["lesion_ce"])

        current_lr = optimizer.param_groups[0]["lr"]

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_image_ce": validation["image_ce"],
            "validation_lesion_ce": validation["lesion_ce"],
            "validation_lesions": validation["lesion_count"],
            "validation_lesion_accuracy": validation["lesion_accuracy"],
            "validation_balanced_accuracy": (
                validation["lesion_balanced_accuracy"]
            ),
            "validation_macro_f1": validation["lesion_macro_f1"],
            "learning_rate": current_lr,
        }
        history.append(record)

        print(
            f"\nEpoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f} | "
            f"image CE {validation['image_ce']:.4f} | "
            f"lesion CE {validation['lesion_ce']:.4f}"
        )
        print(
            f"Lesion accuracy {validation['lesion_accuracy']:.4f} | "
            f"balanced accuracy "
            f"{validation['lesion_balanced_accuracy']:.4f} | "
            f"macro F1 {validation['lesion_macro_f1']:.4f}"
        )
        print("Learning rate:", current_lr)

        print("Validation F1 by class:")
        for class_name, score in validation["class_f1"].items():
            print(f"  {class_name}: {score:.4f}")

        improved = (
            validation["lesion_ce"] < best_validation_loss - 1e-4
        )

        if improved:
            best_validation_loss = validation["lesion_ce"]
            epochs_without_improvement = 0

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "architecture": "mobilenet_v3_small",
                "classes": list(CLASSES),
                "epoch": epoch,
                "validation_lesion_ce": best_validation_loss,
                "model_config": {
                    "pretrained": True,
                    "freeze_features": True,
                    "image_size": 224,
                },
                "training_config": {
                    "seed": args.seed,
                    "batch_size": args.batch_size,
                    "learning_rate": args.learning_rate,
                    "weight_decay": args.weight_decay,
                    "sampling": "equal class probability; equal patient weight within class; divided across lesions and images",
                },
            }

            temporary_path = args.checkpoint.with_name(
                args.checkpoint.name + ".tmp"
            )
            torch.save(checkpoint, temporary_path)
            temporary_path.replace(args.checkpoint)

            print("New best checkpoint saved:", args.checkpoint)
        else:
            epochs_without_improvement += 1
            print(
                "No validation improvement:",
                epochs_without_improvement,
                "/",
                args.patience,
            )

        pd.DataFrame(history).to_csv(
            args.history,
            index=False,
        )

        if epochs_without_improvement >= args.patience:
            print("\nEarly stopping triggered.")
            break

    print("\nTRAINING FINISHED")
    print("=" * 65)
    print("Best validation lesion CE:", f"{best_validation_loss:.4f}")
    print("Checkpoint:", args.checkpoint)
    print("History:", args.history)
    print(
        "\nThe held-out test partition has not been evaluated or used "
        "for model selection."
    )


if __name__ == "__main__":
    main()
