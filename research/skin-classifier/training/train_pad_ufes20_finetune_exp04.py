from pathlib import Path
import argparse
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, WeightedRandomSampler

from training.pad_ufes20_dataset import CLASSES
from training.pad_ufes20_dataset_exp04 import PADUFES20DatasetExp04
from training.pad_ufes20_model import build_pad_model
from training.train_pad_ufes20_balanced import validate


ROOT = Path(__file__).resolve().parents[1]

SOURCE_CHECKPOINT = (
    ROOT / "models/pad_ufes20_mobilenetv3_small_balanced_best.pth"
)

OUTPUT_CHECKPOINT = (
    ROOT / "models/pad_ufes20_finetune_exp04_best.pth"
)

OUTPUT_HISTORY = (
    ROOT / "results/pad_ufes20_finetune_exp04_history.csv"
)


def configure_training_mode(model):
    model.train()

    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("Epochs, batch size and patience must be positive.")

    if not SOURCE_CHECKPOINT.is_file():
        raise SystemExit("STOP: Source checkpoint missing.")

    # Never overwrite an existing experiment artifact.
    if OUTPUT_CHECKPOINT.exists() or OUTPUT_HISTORY.exists():
        raise SystemExit(
            "STOP: Experiment output already exists. "
            "No existing artifact will be overwritten."
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)

    device = torch.device("cpu")

    checkpoint = torch.load(
        SOURCE_CHECKPOINT,
        map_location=device,
        weights_only=True,
    )

    if checkpoint.get("classes") != list(CLASSES):
        raise SystemExit("STOP: Class ordering mismatch.")

    model = build_pad_model(
        pretrained=False,
        freeze_features=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    for parameter in model.features.parameters():
        parameter.requires_grad = False

    for block in list(model.features)[12:]:
        for parameter in block.parameters():
            parameter.requires_grad = True

    for parameter in model.classifier.parameters():
        parameter.requires_grad = True

    backbone_parameters = [
        parameter
        for parameter in model.features.parameters()
        if parameter.requires_grad
    ]

    classifier_parameters = list(model.classifier.parameters())

    optimizer = torch.optim.AdamW(
        [
            {
                "params": backbone_parameters,
                "lr": 5e-6,
            },
            {
                "params": classifier_parameters,
                "lr": 5e-5,
            },
        ],
        weight_decay=1e-4,
    )

    criterion = nn.CrossEntropyLoss()

    train_dataset = PADUFES20DatasetExp04(
        split="train",
        augment=True,
    )

    validation_dataset = PADUFES20DatasetExp04(
        split="validation",
        augment=False,
    )

    rows = train_dataset.manifest

    class_patients = (
        rows.groupby("diagnostic")["patient_id"]
        .transform("nunique")
    )

    patient_lesions = (
        rows.groupby(["diagnostic", "patient_id"])["lesion_id"]
        .transform("nunique")
    )

    lesion_images = (
        rows.groupby(
            ["diagnostic", "patient_id", "lesion_id"]
        )["img_id"].transform("count")
    )

    # Experiment 04: preserve partial balancing (alpha = 0.50).
    # Preserve patient-aware and lesion-aware weighting.
    weight_values = (
        1.0
        / class_patients.pow(0.5)
        / patient_lesions
        / lesion_images
    ).to_numpy(dtype="float64").copy()

    weights = torch.from_numpy(weight_values)

    generator = torch.Generator().manual_seed(args.seed)

    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=len(train_dataset),
        replacement=True,
        generator=generator,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=0,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    print("===== PAD-UFES-20 FINE-TUNING EXPERIMENT 04 =====")
    print("Source checkpoint:", SOURCE_CHECKPOINT)
    print("Source epoch:", checkpoint.get("epoch"))
    print("Training images:", len(train_dataset))
    print("Validation images:", len(validation_dataset))
    print("Trainable blocks: 12")
    print("Epoch limit:", args.epochs)
    print("Batch size:", args.batch_size)
    print("Device:", device)

    best_loss = float("inf")
    no_improvement = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        configure_training_mode(model)

        running_loss = 0.0
        image_count = 0

        for batch in train_loader:
            images = batch["image"].to(device)
            targets = batch["target"].to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, targets)

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss.")

            loss.backward()
            optimizer.step()

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size
            image_count += batch_size

        training_loss = running_loss / image_count

        metrics = validate(
            model,
            validation_loader,
            criterion,
            device,
        )

        record = {
            "epoch": epoch,
            "training_loss": training_loss,
            "validation_lesion_ce": metrics["lesion_ce"],
            "validation_accuracy": metrics["lesion_accuracy"],
            "validation_balanced_accuracy":
                metrics["lesion_balanced_accuracy"],
            "validation_macro_f1": metrics["lesion_macro_f1"],
        }

        history.append(record)

        print(
            f"Epoch {epoch:02d} | "
            f"train={training_loss:.4f} | "
            f"val_CE={metrics['lesion_ce']:.4f} | "
            f"accuracy={metrics['lesion_accuracy']:.4f} | "
            f"balanced={metrics['lesion_balanced_accuracy']:.4f} | "
            f"macro_F1={metrics['lesion_macro_f1']:.4f}",
            flush=True,
        )

        improved = metrics["lesion_ce"] < best_loss - 1e-4

        if improved:
            best_loss = metrics["lesion_ce"]
            no_improvement = 0

            output = {
                "model_state_dict": model.state_dict(),
                "architecture": "mobilenet_v3_small",
                "classes": list(CLASSES),
                "epoch": epoch,
                "validation_lesion_ce": best_loss,
                "model_config": {
                    "pretrained": True,
                    "freeze_features": False,
                    "fine_tune_from_block": 12,
                    "image_size": 224,
                },
                "training_config": {
                    "source_checkpoint": SOURCE_CHECKPOINT.name,
                    "source_epoch": checkpoint.get("epoch"),
                    "seed": args.seed,
                    "batch_size": args.batch_size,
                    "backbone_lr": 5e-6,
                    "classifier_lr": 5e-5,
                    "sampling": "partial-balanced alpha=0.50, patient-aware",
                    "augmentation": "horizontal_flip + vertical_flip + right_angle_rotation",
                    "batchnorm_running_stats": "frozen",
                },
            }

            # Exclusive creation prevents overwriting an existing checkpoint.
            with OUTPUT_CHECKPOINT.open("xb") as file:
                torch.save(output, file)

            print("Saved experiment checkpoint.", flush=True)

        else:
            no_improvement += 1

        # Exclusive creation protects an existing history file.
        # This first version intentionally stops after the first
        # completed epoch; later continuation requires a revised
        # save strategy.
        with OUTPUT_HISTORY.open("x") as file:
            pd.DataFrame(history).to_csv(file, index=False)

        print("Saved experiment history.", flush=True)
        print("Stopping after first epoch for safety verification.")
        break

    print("===== EXPERIMENT 04 INITIAL EPOCH COMPLETE =====")


if __name__ == "__main__":
    main()
