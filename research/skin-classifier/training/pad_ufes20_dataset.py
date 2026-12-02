from pathlib import Path
import random

import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageOps
from torchvision.transforms import functional as TF


ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "datasets" / "PAD-UFES-20"
MANIFEST_PATH = DATASET_ROOT / "image_manifest.csv"

CLASSES = ("ACK", "BCC", "MEL", "NEV", "SCC", "SEK")
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASSES)}

IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]


class PADUFES20Dataset(Dataset):
    """Image-only six-class PAD-UFES-20 dataset.

    Patient IDs and lesion IDs are used for grouping and sampling
    only. They are never passed to the model as input features.

    Each patient receives equal total sampling weight. That weight
    is divided equally between the patient's lesions and then
    between the images belonging to each lesion.
    """

    VALID_SPLITS = {"train", "validation", "test"}

    REQUIRED_COLUMNS = {
        "patient_id",
        "lesion_id",
        "diagnostic",
        "img_id",
        "split",
        "image_path",
    }

    def __init__(
        self,
        split="train",
        image_size=224,
        augment=False,
        manifest_path=MANIFEST_PATH,
    ):
        if split not in self.VALID_SPLITS:
            raise ValueError(
                f"Invalid split '{split}'. "
                f"Choose from {sorted(self.VALID_SPLITS)}."
            )

        if image_size <= 0:
            raise ValueError("image_size must be positive.")

        if augment and split != "train":
            raise ValueError("Augmentation is allowed only for training.")

        self.split = split
        self.image_size = image_size
        self.augment = augment

        manifest_path = Path(manifest_path)

        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Manifest not found: {manifest_path}"
            )

        manifest = pd.read_csv(
            manifest_path,
            dtype={
                "patient_id": "string",
                "lesion_id": "string",
                "img_id": "string",
                "image_path": "string",
            },
        )

        missing_columns = self.REQUIRED_COLUMNS - set(manifest.columns)

        if missing_columns:
            raise ValueError(
                f"Manifest is missing columns: {sorted(missing_columns)}"
            )

        # Check that every patient belongs to exactly one split.
        patient_split_counts = (
            manifest.groupby("patient_id")["split"].nunique()
        )

        if (patient_split_counts > 1).any():
            raise ValueError("Patient leakage detected in manifest.")

        # Check that each patient-lesion pair belongs to one split.
        lesion_split_counts = (
            manifest.groupby(["patient_id", "lesion_id"])["split"]
            .nunique()
        )

        if (lesion_split_counts > 1).any():
            raise ValueError("Patient-lesion leakage detected.")

        if manifest["img_id"].isna().any():
            raise ValueError("Missing image IDs found.")

        if manifest["img_id"].duplicated().any():
            raise ValueError("Duplicate image IDs found.")

        if manifest["image_path"].isna().any():
            raise ValueError("Missing image paths found.")

        if manifest["image_path"].duplicated().any():
            raise ValueError("Duplicate image paths found.")

        unknown_labels = (
            set(manifest["diagnostic"].dropna().unique()) - set(CLASSES)
        )

        if unknown_labels:
            raise ValueError(
                f"Unexpected diagnostic labels: {sorted(unknown_labels)}"
            )

        if manifest["diagnostic"].isna().any():
            raise ValueError("Missing diagnostic labels found.")

        if manifest["patient_id"].isna().any():
            raise ValueError("Missing patient IDs found.")

        if manifest["lesion_id"].isna().any():
            raise ValueError("Missing lesion IDs found.")

        self.manifest = manifest[
            manifest["split"] == split
        ].copy().reset_index(drop=True)

        if self.manifest.empty:
            raise ValueError(f"No images found for split '{split}'.")

        self.manifest["target"] = (
            self.manifest["diagnostic"].map(CLASS_TO_INDEX)
        )

        if self.manifest["target"].isna().any():
            raise ValueError("Could not encode every diagnostic label.")

        self.manifest["target"] = self.manifest["target"].astype(int)

        # Resolve paths safely inside the PAD-UFES-20 directory.
        self.image_paths = []

        for relative_path in self.manifest["image_path"]:
            full_path = (DATASET_ROOT / relative_path).resolve()

            if not full_path.is_relative_to(DATASET_ROOT.resolve()):
                raise ValueError(
                    f"Image path escapes dataset directory: {relative_path}"
                )

            if not full_path.is_file():
                raise FileNotFoundError(
                    f"Image not found: {full_path}"
                )

            self.image_paths.append(full_path)

        # Calculate how many lesions each patient has in this split.
        self.manifest["patient_lesion_count"] = (
            self.manifest.groupby("patient_id")["lesion_id"]
            .transform("nunique")
        )

        # Calculate how many photographs belong to each lesion.
        self.manifest["lesion_image_count"] = (
            self.manifest.groupby(["patient_id", "lesion_id"])["img_id"]
            .transform("count")
        )

        # Each patient has total weight 1, shared equally between
        # their lesions and then between photographs of each lesion.
        self.manifest["sample_weight"] = (
            1.0
            / self.manifest["patient_lesion_count"]
            / self.manifest["lesion_image_count"]
        )

        self.classes = list(CLASSES)
        self.class_to_index = dict(CLASS_TO_INDEX)
        self.patient_count = self.manifest["patient_id"].nunique()
        self.lesion_count = (
            self.manifest[["patient_id", "lesion_id"]]
            .drop_duplicates()
            .shape[0]
        )

        self.image_counts = (
            self.manifest["diagnostic"]
            .value_counts()
            .reindex(CLASSES, fill_value=0)
            .to_dict()
        )

        self.patient_counts = (
            self.manifest.groupby("diagnostic")["patient_id"]
            .nunique()
            .reindex(CLASSES, fill_value=0)
            .to_dict()
        )

        # Confirm that each patient's total sampling weight is equal.
        patient_weights = (
            self.manifest.groupby("patient_id")["sample_weight"].sum()
        )

        if not torch.allclose(
            torch.tensor(patient_weights.to_numpy(), dtype=torch.float64),
            torch.ones(len(patient_weights), dtype=torch.float64),
            atol=1e-8,
        ):
            raise ValueError("Patient sampling weights are not balanced.")

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, index):
        row = self.manifest.iloc[index]
        image_path = self.image_paths[index]

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        image = ImageOps.pad(
            image,
            (self.image_size, self.image_size),
            method=Image.Resampling.BICUBIC,
            color=(124, 116, 104),
            centering=(0.5, 0.5),
        )

        # Mild horizontal-flip augmentation for training only.
        if self.augment and random.random() < 0.5:
            image = TF.hflip(image)

        image_tensor = TF.to_tensor(image)
        image_tensor = TF.normalize(
            image_tensor,
            mean=IMAGE_MEAN,
            std=IMAGE_STD,
        )

        return {
            "image": image_tensor,
            "target": torch.tensor(
                int(row["target"]), dtype=torch.long
            ),
            "patient_id": str(row["patient_id"]),
            "lesion_id": str(row["lesion_id"]),
            "img_id": str(row["img_id"]),
            "sample_weight": float(row["sample_weight"]),
            "image_path": str(image_path),
        }


if __name__ == "__main__":
    print("PAD-UFES-20 DATASET LOADER CHECK")
    print("=" * 55)

    for split in ("train", "validation", "test"):
        dataset = PADUFES20Dataset(split=split)

        print(f"\n{split.upper()}")
        print("Images:", len(dataset))
        print("Patients:", dataset.patient_count)
        print("Lesions:", dataset.lesion_count)
        print("Image counts:", dataset.image_counts)
        print("Patient counts:", dataset.patient_counts)

        sample = dataset[0]

        print("Sample tensor shape:", tuple(sample["image"].shape))
        print("Sample target:", sample["target"].item())
        print("Sample patient:", sample["patient_id"])
        print("Sample lesion:", sample["lesion_id"])

    print("\nAll dataset loader checks passed.")
