"""Isolated PAD-UFES-20 dataset for Experiment 04."""

from PIL import Image, ImageOps
from torchvision.transforms import functional as TF

from training.pad_ufes20_dataset import (
    PADUFES20Dataset,
    IMAGE_MEAN,
    IMAGE_STD,
)
from training.pad_ufes20_augmentation_exp04 import (
    augment_image_exp04,
)


class PADUFES20DatasetExp04(PADUFES20Dataset):
    """Apply geometric augmentation only to training images."""

    def __init__(self, split="train", augment=False, **kwargs):

        # Preserve all original manifest and leakage checks.
        super().__init__(
            split=split,
            augment=False,
            **kwargs,
        )

        if augment and split != "train":
            raise ValueError(
                "Experiment 04 augmentation is training-only."
            )

        self.exp04_augment = augment

    def __getitem__(self, index):

        # Without augmentation, use the original implementation.
        # This guarantees identical validation preprocessing.
        if not self.exp04_augment:
            return super().__getitem__(index)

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

        image = augment_image_exp04(image)

        image_tensor = TF.to_tensor(image)

        image_tensor = TF.normalize(
            image_tensor,
            mean=IMAGE_MEAN,
            std=IMAGE_STD,
        )

        return {
            "image": image_tensor,
            "target": row_target(row),
            "patient_id": str(row["patient_id"]),
            "lesion_id": str(row["lesion_id"]),
            "img_id": str(row["img_id"]),
            "sample_weight": float(row["sample_weight"]),
            "image_path": str(image_path),
        }


def row_target(row):
    import torch

    return torch.tensor(
        int(row["target"]),
        dtype=torch.long,
    )
