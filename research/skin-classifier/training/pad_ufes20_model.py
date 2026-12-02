import torch.nn as nn

from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights,
)

from training.pad_ufes20_dataset import CLASSES


def build_pad_model(pretrained=True, freeze_features=True):
    """Build MobileNetV3-Small for six PAD-UFES-20 labels."""

    weights = (
        MobileNet_V3_Small_Weights.DEFAULT
        if pretrained else None
    )

    model = mobilenet_v3_small(weights=weights)

    input_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(
        input_features,
        len(CLASSES),
    )

    model.pad_features_frozen = freeze_features
    model.pad_classes = tuple(CLASSES)

    if freeze_features:
        for parameter in model.features.parameters():
            parameter.requires_grad = False

    return model


def set_pad_training_mode(model):
    """Keep frozen feature-extractor batch normalisation stable."""

    model.train()

    if getattr(model, "pad_features_frozen", False):
        model.features.eval()

    return model


if __name__ == "__main__":
    model = build_pad_model(
        pretrained=False,
        freeze_features=True,
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("PAD-UFES-20 MODEL CHECK")
    print("=" * 45)
    print("Architecture: MobileNetV3-Small")
    print("Classes:", list(CLASSES))
    print("Output features:", model.classifier[-1].out_features)
    print("Trainable parameters:", f"{trainable:,}")
    print("Total parameters:", f"{total:,}")
    print("Features frozen:", model.pad_features_frozen)

    print("\nModel construction passed.")
