from pathlib import Path
import argparse
import json

import torch
from PIL import Image, ImageOps
from torchvision.transforms import functional as TF

from training.pad_ufes20_dataset import (
    CLASSES,
    IMAGE_MEAN,
    IMAGE_STD,
)
from training.pad_ufes20_model import build_pad_model


ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT = (
    ROOT / "models" /
    "pad_ufes20_mobilenetv3_small_balanced_best.pth"
)

CLASS_NAMES = {
    "ACK": "Actinic keratosis",
    "BCC": "Basal cell carcinoma",
    "MEL": "Melanoma",
    "NEV": "Nevus",
    "SCC": "Squamous cell carcinoma",
    "SEK": "Seborrheic keratosis",
}


def analyse_image(image_path, checkpoint_path=CHECKPOINT):
    image_path = Path(image_path)
    checkpoint_path = Path(checkpoint_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    if checkpoint.get("classes") != list(CLASSES):
        raise ValueError("Checkpoint classes do not match the model.")

    model = build_pad_model(
        pretrained=False,
        freeze_features=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(device)
    model.eval()

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    image = ImageOps.pad(
        image,
        (224, 224),
        method=Image.Resampling.BICUBIC,
        color=(124, 116, 104),
        centering=(0.5, 0.5),
    )

    tensor = TF.to_tensor(image)
    tensor = TF.normalize(
        tensor,
        mean=IMAGE_MEAN,
        std=IMAGE_STD,
    )

    tensor = tensor.unsqueeze(0).to(device)

    with torch.inference_mode():
        logits = model(tensor)
        scores = torch.softmax(logits, dim=1)[0].cpu().tolist()

    ranked = sorted(
        [
            {
                "class_code": class_code,
                "class_name": CLASS_NAMES[class_code],
                "model_score": round(float(score), 6),
                "model_score_percent": round(float(score) * 100, 2),
            }
            for class_code, score in zip(CLASSES, scores)
        ],
        key=lambda item: item["model_score"],
        reverse=True,
    )

    return {
        "image": image_path.name,
        "model": "MobileNetV3-Small",
        "checkpoint": checkpoint_path.name,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "predicted_class": ranked[0]["class_code"],
        "predicted_class_name": ranked[0]["class_name"],
        "ranked_class_scores": ranked,
        "clinical_status": (
            "Research prototype only. This output is not a medical "
            "diagnosis or a validated cancer-screening result."
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Analyse an image using the PAD-UFES-20 research model."
    )

    parser.add_argument(
        "image",
        type=Path,
        help="Path to an image file.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINT,
        help="Optional model checkpoint path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save the analysis as JSON.",
    )

    args = parser.parse_args()

    torch.set_num_threads(3)

    result = analyse_image(
        args.image,
        args.checkpoint,
    )

    print("\nSKIN LESION IMAGE ANALYSIS")
    print("=" * 65)
    print("Image:", result["image"])
    print("Model:", result["model"])
    print("Checkpoint epoch:", result["checkpoint_epoch"])

    print("\nHIGHEST-RANKED MODEL OUTPUT")
    print("-" * 65)
    print(result["predicted_class"], "-", result["predicted_class_name"])

    print("\nALL SIX CLASS SCORES")
    print("-" * 65)

    for item in result["ranked_class_scores"]:
        print(
            f"{item['class_code']:>4} | "
            f"{item['class_name']:<28} | "
            f"{item['model_score_percent']:>6.2f}%"
        )

    print("\nIMPORTANT")
    print(result["clinical_status"])

    if args.output:
        output_path = args.output
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=2)

        print("\nAnalysis saved:", output_path)


if __name__ == "__main__":
    main()
