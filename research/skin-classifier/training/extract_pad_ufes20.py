from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from tempfile import TemporaryDirectory
import shutil
import os

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

ARCHIVE = Path(
    "/mnt/c/Users/Imran khan/Downloads/zr7vgbcyr2-1.zip"
)

DESTINATION = ROOT / "datasets/PAD-UFES-20"
IMAGES_DESTINATION = DESTINATION / "images"
METADATA_DESTINATION = DESTINATION / "metadata.csv"

NESTED_ARCHIVES = [
    "images/imgs_part_1.zip",
    "images/imgs_part_2.zip",
    "images/imgs_part_3.zip",
]

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def main():
    if not ARCHIVE.is_file():
        raise FileNotFoundError(f"Archive not found: {ARCHIVE}")

    DESTINATION.mkdir(parents=True, exist_ok=True)

    if METADATA_DESTINATION.exists():
        raise FileExistsError(
            f"Metadata already exists: {METADATA_DESTINATION}"
        )

    if IMAGES_DESTINATION.exists():
        if any(IMAGES_DESTINATION.iterdir()):
            raise FileExistsError(
                f"Image directory already contains files: "
                f"{IMAGES_DESTINATION}"
            )
        IMAGES_DESTINATION.rmdir()

    print("PAD-UFES-20 EXTRACTION")
    print("=" * 65)

    with ZipFile(ARCHIVE, "r") as outer:

        for name in NESTED_ARCHIVES:
            outer.getinfo(name)

        outer.getinfo("metadata.csv")

        with TemporaryDirectory(
            prefix=".pad_ufes20_temp_",
            dir=DESTINATION,
        ) as temp:
            temp_root = Path(temp)
            temp_metadata = temp_root / "metadata.csv"
            temp_images = temp_root / "images"
            temp_images.mkdir()

            # Extract metadata.
            with outer.open("metadata.csv") as source:
                with temp_metadata.open("wb") as target:
                    shutil.copyfileobj(source, target)

            metadata = pd.read_csv(
                temp_metadata,
                dtype={
                    "patient_id": str,
                    "lesion_id": str,
                    "img_id": str,
                },
            )

            if metadata["img_id"].isna().any():
                raise ValueError("Missing image IDs in metadata.")

            if metadata["img_id"].duplicated().any():
                raise ValueError("Duplicate image IDs in metadata.")

            expected_images = set(metadata["img_id"])

            seen_images = set()
            total_bytes = 0

            # Extract images from nested ZIP archives.
            for archive_number, archive_name in enumerate(
                NESTED_ARCHIVES, start=1
            ):
                archive_count = 0

                with outer.open(archive_name) as stream:
                    with ZipFile(stream, "r") as nested:
                        for info in nested.infolist():

                            if info.is_dir():
                                continue

                            image_path = PurePosixPath(info.filename)

                            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                                continue

                            filename = image_path.name

                            if filename in seen_images:
                                raise ValueError(
                                    f"Duplicate image filename: {filename}"
                                )

                            if filename not in expected_images:
                                raise ValueError(
                                    f"Image absent from metadata: {filename}"
                                )

                            destination = temp_images / filename

                            with nested.open(info) as source:
                                with destination.open("wb") as target:
                                    shutil.copyfileobj(source, target)

                            size = destination.stat().st_size

                            if size == 0:
                                raise ValueError(
                                    f"Empty image: {filename}"
                                )

                            seen_images.add(filename)
                            archive_count += 1
                            total_bytes += size

                print(
                    f"Archive {archive_number}/3 extracted: "
                    f"{archive_count} images",
                    flush=True,
                )

            missing = expected_images - seen_images
            extra = seen_images - expected_images

            if missing or extra:
                raise ValueError(
                    f"Metadata/image mismatch. "
                    f"Missing: {len(missing)}, extra: {len(extra)}"
                )

            if len(seen_images) != 2298:
                raise ValueError(
                    f"Expected 2298 images, found {len(seen_images)}"
                )

            # Move completed extraction into its final location.
            os.replace(temp_images, IMAGES_DESTINATION)
            os.replace(temp_metadata, METADATA_DESTINATION)

    print("\nEXTRACTION COMPLETE")
    print("Images extracted:", len(seen_images))
    print("Metadata records:", len(metadata))
    print("Image size: {:.2f} GB".format(
        total_bytes / (1024 ** 3)
    ))
    print("Destination:", DESTINATION)


if __name__ == "__main__":
    main()
