"""Experiment 04: lossless geometric image augmentation.

Training-only augmentation using horizontal/vertical flips
and right-angle rotations. No cropping, colour modification,
or interpolation is performed by these transformations.
"""

import random

from PIL import Image, ImageOps


def augment_image_exp04(image):
    """Return a geometrically augmented PIL RGB image."""

    if image.mode != "RGB":
        raise ValueError("Expected RGB image.")

    # Preserve the horizontal-flip probability from Experiment 03.
    if random.random() < 0.5:
        image = ImageOps.mirror(image)

    # New augmentation: vertical flip.
    if random.random() < 0.5:
        image = ImageOps.flip(image)

    # New augmentation: right-angle rotation.
    turns = random.randrange(4)

    if turns == 1:
        image = image.transpose(
            Image.Transpose.ROTATE_90
        )
    elif turns == 2:
        image = image.transpose(
            Image.Transpose.ROTATE_180
        )
    elif turns == 3:
        image = image.transpose(
            Image.Transpose.ROTATE_270
        )

    return image
