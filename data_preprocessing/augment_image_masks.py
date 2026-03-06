import os
import random
import numpy as np
from PIL import Image


import os
import re
from typing import List

def get_mask_paths(image_name: str, masks_dir: str) -> List[str]:
    """
    Find all masks corresponding to an image by scanning the masks directory.

    Supports:
      1) Any mask whose filename starts with the image base name
      2) Specific pattern: <imageID>_query_mask_<description>.png (up to 4 masks)
    """
    base_name = os.path.splitext(os.path.basename(image_name.strip()))[0]  # e.g., "train_1" or "TCGA-..._[..]"
    base_escaped = re.escape(base_name)

    # pattern for the new format (case-insensitive on extensions)
    query_mask_re = re.compile(rf"^{base_escaped}_query_mask_[^/\\]+\.png$", re.IGNORECASE)

    mask_paths = []
    for f in os.listdir(masks_dir):
        f_stripped = f.strip()
        if not f_stripped:
            continue

        stem = os.path.splitext(f_stripped)[0]
        # skip the image file itself if it's in masks_dir for some reason
        if stem.lower() == base_name.lower():
            continue

        # New format match
        if query_mask_re.match(f_stripped):
            mask_paths.append(os.path.join(masks_dir, f_stripped))
            continue

        # Backward-compatible: starts with base name (your old behavior)
        if f_stripped.startswith(base_name):
            mask_paths.append(os.path.join(masks_dir, f_stripped))

    return sorted(set(mask_paths))


def get_mask_area(mask):
    """Return the number of foreground pixels in a mask."""
    return int(np.count_nonzero(np.array(mask)))


def crop_retains_enough(mask, box, min_retention=0.5):
    """
    Check whether cropping a mask with `box` retains at least
    `min_retention` fraction of the original foreground pixels.
    """
    original_area = get_mask_area(mask)
    if original_area == 0:
        return True  # empty mask — no constraint needed
    cropped_area = get_mask_area(mask.crop(box))
    return (cropped_area / original_area) >= min_retention


def pad_and_crop(img, box, target_size, resample):
    """Pad image if smaller than target_size, then crop."""
    if img.size[0] < target_size[0] or img.size[1] < target_size[1]:
        padded = Image.new(img.mode, target_size, 0)
        padded.paste(img, (0, 0))
        img = padded
    return img.crop(box)


CROP_SIZE    = 1024          # FixedSizeCrop target
SCALE_RANGE  = (0.9, 1.1)   # ResizeScale range
ROT_PROB     = 0.5           # probability of applying rotation


def apply_augmentation(image, masks, min_retention=0.5, max_crop_attempts=20):
    """
    Sequential augmentation pipeline (applied to every sample):

      ① ResizeScale     — random scale in SCALE_RANGE, applied to image + masks
      ② FixedSizeCrop   — crop to CROP_SIZE × CROP_SIZE, mask-aware (≥50% GT retained)
      ③ Random rotation — 50% chance; if applied, angle ∈ {90, 180, 270}°

    The same spatial parameters (scale, crop box, angle) are applied identically
    to the image and all its masks to keep them aligned.

    Args:
        image             : PIL Image (RGB)
        masks             : list of PIL Images
        min_retention     : min fraction of foreground to retain in at least one mask
        max_crop_attempts : random crop attempts before falling back to center crop

    Returns:
        aug_image, aug_masks, angle (0 if no rotation applied)
    """
    crop_w = crop_h = CROP_SIZE

    # ── ① ResizeScale ─────────────────────────────────────────────────────────
    scale    = random.uniform(*SCALE_RANGE)
    new_size = (int(image.size[0] * scale), int(image.size[1] * scale))

    image = image.resize(new_size, Image.BILINEAR)
    masks = [m.resize(new_size, Image.NEAREST) for m in masks]

    # Pad if scaled size is smaller than the crop window
    pad_w = max(new_size[0], crop_w)
    pad_h = max(new_size[1], crop_h)
    if new_size[0] < crop_w or new_size[1] < crop_h:
        padded_img = Image.new(image.mode, (pad_w, pad_h), 0)
        padded_img.paste(image, (0, 0))
        image = padded_img
        padded_masks = []
        for m in masks:
            pm = Image.new(m.mode, (pad_w, pad_h), 0)
            pm.paste(m, (0, 0))
            padded_masks.append(pm)
        masks    = padded_masks
        new_size = (pad_w, pad_h)

    # ── ② FixedSizeCrop (mask-aware) ─────────────────────────────────────────
    max_x = new_size[0] - crop_w
    max_y = new_size[1] - crop_h

    box = None
    for _ in range(max_crop_attempts):
        x             = random.randint(0, max_x)
        y             = random.randint(0, max_y)
        candidate_box = (x, y, x + crop_w, y + crop_h)
        # Accept if at least one mask retains >= min_retention of its foreground
        if any(crop_retains_enough(m, candidate_box, min_retention) for m in masks):
            box = candidate_box
            break

    if box is None:
        # Fallback: center crop
        box = (max_x // 2, max_y // 2, max_x // 2 + crop_w, max_y // 2 + crop_h)

    image = image.crop(box)
    masks = [m.crop(box) for m in masks]

    # ── ③ Random 90° rotation (50% probability) ───────────────────────────────
    angle = 0
    if random.random() < ROT_PROB:
        angle = random.choice([90, 180, 270])
        image = image.rotate(angle, expand=True)
        masks = [m.rotate(angle, expand=True, resample=Image.NEAREST) for m in masks]

    return image, masks, angle


def augment_and_save(image_path, mask_paths, output_images_dir, output_masks_dir, aug_idx):
    """Augment one image + its masks and save with augmentation index suffix."""
    os.makedirs(output_images_dir, exist_ok=True)
    os.makedirs(output_masks_dir, exist_ok=True)

    image = Image.open(image_path).convert("RGB")
    masks = [Image.open(mp) for mp in mask_paths]

    aug_image, aug_masks, angle = apply_augmentation(image, masks)

    base_name = os.path.splitext(os.path.basename(image_path))[0].strip()
    suffix = f"_aug{aug_idx}_rot{angle}"

    aug_image.save(os.path.join(output_images_dir, f"{base_name}{suffix}.png"))

    for mask_path, aug_mask in zip(mask_paths, aug_masks):
        mask_base = os.path.splitext(os.path.basename(mask_path))[0].strip()
        aug_mask.save(os.path.join(output_masks_dir, f"{mask_base}{suffix}.png"))


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    root              = "/Reasoning segmentation dataset/train/colon"
    images_dir        = os.path.join(root, "images")
    masks_dir         = os.path.join(root, "masks")
    output_dir        = os.path.join(root, "augmentations")
    output_images_dir = os.path.join(output_dir, "images")
    output_masks_dir  = os.path.join(output_dir, "masks")

    NUM_AUGMENTATIONS = 3  # number of augmented copies per image

    for image_name in os.listdir(images_dir):
        # if not image_name.endswith(".png"):
        if not image_name.endswith(".bmp"):
            continue

        image_path = os.path.join(images_dir, image_name)
        mask_paths = get_mask_paths(image_name, masks_dir)

        if not mask_paths:
            print(f"[WARNING] No masks found for {image_name}, skipping.")
            continue

        for aug_idx in range(NUM_AUGMENTATIONS):
            augment_and_save(image_path, mask_paths, output_images_dir, output_masks_dir, aug_idx)

        print(f"Augmented '{image_name}' → {len(mask_paths)} mask(s) × {NUM_AUGMENTATIONS} copies")
