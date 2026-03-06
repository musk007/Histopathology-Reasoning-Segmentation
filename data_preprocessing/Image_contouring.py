import os
import re
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List


def _base_id_from_mask_name_prostate(name: str) -> str:
    stem = Path(name).stem
    stem = re.sub(r"_region\d+$", "", stem)
    stem = re.sub(r"_\(\s*-?\d+\s*,\s*-?\d+\s*,\s*-?\d+\s*,\s*-?\d+\s*\)$", "", stem)
    return stem

def _base_id_from_mask_name(name: str) -> str:
    stem = Path(name).stem
    # handle names like testA_38_query_mask_largest.png -> testA_38
    stem = re.sub(r"_query_mask_.*$", "", stem)
    # masks:  ..._[x1,y1,x2,y2]_<k>  -> keep ..._[x1,y1,x2,y2]
    # stem = re.sub(r"_(\d+)$", "", stem)
    stem = re.sub(r"(\[[^\]]+\])_\d+$", r"\1", stem)
    # optional: if you ever have ..._regionN
    stem = re.sub(r"_region\d+$", "", stem)
    # breakpoint()
    return stem



def draw_single_mask_contour_and_save(
    image_path: str,
    mask_path: str,
    out_path: str,
    *,
    mask_threshold: int = 0,
    contour_thickness: int = 2,
    min_area: int = 10,
):
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(f"Could not read mask: {mask_path}")

    if mask.ndim == 3:
        mask = mask[..., 0]

    fg = (mask > mask_threshold).astype(np.uint8) * 255
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]

    # Draw green contour for THIS mask only
    cv2.drawContours(img, contours, -1, (0, 255, 0), contour_thickness)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    if not cv2.imwrite(out_path, img):
        raise IOError(f"Failed to write output image: {out_path}")

    return out_path, len(contours)


def group_masks_by_base_id(masks_dir: str) -> Dict[str, List[str]]:
    groups: Dict[str, List[str]] = {}
    for p in Path(masks_dir).iterdir():
        if p.suffix.lower() != ".png":
            continue
        base = _base_id_from_mask_name(p.name)
        # base = _base_id_from_mask_name_prostate(p.name)
        groups.setdefault(base, []).append(str(p))
    # stable ordering
    for k in groups:
        groups[k] = sorted(groups[k], key=lambda x: Path(x).name.lower())
    return groups


# -------------------------
# Example usage
# -------------------------
images_dir = "splits/bcss/train/images"
masks_dir  = "splits/bcss/train/masks"
out_dir    = "splits/bcss/train/contoured"

mask_groups = group_masks_by_base_id(masks_dir)

for img_name in os.listdir(images_dir):
    if not img_name.lower().endswith(".png"):
        continue

    img_path = os.path.join(images_dir, img_name)
    img_stem = Path(img_name).stem  # e.g. ZT111_4_A_7_2

    masks_for_img = mask_groups.get(img_stem, [])

    if not masks_for_img:
        print("img_stem:", img_stem)
        print("closest keys sample:", list(mask_groups.keys())[:3])
        print(f"[WARN] No masks found for {img_name} (stem={img_stem})")
        continue

    for mp in masks_for_img:
        mask_stem = Path(mp).stem  # keep EXACT mask name (no extension)
        out_path = os.path.join(out_dir, f"{mask_stem}.png")

   
        saved_path, n_contours = draw_single_mask_contour_and_save(
            image_path=img_path,
            mask_path=mp,
            out_path=out_path,
            mask_threshold=0,
            contour_thickness=10,
            min_area=50,
        )
        print("Saved:", saved_path, "Contours:", n_contours, "Mask:", Path(mp).name)
