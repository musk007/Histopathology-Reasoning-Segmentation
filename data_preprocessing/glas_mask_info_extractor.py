#!/usr/bin/env python3
"""
Extract spatial metadata (bbox, centroid, quadrant, edge contact, area ratio, etc.)
for multiple binary masks per image and save to a JSON:

{
  "<image_id>": {
    "<mask_id>": {
      "image_size_wh": [W, H],
      "mask_path": "...",
      "bbox_xyxy": [x1, y1, x2, y2],
      "centroid_xy": [cx, cy],
      "quadrant": "superior-left",
      "edge_contact": ["top", "left"],
      "mask_area_px": 12345,
      "mask_area_ratio": 0.0123,
      "bbox_area_px": 67890,
      "fill_ratio_in_bbox": 0.18
    },
    ...
  },
  ...
}

Assumptions:
- Each image has 1–5 mask PNGs.
- Mask pixels are binary-ish: foreground = white (>= thresh), background = black.
- By default: IMAGE_DIR contains images; MASK_DIR contains masks whose filenames start with the image_id.
  Example:
    images/testA_1.bmp
    masks/testA_1_query_mask_02.png
"""

import argparse
import json
import os
from glob import glob
from typing import Dict, List, Tuple, Optional

import numpy as np
from PIL import Image


# -------------------------
# Helpers
# -------------------------
IMAGE_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def stem(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def load_mask_binary(mask_path: str, thresh: int = 127) -> np.ndarray:
    """Return boolean mask (H,W) where True=foreground."""
    m = Image.open(mask_path).convert("L")
    arr = np.array(m)
    return arr >= thresh


def bbox_from_binary(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """bbox in xyxy inclusive-exclusive: x1,y1,x2,y2 where x2,y2 are exclusive. Returns None if empty."""
    ys, xs = np.where(mask)
    if xs.size == 0:
        return None
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    
    
    return x1, y1, x2, y2


def centroid_from_binary(mask: np.ndarray) -> Optional[Tuple[float, float]]:
    """Centroid in x,y image coordinates (float). Returns None if empty."""
    ys, xs = np.where(mask)
    
    if xs.size == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def quadrant_from_centroid(cx: float, cy: float, w: int, h: int) -> str:
    """4-quadrant label using image midlines."""
    left = cx < (w / 2.0)
    top = cy < (h / 2.0)
    if top and left:
        return "superior-left"
    if top and not left:
        return "superior-right"
    if not top and left:
        return "inferior-left"
    return "inferior-right"


def edge_contact_from_bbox(x1: int, y1: int, x2: int, y2: int, w: int, h: int, margin: int = 0) -> List[str]:
    """
    Edge contact: touches top/left/bottom/right within a margin (pixels).
    bbox is exclusive x2/y2. Image edges: x==0 or x==w-1; y==0 or y==h-1.
    """
    edges = []
    if y1 <= margin:
        edges.append("top")
    if x1 <= margin:
        edges.append("left")
    if (h - y2) <= margin:
        edges.append("bottom")
    if (w - x2) <= margin:
        edges.append("right")
    return edges


def mask_id_from_filename(mask_path: str, image_id: str) -> str:
    """
    Derive a stable mask_id from filename.
    If mask filename starts with image_id_, we take the remainder; else full stem.
    """
    s = stem(mask_path)
    prefix = image_id + "_"
    if s.startswith(prefix):
        return s[len(prefix):]
    return s


# -------------------------
# Core extraction
# -------------------------
def extract_mask_metadata(mask_path: str, image_size_wh: Tuple[int, int], edge_margin_px: int, thresh: int) -> Dict:
    w, h = image_size_wh
    m = load_mask_binary(mask_path, thresh=thresh)

    if m.shape != (h, w):
        raise ValueError(f"Mask size {m.shape[::-1]} != image size {(w,h)} for mask: {mask_path}")

    bbox = bbox_from_binary(m)
    area_px = int(m.sum())
    img_area = int(w * h)
    area_ratio = float(area_px / img_area) if img_area > 0 else 0.0

    if bbox is None:
        # Empty mask
        return {
            "image_size_wh": [w, h],
            "mask_path": mask_path,
            "bbox_xyxy": None,
            "centroid_xy": None,
            "quadrant": None,
            "edge_contact": [],
            "mask_area_px": 0,
            "mask_area_ratio": 0.0,
            "bbox_area_px": 0,
            "fill_ratio_in_bbox": 0.0,
        }

    x1, y1, x2, y2 = bbox
    centroid = centroid_from_binary(m)
    cx, cy = centroid if centroid is not None else (None, None)

    bbox_area = int((x2 - x1) * (y2 - y1))
    fill_ratio = float(area_px / bbox_area) if bbox_area > 0 else 0.0

    quad = quadrant_from_centroid(cx, cy, w, h) if (cx is not None and cy is not None) else None
    edges = edge_contact_from_bbox(x1, y1, x2, y2, w, h, margin=edge_margin_px)
    

    return {
        "image_size_wh": [w, h],
        "mask_path": mask_path,
        "bbox_xyxy": [x1, y1, x2, y2],
        "centroid_xy": [cx, cy],
        "quadrant": quad,
        "edge_contact": edges,
        "mask_area_px": area_px,
        "mask_area_ratio": area_ratio,
        "bbox_area_px": bbox_area,
        "fill_ratio_in_bbox": fill_ratio,
    }


def find_image_paths(image_dir: str) -> List[str]:
    paths = []
    for ext in IMAGE_EXTS:
        paths.extend(glob(os.path.join(image_dir, f"*{ext}")))
    return sorted(paths)


def find_masks_for_image(mask_dir: str, image_id: str) -> List[str]:
    # Common patterns:
    #   testA_1_query_mask_02.png
    #   testA_1_mask1.png
    # Adjust here if needed
    pats = [
        os.path.join(mask_dir, f"{image_id}*.png"),
        os.path.join(mask_dir, f"{image_id}*.bmp"),
        os.path.join(mask_dir, f"{image_id}*.tif"),
        os.path.join(mask_dir, f"{image_id}*.tiff"),
        os.path.join(mask_dir, f"{image_id}*.jpg"),
        os.path.join(mask_dir, f"{image_id}*.jpeg"),
    ]
    out = []
    for p in pats:
        out.extend(glob(p))
    return sorted(set(out))

# -----------------------------------
# Main Loop
# -----------------------------------

mask_dir = "/l/users/roba.majzoub/reasoning/GlaS/final_masks"
image_dir = "/l/users/roba.majzoub/reasoning/GlaS/Warwick_QU_Dataset/images"
out_json = "/l/users/roba.majzoub/reasoning/GlaS/masks_metadata.json"
max_masks_per_image = 5
edge_margin_px = 3
mask_thresh = 127
image_paths = find_image_paths(image_dir)
if not image_paths:
    raise SystemExit(f"No images found in {image_dir}")

result: Dict[str, Dict] = {}

for img_path in image_paths:
    image_id = stem(img_path)
    im = Image.open(img_path)
    w, h = im.size
    

    masks_folder = os.path.join(mask_dir, image_id)
    mask_paths = find_masks_for_image(masks_folder, image_id)
    
    if not mask_paths:
        # Keep empty entry or skip; here we keep an empty dict
        result[image_id] = {}
        continue

    if max_masks_per_image and len(mask_paths) > max_masks_per_image:
        mask_paths = mask_paths[: max_masks_per_image]

    per_image: Dict[str, Dict] = {}
    for mp in mask_paths:
        mid = os.path.splitext(os.path.basename(mp))[0]  # mask_id == mask name (no extension)
        # mid = mask_id_from_filename(mp, image_id)
        per_image[mid] = extract_mask_metadata(
            mp, (w, h), edge_margin_px=edge_margin_px, thresh=mask_thresh
        )

    result[image_id] = per_image


os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
with open(out_json, "w") as f:
    json.dump(result, f, indent=2)

print(f"[OK] Wrote: {out_json}")
print(f"[OK] Images processed: {len(image_paths)}")

