import os, json
import numpy as np
from PIL import Image
from tqdm import tqdm
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None


# ----------------------------
# Helpers
# ----------------------------
def quadrant_from_xy(cx, cy, W, H):
    # x increases to the right, y increases downward
    left  = cx < (W / 2)
    upper = cy < (H / 2)
    if upper and left:  return "superior-left"
    if upper and not left: return "superior-right"
    if not upper and left: return "inferior-left"
    return "inferior-right"


def edge_contact_from_bbox(x1, y1, x2, y2, W, H):
    contacts = []
    if y1 <= 0:       contacts.append("top")
    if x1 <= 0:       contacts.append("left")
    if y2 >= H:       contacts.append("bottom")
    if x2 >= W:       contacts.append("right")
    return contacts


def compute_class_adjacency(label_map, ignore_labels=set()):
    m = label_map
    adj = {}

    def add(a, b):
        if a == b or a in ignore_labels or b in ignore_labels:
            return
        adj.setdefault(int(a), set()).add(int(b))
        adj.setdefault(int(b), set()).add(int(a))

    # horizontal
    a, b = m[:, :-1], m[:, 1:]
    diff = a != b
    for va, vb in zip(a[diff].ravel(), b[diff].ravel()):
        add(va, vb)

    # vertical
    a, b = m[:-1, :], m[1:, :]
    diff = a != b
    for va, vb in zip(a[diff].ravel(), b[diff].ravel()):
        add(va, vb)

    return {int(k): sorted(list(v)) for k, v in adj.items()}


def quadrant_from_xy(cx, cy, W, H):
    left  = cx < (W / 2)
    upper = cy < (H / 2)
    if upper and left: return "superior-left"
    if upper and not left: return "superior-right"
    if not upper and left: return "inferior-left"
    return "inferior-right"


def edge_contact_from_bbox(x1, y1, x2, y2, W, H):
    contacts = []
    if y1 <= 0: contacts.append("top")
    if x1 <= 0: contacts.append("left")
    if y2 >= H: contacts.append("bottom")
    if x2 >= W: contacts.append("right")
    return contacts


def component_neighbors_from_bbox(label_map, comp_mask, bbox, ignore_labels=set()):
    y1, x1, y2, x2 = bbox
    region = label_map[y1:y2, x1:x2]
    ring = ndimage.binary_dilation(comp_mask, iterations=1) & (~comp_mask)
    neigh = np.unique(region[ring])
    neigh = [int(x) for x in neigh if int(x) not in ignore_labels]
    return sorted(neigh)


def extract_class_level_metadata(mask_arr,
                                 background_label=0,
                                 ignore_labels=(7,),
                                 min_size=7,
                                 connectivity=1,
                                 include_components=True):
    """
    Output structure:
    {
      "mask_size": {"h":..., "w":...},
      "classes": {
         "1": { "area_px":..., "area_ratio":..., "adjacent_classes":[...], "components": {...} },
         ...
      }
    }
    """
    m = mask_arr
    if m.ndim == 3:
        m = m[..., 0]
    m = m.astype(np.int32)

    H, W = m.shape
    total_px = H * W

    ignore = set([background_label, *ignore_labels])

    labels_present = [int(x) for x in np.unique(m) if int(x) not in ignore]
    labels_present.sort()

    class_adj = compute_class_adjacency(m, ignore_labels=ignore)

    out = {
        "mask_size": {"h": int(H), "w": int(W)},
        "classes": {}
    }

    for lab in labels_present:
        lab_mask = (m == lab)
        area_px = int(lab_mask.sum())
        area_ratio = float(area_px / total_px)

        cls_entry = {
            "label": int(lab),
            "area_px": area_px,
            "area_ratio": area_ratio,
            "adjacent_classes": class_adj.get(lab, []),
        }

        if include_components:
            # connected components within this class
            structure = None if connectivity == 1 else np.ones((3, 3), dtype=np.uint8)
            cc, n = ndimage.label(lab_mask.astype(np.uint8), structure=structure)
            slices = ndimage.find_objects(cc)

            comps = {}
            for idx, slc in enumerate(slices, start=1):
                if slc is None:
                    continue

                y1, y2 = slc[0].start, slc[0].stop
                x1, x2 = slc[1].start, slc[1].stop

                if (x2 - x1) < min_size or (y2 - y1) < min_size:
                    continue

                comp = (cc[slc] == idx)
                comp_area = int(comp.sum())
                if comp_area == 0:
                    continue

                cy_local, cx_local = ndimage.center_of_mass(comp.astype(np.uint8))
                cx = float(x1 + cx_local)
                cy = float(y1 + cy_local)

                bbox_area = int((x2 - x1) * (y2 - y1))
                fill_ratio = float(comp_area / max(1, bbox_area))

                neigh = component_neighbors_from_bbox(
                    label_map=m,
                    comp_mask=comp,
                    bbox=(y1, x1, y2, x2),
                    ignore_labels=ignore
                )

                comp_id = f"{lab}_{idx:03d}"
                comps[comp_id] = {
                    "component_idx": int(idx),
                    "area_px": comp_area,
                    "bbox_xyxy": [int(x1), int(y1), int(x2), int(y2)],
                    "bbox_area_px": bbox_area,
                    "fill_ratio_in_bbox": fill_ratio,
                    "centroid_xy": [cx, cy],
                    "quadrant": quadrant_from_xy(cx, cy, W, H),
                    "edge_contact": edge_contact_from_bbox(x1, y1, x2, y2, W, H),
                    "neighbor_labels": neigh,
                }

            cls_entry["components"] = comps

        out["classes"][str(lab)] = cls_entry

    return out


# ----------------------------
# Runner
# ----------------------------
if __name__ == "__main__":
    split = "cells"  # change if needed

    root = f"/TIGER/wsirois/roi-level-annotations/tissue-{split}"
    masks_dir = os.path.join(root, "masks")

    out_json = os.path.join(root, f"classwise_{split}_mask_spatial_metadata.json")

    # Label map:
    # 0 background, 1..6 valid, 7 ignored ("rest")
    background_label = 0
    ignore_labels = (7,)

    all_meta = {}

    exts = {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"}
    for fname in tqdm(sorted(os.listdir(masks_dir))):
        if os.path.splitext(fname)[1].lower() not in exts:
            continue

        mask_path = os.path.join(masks_dir, fname)
        image_id = os.path.splitext(fname)[0]  # same id as mask stem

        mask_arr = np.array(Image.open(mask_path))
        meta = extract_class_level_metadata(
            mask_arr,
            background_label=background_label,
            ignore_labels=ignore_labels,
            min_size=7,
            connectivity=1,  # 4-connectivity
        )

        meta["mask_path"] = mask_path
        all_meta[image_id] = meta

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_meta, f, indent=2, ensure_ascii=False)

    print(f"[OK] Saved metadata for {len(all_meta)} masks -> {out_json}")
