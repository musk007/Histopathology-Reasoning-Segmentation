from PIL import Image
import numpy as np
import os

from scipy import ndimage
from skimage.measure import regionprops
from skimage.morphology import remove_small_holes, remove_small_objects

# -------------------
# CONFIG
# -------------------
root = "/GlaS/Warwick_QU_Dataset"
imgs_root  = os.path.join(root, "images")
masks_root = os.path.join(root, "masks")       # adjust if needed
out_root   = os.path.join(root, "extracted_glands")
os.makedirs(out_root, exist_ok=True)

mask_ext = ".bmp"   # ".bmp" or ".png" depending on your dataset

export_mode = "diverse"   # "diverse" or "all"
use_255     = True        # True -> {0,255}, False -> {0,1}
max_outputs = 4           # only used in "diverse" mode

# NEW: largest-k outputs
save_largest_k = True
largest_k = 1  # e.g., 1, 2, 3 ...


# -------------------
# CONNECTIVITY: 4-neighborhood (prevents diagonal touching glands from merging)
# -------------------
CROSS_4 = np.array([[0,1,0],
                    [1,1,1],
                    [0,1,0]], dtype=np.uint8)


def keep_largest_k_components(mask_arr, k=1):
    """
    Keeps the top-k largest connected components (by area) in a binary-ish mask.
    Uses 4-connectivity (CROSS_4) to avoid diagonal merging.
    Returns: (output_mask_255, topk_labels)
    """
    binary_mask = (mask_arr > 0).astype(np.uint8)

    labeled_mask, num_components = ndimage.label(binary_mask, structure=CROSS_4)

    areas = ndimage.sum(binary_mask, labeled_mask, index=range(1, num_components + 1))
    if len(areas) == 0:
        return np.zeros_like(mask_arr, dtype=np.uint8), []

    topk = min(k, len(areas))
    topk_indices = (np.argsort(areas)[-topk:] + 1).astype(int)

    output_mask = np.isin(labeled_mask, topk_indices).astype(np.uint8) * 255
    return output_mask, topk_indices.tolist()


def label_components_clean(binary01: np.ndarray):
    """
    Clean separation labeling:
    - input binary 0/1
    - returns labeled cc (1..N) using 4-connectivity
    """
    cc, n = ndimage.label(binary01.astype(np.uint8), structure=CROSS_4)
    return cc, n


for im in sorted(os.listdir(imgs_root)):
    if im.startswith("."):
        continue
    if not im.lower().endswith(".bmp"):  # images are bmp in your code
        continue

    stem = os.path.splitext(im)[0]
    case_folder = os.path.join(out_root, stem)
    os.makedirs(case_folder, exist_ok=True)

    mask_path = os.path.join(masks_root, f"{stem}_anno{mask_ext}")
    if not os.path.exists(mask_path):
        print(f"[WARN] Mask not found for {stem}: {mask_path}")
        continue

    # -------------------
    # LOAD + BINARIZE
    # -------------------
    mask_np = np.array(Image.open(mask_path))
    if mask_np.ndim == 3:
        gray01 = (mask_np.sum(axis=-1) > 0).astype(np.uint8)
    else:
        gray01 = (mask_np > 0).astype(np.uint8)

    # -------------------
    # CLEAN (NO closing -> prevents bridging gaps)
    # -------------------
    # Fill tiny holes inside glands (does NOT merge separate glands)
    binary = remove_small_holes(gray01.astype(bool), area_threshold=20)

    # Remove tiny specks (optional but helps)
    binary = remove_small_objects(binary, min_size=20)

    binary01 = binary.astype(np.uint8)

    # -------------------
    # OPTIONAL: save largest-k mask (union)
    # -------------------
    if save_largest_k:
        largest_mask_255, _ = keep_largest_k_components(binary01, k=largest_k)
        largest_out = os.path.join(case_folder, f"{stem}_query_mask_largest.png" if largest_k == 1 else f"{stem}_largest_{largest_k}.png")
        Image.fromarray(largest_mask_255.astype(np.uint8)).save(largest_out)

    # -------------------
    # LABEL USING CLEAN SEPARATION
    # -------------------
    cc, ncomp = label_components_clean(binary01)
    props = regionprops(cc)

    if not props:
        print(f"[WARN] No gland components found in {stem}. Skipping.")
        continue

    H, W = binary01.shape
    areas = np.array([p.area for p in props])
    median_area = float(np.median(areas))
    min_small_round_area = 0.7 * median_area

    # -------------------
    # CANDIDATES (same as your code)
    # -------------------
    cands = []
    for p in props:
        y, x = p.centroid
        bbox_area = max(1, (p.bbox[2]-p.bbox[0]) * (p.bbox[3]-p.bbox[1]))
        extent = p.area / bbox_area
        ecc = getattr(p, "eccentricity", 0.0)
        dist_border = min(y, x, H-1-y, W-1-x)
        cands.append({
            "label": p.label,
            "area": int(p.area),
            "ecc": float(ecc),
            "extent": float(extent),
            "centroid": (float(y), float(x)),
            "dist_border": float(dist_border),
        })

    # -------------------
    # HELPERS (same as your code)
    # -------------------
    def pick_one(pool, key, used):
        avail = [c for c in pool if c["label"] not in used]
        return max(avail, key=key) if avail else None

    def pick_min(pool, key, used):
        avail = [c for c in pool if c["label"] not in used]
        return min(avail, key=key) if avail else None

    def pick_round_small(pool, used):
        candidates = [c for c in pool
                      if c["label"] not in used and c["area"] >= min_small_round_area]
        if candidates:
            return min(candidates, key=lambda d: (d["area"], d["ecc"]))
        return pick_min(pool, key=lambda d: (d["area"], d["ecc"]), used=used)

    out_paths = []

    # -------------------
    # EXPORT ALL
    # -------------------
    if export_mode == "all":
        for i, c in enumerate(cands, 1):
            m = (cc == c["label"]).astype(np.uint8)
            m = (m * 255).astype(np.uint8) if use_255 else m
            out = os.path.join(case_folder, f"{stem}_component_{i:03d}.png")
            Image.fromarray(m).save(out)
            out_paths.append(out)

    # -------------------
    # EXPORT DIVERSE (unchanged logic)
    # -------------------
    else:
        picked, used = [], set()

        s1 = pick_one(cands, key=lambda d: d["area"], used=used)
        if s1: picked.append(s1); used.add(s1["label"])

        s2 = pick_one(cands, key=lambda d: (d["area"], d["ecc"]), used=used)
        if s2: picked.append(s2); used.add(s2["label"])

        s3 = pick_round_small(cands, used=used)
        if s3: picked.append(s3); used.add(s3["label"])

        s4 = pick_min(cands, key=lambda d: (d["dist_border"], abs(d["area"] - median_area)), used=used)
        if s4: picked.append(s4); used.add(s4["label"])

        picked = picked[:max_outputs]

        if len(picked) < max_outputs:
            for c in cands:
                if c["label"] not in used:
                    picked.append(c)
                    used.add(c["label"])
                    if len(picked) >= max_outputs:
                        break

        for i, c in enumerate(picked, 2):
            m = (cc == c["label"]).astype(np.uint8)
            m = (m * 255).astype(np.uint8) if use_255 else m
            out = os.path.join(case_folder, f"{stem}_query_mask_{i:02d}.png")
            Image.fromarray(m).save(out)
            out_paths.append(out)

    print(f"[OK] {stem}: saved {len(out_paths)} mask(s) → {case_folder}")
