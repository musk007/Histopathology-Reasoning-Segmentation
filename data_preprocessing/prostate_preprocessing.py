import os, json, glob
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm

# If you use these elsewhere, keep them; otherwise remove.
from skimage.measure import label as sk_label, regionprops  # not used below, but ok if needed elsewhere

# ------------------------ COLOR -> CLASS ID --------------------------
# IMPORTANT: set these to EXACT colors in your saved RGB masks.
COLOR_TO_ID = {
    (0, 255, 0): 0,       # Benign
    (0, 0, 255): 1,       # Grade 3
    (255, 255, 0): 2,     # Grade 4
    (255, 0, 0): 3,       # Grade 5
}
BACKGROUND_COLORS_DEFAULT = {(0, 0, 0), (255, 255, 255)}  # optional

# ------------------------ Mask Loading -------------------------------

def to_label_map_and_base(mask_path_or_img, background_colors=None, debug=False):
    """
    Returns (label_map: HxW uint8, 0..K, and base_rgb: HxWx3 uint8 for visual).
    Handles palette PNGs, RGB masks, and single-channel masks.
    """
    img = Image.open(mask_path_or_img) if isinstance(mask_path_or_img, (str, bytes, os.PathLike)) else mask_path_or_img

    if isinstance(img, Image.Image):
        # Palette PNG: values already represent labels
        if img.mode == "P":
            label_map = np.array(img).astype(np.uint8)
            base_rgb  = np.array(img.convert("RGB"))
            if debug:
                print(f"[DEBUG] Palette mask -> unique labels: {np.unique(label_map)}")
            return label_map, base_rgb

        # RGB(A): map colors to fixed class IDs (preserves labeling)
        if img.mode in ("RGB", "RGBA"):
            rgb = np.array(img.convert("RGB"))
            flat = rgb.reshape(-1, 3)

            if background_colors is None:
                bg = set(BACKGROUND_COLORS_DEFAULT)
            else:
                def hex2rgb(h):
                    h = h.lstrip('#')
                    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))
                bg = {hex2rgb(c) if isinstance(c, str) and str(c).startswith('#') else tuple(c)
                      for c in background_colors}

            # Map each pixel color -> class id, unknown non-bg colors -> 0 by default
            # (You can change unknown handling if needed.)
            label_flat = np.zeros((flat.shape[0],), dtype=np.uint8)
            for i, c in enumerate(map(tuple, flat)):
                if c in bg:
                    label_flat[i] = 0
                else:
                    label_flat[i] = COLOR_TO_ID.get(c, 0)

            label_map = label_flat.reshape(rgb.shape[:2]).astype(np.uint8)

            if debug:
                uniq_cols = np.unique(flat, axis=0)
                print(f"[DEBUG] RGB mask -> unique colors: {list(map(tuple, uniq_cols))[:20]} ...")
                print(f"[DEBUG] RGB mask -> unique labels after mapping: {sorted(np.unique(label_map).tolist())}")
            return label_map, rgb

        # Grayscale-like
        arr = np.array(img)
    else:
        arr = np.asarray(img)

    # Single-channel
    arr_u8 = arr.astype(np.uint8)
    uniq_vals = np.unique(arr_u8)
    if set(uniq_vals.tolist()).issubset({0, 1}):
        label_map = arr_u8
        vis = arr_u8 * 255
    elif set(uniq_vals.tolist()).issubset({0, 255}):
        label_map = (arr_u8 > 0).astype(np.uint8)
        vis = arr_u8
    else:
        label_map = arr_u8
        vis = arr_u8 if arr_u8.max() == 0 else (arr_u8.astype(np.float32)/max(1, arr_u8.max())*255).astype(np.uint8)

    base_rgb = cv2.cvtColor(vis, cv2.COLOR_GRAY2RGB)
    if debug:
        print(f"[DEBUG] Grayscale mask -> labels: {sorted(np.unique(label_map))}")
    return label_map, base_rgb


def distance_transform_centroid(binary_mask_0_255):
    """Return a visually nice center (cx, cy) via distance transform."""
    dt = cv2.distanceTransform(binary_mask_0_255, cv2.DIST_L2, 5)
    _, _, _, max_loc = cv2.minMaxLoc(dt)
    return int(max_loc[0]), int(max_loc[1])


# ------------------------ Component Enumeration -----------------------

def enumerate_components(label_map, skip_labels=None, min_area=0.0, per_class=False, debug=False):
    """
    Extract contours for each label and assign stable numbers.
    Returns list of dicts:
      {
        'label': int,
        'contour': np.ndarray,
        'area': float,
        'centroid': (cx,cy),
        'num': int,
        'bbox': (x, y, w, h)
      }
    """
    if skip_labels is None:
        skip_labels = {0}
    values = [int(v) for v in np.unique(label_map) if int(v) not in skip_labels]
    values.sort()
    if debug:
        print(f"[DEBUG] Will process labels (excluding {skip_labels}): {values}")

    components = []
    global_counter = 1
    per_class_counters = {}

    for val in values:
        mask_cls = (label_map == val).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask_cls, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if per_class:
            per_class_counters.setdefault(val, 1)

        kept = 0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < float(min_area):
                continue

            comp_fill = np.zeros_like(mask_cls, dtype=np.uint8)
            cv2.drawContours(comp_fill, [cnt], -1, 255, thickness=cv2.FILLED)
            cx, cy = distance_transform_centroid(comp_fill)

            if per_class:
                num = per_class_counters[val]
                per_class_counters[val] += 1
            else:
                num = global_counter
                global_counter += 1

            x, y, w, h = cv2.boundingRect(cnt)

            components.append({
                "label": int(val),
                "contour": cnt,
                "area": float(area),
                "centroid": (int(cx), int(cy)),
                "num": int(num),
                "bbox": (int(x), int(y), int(w), int(h)),
            })
            kept += 1

        if debug:
            print(f"[DEBUG] Label {val}: contours={len(contours)}, kept>={min_area} px = {kept}")

    # stable ordering: by label then top-left
    components.sort(key=lambda c: (c["label"], c["bbox"][1], c["bbox"][0]))
    return components


def label_color(label):
    """Deterministic color per label."""
    palette = [
        (255,  64,  64), ( 64, 220,  64), ( 64, 128, 255),
        (255, 200,  64), (255,  64, 255), ( 64, 255, 255),
        (180, 100,  30), (150,   0, 150),
        (  0, 180, 180), (180,  60,  60), ( 60, 180,  60),
    ]
    return palette[int(label) % len(palette)]


# ------------------------------ Drawing -------------------------------

def _ensure_write(path, img):
    ok = cv2.imwrite(path, img)
    if not ok:
        raise IOError(f"cv2.imwrite failed for: {path}")

def draw_numbers_on_mask(mask_path, out_path, components, draw_contours=True, font_scale=0.9, thickness=3):
    _, base_rgb = to_label_map_and_base(mask_path)
    canvas = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR)

    for c in components:
        color = label_color(c["label"])
        if draw_contours:
            cv2.drawContours(canvas, [c["contour"]], -1, color, 1)

        cx, cy = c["centroid"]
        text = str(c["num"])
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        org = (cx - tw // 2, cy + th // 2)
        cv2.circle(canvas, (cx, cy), max(10, th), (255, 255, 255), -1)
        cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)

    _ensure_write(out_path, canvas)


# --------------------------- Folder Pipeline --------------------------

def process_folder(
    masks_dir,
    images_dir,
    out_root,
    per_class=False,
    skip_labels=None,
    min_area=5,
    draw_contours=True,
    font_scale=0.9,
    thickness=3,
    contour_thickness=1,
    resize_image_to_mask=True,
    background_colors=None,
    debug=False,
    limit=None,
    draw_boxes=True,
):
    if skip_labels is None:
        skip_labels = {0}

    os.makedirs(out_root, exist_ok=True)
    mask_exts = (".png", ".tif", ".tiff")

    processed = 0
    for fname in tqdm(os.listdir(masks_dir)):
        if not fname.lower().endswith(mask_exts):
            continue

        mask_path = os.path.join(masks_dir, fname)
        stem = os.path.splitext(fname)[0]
        if "mask_" in stem:
            stem = stem.split("mask_")[-1]

        # Load mask -> label_map with preserved class IDs
        label_map, _ = to_label_map_and_base(mask_path, background_colors=background_colors, debug=debug)
        Hm, Wm = label_map.shape

        # Enumerate components (keeps contour + bbox + centroid)
        components = enumerate_components(
            label_map=label_map,
            skip_labels=skip_labels,
            min_area=min_area,
            per_class=per_class,
            debug=debug
        )

        out_dir = os.path.join(out_root, stem)
        os.makedirs(out_dir, exist_ok=True)
        out_mask  = os.path.join(out_dir, f"mask_{stem}.png")

        if components:
            # 1) draw numbered mask
            draw_numbers_on_mask(
                mask_path=mask_path,
                out_path=out_mask,
                components=components,
                draw_contours=draw_contours,
                font_scale=font_scale,
                thickness=thickness
            )

            # 2) save JSON: dims + num->bbox/label/centroid
            payload = {
                "mask_size": {"h": int(Hm), "w": int(Wm)},
                "components": {
                    int(c["num"]): {
                        "label": int(c["label"]),
                        "area": float(c["area"]),
                        "bbox_xyxy": {
                            "x1": int(c["bbox"][0]),
                            "y1": int(c["bbox"][1]),
                            "x2": int(c["bbox"][0] + c["bbox"][2] - 1),
                            "y2": int(c["bbox"][1] + c["bbox"][3] - 1),
                        },
                        "centroid": {
                            "cx": int(c["centroid"][0]),
                            "cy": int(c["centroid"][1]),
                        },
                    }
                    for c in components
                }
            }

            bbox_json_path = os.path.join(out_dir, f"{stem}_num_to_bbox.json")
            with open(bbox_json_path, "w") as f:
                json.dump(payload, f, indent=2)

            # 3) save each connected component as its own binary mask
            for c in components:
                comp = np.zeros((Hm, Wm), dtype=np.uint8)
                cv2.drawContours(comp, [c["contour"]], -1, 255, thickness=cv2.FILLED)

                x1 = int(c["bbox"][0])
                y1 = int(c["bbox"][1])
                x2 = int(c["bbox"][0] + c["bbox"][2] - 1)
                y2 = int(c["bbox"][1] + c["bbox"][3] - 1)

                bbox_str = f"({y1}, {x1}, {y2}, {x2})"  # matches your earlier naming style
                out_comp = os.path.join(out_dir, f"{stem}_{bbox_str}_region{c['num']}.png")
                _ensure_write(out_comp, comp)

        else:
            print(f"[WARN] No components kept for {fname}. Check skip_labels={skip_labels}, min_area={min_area}.")

        processed += 1
        if limit is not None and processed >= limit:
            break



# ------------------------------ Run -----------------------------------

if __name__ == "__main__":
    ## Note that all images were copied to a single folder in the root directory
    masks_dir = "files_1/Gleason_masks_train"
    images_dir = "/all_images"
    out_root   = "/prostate_setOmarks"
    

    # START SIMPLE: don’t skip your foreground label unless you’re sure.
    process_folder(
        masks_dir=masks_dir,
        images_dir=images_dir,
        out_root=out_root,
        per_class=False,
        skip_labels={4},
        min_area=5,
        draw_contours=False,
        font_scale=2.2,
        thickness=2,
        contour_thickness=5,
        resize_image_to_mask=True,
        debug=False,
        limit=700,
        draw_boxes=False,   # <— toggle boxes on/off here
    )