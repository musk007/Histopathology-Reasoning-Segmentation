import os
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

# ----------------------- Load mask as labels + RGB base -----------------------
def to_label_map_and_base(mask_path, background_colors=None):
    img = Image.open(mask_path)

    # Palette PNG → labels already encoded
    if img.mode == "P":
        label_map = np.array(img).astype(np.uint8)
        base_rgb  = np.array(img.convert("RGB"))
        return label_map, base_rgb

    # RGB(A) mask → map unique colors to IDs (keep 0 for background colors)
    if img.mode in ("RGB", "RGBA"):
        rgb = np.array(img.convert("RGB"))
        flat = rgb.reshape(-1, 3)
        uniq = np.unique(flat, axis=0)

        if background_colors is None:
            bg = {(0, 0, 0), (255, 255, 255)}
        else:
            def hex2rgb(h):
                h = h.lstrip('#')
                return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))
            bg = {hex2rgb(c) if isinstance(c, str) and str(c).startswith('#') else tuple(c)
                  for c in background_colors}

        color_to_id, nxt = {}, 1
        for col in map(tuple, uniq):
            color_to_id[col] = 0 if col in bg else nxt; nxt += (col not in bg)
        label_map = np.array([color_to_id[tuple(c)] for c in flat], dtype=np.uint8).reshape(rgb.shape[:2])
        return label_map, rgb

    # Single-channel
    arr = np.array(img).astype(np.uint8)
    vis = arr if arr.max() == 0 else (arr.astype(np.float32)/max(1, arr.max())*255).astype(np.uint8)
    base_rgb = cv2.cvtColor(vis, cv2.COLOR_GRAY2RGB)
    return arr, base_rgb


# ------------------------------ Coloring utils -------------------------------
def label_color(label):
    palette = [
        (255,  64,  64), ( 64, 220,  64), ( 64, 128, 255),
        (255, 200,  64), (255,  64, 255), ( 64, 255, 255),
        (180, 100,  30), (150,   0, 150),
        (  0, 180, 180), (180,  60,  60), ( 60, 180,  60),
    ]
    return palette[int(label) % len(palette)]  # RGB

def render_color_coded(label_map, palette, skip_labels=set()):
    """Return an RGB image where each label maps to a color from `palette`."""
    H, W = label_map.shape
    rgb = np.zeros((H, W, 3), np.uint8)
    for lab in np.unique(label_map):
        if int(lab) in skip_labels:
            continue
        rgb[label_map == lab] = palette[int(lab) % len(palette)]  # RGB
    return rgb


# ----------------------- Strict interior placement helpers --------------------
def clamp_point_for_text_and_circle(cx, cy, text, W, H, font_scale, thickness, r, pad=2):
    # text box size
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    half_w = tw // 2
    half_h = th // 2

    # need room for BOTH circle radius and text box
    margin_x = max(r, half_w) + pad
    margin_y = max(r, half_h) + pad

    cx = int(np.clip(cx, margin_x, W - 1 - margin_x))
    cy = int(np.clip(cy, margin_y, H - 1 - margin_y))
    return cx, cy

def _dt_candidates_inside(comp, topk=600):
    """Return candidate points sorted by DT value (x, y, dt_val)."""
    dt = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
    mx = cv2.dilate(dt, np.ones((3, 3), np.uint8))
    peaks = (dt == mx) & (dt > 0)
    ys, xs = np.where(peaks)
    vals = dt[ys, xs]
    order = np.argsort(-vals)
    xs, ys, vals = xs[order], ys[order], vals[order]
    if topk is not None and len(xs) > topk:
        xs, ys, vals = xs[:topk], ys[:topk], vals[:topk]
    return list(zip(xs.astype(int), ys.astype(int), vals.astype(float)))

def _text_mask(H, W, cx, cy, text, font_scale, thickness):
    """Rasterize centered text into a binary mask for containment testing."""
    tmp = np.zeros((H, W), np.uint8)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    org = (int(cx - tw // 2), int(cy + th // 2))
    cv2.putText(tmp, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 255, thickness, cv2.LINE_AA)
    return tmp

def _fit_font_to_radius(text, radius, init_font, thickness=1, max_iters=10):
    """Reduce font if needed so text fits inside circle of given radius."""
    font = init_font
    for _ in range(max_iters):
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, thickness)
        need = 0.95 * max(tw, th)  # a bit of breathing room
        if 2*radius >= need:
            return font
        font = max(0.2, font - 0.1)
    return font

def _place_number_strict(comp, text, max_font=0.5, min_font=0.2, pad=4, thickness=1):
    """
    Find (cx, cy, font_scale, radius) so BOTH:
      1) a filled circle behind the text, and
      2) the rasterized text glyphs
    lie entirely inside 'comp', and the circle is also inside image borders.
    Uses a smaller bubble than before.
    """
    H, W = comp.shape
    candidates = _dt_candidates_inside(comp, topk=600)

    for cx, cy, dtv in candidates:
        font = max_font
        while font >= min_font:
            # Smaller bubble: 0.5× text size (was ~0.7×)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, thickness)
            r_text = int(0.3 * max(tw, th))

            # Radius must fit inside component DT and image borders
            r = int(min(dtv - pad, max(6, r_text)))
            # Clamp to image borders
            r = max(6, min(r, cx, cy, W - 1 - cx, H - 1 - cy))

            # Verify circle is inside component
            circ = np.zeros_like(comp, np.uint8)
            cv2.circle(circ, (cx, cy), r, 255, -1)
            if not np.all(comp[circ == 255] == 255):
                font -= 0.1
                continue

            # Verify text glyphs inside component
            tmask = _text_mask(H, W, cx, cy, text, font, thickness)
            if not np.all(comp[tmask == 255] == 255):
                font -= 0.1
                continue

            # If clamping shrank the bubble, ensure text fits in the bubble
            font_adj = _fit_font_to_radius(text, r, font, thickness=thickness)
            return cx, cy, font_adj, r

    # Fallback: global DT peak with conservative size and border clamp
    dt = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
    _, _, _, p = cv2.minMaxLoc(dt)
    cx, cy = int(p[0]), int(p[1])
    r = int(max(6, dt[cy, cx] - pad))
    r = max(6, min(r, cx, cy, W - 1 - cx, H - 1 - cy))
    font = _fit_font_to_radius(text, r, 0.8, thickness=thickness)
    return cx, cy, font, r


# ------------------------------ Image matching -------------------------------
def find_matching_image(stem, images_dir, exts=(".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")):
    """Find an image whose basename without extension matches `stem`."""
    for ext in exts:
        cand = os.path.join(images_dir, stem + ext)
        if os.path.isfile(cand):
            return cand
    # fallback: any file starting with stem
    for ext in exts:
        hits = [p for p in os.listdir(images_dir) if p.lower().endswith(ext) and p.startswith(stem)]
        if hits:
            return os.path.join(images_dir, hits[0])
    return None


# --------- Mark largest region per label and save three visualizations --------
def mark_largest_region_per_label_and_save(
    mask_path,
    out_overlay_path,
    images_dir=None,                    # kept but unused unless you want it later
    skip_labels={3},
    min_area=5,
):
    """
    Saves ONLY:
      - out_overlay_path: numbers over the ORIGINAL mask rendering (no recoloring).
    Numbers are the CLASS IDS (lab), placed on the largest component of each class.
    Does NOT number the source image.
    Does NOT draw boundaries/contours.
    """
    label_map, base_rgb = to_label_map_and_base(mask_path)
    H, W = label_map.shape

    # Canvas: overlay on original-looking mask ONLY (no recoloring)
    overlay = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR)

    labels = [int(v) for v in np.unique(label_map) if int(v) not in skip_labels]
    labels.sort()

    for lab in labels:
        comp_mask = (label_map == lab).astype(np.uint8) * 255
        contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        # Largest component by area
        areas = [(cv2.contourArea(c), i) for i, c in enumerate(contours)]
        areas = [(a, i) for a, i in areas if a >= float(min_area)]
        if not areas:
            continue
        _, idx = max(areas, key=lambda t: t[0])
        cnt = contours[idx]

        # Build filled component for strict placement
        comp = np.zeros((H, W), np.uint8)
        cv2.drawContours(comp, [cnt], -1, 255, thickness=cv2.FILLED)

        # Place CLASS ID as the number (label-based numbering)
        cx, cy, font_scale, r = _place_number_strict(
            comp, str(lab), max_font=1.0, min_font=0.2, pad=4, thickness=1
        )
        

        text = str(lab)
        H, W = overlay.shape[:2]

        # enforce minimums (optional but recommended)
        r = max(r, 10)
        font_scale = max(font_scale, 0.45)

        # CLAMP so it never goes outside image
        cx, cy = clamp_point_for_text_and_circle(cx, cy, text, W, H, font_scale, thickness=2, r=r, pad=3)

        # now draw bubble + text
        cv2.circle(overlay, (cx, cy), r, (255, 255, 255), -1)
        cv2.circle(overlay, (cx, cy), r, (0, 0, 0), 2)

        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        org = (cx - tw // 2, cy + th // 2)

        cv2.putText(overlay, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.putText(overlay, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 2, cv2.LINE_AA)


    if not cv2.imwrite(out_overlay_path, overlay):
        raise IOError(f"Failed to write {out_overlay_path}")


# --------------------------------- Runner ------------------------------------
if __name__ == "__main__":
    root  = "WSSS4LUAD/val"
    masks_dir  = os.path.join(root, "mask")
    images_dir = os.path.join(root, "img")
    dest_dir   = os.path.join(root, "out")
    os.makedirs(dest_dir, exist_ok=True)

    exts = {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"}
    for fname in tqdm(sorted(os.listdir(masks_dir))):
        if os.path.splitext(fname)[1].lower() not in exts:
            continue
        mask_path = os.path.join(masks_dir, fname)
        stem = os.path.splitext(fname)[0]

        out_overlay = os.path.join(dest_dir, f"{stem}_overlay.png")

        mark_largest_region_per_label_and_save(
            mask_path,
            out_overlay,
            skip_labels={3},
            min_area=10
        )

print("[OK] Saved at ", dest_dir)
