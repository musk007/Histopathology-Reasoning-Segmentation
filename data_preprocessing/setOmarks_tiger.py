import os
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm

def overlay_numbers_largest_per_class(mask_path, out_path,
                                     background_vals=(0, 255),
                                     base_font_frac=0.035,
                                     thickness=2):
    # --- load label map (preserve labels) ---
    m = np.array(Image.open(mask_path))
    if m.ndim == 3:  # just in case
        m = m[..., 0]
    m = m.astype(np.uint8)
    H, W = m.shape

    # --- make a VISUAL copy to draw on (keeps original mask unchanged) ---
    # If you want grayscale look:
    overlay = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)

    # all labels present
    labels = [int(x) for x in np.unique(m) if int(x) not in set(background_vals)]
    labels.sort()
    # print("current classes present : ", labels)

    def fit_font(text, target_h):
        font = 2.0
        while font >= 0.25:
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, thickness)
            if th <= target_h:
                return font, tw, th
            font -= 0.05
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.25, thickness)
        return 0.25, tw, th

    target_text_h = max(10, int(base_font_frac * min(H, W)))

    for lab in labels:
        binm = (m == lab).astype(np.uint8)

        n, cc, stats, cents = cv2.connectedComponentsWithStats(binm, connectivity=8)
        if n <= 1:
            continue

        # pick largest component (skip background index 0)
        areas = stats[1:, cv2.CC_STAT_AREA]
        idx = 1 + int(np.argmax(areas))

        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        h = int(stats[idx, cv2.CC_STAT_HEIGHT])

        cx = int(cents[idx][0])
        cy = int(cents[idx][1])

        text = str(lab)

        font, tw, th = fit_font(text, target_text_h)

        # clamp text fully inside image
        # white circle behind text (readable)
        r = max(8, int(0.6 * max(tw, th)))

        # clamp CENTER accounting for BOTH circle radius and text size
        cx, cy = clamp_center_for_circle_and_text(cx, cy, tw, th, r, W, H, pad=3)

        # compute origin from clamped center (keeps text inside by construction)
        org_x = cx - tw // 2
        org_y = cy + th // 2

        cv2.circle(overlay, (cx, cy), r, (255, 255, 255), -1)
        cv2.circle(overlay, (cx, cy), r, (0, 0, 0), 2)  # optional outline for visibility

        # draw number (optional stroke + fill for contrast)
        cv2.putText(overlay, text, (org_x, org_y),
                    cv2.FONT_HERSHEY_SIMPLEX, font,
                    (255, 255, 255), thickness + 2, cv2.LINE_AA)  # stroke
        cv2.putText(overlay, text, (org_x, org_y),
                    cv2.FONT_HERSHEY_SIMPLEX, font,
                    (0, 0, 0), thickness, cv2.LINE_AA)            # main



    cv2.imwrite(out_path, overlay)


def clamp_center_for_circle_and_text(cx, cy, tw, th, r, W, H, pad=2):
    half_w = tw // 2
    half_h = th // 2
    margin_x = max(r, half_w) + pad
    margin_y = max(r, half_h) + pad
    cx = int(np.clip(cx, margin_x, W - 1 - margin_x))
    cy = int(np.clip(cy, margin_y, H - 1 - margin_y))
    return cx, cy


# --------------------------------- Runner ------------------------------------
if __name__ == "__main__":
    split = "bcss"
    root  = f"TIGER/wsirois/roi-level-annotations/tissue-{split}"
    images_dir = os.path.join(root, "images")
    masks_dir  = os.path.join(root, "masks")
    dest_dir   = os.path.join(root, f"clamped_setOmarks_{split}")
    os.makedirs(dest_dir, exist_ok=True)

    exts = {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"}
    for fname in tqdm(sorted(os.listdir(masks_dir))):
        if os.path.splitext(fname)[1].lower() not in exts:
            continue
        mask_path = os.path.join(masks_dir, fname)
        stem = os.path.splitext(fname)[0]

        out_overlay = os.path.join(dest_dir, f"{stem}_overlay.png")

        overlay_numbers_largest_per_class(mask_path, out_overlay, background_vals=(0,7))
    print("[OK] Saved at ", dest_dir)
        # break