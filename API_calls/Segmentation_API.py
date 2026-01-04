#!/usr/bin/env python3
import argparse
import json
import os
import io, base64
from typing import Any, Dict
import numpy as np
from PIL import Image

from google import genai


LABEL_ID_TO_NAME = {
    1: "Invasive tumor",
    2: "Tumor-associated stroma",
    3: "In-situ tumor",
    4: "Healthy glands",
    5: "Necrosis not in-situ",
    6: "Inflamed stroma",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--gemini_api_key", required=False, default=os.environ.get("GEMINI_API_KEY", ""))
    p.add_argument("--images_dir", required=True)
    p.add_argument("--queries_json", required=True)
    p.add_argument("--out_dir", required=True)

    p.add_argument("--model", default="gemini-3-pro-image-preview")
    p.add_argument("--temperature", type=float, default=0.0)

    # optional tagging / branching
    p.add_argument("--dataset", default="")  # just stored/available if you need it
    p.add_argument("--image_ext", default=".png")

    # resizing for huge images
    p.add_argument("--max_side", type=int, default=2048)

    # JSON layout selector:
    # - "regions": {case: {"regions": {region: ...}}}  (GlaS-style)
    # - "classes": {case: {"gpt": {"1": {...}, ...}}}  (class-id keys under gpt)
    p.add_argument("--layout", choices=["regions", "classes"], default="classes")

    return p.parse_args()


# ---------- safe loaders ----------
def load_rgb_safe(path, max_side=2048):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    if max(w, h) > max_side:
        if w >= h:
            new_w, new_h = max_side, int(h * (max_side / w))
        else:
            new_h, new_w = max_side, int(w * (max_side / h))
        im = im.resize((new_w, new_h), Image.LANCZOS)
    return im


def to_b64_png_sanitized(pil_img, png_optimize=True):
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", optimize=png_optimize)
    return base64.b64encode(buf.getvalue()).decode("ascii")
# -------------------------------

def build_text_blocks(region_data):
    text_blocks = []
    for k, v in region_data.items():
        if isinstance(v, list):
            text_blocks.extend(v)
    return text_blocks


def safe_get_queries_regions(info: Dict[str, Any], region: str) -> Any:
    # Match your current nested-structure fallbacks (kept)
    try:
        try:
            return info["regions"][region]["gpt"]["glands"][region]
        except Exception:
            return info["regions"][region]["gpt"]
    except Exception:
        return info["regions"][region]["gpt"][region]


def main():
    args = parse_args()
    if not args.gemini_api_key:
        raise ValueError("Missing Gemini API key. Pass --gemini_api_key or set GEMINI_API_KEY.")

    os.makedirs(args.out_dir, exist_ok=True)
    client = genai.Client(api_key=args.gemini_api_key)

    with open(args.queries_json, "r", encoding="utf-8") as f:
        json_file = json.load(f)

    for im in sorted(os.listdir(args.images_dir)):
        if not im.lower().endswith(args.image_ext.lower()):
            continue

        case = os.path.splitext(im)[0]
        if case not in json_file:
            print(f"[WARN] Case {case} not found in queries JSON. Skipping.")
            continue

        info = json_file[case]
        image_path = os.path.join(args.images_dir, im)

        # safe image load (downscale if needed)
        base_img = load_rgb_safe(image_path, max_side=args.max_side)

        # ---------------- layout: for breast and lung datasets (similar json structure) ----------------
        if args.layout in ["breast", "lung"]:
            gpt_block = info.get("gpt", {})
            if not isinstance(gpt_block, dict) or not gpt_block:
                print(f"[WARN] No 'gpt' block for {case}. Skipping.")
                continue

            for cls_id, queries in gpt_block.items():
                cls_name = LABEL_ID_TO_NAME.get(int(cls_id), str(cls_id))

                # keep your prompt EXACTLY (only fill variables)
                prompt = (
                    f"""Generate a segmentation mask for this image's region (ROI) described by a pathologist as follows. Make sure the generated mask is exactly the same size as the input image I provided to you, and is exactly black and white (that is no gray scale or colors allowed), it should contain a binary segmentation mask "{case}": {{ "diagnosis": "{cls_name}", "regions": {{ "{cls_id}": {{ "glands": {{ "{cls_id}": {{ {queries} }} }} }} }} }}"""
                )

                print(f"[INFO] Working on {case} / class {cls_id}")

                response = client.models.generate_content(
                    model=args.model,
                    config={"temperature": args.temperature},
                    contents=[prompt, base_img],
                )

                saved = False
                for part in getattr(response, "parts", []):
                    if getattr(part, "text", None) is not None:
                        print(part.text)
                    elif getattr(part, "inline_data", None) is not None:
                        out_name = f"{case}_{cls_id}.png"
                        out_path = os.path.join(args.out_dir, out_name)
                        part.as_image().save(out_path)
                        print(f"[OK] Saved {out_path}")
                        saved = True

                if not saved:
                    print(f"[WARN] No image returned for {case} / class {cls_id}")

        # ---------------- layout: prostate datase (multiple regions per json)) ----------------
        elif args.layout == "prostate":
            regions = info.get("gpt", {})
            if not isinstance(regions, dict) or not regions:
                print(f"[WARN] No 'gpt' regions for {case}. Skipping.")
                continue

            for region_id, region_data in regions.items():
                text_blocks = build_text_blocks(region_data)

                prompt = (
                    "Generate a segmentation mask for this image's region (ROI) described by a pathologist as follows. Make sure the generated mask is exactly the same size as the input image I provided to you, and is exactly black and white (that is no gray scale or colors allowed), it should contain a binary segmentation mask .\n\n"
                    f"Case: {case}\n"
                    f"Region: {region_id}\n"
                    "Instructions:\n"
                    + " ".join(text_blocks)
                )

                print(f"[INFO] Working on {case} | region {region_id}")

                response = client.models.generate_content(
                    model=args.model,
                    config={"temperature": args.temperature},
                    contents=[prompt, base_img],
                )

                saved = False
                for part in getattr(response, "parts", []):
                    if getattr(part, "text", None) is not None:
                        print(part.text)
                    elif getattr(part, "inline_data", None) is not None:
                        out_name = f"{case}_region_{region_id}.png"
                        out_path = os.path.join(args.out_dir, out_name)
                        part.as_image().save(out_path)
                        print(f"[OK] Saved {out_name}")
                        saved = True

                if not saved:
                    print(f"[WARN] No image returned for {case} / region {region_id}")

        # ---------------- layout: regions for GlaS dataset ----------------
        else:
            diagnosis = info.get("diagnosis", "")

            regions = list(info.get("regions", {}).keys())
            if not regions:
                print(f"[WARN] No regions for {case}. Skipping.")
                continue

            for region in regions:
                queries = safe_get_queries_regions(info, region)
                queries_str = json.dumps(queries, ensure_ascii=False)

                prompt = (
                    "Generate a segmentation mask for this image's region (ROI) described by a pathologist as follows. "
                    "Make sure the generated mask is exactly the same size as the input image I provided to you, and is exactly "
                    "black and white (that is no gray scale or colors allowed), it should contain a binary segmentation mask.\n\n"
                    f"\"{case}\": {{ \"diagnosis\": \"{diagnosis}\", \"regions\": {{ \"{region}\": {{ \"glands\": {{ \"{region}\": {queries_str} }} }} }} }}"
                )

                print(f"[INFO] Working on {case} / {region}")

                response = client.models.generate_content(
                    model=args.model,
                    config={"temperature": args.temperature},
                    contents=[prompt, base_img],
                )

                saved = False
                for part in getattr(response, "parts", []):
                    if getattr(part, "text", None) is not None:
                        print(part.text)
                    elif getattr(part, "inline_data", None) is not None:
                        out_path = os.path.join(args.out_dir, f"{region}.png")
                        part.as_image().save(out_path)
                        print(f"[OK] Saved {out_path}")
                        saved = True

                if not saved:
                    print(f"[WARN] No image returned for {case} / {region}")


if __name__ == "__main__":
    main()
