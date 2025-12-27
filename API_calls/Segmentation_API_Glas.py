#!/usr/bin/env python3
import argparse
import json
import os
from PIL import Image

from google import genai


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--gemini_api_key", required=True)
    p.add_argument("--images_dir", required=True)
    p.add_argument("--queries_json", required=True)
    p.add_argument("--out_dir", required=True)

    p.add_argument("--model", default="gemini-3-pro-image-preview")
    p.add_argument("--temperature", type=float, default=0.0)

    p.add_argument("--image_ext", default=".bmp")
    return p.parse_args()


def safe_get_queries(info, region):
    # Match your current nested-structure fallbacks
    try:
        try:
            return info["regions"][region]["gpt"]["glands"][region]
        except Exception:
            return info["regions"][region]["gpt"]
    except Exception:
        return info["regions"][region]["gpt"][region]


def main():
    args = parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    client = genai.Client(api_key=args.gemini_api_key)

    with open(args.queries_json, "r", encoding="utf-8") as f:
        json_file = json.load(f)

    for im in sorted(os.listdir(args.images_dir)):
        if not im.lower().endswith(args.image_ext):
            continue

        case = os.path.splitext(im)[0]
        if case not in json_file:
            print(f"[WARN] Case {case} not found in queries JSON. Skipping.")
            continue

        info = json_file[case]
        diagnosis = info.get("diagnosis", "")

        regions = list(info.get("regions", {}).keys())
        if not regions:
            print(f"[WARN] No regions for {case}. Skipping.")
            continue

        image_path = os.path.join(args.images_dir, im)
        base_img = Image.open(image_path).convert("RGB")

        for region in regions:
            queries = safe_get_queries(info, region)

            # Important: queries must be JSON-ish in the prompt; stringify safely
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
                    out_path = os.path.join(args.out_dir, f"{region}.png")  # <--- matches your original
                    part.as_image().save(out_path)
                    print(f"[OK] Saved {out_path}")
                    saved = True
                    

            if not saved:
                print(f"[WARN] No image returned for {case} / {region}")


if __name__ == "__main__":
    main()
