# gen_queries_from_numbered_mask.py
import os, io, json, base64, glob, re
from PIL import Image
Image.MAX_IMAGE_PIXELS = None  # disable DecompressionBombError for large images
from openai import OpenAI
from tqdm import tqdm
import pandas as pd
from google import genai
import argparse

# --- IO helpers ---
def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--images_dir", required=True)
    p.add_argument("--masks_dir", required=True)
    p.add_argument("--json_path", required=True)
    p.add_argument("--out_path", required=True)

    p.add_argument("--system_msg_path", required=True)
    p.add_argument("--user_instructions_path", required=True)

    p.add_argument("--gpt_api_key", required=True)

    p.add_argument("--use_gemini", action="store_true")
    p.add_argument("--gemini_api_key", default=None)  # only needed if --use_gemini
    return p.parse_args()



def load_rgb(path: str) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")

def to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def _extract_json(s: str):
    if not s:
        return None
    s = s.strip()
    # direct JSON
    if s.startswith("{") and s.endswith("}"):
        return json.loads(s)
    # fenced block ```json ... ```
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL)
    if m:
        return json.loads(m.group(1))
    # first {...} span
    m = re.search(r"(\{.*\})", s, flags=re.DOTALL)
    if m:
        return json.loads(m.group(1))
    return None


def gemini_classify_text(gemini_client, gemini_model, text, classes):
    prompt = f"""
Classify the text into exactly ONE of these classes:
{classes}

Return JSON ONLY (no markdown, no extra text):
{{"predicted_class":"...", "confidence":0-1, "rationale":"one short sentence"}}

Text:
{text}
""".strip()

    resp = gemini_client.models.generate_content(
        model=gemini_model,
        contents=[{"role":"user","parts":[{"text": prompt}]}],
    )

    raw = (getattr(resp, "text", None) or "").strip()

    obj = _extract_json(raw)
    if obj is None:
        # debug + safe fallback
        print("[GEMINI WARN] Non-JSON/empty response. Raw:\n", raw[:500])
        return {"predicted_class": None, "confidence": None, "rationale": "Non-JSON response", "raw": raw}

    return obj

def flatten_region_text(region_obj: dict) -> str:
    parts = []
    for k, v in region_obj.items():
        if k == "diagnosis":
            continue
        if isinstance(v, list):
            parts.extend([str(x) for x in v])
        elif isinstance(v, str):
            parts.append(v)
    return " ".join(parts).strip()

MAX_RETRIES = 2

def gpt_regen_one_region_repair_min(
    client,
    SYSTEM_MSG,
    MODEL,
    temp,
    image_id, region_id, expected_class,
    he_b64, mask_b64,
    prev_region_obj,
    gemini_pred=None
):
    repair_text = f"""
    You previously wrote segmentation instructions for region "{region_id}" in image "{image_id}".
    That region MUST describe class: {expected_class}.
    Gemini predicted: {gemini_pred}

    Rewrite to be unambiguously consistent with {expected_class}.
    Keep only informative dimensions:
    - "Histological Reasoning" is REQUIRED (exactly one string in the list).
    - Include "Spatial Reasoning" / "Hierarchical Reasoning" / "Ambiguity Reasoning" ONLY if they add distinct disambiguation value.
    - Omit unused keys entirely (do NOT output empty lists).

    Return JSON ONLY with this schema:
    {{
    "{region_id}": {{
        "diagnosis": "Benign" | "Grade 3" | "Grade 4" | "Grade 5",
        "Histological Reasoning": ["..."]
        // optionally include any of:
        // "Spatial Reasoning": ["..."],
        // "Hierarchical Reasoning": ["..."],
        // "Ambiguity Reasoning": ["..."]
    }}
    }}

    Previous region output (fix it):
    {json.dumps(prev_region_obj, ensure_ascii=False)}
    """.strip()

    r = client.chat.completions.create(
        model=MODEL,
        temperature=temp,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_MSG},
            {"role": "user", "content": [
                {"type": "text", "text": repair_text},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{he_b64}"}},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{mask_b64}"}},
            ]},
        ],
    )

    out = json.loads(r.choices[0].message.content)

    if str(region_id) in out:
        return out[str(region_id)]
    if image_id in out and str(region_id) in out[image_id]:
        return out[image_id][str(region_id)]
    raise ValueError(f"Bad regen JSON keys: {list(out.keys())}")



CLASSES = ["adenomatous",
            "healthy",
            "moderately differentiated",
            "moderately-to-poorly differentated",
            "poorly differentiated"]


# --- CONFIG ---


GMODEL    = "gemini-3-pro-preview"
MODEL        = "gpt-5.1"
temp         = 0

# -------------------
# MAIN
# -------------------
def main(args):
    # prompts
    SYSTEM_MSG = read_text(args.system_msg_path)
    USER_INSTRUCTIONS = read_text(args.user_instructions_path)

    # metadata json
    with open(args.json_path, "r", encoding="utf-8") as f:
        info = json.load(f)

    # clients
    client = OpenAI(api_key=args.gpt_api_key)

    gemi_client = None
    if args.use_gemini:
        if not args.gemini_api_key:
            raise ValueError("--gemini_api_key is required when --use_gemini is set")
        gemi_client = genai.Client(api_key=args.gemini_api_key)

    all_data = {}

    for fl in tqdm(sorted(os.listdir(args.images_dir))):
        if not fl.lower().endswith(".bmp"):
            continue

        image_id  = os.path.splitext(fl)[0]
        image_fp  = os.path.join(args.images_dir, fl)

        mask_pattern = os.path.join(args.masks_dir, f"{image_id}_query_mask_*.png")
        mask_files   = sorted(glob.glob(mask_pattern))
        if not mask_files:
            print(f"[WARN] No target masks found for {image_id} at {mask_pattern}")
            continue

        all_data.setdefault(image_id, {"diagnosis": None, "regions": {}})

        he_img = load_rgb(image_fp)
        he_b64 = to_b64_png(he_img)

        for mfp in mask_files:
            region_id = os.path.splitext(os.path.basename(mfp))[0]

            meta = info.get(image_id, {}).get(region_id)
            if meta is None:
                print(f"[WARN] No info entry for {image_id} / {region_id}")
                continue

            expected_class = (meta.get("diagnosis") or "").strip()

            
            prompt_text  = USER_INSTRUCTIONS
            prompt_text += f"\n\nImage ID: {image_id}"
            prompt_text += f"\nRegion key to use in your JSON output: {region_id}"
            if expected_class:
                prompt_text += f"\nCase context (overall diagnosis/grade): {expected_class}"
                if all_data[image_id]["diagnosis"] is None:
                    all_data[image_id]["diagnosis"] = expected_class

            spatial = {
                "image_size_wh": meta.get("image_size_wh"),
                "bbox_xyxy": meta.get("bbox_xyxy"),
                "centroid_xy": meta.get("centroid_xy"),
                "quadrant": meta.get("quadrant"),
                "edge_contact": meta.get("edge_contact"),
                "mask_area_ratio": meta.get("mask_area_ratio"),
                "fill_ratio_in_bbox": meta.get("fill_ratio_in_bbox"),
            }

            prompt_text += "\n\nSpatial metadata for this ROI (authoritative):\n"
            prompt_text += json.dumps(spatial, ensure_ascii=False)
            prompt_text += (
                "\nRules:\n"
                "- Use the spatial metadata above; do NOT infer location from visual salience.\n"
                "- Any spatial wording MUST be consistent with quadrant and edge_contact.\n"
            )

            mask_img = Image.open(mfp).convert("L")
            mask_b64 = to_b64_png(mask_img)

            resp = client.chat.completions.create(
                model=MODEL,
                temperature=temp,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_MSG},
                    {"role": "user", "content": [
                        {"type": "text", "text": prompt_text},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{he_b64}"}},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{mask_b64}"}},
                    ]},
                ],
            )

            data = json.loads(resp.choices[0].message.content)
            region_payload = data.get(image_id, data)
            if isinstance(region_payload, dict) and region_id in region_payload:
                region_payload = region_payload[region_id]

            if expected_class:
                region_payload["diagnosis"] = expected_class

            cur_obj = region_payload

            # ---- OPTIONAL Gemini check/regeneration ----
            if args.use_gemini and expected_class:
                gemini_preds = []
                for attempt in range(MAX_RETRIES + 1):
                    region_text = flatten_region_text(cur_obj)
                    pred = gemini_classify_text(gemi_client, GMODEL, region_text, CLASSES)
                    gemini_preds.append(pred)

                    if (pred.get("predicted_class") or "").strip() == expected_class:
                        break

                    if attempt < MAX_RETRIES:
                        cur_obj = gpt_regen_one_region_repair_min(
                          client=client,
                          SYSTEM_MSG=SYSTEM_MSG,
                          MODEL=MODEL,
                          temp=temp,
                          image_id=image_id,
                          region_id=region_id,
                          expected_class=expected_class,
                          he_b64=he_b64,
                          mask_b64=mask_b64,
                          prev_region_obj=cur_obj,
                          gemini_pred=pred.get("predicted_class"),
                      )

                        cur_obj["diagnosis"] = expected_class

                all_data[image_id]["regions"][region_id] = {
                    "gpt": cur_obj,
                    "gemini_history": gemini_preds,
                }
            else:
                all_data[image_id]["regions"][region_id] = {"gpt": cur_obj}

    with open(args.out_path, "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2, ensure_ascii=False)

    print(f"[OK] Saved {len(all_data)} image entries to {args.out_path}")


if __name__ == "__main__":
    args = parse_args()
    main(args)
