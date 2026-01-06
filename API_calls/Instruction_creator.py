#!/usr/bin/env python3
# run_api_calls.py
import os, io, json, base64, glob, re, argparse
from typing import Any, Dict, Optional, List
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

from tqdm import tqdm
from openai import OpenAI

# -----------------------------
# Shared helpers
# -----------------------------
def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()

def load_rgb(path: str) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")

def to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def to_b64_png_sanitized(pil_img: Image.Image, png_optimize: bool = True) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", optimize=png_optimize)
    return base64.b64encode(buf.getvalue()).decode("ascii")

def _extract_json(s: str):
    if not s:
        return None
    s = s.strip()
    if s.startswith("{") and s.endswith("}"):
        return json.loads(s)
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL)
    if m:
        return json.loads(m.group(1))
    m = re.search(r"(\{.*\})", s, flags=re.DOTALL)
    if m:
        return json.loads(m.group(1))
    return None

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

def ensure_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)

# -----------------------------
# Gemini (optional)
# -----------------------------
GMODEL_DEFAULT = "gemini-3-pro-preview"

def gemini_classify_text(gemini_client, gemini_model: str, text: str, classes: List[str]) -> dict:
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
        contents=[{"role": "user", "parts": [{"text": prompt}]}],
    )
    raw = (getattr(resp, "text", None) or "").strip()
    obj = _extract_json(raw)
    if obj is None:
        print("[GEMINI WARN] Non-JSON/empty response. Raw:\n", raw[:500])
        return {"predicted_class": None, "confidence": None, "rationale": "Non-JSON response", "raw": raw}
    return obj

# -----------------------------
# GPT regeneration helper (used by colon/breast)
# -----------------------------
def gpt_regen_one_region_repair_min(
    client: OpenAI,
    SYSTEM_MSG: str,
    MODEL: str,
    temp: float,
    image_id: str,
    region_id: str,
    expected_class: str,
    he_b64: str,
    mask_b64: str,
    prev_region_obj: dict,
    gemini_pred: Optional[str] = None,
) -> dict:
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
    "diagnosis": "...",
    "Histological Reasoning": ["..."]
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

# -----------------------------
# Subcommand: COLON (multi binary masks per image + optional Gemini check)
# -----------------------------
COLON_CLASSES_DEFAULT = [
    "adenomatous",
    "healthy",
    "moderately differentiated",
    "moderately-to-poorly differentated",
    "poorly differentiated",
]

def run_colon(args):
    SYSTEM_MSG = read_text(args.system_msg_path)
    USER_INSTRUCTIONS = read_text(args.user_instructions_path)

    with open(args.json_path, "r", encoding="utf-8") as f:
        info = json.load(f)

    client = OpenAI(api_key=args.gpt_api_key)

    gemi_client = None
    if args.use_gemini:
        if not args.gemini_api_key:
            raise ValueError("--gemini_api_key is required when --use_gemini is set")
        from google import genai
        gemi_client = genai.Client(api_key=args.gemini_api_key)

    MODEL = args.model
    temp = args.temperature
    MAX_RETRIES = args.max_retries
    classes = args.classes if args.classes else COLON_CLASSES_DEFAULT

    all_data = {}

    for fl in tqdm(sorted(os.listdir(args.images_dir))):
        if not fl.lower().endswith((".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff")):
            continue

        image_id = os.path.splitext(fl)[0]
        image_fp = os.path.join(args.images_dir, fl)

        mask_pattern = os.path.join(args.masks_dir, f"{image_id}_query_mask_*.png")
        mask_files = sorted(glob.glob(mask_pattern))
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

            prompt_text = USER_INSTRUCTIONS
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
            gemini_preds = []

            if args.use_gemini and expected_class:
                for attempt in range(MAX_RETRIES + 1):
                    region_text = flatten_region_text(cur_obj)
                    pred = gemini_classify_text(gemi_client, args.gemini_model, region_text, classes)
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

            out_entry = {"gpt": cur_obj}
            if args.use_gemini and expected_class:
                out_entry["gemini_pred_history"] = gemini_preds

            all_data[image_id]["regions"][region_id] = out_entry

    ensure_dir(args.out_path)
    with open(args.out_path, "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2, ensure_ascii=False)
    print(f"[OK] Saved {len(all_data)} image entries to {args.out_path}")

# -----------------------------
# Subcommand: PROSTATE (single numbered mask per image)
# -----------------------------
PROSTATE_LABEL_ID_TO_NAME = {
    0: "Benign tissue",
    1: "Grade 3 tumor tissue",
    2: "Grade 4 tumor tissue",
    3: "Grade 5 tumor tissue",
}

def run_prostate(args):
    SYSTEM_MSG = read_text(args.system_msg_path)
    USER_INSTRUCTIONS = read_text(args.user_instructions_path)

    client = OpenAI(api_key=args.gpt_api_key)

    all_data = {}

    for fl in tqdm(sorted(os.listdir(args.images_dir))):
        if not fl.lower().endswith((".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff")):
            continue

        stem = os.path.splitext(fl)[0]
        image_id = stem
        image_fp = os.path.join(args.images_dir, fl)

        mask_fp = os.path.join(args.masks_dir, f"mask_{stem}.png")
        if not os.path.exists(mask_fp):
            # fallback glob if extension differs
            cands = sorted(glob.glob(os.path.join(args.masks_dir, f"mask_{stem}.*")))
            if not cands:
                print(f"[WARN] No mask found for {stem} at {mask_fp}")
                continue
            mask_fp = cands[0]

        he_img = load_rgb(image_fp)
        he_b64 = to_b64_png(he_img)

        mask_img = load_rgb(mask_fp)
        mask_b64 = to_b64_png(mask_img)

        bbox_json_path = os.path.join(args.masks_dir, f"{stem}_num_to_bbox.json")
        if not os.path.exists(bbox_json_path):
            print(f"[WARN] Missing bbox json: {bbox_json_path}")
            continue

        with open(bbox_json_path, "r", encoding="utf-8") as f:
            sup = json.load(f)

        region_sup = {
            "image_size": sup.get("mask_size"),
            "Gleason": sup.get("Gleason Score"),
            "ISUP": sup.get("ISUP"),
            "regions": {
                rid: {
                    "class": PROSTATE_LABEL_ID_TO_NAME.get(int(r.get("label", -1)), int(r.get("label", -1))),
                    "area": r.get("area"),
                    "bbox_xyxy": r.get("bbox_xyxy"),
                }
                for rid, r in sup.get("components", {}).items()
            }
        }

        prompt_text = USER_INSTRUCTIONS
        prompt_text += f"\n\nImage ID: {image_id}"
        prompt_text += "\n\nNumbered-region supervision (use for spatial grounding; do NOT mention numbers/bboxes in output):\n"
        prompt_text += json.dumps(region_sup, ensure_ascii=False)
        prompt_text += (
            "\nRules:\n"
            "- Use the spatial metadata above; do NOT infer location from visual salience.\n"
            "- Any spatial wording MUST be consistent with provided information about each the regions in the json file.\n"
            "- Any hierarchical phrases MUST be consistent with the Gleason and ISUP scores.\n"
        )

        resp = client.chat.completions.create(
            model=args.model,
            temperature=args.temperature,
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
        all_data[image_id] = data.get(image_id, data)

    ensure_dir(args.out_path)
    with open(args.out_path, "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2, ensure_ascii=False)
    print(f"[OK] Saved {len(all_data)} image entries to {args.out_path}")

# -----------------------------
# Subcommand: BREAST / LUNG (single overlay mask per image + optional Gemini check)
# -----------------------------


BREAST_LABEL_ID_TO_NAME = {
    1: "Invasive tumor",
    2: "Tumor-associated stroma",
    3: "In-situ tumor",
    4: "Healthy glands",
    5: "Necrosis not in-situ",
    6: "Inflamed stroma",
}

BREAST_CLASSES_DEFAULT = [
    "Invasive tumor",
    "Tumor-associated stroma",
    "In-situ tumor",
    "Healthy glands",
    "Necrosis not in-situ",
    "Inflamed stroma",
]
LUNG_LABEL_ID_TO_NAME = {
    0: "Tumor epithelium",
    1: "Tumor stroma",
    2: "Normal tissue",
}

LUNG_CLASSES_DEFAULT = [
    "Tumor epithelium",
    "Tumor stroma",
    "Normal tissue",
]

def run_breast_lung(args):
    import numpy as np  # only needed here
    if args.dataset_name == "lung":
        default_classes = LUNG_CLASSES_DEFAULT
        default_labels = LUNG_LABEL_ID_TO_NAME
    elif args.dataset_name == "breast":
        default_classes = BREAST_CLASSES_DEFAULT
        default_labels = BREAST_LABEL_ID_TO_NAME
    else:
        raise ValueError(f"Invalid dataset name: {args.dataset_name}")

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

    def load_overlay_safe(path, max_side=2048):
        im = Image.open(path).convert("RGB")   # keep overlay colors + numbers
        w, h = im.size
        if max(w, h) > max_side:
            if w >= h:
                new_w, new_h = max_side, int(h * (max_side / w))
            else:
                new_h, new_w = max_side, int(w * (max_side / h))
            im = im.resize((new_w, new_h), Image.NEAREST)
        return im

    SYSTEM_MSG = read_text(args.system_msg_path)
    USER_INSTRUCTIONS = read_text(args.user_instructions_path)

    client = OpenAI(api_key=args.gpt_api_key)

    gemi_client = None
    if args.use_gemini:
        if not args.gemini_api_key:
            raise ValueError("--gemini_api_key is required when --use_gemini is set")
        from google import genai
        gemi_client = genai.Client(api_key=args.gemini_api_key)

    MODEL = args.model
    temp = args.temperature
    MAX_RETRIES = args.max_retries
    classes = args.classes if args.classes else default_classes

    with open(args.json_path, "r", encoding="utf-8") as f:
        sup_all = json.load(f)

    all_data = {}

    for fl in tqdm(sorted(os.listdir(args.images_dir))):
        if not fl.lower().endswith((".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff")):
            continue

        stem = os.path.splitext(fl)[0]
        image_id = stem
        image_path = os.path.join(args.images_dir, fl)

        mask_path = os.path.join(args.masks_dir, f"{stem}_overlay.png")
        if not os.path.isfile(mask_path):
            print(f"[WARN] No overlay mask found for {stem} in {args.masks_dir}")
            continue

        he_img = load_rgb_safe(image_path, max_side=2048)
        mask_img = load_overlay_safe(mask_path, max_side=2048)
        # mask_img = load_mask_safe(mask_path, max_side=2048)
        he_b64 = to_b64_png_sanitized(he_img)
        mask_b64 = to_b64_png_sanitized(mask_img)

        if image_id not in sup_all:
            print(f"[WARN] No classwise metadata for image_id={image_id}")
            continue

        sup = sup_all[image_id]
        # You can append this to the prompt if you want grounding; leaving minimal by default:
        region_sup = {
            "image_size": sup.get("mask_size"),
            "classes": {
                rid: {
                    "class": default_labels.get(int(r.get("label",-1)), int(r.get("label",-1))),
                    "adjacent_classes": r.get("adjacent_classes", []),
                }
                for rid, r in sup.get("classes", {}).items()
            }
        }

        prompt_text = USER_INSTRUCTIONS + f"\n\nImage ID: {image_id}"
        prompt_text += "\n\nNumbered-region supervision (use for spatial grounding; do NOT mention numbers/bboxes in output):\n"
        prompt_text += json.dumps(region_sup, ensure_ascii=False)
        prompt_text += (
            "\nRules:\n"
            "- Use the spatial metadata above; do NOT infer location from visual salience.\n"
            "- Any spatial/dimensional wording MUST be consistent with provided information about each the regions in the json file.\n"
        )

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
        gpt_img = data.get(image_id, data)  # { "1": {...}, "2": {...}, ... } expected

        gemini_preds = None
        if args.use_gemini:
            gemini_preds = {}
            for region_id, region_obj in gpt_img.items():
                expected_class = region_obj.get("diagnosis")
                if expected_class is None:
                    raise ValueError(f"No expected 'diagnosis' for region {region_id} in image {image_id}")

                cur_obj = region_obj
                for attempt in range(MAX_RETRIES + 1):
                    region_text = flatten_region_text(cur_obj)
                    pred = gemini_classify_text(gemi_client, args.gemini_model, region_text, classes)
                    gemini_preds[str(region_id)] = pred

                    if (pred.get("predicted_class") or "").strip() == (expected_class or "").strip():
                        break

                    if attempt < MAX_RETRIES:
                        cur_obj = gpt_regen_one_region_repair_min(
                            client=client,
                            SYSTEM_MSG=SYSTEM_MSG,
                            MODEL=MODEL,
                            temp=temp,
                            image_id=image_id,
                            region_id=str(region_id),
                            expected_class=expected_class,
                            he_b64=he_b64,
                            mask_b64=mask_b64,
                            prev_region_obj=cur_obj,
                            gemini_pred=pred.get("predicted_class"),
                        )
                        cur_obj["diagnosis"] = expected_class

                gpt_img[region_id] = cur_obj

        all_data[image_id] = {"gpt": gpt_img}
        if args.use_gemini:
            all_data[image_id]["gemini_pred"] = gemini_preds

    ensure_dir(args.out_path)
    with open(args.out_path, "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2, ensure_ascii=False)
    print(f"[OK] Saved {len(all_data)} image entries to {args.out_path} (use_gemini={args.use_gemini})")

# -----------------------------
# CLI
# -----------------------------
def build_parser():
    p = argparse.ArgumentParser("Unified runner (colon/prostate/breast)")
    sub = p.add_subparsers(dest="cmd", required=True)

    # ---- colon ----
    c = sub.add_parser("colon")
    c.add_argument("--images_dir", required=True)
    c.add_argument("--masks_dir", required=True)
    c.add_argument("--json_path", required=True)
    c.add_argument("--out_path", required=True)
    c.add_argument("--system_msg_path", required=True)
    c.add_argument("--user_instructions_path", required=True)
    c.add_argument("--gpt_api_key", required=True)
    c.add_argument("--model", default="gpt-5.1")
    c.add_argument("--temperature", type=float, default=0)
    c.add_argument("--use_gemini", action="store_true")
    c.add_argument("--gemini_api_key", default=None)
    c.add_argument("--gemini_model", default=GMODEL_DEFAULT)
    c.add_argument("--max_retries", type=int, default=2)
    c.add_argument("--classes", nargs="*", default=None)  # optional override

    # ---- prostate ----
    pr = sub.add_parser("prostate")
    pr.add_argument("--images_dir", required=True)
    pr.add_argument("--masks_dir", required=True)
    pr.add_argument("--out_path", required=True)
    pr.add_argument("--system_msg_path", required=True)
    pr.add_argument("--user_instructions_path", required=True)
    pr.add_argument("--gpt_api_key", required=True)
    pr.add_argument("--model", default="gpt-5.1")
    pr.add_argument("--temperature", type=float, default=0)

    # ---- breast ----
    for name in ("breast", "lung"):
        b = sub.add_parser(name)
        b.set_defaults(dataset_name=name)  # auto-set based on subcommand:
        
        b.add_argument("--dataset_name", required=True)
        b.add_argument("--images_dir", required=True)
        b.add_argument("--masks_dir", required=True)
        b.add_argument("--json_path", required=True)
        b.add_argument("--out_path", required=True)
        b.add_argument("--system_msg_path", required=True)
        b.add_argument("--user_instructions_path", required=True)
        b.add_argument("--gpt_api_key", required=True)
        b.add_argument("--model", default="gpt-5.1")
        b.add_argument("--temperature", type=float, default=0)
        b.add_argument("--use_gemini", action="store_true")
        b.add_argument("--gemini_api_key", default=None)
        b.add_argument("--gemini_model", default=GMODEL_DEFAULT)
        b.add_argument("--max_retries", type=int, default=2)
        b.add_argument("--classes", nargs="*", default=None)  # optional override

    return p

def main():
    args = build_parser().parse_args()
    if args.cmd == "colon":
        run_colon(args)
    elif args.cmd == "prostate":
        run_prostate(args)
    elif args.cmd == "breast":
        run_breast_lung(args)
    elif args.cmd == "lung":
        run_breast_lung(args)
    else:
        raise ValueError(args.cmd)

if __name__ == "__main__":
    main()
