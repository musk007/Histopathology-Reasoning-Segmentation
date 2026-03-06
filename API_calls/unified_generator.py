"""
Unified instruction generator for histopathology datasets.
This module provides a common data loading interface for breast, colon, lung, and prostate datasets.
"""

import os
import re
import json
import glob
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass
from tqdm import tqdm
from PIL import Image
import time
from openai import BadRequestError, APIError, RateLimitError, APITimeoutError


SYSTEM_MSG = "You are a careful assistant. Only output valid JSON exactly matching the requested schema. Output JSON only—no markdown, no code fences, no extra text."

# Default classes for Gemini text classification (dataset-specific; used when USE_GEMINI=True)
COLON_CLASSES = [
    "adenomatous",
    "healthy",
    "moderately differentiated",
    "moderately-to-poorly differentated",
    "poorly differentiated",
]
PROSTATE_CLASSES = [
    "Benign",
    "Gleason grade 3 tissue",
    "Gleason grade 4 tissue",
    "Gleason grade 5 tissue",
]
BREAST_BCSS_CLASSES = [
    "invasive tumor",
    "tumor-associated stroma",
    "in-situ tumor",
    "Healthy glands",
    "necrosis not in-situ",
    "inflamed stroma",
]
LUNG_CLASSES = [
    "tumor epithelium",
    "tumor stroma",
    "normal tissue",
]

# -------------------------
# Gemini Check Functions
# -------------------------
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
        contents=prompt,
    )
    raw = (getattr(resp, "text", None) or "").strip()
    obj = _extract_json(raw)
    if obj is None:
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

def gpt_regen_one_region_repair_min(
    image_id, region_id, expected_class,
    he_b64, mask_b64,
    prev_region_obj,
    gemini_pred,
    client,
    MODEL,
    temp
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
}}
}}

Previous region output (fix it):
{json.dumps(prev_region_obj, ensure_ascii=False)}
""".strip()

    user_content = [
        {"type": "text", "text": repair_text},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{he_b64}"}},
    ]

    # Only add mask if it exists
    if mask_b64 is not None:
        user_content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{mask_b64}"}}
        )

    r = client.chat.completions.create(
        model=MODEL,
        temperature=temp,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_MSG},
            {"role": "user", "content": user_content},
        ],
    )

    out = json.loads(r.choices[0].message.content)
    if str(region_id) in out:
        return out[str(region_id)]
    if image_id in out and str(region_id) in out[image_id]:
        return out[image_id][str(region_id)]
    raise ValueError(f"Bad regen JSON keys: {list(out.keys())}")

# -------------------------
# Dataset Loaders
# -------------------------
@dataclass
class RegionData:
    """Container for region-specific data extracted from files."""
    base_id: str
    region_id: str
    label: Optional[str]
    label_name: Optional[str]
    metadata: Dict
    image_path: str


class DatasetLoader:
    """Base class for dataset-specific loaders."""
    
    def __init__(self, images_dir: str, metadata_path: Optional[str] = None):
        self.images_dir = images_dir
        self.metadata_path = metadata_path
        self._metadata_cache = None
    
    def load_metadata(self) -> Dict:
        """Load metadata from CSV/JSON if needed."""
        raise NotImplementedError
    
    def parse_filename(self, filename: str) -> Optional[RegionData]:
        """Parse filename to extract base_id, region_id, label, etc."""
        raise NotImplementedError
    
    def get_image_files(self) -> List[str]:
        """Get list of image files to process."""
        return sorted([
            f for f in os.listdir(self.images_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png")) and not f.startswith("._")
        ])


class BreastLoader(DatasetLoader):
    """Loader for breast cancer dataset."""
    
    LABEL_TO_CLASS = {
        "1": "invasive tumor",
        "2": "tumor-associated stroma",
        "3": "in-situ tumor",
        "4": "Healthy glands",
        "5": "necrosis not in-situ",
        "6": "inflamed stroma",
    }
    
    def __init__(self, images_dir: str, metadata_path: Optional[str] = None):
        super().__init__(images_dir, metadata_path)
        self._label_re = re.compile(r"_(\d+)$")
    
    def load_metadata(self) -> Dict:
        """Breast dataset doesn't use external metadata."""
        return {}
    
    def parse_filename(self, filename: str) -> Optional[RegionData]:
        """
        Parse filename like: TCGA-..._[36435,29731,38871,31236]_5.jpg
        Returns base_id, label, and class name.
        """
        stem = os.path.splitext(os.path.basename(filename))[0]
        m = self._label_re.search(stem)
        
        if not m:
            return None
        
        label_str = m.group(1)
        base_id = stem[:m.start()]
        class_name = self.LABEL_TO_CLASS.get(label_str)
        
        if class_name is None:
            return None
        
        region_id = stem
        image_path = os.path.join(self.images_dir, filename)
        
        return RegionData(
            base_id=base_id,
            region_id=region_id,
            label=label_str,
            label_name=class_name,
            metadata={"region_label": int(label_str), "region_class": class_name},
            image_path=image_path
        )


class ColonLoader(DatasetLoader):
    """Loader for colon cancer dataset."""
    
    def __init__(self, images_dir: str, metadata_path: str, 
                 id_col: str = "name", 
                 grade_col: str = "grade (Sirinukunwattana et al. 2015)"):
        super().__init__(images_dir, metadata_path)
        self.id_col = id_col
        self.grade_col = grade_col
    
    def load_metadata(self) -> Dict:
        """Load grade information from CSV."""
        if self._metadata_cache is not None:
            return self._metadata_cache
        
        import pandas as pd
        df = pd.read_csv(self.metadata_path)
        df.columns = [c.strip() for c in df.columns]
        
        if self.id_col not in df.columns:
            raise KeyError(f"'{self.id_col}' not found in CSV columns: {df.columns.tolist()}")
        if self.grade_col not in df.columns:
            raise KeyError(f"'{self.grade_col}' not found in CSV columns: {df.columns.tolist()}")
        
        diag_map = {}
        for _, row in df.iterrows():
            k = self._normalize_id(row[self.id_col])
            v = str(row[self.grade_col]).strip()
            if k and v and v.lower() != "nan":
                diag_map[k] = v
        
        self._metadata_cache = diag_map
        return diag_map
    
    def _normalize_id(self, x: str) -> str:
        x = str(x).strip()
        return os.path.splitext(x)[0]
    
    def _base_id_from_filename(self, fn: str) -> str:
        fn = os.path.splitext(os.path.basename(fn))[0]
        return fn.split("_query_mask_")[0] if "_query_mask_" in fn else fn
    
    def parse_filename(self, filename: str) -> Optional[RegionData]:
        """
        Parse filename like: train_82_query_mask_largest_contoured.png
        Returns base_id and diagnosis from CSV.
        """
        base_id = self._base_id_from_filename(filename)
        metadata = self.load_metadata()
        diagnosis = metadata.get(base_id, "")
        
        if not diagnosis:
            return None
        
        region_id = os.path.splitext(filename)[0]
        image_path = os.path.join(self.images_dir, filename)
        
        return RegionData(
            base_id=base_id,
            region_id=region_id,
            label=None,
            label_name=diagnosis,
            metadata={"diagnosis": diagnosis},
            image_path=image_path
        )


class LungLoader(DatasetLoader):
    """Loader for lung cancer dataset."""
    
    LABEL_TO_CLASS = {
        "0": "tumor epithelium",
        "1": "tumor stroma",
        "2": "normal tissue"
    }
    
    def __init__(self, images_dir: str, metadata_path: Optional[str] = None, masks_dir: Optional[str] = None):
        super().__init__(images_dir, metadata_path)
        # Kept for backward compatibility with existing call sites.
        self.masks_dir = masks_dir
        # Primary format: imageID_label.ext (e.g., 00_0.png)
        # Also supports optional "image_" prefix (e.g., image_00_0.png).
        self._name_re = re.compile(r"^(?:image_)?(\d+)_([0-9]+)$")
    
    def load_metadata(self) -> Dict:
        """Lung dataset doesn't use external metadata."""
        return {}
    
    def get_image_files(self) -> List[str]:
        """Get list of lung image files to process."""
        return sorted([
            f for f in os.listdir(self.images_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png")) and not f.startswith("._")
        ])
    
    def parse_filename(self, filename: str) -> Optional[RegionData]:
        """
        Parse image filename like:
          00_0.png or image_00_0.png
        Returns base_id="00", label_str="0", class_name="tumor epithelium".
        """
        stem = os.path.splitext(os.path.basename(filename))[0]
        m = self._name_re.match(stem)
        if not m:
            return None

        base_id = m.group(1)
        label_str = m.group(2)
        class_name = self.LABEL_TO_CLASS.get(label_str)
        if class_name is None:
            return None

        region_id = stem
        image_path = os.path.join(self.images_dir, filename)
        return RegionData(
            base_id=base_id,
            region_id=region_id,
            label=label_str,
            label_name=class_name,
            metadata={"region_label": int(label_str), "region_class": class_name},
            image_path=image_path
        )


class ProstateLoader(DatasetLoader):
    """Loader for prostate cancer dataset."""
    
    LABEL_MAP = {
        0: "Benign",
        1: "Gleason grade 3 tissue",
        2: "Gleason grade 4 tissue",
        3: "Gleason grade 5 tissue",
    }
    
    def __init__(self, images_dir: str, metadata_path: str):
        super().__init__(images_dir, metadata_path)
    
    def load_metadata(self) -> Dict:
        """Load JSON metadata for all base IDs."""
        if self._metadata_cache is not None:
            return self._metadata_cache
        
        # Load all JSON files in metadata directory (exclude macOS ._ resource forks)
        json_files = [f for f in os.listdir(self.metadata_path) 
                      if f.endswith("_num_to_bbox.json") and not f.startswith("._")]
        
        metadata = {}
        for jf in json_files:
            base_id = jf.replace("_num_to_bbox.json", "")
            json_path = os.path.join(self.metadata_path, jf)
            raw = None
            for enc in ("utf-8", "latin-1", "cp1252"):
                try:
                    with open(json_path, "r", encoding=enc) as f:
                        raw = f.read()
                    break
                except UnicodeDecodeError:
                    continue
            if raw is None:
                print(f"[WARN] Skipping {jf}: could not decode (try utf-8, latin-1, cp1252)")
                continue
            if not raw.strip():
                print(f"[WARN] Skipping {jf}: file is empty")
                continue
            try:
                metadata[base_id] = json.loads(raw)
            except json.JSONDecodeError as e:
                print(f"[WARN] Skipping {jf}: invalid JSON - {e}")
                continue
        
        self._metadata_cache = metadata
        return metadata
    
    def _extract_base_id(self, filename: str) -> str:
        stem = os.path.splitext(os.path.basename(filename))[0]
        if "_region" in stem:
            stem = stem.rsplit("_region", 1)[0]
        paren_idx = stem.find("(")
        if paren_idx != -1:
            return stem[:paren_idx].rstrip("_")
        return stem
    
    def _extract_region_number(self, filename: str) -> Optional[str]:
        stem = os.path.splitext(os.path.basename(filename))[0]
        if "_region" not in stem:
            return None
        return stem.split("_region")[-1]
    
    def parse_filename(self, filename: str) -> Optional[RegionData]:
        """
        Parse filename and lookup region info in JSON metadata.
        """
        base_id = self._extract_base_id(filename)
        region_num = self._extract_region_number(filename)
        
        if region_num is None:
            return None
        
        metadata = self.load_metadata()
        if base_id not in metadata:
            return None
        
        components = metadata[base_id].get("components", {})
        region_info = components.get(str(region_num))
        
        if not region_info:
            return None
        
        label_int = region_info.get("label")
        label_name = self.LABEL_MAP.get(label_int, f"Unknown label {label_int}")
        
        region_id = os.path.splitext(filename)[0]
        image_path = os.path.join(self.images_dir, filename)
        
        return RegionData(
            base_id=base_id,
            region_id=region_id,
            label=str(label_int) if label_int is not None else None,
            label_name=label_name,
            metadata={"diagnosis": label_name},
            image_path=image_path
        )


def generate_instructions_unified(
    loader: DatasetLoader,
    prompt_text: str,
    out_path: str,
    model: str,
    temp: float,
    client,
    gemini_client,
    GMODEL,
    system_msg: str,
    USE_GEMINI: bool,
    load_rgb: Callable,
    to_b64_png: Callable,
    additional_metadata_fn: Optional[Callable[[RegionData], Dict]] = None,
    MAX_RETRIES: int = 2,
    classes: Optional[List[str]] = None,
    save_gemini_preds: bool = False,
) -> None:
    """
    Unified instruction generation function for all datasets.
    
    Args:
        loader: Dataset-specific loader instance
        prompt_text: Base prompt text for the dataset
        out_path: Output JSON file path
        model: Model name for API
        temp: Temperature for API
        client: OpenAI client instance
        system_msg: System message for API
        load_rgb: Function to load image as RGB
        to_b64_png: Function to convert image to base64 PNG
        additional_metadata_fn: Optional function to add dataset-specific metadata to payload
         save_gemini_preds: If True and USE_GEMINI is True, include Gemini predictions in output JSON
    """
    all_data = {}
    
    # Define checkpoint save function
    def _save_checkpoint():
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_data, f, indent=2, ensure_ascii=False)
    
    # Try to resume from existing progress
    if os.path.exists(out_path):
        try:
            with open(out_path, "r", encoding="utf-8") as f:
                all_data = json.load(f) or {}
            if not isinstance(all_data, dict):
                all_data = {}
            print(f"[OK] Resumed from {out_path} ({len(all_data)} image entries)")
        except Exception as e:
            print(f"[WARN] Could not resume from {out_path}: {e}")
            all_data = {}
    
    image_files = loader.get_image_files()
    
    for filename in tqdm(image_files, total=len(image_files)):
        region_data = loader.parse_filename(filename)
        
        if region_data is None:
            print(f"[WARN] Could not parse filename: {filename}")
            continue
        
        # Initialize base_id entry if needed
        if region_data.base_id not in all_data:
            all_data[region_data.base_id] = {
                "regions": {},
                **{k: v for k, v in region_data.metadata.items() if k == "diagnosis"}
            }
        
        # Ensure regions dict exists
        all_data[region_data.base_id].setdefault("regions", {})
        
        # Skip if already processed (resume-safe)
        if region_data.region_id in all_data[region_data.base_id]["regions"]:
            continue
        
        # Load and encode image
        img = load_rgb(region_data.image_path)
        img_b64 = to_b64_png(img)
        
        # Build prompt
        prompt = prompt_text
        prompt += f"\n\nImage ID: {region_data.base_id}"
        prompt += f"\nRegion key to use in your JSON output: {region_data.region_id}"
        
        # Add label information if available
        if region_data.label and region_data.label_name:
            prompt += f"\nRegion class label (authoritative): {region_data.label} = {region_data.label_name}"
        elif region_data.label_name:
            prompt += f"\nCase grade (authoritative): {region_data.label_name}"
        
        # API call
        resp = client.chat.completions.create(
            model=model,
            temperature=temp,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                ]},
            ],
        )
        
        # Parse response
        data = json.loads(resp.choices[0].message.content)
        payload = data.get(region_data.base_id, data)

        # Colon: GPT may key by region_id instead of base_id; unwrap to get diagnosis+glands
        if isinstance(payload, dict) and "glands" not in payload and len(payload) == 1:
            sole_val = next(iter(payload.values()))
            if isinstance(sole_val, dict) and "glands" in sole_val:
                payload = sole_val

        # ---------------------------------------------------
        # 2) Gemini text-check + GPT regen per region (optional)
        # ---------------------------------------------------
        gemini_preds = None

        if USE_GEMINI:
            gemini_preds = {}
            # Use provided classes or infer from payload: colon (glands) vs prostate/other
            if classes is not None:
                gemini_classes = classes
            elif "glands" in payload and isinstance(payload.get("glands"), dict):
                gemini_classes = COLON_CLASSES
            else:
                gemini_classes = PROSTATE_CLASSES

            # Colon: payload has {"diagnosis": "...", "glands": {id: {...}}}
            # Others: payload has {region_id: {"diagnosis": "...", ...}}
            if "glands" in payload and isinstance(payload.get("glands"), dict):
                expected_class = payload.get("diagnosis")
                if expected_class is None:
                    raise ValueError(f"No expected 'diagnosis' in image {region_data.base_id}")
                regions_to_check = list(payload["glands"].items())
            else:
                regions_to_check = [(k, v) for k, v in payload.items() if isinstance(v, dict)]

            for region_id, region_obj in regions_to_check:
                if "glands" not in payload:
                    expected_class = region_obj.get("diagnosis")
                    # Fallback to metadata when GPT omits diagnosis (e.g. prostate)
                    if expected_class is None and region_data.label_name:
                        expected_class = region_data.label_name
                if expected_class is None:
                    raise ValueError(f"No expected 'diagnosis' for region {region_id} in image {region_data.base_id}")

                cur_obj = region_obj

                for attempt in range(MAX_RETRIES + 1):
                    region_text = flatten_region_text(cur_obj)
                    pred = gemini_classify_text(gemini_client, GMODEL, region_text, gemini_classes)
                    gemini_preds[str(region_id)] = pred

                    if (pred.get("predicted_class") or "").strip() == (expected_class or "").strip():
                        break

                    if attempt < MAX_RETRIES:
                        cur_obj = gpt_regen_one_region_repair_min(
                            image_id=region_data.base_id,
                            region_id=str(region_id),
                            expected_class=expected_class,
                            he_b64=img_b64,
                            mask_b64=None,
                            prev_region_obj=cur_obj,
                            client=client,
                            MODEL=model,
                            temp=temp,
                            gemini_pred=pred.get("predicted_class"),
                        )
                        cur_obj["diagnosis"] = expected_class

                if "glands" in payload:
                    payload["glands"][region_id] = cur_obj
                else:
                    payload[region_id] = cur_obj



        if isinstance(payload, dict) and region_data.region_id in payload:
            payload = payload[region_data.region_id]
        
        # Attach metadata
        if isinstance(payload, dict):
            payload.update(region_data.metadata)
            if additional_metadata_fn:
                payload.update(additional_metadata_fn(region_data))
        
        # Store results
        region_entry = {"gpt": payload}
        if save_gemini_preds and gemini_preds is not None and len(gemini_preds) > 0:
            region_entry["gemini_preds"] = gemini_preds
        all_data[region_data.base_id]["regions"][region_data.region_id] = region_entry
        
        # Save checkpoint after each successful region
        _save_checkpoint()
    
    # Final save
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2, ensure_ascii=False)
    
    print(f"[OK] Saved {len(all_data)} base image entries to {out_path}")


# Convenience functions for backward compatibility
def generate_instructions_breast_cells(images_dir, out_path, model, temp, client, system_msg, 
                                 breast_prompt, load_rgb, to_b64_png,
                                 gemini_client=None,
                                 GMODEL=None,
                                 USE_GEMINI: bool = False,
                                 save_gemini_preds: bool = False):
    """Generate instructions for breast cancer (cells) dataset."""
    loader = BreastLoader(images_dir)
    generate_instructions_unified(
        loader=loader,
        prompt_text=breast_prompt,
        out_path=out_path,
        model=model,
        temp=temp,
        client=client,
        gemini_client=gemini_client,
        GMODEL=GMODEL,
        system_msg=system_msg,
        USE_GEMINI=USE_GEMINI,
        load_rgb=load_rgb,
        to_b64_png=to_b64_png,
        classes=BREAST_BCSS_CLASSES,
        save_gemini_preds=save_gemini_preds,
    )


def generate_instructions_colon(csv_path, images_dir, out_path, model, temp, client, 
                               system_msg, colon_prompt, load_rgb, to_b64_png,
                               gemini_client,
                               USE_GEMINI,
                               GMODEL,
                               id_col="name", 
                               grade_col="grade (Sirinukunwattana et al. 2015)",
                               save_gemini_preds: bool = False,
                               ):
    """Generate instructions for colon cancer dataset."""
    loader = ColonLoader(images_dir, csv_path, id_col, grade_col)
    generate_instructions_unified(
        loader=loader,
        prompt_text=colon_prompt,
        out_path=out_path,
        model=model,
        temp=temp,
        client=client,
        gemini_client=gemini_client,
        system_msg=system_msg,
        USE_GEMINI=USE_GEMINI,
        GMODEL=GMODEL,
        load_rgb=load_rgb,
        to_b64_png=to_b64_png,
        save_gemini_preds=save_gemini_preds,
    )


def generate_instructions_lung(images_dir, out_path, model, temp, client, system_msg,
                               lung_prompt, load_rgb, to_b64_png, masks_dir=None,
                               gemini_client=None,
                               GMODEL=None,
                               USE_GEMINI: bool = False,
                               save_gemini_preds: bool = False):
    """
    Generate instructions for lung cancer dataset.
    
    Args:
        images_dir: Directory containing image files (e.g., 00.png, 01.png)
        out_path: Output JSON file path
        model: Model name for API
        temp: Temperature for API
        client: OpenAI client instance
        system_msg: System message for API
        lung_prompt: Base prompt text for lung dataset
        load_rgb: Function to load image as RGB
        to_b64_png: Function to convert image to base64 PNG
        masks_dir: Optional directory containing mask files (e.g., 00_0.jpg, 01_1.jpg).
                   If provided, processes masks to find corresponding images.
                   If None, assumes image files follow old format (image_00_0.png).
        gemini_client: Google GenAI client for instruction check (optional)
        GMODEL: Gemini model name (optional)
        USE_GEMINI: If True, run Gemini to verify instructions match expected class
        save_gemini_preds: If True, include Gemini predictions in output JSON
    """
    loader = LungLoader(images_dir, masks_dir=masks_dir)
    generate_instructions_unified(
        loader=loader,
        prompt_text=lung_prompt,
        out_path=out_path,
        model=model,
        temp=temp,
        client=client,
        gemini_client=gemini_client,
        GMODEL=GMODEL,
        system_msg=system_msg,
        USE_GEMINI=USE_GEMINI,
        load_rgb=load_rgb,
        to_b64_png=to_b64_png,
        classes=LUNG_CLASSES,
        save_gemini_preds=save_gemini_preds,
    )


def generate_instructions_prostate(
    images_dir, 
    json_dir, 
    out_path, 
    model, 
    temp, 
    client,
    gemini_client,
    GMODEL,
    system_msg, 
    USE_GEMINI,
    prostate_prompt, 
    load_rgb, 
    to_b64_png,
    save_gemini_preds: bool = False,
):
    """Generate instructions for prostate cancer dataset."""
    loader = ProstateLoader(images_dir, json_dir)
    generate_instructions_unified(
        loader=loader,
        prompt_text=prostate_prompt,
        out_path=out_path,
        model=model,
        temp=temp,
        client=client,
        gemini_client=gemini_client,
        GMODEL=GMODEL,
        system_msg=system_msg,
        USE_GEMINI=USE_GEMINI,
        load_rgb=load_rgb,
        to_b64_png=to_b64_png,
        save_gemini_preds=save_gemini_preds,
    )


# Helper functions for breast-bcss dataset
def _strip_components(class_block: dict) -> dict:
    """Return class info WITHOUT the 'components' key."""
    if not isinstance(class_block, dict):
        return {}
    return {k: v for k, v in class_block.items() if k != "components"}


def _infer_label_from_region_id(region_id: str):
    """
    Tries to infer numeric label from a filename like:
      <case>_[... ]_1   OR  ..._5
    Returns int or None.
    """
    try:
        return int(region_id.rsplit("_", 1)[-1])
    except Exception:
        return None


def generate_instructions_breast_bcss(
    images_dir,
    masks_dir,
    out_path,
    model,
    temp,
    client,
    system_msg,
    breast_prompt,
    load_rgb,
    to_b64_png,
    classinfo_json_path,   # path to class-info json (the big one with mask_size/classes)
    gemini_client=None,
    GMODEL=None,
    USE_GEMINI: bool = False,
    MAX_RETRIES: int = 2,
    save_gemini_preds: bool = False,
):
    """
    Generate instructions for breast-bcss split dataset.
    
    This function handles datasets where:
    - Images are in one directory (H&E stained)
    - Multiple mask files exist per image with pattern: <image_stem>_*.png
    - Class information is stored in a JSON file with mask_size and per-class details
    - Each region is associated with a specific class label
    
    Args:
        images_dir: Directory containing H&E images
        masks_dir: Directory containing mask files
        out_path: Output JSON file path
        model: Model name for API
        temp: Temperature for API
        client: OpenAI client instance
        system_msg: System message for API
        breast_prompt: Base prompt text for breast dataset
        load_rgb: Function to load image as RGB
        to_b64_png: Function to convert image to base64 PNG
        classinfo_json_path: Path to JSON file containing class info with mask_size and classes
        gemini_client: Google GenAI client for instruction check (optional)
        GMODEL: Gemini model name (optional)
        USE_GEMINI: If True, run Gemini to verify instructions match expected class
        MAX_RETRIES: Max regen attempts when Gemini prediction mismatches (default 2)
        save_gemini_preds: If True, include Gemini predictions in output JSON
    """
    # Label to class name mapping
    LABEL_TO_CLASS = {
        "1": "invasive tumor",
        "2": "tumor-associated stroma",
        "3": "in-situ tumor",
        "4": "Healthy glands",
        "5": "necrosis not in-situ",
        "6": "inflamed stroma",
    }

    all_data = {}
    def _save_checkpoint():
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_data, f, indent=2, ensure_ascii=False)

    if os.path.exists(out_path):
        try:
            with open(out_path, "r", encoding="utf-8") as f:
                all_data = json.load(f) or {}
            if not isinstance(all_data, dict):
                all_data = {}
            print(f"[OK] Resumed from {out_path} ({len(all_data)} image entries)")
        except Exception as e:
            print(f"[WARN] Could not resume from {out_path}: {e}")
            all_data = {}
    
    # Load class-info json (mask_size + per-class info)
    with open(classinfo_json_path, "r") as f:
        classinfo = json.load(f)

    for fl in tqdm(sorted(os.listdir(images_dir))):
        if not fl.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        stem = os.path.splitext(fl)[0]
        image_class_label = stem.split("_")[-1]

        # Extract class label from image filename (e.g., ...874_[34243,19538,38681,23646]_5 -> 5)
        image_class_label = _infer_label_from_region_id(stem)
        if image_class_label is None:
            print(f"[WARN] Could not infer class label from image filename: {fl}")
            continue
        
        # Extract base stem without the class number (for matching with masks)
        # e.g., ...874_[34243,19538,38681,23646]_5 -> ...874_[34243,19538,38681,23646]
        base_stem = stem.rsplit("_", 1)[0]
        image_id = base_stem
        images_dir = images_dir.replace("contoured", "images")
        image_fp = os.path.join(images_dir, image_id+".png")
        # breakpoint()

        # Find the specific mask for this class
        mask_filename = f"{base_stem}_{image_class_label}.png"
        mask_path = os.path.join(masks_dir, mask_filename)

        if not os.path.exists(mask_path):
            print(f"[WARN] No mask found for {stem} at {mask_path}")
            continue

        all_data.setdefault(image_id, {"diagnosis": None, "regions": {}})
        all_data[image_id].setdefault("regions", {})


        # Load HE image once
        he_img = load_rgb(image_fp)
        he_b64 = to_b64_png(he_img)

        # Pull per-case class info once
        case_classinfo = classinfo.get(image_id, {})
        case_mask_size = case_classinfo.get("mask_size", None)
        case_classes = case_classinfo.get("classes", {}) if isinstance(case_classinfo.get("classes", {}), dict) else {}

        # Process the single mask for this image
        region_id = os.path.splitext(mask_filename)[0]
        class_label = image_class_label

        # --- NEW: skip if already processed (resume-safe) ---
        if region_id in all_data[image_id]["regions"]:
            continue

        class_label_str = str(class_label)
        class_name = LABEL_TO_CLASS.get(class_label_str, class_label_str)

        # Get class info (exclude components)
        class_block = _strip_components(case_classes.get(class_label_str, {}))

        # Build prompt: ONLY prompt + ids + class label/name + class info (NO component details)
        prompt_text = breast_prompt
        prompt_text += f"\n\nImage ID: {image_id}"
        prompt_text += f"\nRegion ID: {region_id}"
        prompt_text += f"\nClass label: {class_label}"
        prompt_text += f"\nClass name: {class_name}"

        # Include class-level info (excluding components) + optional mask_size
        info_payload = {
            "mask_size": case_mask_size,
            "class_info": class_block,
        }
        prompt_text += "\n\nClass information (authoritative; components omitted):\n"
        prompt_text += json.dumps(info_payload, ensure_ascii=False)

        # Load mask
        mask_img = Image.open(mask_path).convert("L")
        mask_b64 = to_b64_png(mask_img)
        case_tag = f"{image_id} | {region_id} | {mask_filename}"
        try:
        # API call: (prompt, image, mask, info)
            resp = client.chat.completions.create(
                model=model,
                temperature=temp,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": [
                        {"type": "text", "text": prompt_text},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{he_b64}"}},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{mask_b64}"}},
                    ]},
                ],
            )

            data = json.loads(resp.choices[0].message.content)
        except BadRequestError as e:
            # 400: malformed/unsupported request for this one sample -> skip
            print(f"[SKIP][400] {case_tag} :: {e}")
            continue
        except (RateLimitError, APITimeoutError, APIError) as e:
            # transient: retry a couple times then skip
            ok = False
            for attempt in range(2):
                time.sleep(2 * (attempt + 1))
                try:
                    resp = client.chat.completions.create(
                        model=model,
                        temperature=temp,
                        response_format={"type": "json_object"},
                        messages=[
                            {"role": "system", "content": system_msg},
                            {"role": "user", "content": [
                                {"type": "text", "text": prompt_text},
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{he_b64}"}},
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{mask_b64}"}},
                            ]},
                        ],
                    )
                    data = json.loads(resp.choices[0].message.content)
                    ok = True
                    break
                except Exception:
                    pass
            if not ok:
                print(f"[SKIP][transient] {case_tag} :: {e}")
                continue

        except json.JSONDecodeError as e:
            print(f"[SKIP][json] {case_tag} :: bad JSON response :: {e}")
            continue

        region_payload = data.get(image_id, data)

        if isinstance(region_payload, dict) and region_id in region_payload:
            region_payload = region_payload[region_id]

        # Enforce label + class name
        region_payload["region_label"] = class_label
        region_payload["region_class"] = class_name

        gemini_preds = None
        if USE_GEMINI and gemini_client is not None and GMODEL is not None:
            gemini_preds = {}
            expected_class = class_name
            cur_obj = region_payload.copy()
            for attempt in range(MAX_RETRIES + 1):
                region_text = flatten_region_text(cur_obj)
                pred = gemini_classify_text(gemini_client, GMODEL, region_text, BREAST_BCSS_CLASSES)
                gemini_preds[str(region_id)] = pred
                if (pred.get("predicted_class") or "").strip() == (expected_class or "").strip():
                    break
                if attempt < MAX_RETRIES:
                    cur_obj = gpt_regen_one_region_repair_min(
                        image_id=image_id,
                        region_id=str(region_id),
                        expected_class=expected_class,
                        he_b64=he_b64,
                        mask_b64=mask_b64,
                        prev_region_obj=cur_obj,
                        gemini_pred=pred.get("predicted_class"),
                        client=client,
                        MODEL=model,
                        temp=temp,
                    )
                    cur_obj["region_class"] = expected_class
                    cur_obj["region_label"] = class_label
            region_payload = cur_obj

        region_entry = {"gpt": region_payload}
        if save_gemini_preds and gemini_preds is not None and len(gemini_preds) > 0:
            region_entry["gemini_preds"] = gemini_preds
        all_data[image_id]["regions"][region_id] = region_entry
        # --- NEW: checkpoint after every successful region ---
        _save_checkpoint()

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2, ensure_ascii=False)

    print(f"[OK] Saved {len(all_data)} image entries to {out_path}")
