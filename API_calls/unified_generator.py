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
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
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
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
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
        
        # Load all JSON files in metadata directory
        json_files = [f for f in os.listdir(self.metadata_path) 
                      if f.endswith("_num_to_bbox.json")]
        
        metadata = {}
        for jf in json_files:
            base_id = jf.replace("_num_to_bbox.json", "")
            json_path = os.path.join(self.metadata_path, jf)
            with open(json_path, "r", encoding="utf-8") as f:
                metadata[base_id] = json.load(f)
        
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
    system_msg: str,
    load_rgb: Callable,
    to_b64_png: Callable,
    additional_metadata_fn: Optional[Callable[[RegionData], Dict]] = None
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
        if isinstance(payload, dict) and region_data.region_id in payload:
            payload = payload[region_data.region_id]
        
        # Attach metadata
        if isinstance(payload, dict):
            payload.update(region_data.metadata)
            if additional_metadata_fn:
                payload.update(additional_metadata_fn(region_data))
        
        # Store results
        all_data[region_data.base_id]["regions"][region_data.region_id] = {"gpt": payload}
        
        # Save checkpoint after each successful region
        _save_checkpoint()
    
    # Final save
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2, ensure_ascii=False)
    
    print(f"[OK] Saved {len(all_data)} base image entries to {out_path}")


# Convenience functions for backward compatibility
def generate_instructions_breast_cells(images_dir, out_path, model, temp, client, system_msg, 
                                 breast_prompt, load_rgb, to_b64_png):
    """Generate instructions for breast cancer dataset."""
    loader = BreastLoader(images_dir)
    generate_instructions_unified(
        loader=loader,
        prompt_text=breast_prompt,
        out_path=out_path,
        model=model,
        temp=temp,
        client=client,
        system_msg=system_msg,
        load_rgb=load_rgb,
        to_b64_png=to_b64_png
    )


def generate_instructions_colon(csv_path, images_dir, out_path, model, temp, client, 
                               system_msg, colon_prompt, load_rgb, to_b64_png,
                               id_col="name", 
                               grade_col="grade (Sirinukunwattana et al. 2015)"):
    """Generate instructions for colon cancer dataset."""
    loader = ColonLoader(images_dir, csv_path, id_col, grade_col)
    generate_instructions_unified(
        loader=loader,
        prompt_text=colon_prompt,
        out_path=out_path,
        model=model,
        temp=temp,
        client=client,
        system_msg=system_msg,
        load_rgb=load_rgb,
        to_b64_png=to_b64_png
    )


def generate_instructions_lung(images_dir, out_path, model, temp, client, system_msg,
                               lung_prompt, load_rgb, to_b64_png, masks_dir=None):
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
    """
    loader = LungLoader(images_dir, masks_dir=masks_dir)
    generate_instructions_unified(
        loader=loader,
        prompt_text=lung_prompt,
        out_path=out_path,
        model=model,
        temp=temp,
        client=client,
        system_msg=system_msg,
        load_rgb=load_rgb,
        to_b64_png=to_b64_png
    )


def generate_instructions_prostate(images_dir, json_dir, out_path, model, temp, client,
                                   system_msg, prostate_prompt, load_rgb, to_b64_png):
    """Generate instructions for prostate cancer dataset."""
    loader = ProstateLoader(images_dir, json_dir)
    generate_instructions_unified(
        loader=loader,
        prompt_text=prostate_prompt,
        out_path=out_path,
        model=model,
        temp=temp,
        client=client,
        system_msg=system_msg,
        load_rgb=load_rgb,
        to_b64_png=to_b64_png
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

        all_data[image_id]["regions"][region_id] = {
            "gpt": region_payload,
        }
        # --- NEW: checkpoint after every successful region ---
        _save_checkpoint()

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2, ensure_ascii=False)

    print(f"[OK] Saved {len(all_data)} image entries to {out_path}")
