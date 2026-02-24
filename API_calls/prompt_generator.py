# ------------------------------
# importing libraries
# ------------------------------
from unified_generator import (
    generate_instructions_breast_cells,
    generate_instructions_breast_bcss,
    generate_instructions_colon,
    generate_instructions_lung,
    generate_instructions_prostate
)
import os, io, json, base64
from PIL import Image
Image.MAX_IMAGE_PIXELS = None  # disable DecompressionBombError for large images
from openai import OpenAI
from tqdm import tqdm
import pandas as pd
from prompts import system_msg, colon_prompt, prostate_prompt, breast_prompt, lung_prompt

# ------------------------------
# Configurations
# ------------------------------
# --- CONFIG ---

API_KEY     = ""
MODEL       = "gpt-5.1"
temp        = 0

# Example paths - adjust as needed
IMAGES_DIR   = "path/to/images"
MASKS_DIR    = "path/to/masks"
CSV_PATH      = "GlaS/Grade.csv"
JSON_PATH     = "GlaS/masks_metadata.json"
OUT_PATH     = "DataSet_Instructions/train"
CLASSINFO_JSON_PATH = "classwise_bcss_mask_spatial_metadata.json"
client = OpenAI(api_key=API_KEY)

# ------------------------------
# Helper functions
# ------------------------------

def load_rgb(path: str) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")

def to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ------------------------------
# Main function
# ------------------------------
def generate_instructions(dataset, images_path, info_path, output_path, model, temp, prompt_text, masks_dir="", classinfo_json_path=""):
    """
    Generate instructions for the specified dataset.
    
    Args:
        dataset: One of "colon", "prostate", "breast", "lung"
        images_path: Path to directory containing images
        info_path: Path to metadata (CSV for colon, JSON directory for prostate, None for breast/lung)
        output_path: Path where output JSON will be saved
        model: Model name for API
        temp: Temperature for API
        prompt_text: The dataset-specific prompt text
    """
    if dataset == "colon":
        generate_instructions_colon(
            csv_path=info_path,
            images_dir=images_path,
            out_path=output_path,
            model=model,
            temp=temp,
            client=client,
            system_msg=system_msg,
            colon_prompt=prompt_text,
            load_rgb=load_rgb,
            to_b64_png=to_b64_png
        )
    elif dataset == "prostate":
        generate_instructions_prostate(
            images_dir=images_path,
            json_dir=info_path,
            out_path=output_path,
            model=model,
            temp=temp,
            client=client,
            system_msg=system_msg,
            prostate_prompt=prompt_text,
            load_rgb=load_rgb,
            to_b64_png=to_b64_png
        )
    elif dataset == "breast_cells":
        generate_instructions_breast_cells(
            images_dir=images_path,
            out_path=output_path,
            model=model,
            temp=temp,
            client=client,
            system_msg=system_msg,
            breast_prompt=prompt_text,
            load_rgb=load_rgb,
            to_b64_png=to_b64_png
        )
    elif dataset == "breast_bcss":
        generate_instructions_breast_bcss(
            images_dir=images_path,
            masks_dir=masks_dir,
            out_path=output_path,
            model=model,
            temp=temp,
            client=client,
            system_msg=system_msg,
            breast_prompt=prompt_text,
            load_rgb=load_rgb,
            to_b64_png=to_b64_png,
            classinfo_json_path=classinfo_json_path,
        )
    elif dataset == "lung":
        generate_instructions_lung(
            images_dir=images_path,
            out_path=output_path,
            model=model,
            temp=temp,
            client=client,
            system_msg=system_msg,
            lung_prompt=prompt_text,
            load_rgb=load_rgb,
            to_b64_png=to_b64_png
        )
    else:
        raise ValueError(f"Invalid dataset: {dataset}")


# Example usage:
if __name__ == "__main__":
    # You'll need to define your prompts somewhere
    # from prompts import colon_prompt, prostate_prompt, breast_prompt, lung_prompt
    
    # Generate instructions for colon dataset
    generate_instructions(
        dataset="colon",
        images_path=IMAGES_DIR,
        info_path=CSV_PATH,
        output_path=OUT_PATH+"/colon.json",
        model=MODEL,
        temp=temp,
        prompt_text=colon_prompt
    )

    # Generate instructions for prostate dataset
    generate_instructions(
        dataset="prostate",
        images_path=IMAGES_DIR,
        info_path=MASKS_DIR,
        output_path=OUT_PATH+"/prostate.json",
        model=MODEL,
        temp=temp,
        prompt_text=prostate_prompt
    )

    # Generate instructions for Breast-bcss dataset
    generate_instructions(
        dataset="breast_bcss",
        info_path=CSV_PATH,
        images_path=IMAGES_DIR,
        masks_dir=MASKS_DIR,
        output_path=OUT_PATH+"/breast_bcss.json",
        model=MODEL,
        temp=temp,
        prompt_text=breast_prompt,
        classinfo_json_path=CLASSINFO_JSON_PATH,
    )


    # Generate instructions for Breast-cells dataset
    generate_instructions(
        dataset="breast_cells",
        images_path=IMAGES_DIR,
        info_path=MASKS_DIR,
        output_path=OUT_PATH+"/breast_cells.json",
        model=MODEL,
        temp=temp,
        prompt_text=breast_prompt
    )

    # Generate instructions for lung dataset
    generate_instructions(
        dataset="lung",
        images_path=IMAGES_DIR,
        info_path="",  # Not used for lung
        masks_dir=MASKS_DIR,
        output_path=OUT_PATH+"/lung.json",
        model=MODEL,
        temp=temp,
        prompt_text=lung_prompt
    )
