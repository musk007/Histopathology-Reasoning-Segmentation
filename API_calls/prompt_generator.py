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

# Google GenAI for Gemini (when USE_GEMINI=True)
try:
    from google import genai
except ImportError:
    genai = None
import pandas as pd
from prompts import system_msg, colon_prompt, prostate_prompt, breast_prompt, lung_prompt


# Gemini uses Google GenAI SDK (not OpenAI); required when USE_GEMINI=True
def _get_gemini_client(api_key):
    if genai is None:
        raise ImportError("pip install google-genai required for USE_GEMINI=True")
    return genai.Client(api_key=api_key)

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
def generate_instructions(
    dataset, 
    images_path, 
    info_path, 
    output_path, 
    gpt_model, 
    gemini_model, 
    temp, 
    prompt_text, 
    masks_dir="", 
    classinfo_json_path="",
    gpt_client=None,
    gemini_client=None,
    save_gemini_preds: bool = False,
):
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
        save_gemini_preds: If True, include Gemini predictions in output JSON (colon/prostate only)
    """
    if dataset == "colon":
        generate_instructions_colon(
            csv_path=info_path,
            images_dir=images_path,
            out_path=output_path,
            model=gpt_model,
            temp=temp,
            client=gpt_client,
            gemini_client=gemini_client,
            system_msg=system_msg,
            USE_GEMINI=True,
            GMODEL=gemini_model,
            colon_prompt=prompt_text,
            load_rgb=load_rgb,
            to_b64_png=to_b64_png,
            save_gemini_preds=save_gemini_preds,
        )
    elif dataset == "prostate":
        generate_instructions_prostate(
            images_dir=images_path,
            json_dir=info_path,
            out_path=output_path,
            model=gpt_model,
            temp=temp,
            client=gpt_client,
            gemini_client=gemini_client,
            GMODEL=gemini_model,
            system_msg=system_msg,
            USE_GEMINI=True,
            prostate_prompt=prompt_text,
            load_rgb=load_rgb,
            to_b64_png=to_b64_png,
            save_gemini_preds=save_gemini_preds,
        )
    elif dataset == "breast_cells":
        generate_instructions_breast_cells(
            images_dir=images_path,
            out_path=output_path,
            model=gpt_model,
            temp=temp,
            client=gpt_client,
            gemini_client=gemini_client,
            GMODEL=gemini_model,
            USE_GEMINI=True,
            system_msg=system_msg,
            breast_prompt=prompt_text,
            load_rgb=load_rgb,
            to_b64_png=to_b64_png,
            save_gemini_preds=save_gemini_preds,
        )
    elif dataset == "breast_bcss":
        generate_instructions_breast_bcss(
            images_dir=images_path,
            masks_dir=masks_dir,
            out_path=output_path,
            model=gpt_model,
            temp=temp,
            client=gpt_client,
            system_msg=system_msg,
            breast_prompt=prompt_text,
            load_rgb=load_rgb,
            to_b64_png=to_b64_png,
            classinfo_json_path=classinfo_json_path,
            gemini_client=gemini_client,
            GMODEL=gemini_model,
            USE_GEMINI=True,
            save_gemini_preds=save_gemini_preds,
        )
    elif dataset == "lung":
        generate_instructions_lung(
            images_dir=images_path,
            out_path=output_path,
            model=gpt_model,
            temp=temp,
            client=gpt_client,
            gemini_client=gemini_client,
            GMODEL=gemini_model,
            USE_GEMINI=True,
            system_msg=system_msg,
            lung_prompt=prompt_text,
            load_rgb=load_rgb,
            to_b64_png=to_b64_png,
            save_gemini_preds=save_gemini_preds,
        )
    else:
        raise ValueError(f"Invalid dataset: {dataset}")


# ------------------------------
# CLI entry point
# ------------------------------
if __name__ == "__main__":
    import argparse
    prompts_map = {
        "colon": colon_prompt,
        "prostate": prostate_prompt,
        "breast_cells": breast_prompt,
        "breast_bcss": breast_prompt,
        "lung": lung_prompt,
    }
    parser = argparse.ArgumentParser(description="Generate segmentation instructions for histopathology datasets.")
    parser.add_argument("--dataset", required=True, choices=list(prompts_map.keys()),
                        help="Dataset: colon | prostate | breast_cells | breast_bcss | lung")
    parser.add_argument("--images_path", required=True, help="Path to directory containing images")
    parser.add_argument("--info_path", required=True,
                        help="CSV path for colon, JSON dir for prostate; unused for breast/lung (use . for placeholder)")
    parser.add_argument("--output_path", required=True, help="Full output JSON file path")
    parser.add_argument("--masks_dir", default="", help="Masks directory (for breast_bcss, lung)")
    parser.add_argument("--classinfo_path", default="",
                        help="Classinfo JSON path (for breast_bcss)")
    parser.add_argument("--save_gemini_preds", action="store_true",
                        help="Include Gemini predictions in output JSON")
    parser.add_argument("--gpt_key", default="", help="API key for GPT")
    parser.add_argument("--gemini_key", default="", help="API key for Gemini")
    parser.add_argument("--gpt_model", default="gpt-5.1", help="GPT model to use")
    parser.add_argument("--gemini_model", default="gemini-3-pro-preview", help="Gemini model to use")
    parser.add_argument("--temp", type=float, default=0, help="Temperature for API")
    args = parser.parse_args()

    # -------------------
    # Creating API clients (keys from CLI or env)
    # -------------------
    gpt_key = args.gpt_key or os.environ.get("GPT_API_KEY", "")
    gemini_key = args.gemini_key or os.environ.get("GEMINI_API_KEY", "")
    if not gpt_key:
        raise ValueError("GPT API key required: pass --gpt_key or set GPT_API_KEY env var")
    client = OpenAI(api_key=gpt_key)
    gemini_client = _get_gemini_client(gemini_key) if gemini_key else None
    if not gemini_client and args.save_gemini_preds:
        print("[WARN] Gemini key not provided; USE_GEMINI will need client. Some datasets may fail.")

    generate_instructions(
        dataset=args.dataset,
        images_path=args.images_path,
        info_path=args.info_path,
        output_path=args.output_path,
        gpt_model=args.gpt_model,
        gemini_model=args.gemini_model,
        temp=args.temp,
        prompt_text=prompts_map[args.dataset],
        masks_dir=args.masks_dir,
        classinfo_json_path=args.classinfo_path,
        gpt_client=client,
        gemini_client=gemini_client,
        save_gemini_preds=args.save_gemini_preds,
    )
