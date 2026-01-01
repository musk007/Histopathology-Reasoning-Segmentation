import os
import json
from google import genai
from google.genai import types
from PIL import Image

API_KEY = "AIzaSyB43TeThRy_jfPh0ZMPzZeodgC1C_hCy9A"
client = genai.Client(api_key=API_KEY)


IMAGES_DIR   = "/images_examples/prostate_examp"
QUERIES_JSON = "/prostate/segmentation_instructions_set1.json"
OUT_DIR      = "Gemini_Seg/prostate/set1"


json_file = json.load(open(QUERIES_JSON))

for im in os.listdir(IMAGES_DIR):
    if not im.endswith(".jpg"):
        continue

    case = im.split(".")[0]
    if case not in json_file:
        continue

    image = Image.open(os.path.join(IMAGES_DIR, im))
    regions = json_file[case]["gpt"]

    for region_id, region_data in regions.items():
        text_blocks = []

        for k, v in region_data.items():
            if isinstance(v, list):
                text_blocks.extend(v)

        prompt = (
            "Generate a segmentation mask for this image's region (ROI) described by a pathologist as follows. Make sure the generated mask is exactly the same size as the input image I provided to you, and is exactly black and white (that is no gray scale or colors allowed), it should contain a binary segmentation mask .\n\n"
            f"Case: {case}\n"
            f"Region: {region_id}\n"
            "Instructions:\n"
            + " ".join(text_blocks)
        )

        print(f"Working on {case} | region {region_id}")

        response = client.models.generate_content(
            model="gemini-3-pro-image-preview",
            config={"temperature": 0},
            contents=[prompt, image],
        )

        for part in response.parts:
            if part.inline_data is not None:
                out_name = f"{case}_region_{region_id}.png"
                part.as_image().save(os.path.join(OUT_DIR, out_name))
                print(f"Saved {out_name}")
