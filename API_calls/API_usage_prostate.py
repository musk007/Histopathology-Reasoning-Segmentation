# gen_queries_from_numbered_mask.py
import os, io, json, base64
from PIL import Image
Image.MAX_IMAGE_PIXELS = None  # disable DecompressionBombError for large images
from openai import OpenAI
from tqdm import tqdm
import glob




# --- IO helpers ---
def load_rgb(path: str) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")

def to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")
# Example input describing one image and region labels you already have ---

EXAMPLE_JSON = {
    "ZT_4_A_4_13.png":{
        "1":{
            "Histological Reasoning": [
                "Identify the lowest discrete well-formed microacinar gland with round open lumen and stromal cuff, lacking fusion or cribriform architecture."
            ],
            "Spatial Reasoning": [
                "Inferior-right along the fibromuscular band adjacent to the large internal cavity."
            ],
            "Ambiguity Reasoning": [
                "The sole isolated round microgland on the lower band directly against the cavity."
            ]
        },
        "2":{
            "Histological Reasoning": [
                "The lower isolated well-formed microgland to the right of the fibromuscular band adjacent to the cavity."
            ],
            "Spatial Reasoning": [
                "Lower central fibromuscular stroma just left of the large cavity."
            ],
            "Ambiguity Reasoning": [
                "Intermediate isolated microgland between the medial and lateral counterparts along this band."
            ]
        },
        "3": {
            "Histological Reasoning": [
                "Select the leftmostdiscrete well-formed microacinar gland with round lumen and intact stromal separation, lacking fusion."
            ],
            "Spatial Reasoning": [
                "Inferior-left pocket near the peripheral edge within fibromuscular stroma."
            ],
            "Ambiguity Reasoning": [
                "Lateralmost isolated microgland among the small acini at the base."
            ]
        },
        "4": {
            "Histological Reasoning": [
                "Segment the central dilated round gland with smooth outline and intraluminal secretions, preserved stromal separation, lacking cribriform fusion."
            ],
            "Spatial Reasoning": [
                "Left-central stroma recessed within fibromuscular bundles."
            ],
            "Ambiguity Reasoning": [
                "More dilated with secretions compared with adjacent small microacini."
            ]
        },
        "5": {
            "Histological Reasoning": [
                "Select crowded but discrete well-formed glands with open lumina and intervening stroma, lacking cribriform or solid growth."
            ],
            "Spatial Reasoning": [
                "Right-central expansive epithelial rim bordering the large internal space."
            ],
            "Hierarchical Reasoning": [
                "Dominant gland-forming component occupying the right hemicore."
            ],
            "Ambiguity Reasoning": [
                "More differentiated and discrete than the fused fields on the left."
            ]
        }
    }
}
# ambiguities:

# --- Prompt (model reads numbers from mask; infers labels by color) ---
SYSTEM_MSG = (
    "You are a careful assistant. Only output valid JSON exactly matching the requested schema."
    "Output JSON only-no markdown, no code fences, no extra text."
)

USER_INSTRUCTIONS = """
You are a senior GU pathologist advising computer scientists who are building a vision-language model (VLM) for prostate adenocarcinoma grading through tissue segmentation.

Objective
- We are building a triplet dataset of (image, instruction, binary mask).
- The deployed VLM will receive ONLY: (1) an H&E image and (2) ONE instruction, and must output a BINARY MASK for the targeted region(s).
- During dataset creation, you will see the H&E image alongside a matching mask in which each tissue region of interest is color-labeled and marked with an overlaid number for supervision.

Task: 
For each numbered region in the mask, write concise, region-specific instructions that allow that tissue region to be uniquely identified and segmented using only the H&E image.

Inputs you may be given for context (may be blank in some batches)
Organ:prostate
Staining type:H&E
Magnification:40x
Image type:png
Pathology of interest:prostate adenocarcinoma
Number of images:641
Source of data:This dataset provides prostate cancer grading with region-level annotations by pathologists for various adenocarcinoma grades.. More informarion is at https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/OCYCMP

Label context (for your clinical phrasing; do not cite colors):
- multi-label mask shows one or more of the following tissue classes:
    - 0 : (green) for benign 
    - 1 : (blue) for Grade 3 adenocarcinoma
    - 2 : (yellow) for Grade 4 adenocarcinoma
    - 3 : (red) for Grade 5 adenocarcinoma
    - 4 : (white) background (to be ignored)
- Multiple regions may share the same grade within one image.

What to produce per mask
- Write ONE concise pathology instruction per reasoning dimension that uniquely identifies EACH region for segmentation.
- Prioritize brevity and information density—remove redundancy while preserving diagnostic clarity.
- Optional: include "Spatial Reasoning", "Hierarchical Reasoning", and/or "Ambiguity Reasoning" for EACH region ONLY if they add distinct disambiguation value. If included, each must contain exactly one string inside the list.
- Keep all text clinically interpretable and consistent with the region-level diagnosis.


Style requirements for the instruction text
- Use an action verb: Segment, Isolate, Identify, Select
- Use standardized pathology terminology (architecture, gland pattern, stromal context, growth pattern).
- Include implicit disambiguators so the target is distinguished from other regions.
- Be concise and information-dense. Target ~12–25 words for the Histological instruction when possible.
- Use implicit disambiguators so the target is distinguished from other regions.
- You may use negative features only when needed to separate similar grade regions; integrate naturally (e.g., “lacking/without/absent …”).

Reasoning dimensions (how to decide what to write):
- Histological Reasoning (REQUIRED) — Architecture, gland formation, luminal characteristics, stromal relationship, growth pattern. Focus on distinguishing features for the diagnosis.
- Spatial Reasoning (optional) — Qualitative position relative to anatomic landmarks: tissue edges, fibromuscular bands, stromal bundles, large cavities. Use: superior/inferior, medial/lateral, central/peripheral, abutting/adjacent, toward/along.
- Hierarchical Reasoning (optional) — Relation of region to overall tissues or dominance: largest/smallest, dominant/satellite, bulk of tumor, peripheral focus.
- Ambiguity Reasoning (optional) — How this focus contrasts with nearby look-alikes: more/less differentiated, more/less complex architecture, discrete vs confluent, glandular vs cord-like.

Disambiguators to be used when needed (integrate naturally; use more than one when needed):
- Relative size: largest/smallest/dominant among similar foci, compact vs expansive
- Anatomic landmarks: fibromuscular bands/bundles, stromal clefts, large cavities, tissue edges/margins, desmoplastic zones
- Position: quadrant (superior-left, inferior-right), relative (medial, lateral, central, peripheral), proximity (abutting, adjacent, near, along)
- Shape/extent: wedge, strip, nodule, cluster, tract, elongated, tapered, broad, compact
- Growth pattern contrast: discrete vs fused, well-formed vs poorly-formed, cribriform vs solid, glandular vs cord-like
- Relation to dominant pattern: satellite to main mass, peripheral to dominant nodule, separate from confluent areas

DO NOT:
- Mention numbers, region IDs, or mask colors in instruction text
- Fabricate numeric measurements or percentages
- Over-specify when context makes features obvious
- Repeat the same architectural features across multiple dimensions
- Provide multiple candidate instructions per field (each list must contain exactly one string when present).
- Describe features inconsistent with the provided tissue diagnosis.

DO:
- Prioritize distinctive features that enable unique identification
- Use anatomic landmarks for spatial orientation
- Employ comparative language for ambiguity dimension
- State hierarchical relationships concisely (largest, dominant, smallest)
- Write as a pathologist would describe to a colleague
- Ensure each query could standalone guide segmentation from H&E alone

Diagnosis-Driven Feature Selection:
- **Gland formation**: well-formed, discrete, round, oval, microacinar, separate, isolated
- **Fusion patterns**: fused, back-to-back, confluent, crowded, compact
- **Complex architecture**: cribriform, punched-out lumina, luminal bridging, scalloped
- **Poor differentiation**: poorly formed, angulated, cords, single cells, solid, sheet-like
- **Lumina**: open, slit-like, abortive, absent, irregular, narrow
- **Stroma**: fibromuscular, desmoplastic, stromal separation, intervening stroma, stromal cuff
- **Growth patterns**: infiltrative, invasive front, satellite, nodular, linear array

Negative Features (only when disambiguating):
- Integrate with "lacking," "without," or "absent" in main description
- Only include when necessary to distinguish from similar patterns
- Keep concise: "lacking fusion or cribriform architecture" vs lengthy enumeration
- Examples: 
  • "lacking solid sheets or comedonecrosis"
  • "without well-formed lumina"
  • "lacking cribriform fusion, solid nests, or necrosis"

Output format (strict JSON):
{
  "<image_id>": {
    "<mask_id>": {
      "Histological Reasoning": ["Single concise query with integrated negatives"],
      "Spatial Reasoning": ["Single concise spatial descriptor"],
      "Hierarchical Reasoning": ["Single concise relative to overall image size/dominance statement"],
      "Ambiguity Reasoning": ["Single concise comparative statement"]
    }
    // repeat for all regions
  }
}
Notes on optional fields:
- Omit Spatial/Hierarchical/Ambiguity keys entirely when unused (do not output empty lists).
- When included, each list must contain exactly one string.

Few-shot example (style + schema reference only; do not include the <FEW_SHOT_JSON> tags in your output)
<FEW_SHOT_JSON>
{
  "example_case.png": {
    "1": {
      "Histological Reasoning": ["Segment discrete well-formed microacini with open lumina and stromal separation, lacking fusion or cribriform architecture."],
      "Spatial Reasoning": ["Lower-right quadrant along eosinophilic stromal band near periphery."]
    },
    "2": {
      "Histological Reasoning": ["Isolate fused poorly formed glands with slit-like lumina in desmoplastic stroma, lacking solid sheets."],
      "Ambiguity Reasoning": ["More glandular than adjacent cord-predominant focus but less differentiated than well-formed microacini."],
      "Spatial Reasoning": ["Central zone between well-formed glands and infiltrative cords."],
      "Hierarchical Reasoning": ["Intermediate-grade component occupying central sector."]
    },
    "3": {
      "Histological Reasoning": ["Select elongated tract of single cells and solid cords without lumina along fibromuscular bundle, lacking glandular architecture."],
      "Ambiguity Reasoning": ["Only solid lumen-free growth pattern versus surrounding fused or cribriform glands."],
      "Hierarchical Reasoning": ["Highest-grade dedifferentiated focus driving grade assignment."],
      "Spatial Reasoning": ["Central spindle-shaped tract between left infiltrative area and right epithelial rim."]
    }
  }
}
</FEW_SHOT_JSON>

Reminder: training-time supervision uses the provided mask, but instruction text must be usable at test time from H&E image alone.
"""


# --- CONFIG ---

API_KEY   = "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"          # inline for quick tests; rotate later
MODEL        = "gpt-5.1"
temp         = 0
IMAGES_DIR   = "/Users/roba.almajzoub/Desktop/MBZU/2025/internship/codes/cases/prostate_examp"   # H&E images (.bmp)
MASKS_DIR    = "/Users/roba.almajzoub/Desktop/MBZU/2025/internship/codes/cases/prostate"   # where *_query_mask_*.png live (adjust if different)
OUT_PATH     = f"prostate_{MODEL}_{temp}_test_10_NumMask.json"


# -------------------
# OPENAI CLIENT
# -------------------
client = OpenAI(api_key=API_KEY)


# -------------------
# MAIN
# -------------------

def main():
    all_data = {}

    for fl in tqdm(sorted(os.listdir(IMAGES_DIR))):
        # accept PNG or BMP images (adjust if needed)
        if not (fl.lower().endswith(".png") or fl.lower().endswith(".bmp")):
            continue

        stem      = os.path.splitext(fl)[0]   # e.g., ZT111_4_A_1_12
        image_id  = stem
        image_fp  = os.path.join(IMAGES_DIR, fl)

        # -----------------------------
        # find the single mask for this image
        # assume pattern: mask_<stem>.png (or any extension)
        # -----------------------------
        mask_pattern = os.path.join(MASKS_DIR, f"mask_{stem}.png")
        mask_candidates = sorted(glob.glob(mask_pattern))

        # print(fl)
        # print(stem)
        # print(mask_pattern)
        # print(mask_candidates)
        # break

        if not mask_candidates:
            print(f"[WARN] No mask found for {stem} at {mask_pattern}")
            continue

        # if there are multiple matches, just take the first one
        mask_fp = mask_candidates[0]

        # -----------------------------
        # load and base64-encode the H&E and mask
        # -----------------------------
        he_img   = load_rgb(image_fp)
        he_b64   = to_b64_png(he_img)

        mask_img = load_rgb(mask_fp)
        mask_b64 = to_b64_png(mask_img)

        # -----------------------------
        # build prompt (few-shot + instructions)
        # -----------------------------
        fewshot_text = json.dumps(EXAMPLE_JSON, ensure_ascii=False, indent=2)
        prompt_text  = USER_INSTRUCTIONS.replace("<FEW_SHOT_JSON>", fewshot_text)
        prompt_text += f"\n\nImage ID: {image_id}"
        # No per-region grade now; the label meanings are already in SYSTEM_MSG

        # -----------------------------
        # API CALL: one call per image
        # H&E + full multi-class mask
        # -----------------------------
        resp = client.chat.completions.create(
            model=MODEL,
            temperature=temp,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_MSG},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{he_b64}"},
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{mask_b64}"},
                        },
                    ],
                },
            ],
        )

        data = json.loads(resp.choices[0].message.content)

        # -----------------------------
        # merge per-image JSON
        # expected: { "<image_id>": { ... } }
        # if the model doesn't wrap in image_id, store as-is
        # -----------------------------
        if image_id in data:
            all_data[image_id] = data[image_id]
        else:
            all_data[image_id] = data

    # -----------------------------
    # save all outputs to one JSON file
    # -----------------------------
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2, ensure_ascii=False)

    print(f"[OK] Saved {len(all_data)} image entries to {OUT_PATH}")


if __name__ == "__main__":
    main()