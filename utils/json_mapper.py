"""
This script is designed to map the created json prompts into the following format:

{
    "image_name.extension": {
        "masks": [
            {
                "mask": "mask_name.extension",
                "diagnosis": "diagnosis",
                "prompt": "prompt"
            }
        ]
    }
}

Which will be used during the evaluation of the baselines 
"""
import os, json

def build_prompt(d):
    order = ["Histological Reasoning", "Spatial Reasoning", "Hierarchical Reasoning", "Ambiguity Reasoning"]
    return " ".join(d[k][0] for k in order if k in d and d[k]).strip()

def convert_folder(folder, ext):
    out = {}
    for fn in os.listdir(folder):
        if not fn.endswith(".json"):
            continue
        data = json.load(open(os.path.join(folder, fn)))

        for img_id, img_obj in data.items():
            masks = []

            # Case A: datasets that store regions (prostate/colon)
            if isinstance(img_obj, dict) and "regions" in img_obj:
                for region_id, region_obj in img_obj["regions"].items():

                    # COLON schema: region_obj["gpt"]["diagnosis"], region_obj["gpt"]["glands"]
                    if "gpt" in region_obj:
                        gpt = region_obj["gpt"]
                        diagnosis = gpt.get("diagnosis")
                        glands = gpt.get("glands", {})
                        for gland_id, gland_payload in glands.items():
                            masks.append({
                                "mask": f"{region_id}_{gland_id}.png",
                                "diagnosis": diagnosis,
                                "prompt": build_prompt(gland_payload)
                            })

                    # PROSTATE schema: region_obj[region_id] + region_obj["diagnosis"]
                    else:
                        diagnosis = region_obj.get("diagnosis")
                        payload = region_obj.get(region_id, {})
                        masks.append({
                            "mask": f"{region_id}.png",
                            "diagnosis": diagnosis,
                            "prompt": build_prompt(payload)
                        })

            # Case B: datasets that store gpt directly per image (breast/lung)
            elif isinstance(img_obj, dict) and "gpt" in img_obj:
                gpt = img_obj["gpt"]
                diagnosis = img_obj.get("diagnosis")  # often None / missing
                for cls_id, payload in gpt.items():
                    masks.append({
                        "mask": f"{img_id}_lbl_{cls_id}.png",
                        "diagnosis": diagnosis,
                        "prompt": build_prompt(payload)
                    })

            out[f"{img_id}.{ext}"] = {"masks": masks}

    return out

root = "/prompt_ablations/instructions"
dest_folder = "/prompt_ablations/mapped_instructions"
prostate = convert_folder(os.path.join(root, "prostate"), ext="jpg")
colon    = convert_folder(os.path.join(root, "colon"),    ext="bmp")
breast   = convert_folder(os.path.join(root, "breast"),   ext="png")  # set to your true image ext
lung     = convert_folder(os.path.join(root, "lung"),     ext="png")  # set to your true image ext


# all_data = {**prostate, **colon, **breast, **lung}
json.dump(prostate, open(os.path.join(dest_folder, "prostate_prompts.json"),"w"), indent=2)
json.dump(colon, open(os.path.join(dest_folder, "colon_prompts.json"),"w"), indent=2)
json.dump(breast, open(os.path.join(dest_folder, "breast_prompts.json"),"w"), indent=2)
json.dump(lung, open(os.path.join(dest_folder, "lung_prompts.json"),"w"), indent=2)