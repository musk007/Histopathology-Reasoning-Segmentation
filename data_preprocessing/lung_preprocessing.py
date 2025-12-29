import os
import pandas as pd
import json
from PIL import Image
import numpy as np
from tqdm import tqdm
Image.MAX_IMAGE_PIXELS=None
from scipy import ndimage
from skimage import measure, draw, morphology
from skimage.segmentation import find_boundaries
from skimage.morphology import dilation, disk
from tqdm import tqdm
from scipy.ndimage import label


'''
Label map: WSSS4LUAD
            0 -> Tumor epitilium (Blue)
            1 -> Tumor stroma (Green)
            2 -> normal tissue (Yellow)
            3 -> Background (White)
'''


################################################ Prerequisite functions
def binarizer(mask_arr, dest_dir="./", backgrnd=3):
    current_classes = list(np.unique(mask_arr))
    current_classes.remove(backgrnd)
    for j in current_classes:
        bin_mask = np.where(mask_arr==int(j), 255, 0).astype(np.uint8)
        new_mask = Image.fromarray(bin_mask)
        new_mask.save(os.path.join(dest_dir, str(j)+".png"))




################################################ Main function


# elif dataset == "WSSS4LUAD":
root = "/WSSS4LUAD/val"
images = os.path.join(root, "img")
masks = os.path.join(root, "mask")
dest_root = os.path.join(root, "out")

for msk in tqdm(os.listdir(masks)):
    case_dir = os.path.join(dest_root, msk.split(".png")[0])
    os.makedirs(case_dir, exist_ok=True)

    #### Loading the mask
    mask_arr = np.array(Image.open(os.path.join(masks, msk)))
        
    ## extracting binary masks for each of the connected components
    mask_outputs = binarizer(mask_arr, dest_dir=case_dir)
    print(f"[OK] Saved masks at {dest_root}")

    # break





