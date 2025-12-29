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
Label map:
            0 -> background (White)
            1 -> Invasive tumor (sky blue)
            2 -> tumor-associated stroma (green)
            3 -> In-situ tumor (pistachio green)
            4 -> healthy glands (orange)
            5 -> Necrosis not in-situ (pink)
            6 -> Inflamed stroma (violet)
            7 -> Rest (includes blood, glandular secretions, metaplasia-NOS, fat, lymphatics, undetermined, nerve, skin-adnexa, blood vessel, other) (navy blue)
'''


###############################################. Pre-requisit functions to be used

def binarizer(mask_arr, dest_dir="./", backgrnd=0):

    for j in range(6):
        bin_mask = np.where(mask_arr==j, 255, 0).astype(np.uint8)
        new_mask = Image.fromarray(bin_mask)
        new_mask.save(os.path.join(dest_dir, str(j)+".png"))

###############################################   Main code

split = "bcss" # cells
root = f"/TIGER/wsirois/roi-level-annotations/tissue-{split}"
images = os.path.join(root, "images")
masks = os.path.join(root, "masks")
dest_root = os.path.join(root, "trial")
for msk in tqdm(os.listdir(masks)):
    case_dir = os.path.join(dest_root, msk.split(".png")[0])
    os.makedirs(case_dir, exist_ok=True)

    #### Loading the mask
    mask_arr = np.array(Image.open(os.path.join(masks, msk)))

    ### creating binary masks per label
    binarizer(mask_arr, dest_dir=case_dir)

print(f"[OK] cases foldered and class-wise binary masks saved at {dest_root}")