from PIL import Image
import numpy as np
import os
from tqdm import tqdm
from scipy import ndimage
from skimage.measure import regionprops
from skimage.morphology import remove_small_holes, remove_small_objects, binary_erosion, binary_dilation

# -------------------
# CONFIG
# -------------------
root = "/GlaS/Warwick_QU_Dataset"
imgs_root = os.path.join(root, "images")
masks_root = os.path.join(root, "masks")
out_root = os.path.join(root, "extracted_glands")
os.makedirs(out_root, exist_ok=True)

mask_ext = ".bmp"  # ".bmp" or ".png" depending on your dataset
export_mode = "diverse"  # "diverse" or "all"
use_255 = True  # True -> {0,255}, False -> {0,1}

# Largest gland option
save_largest_k = True
largest_k = 1 # number of largest glands to save

# -------------------
# CONNECTIVITY: 4-neighborhood (prevents diagonal touching glands from merging)
# -------------------
CROSS_4 = np.array([[0,1,0],
                     [1,1,1],
                     [0,1,0]], dtype=np.uint8)


def label_components_clean(binary01: np.ndarray):
    """
    Clean separation labeling with enhanced separation strategy:
    1. Label initial components with 4-connectivity
    2. For each component, fill holes individually
    3. Re-label to ensure separation
    
    This prevents hole-filling from bridging separate structures.
    """
    # Initial labeling with 4-connectivity
    cc_initial, n_initial = ndimage.label(binary01.astype(np.uint8), structure=CROSS_4)
    
    if n_initial == 0:
        return cc_initial, 0
    
    # Process each component individually to fill holes without merging
    final_mask = np.zeros_like(binary01, dtype=bool)
    
    for i in range(1, n_initial + 1):
        # Extract single component
        single_comp = (cc_initial == i)
        
        # Fill holes ONLY within this component
        # Use a smaller area threshold to be more conservative
        filled_comp = remove_small_holes(single_comp, area_threshold=15)
        
        # Add to final mask
        final_mask |= filled_comp
    
    # Remove very small objects from the combined mask
    final_mask = remove_small_objects(final_mask, min_size=20)
    
    # Final labeling with 4-connectivity to ensure proper separation
    cc_final, n_final = ndimage.label(final_mask.astype(np.uint8), structure=CROSS_4)
    
    return cc_final, n_final


def separate_close_components(binary_mask, min_separation=2):
    """
    Additional separation step: applies light erosion-dilation cycle
    to separate components that are very close together.
    """
    # Light erosion to separate close components
    eroded = binary_erosion(binary_mask, footprint=np.ones((3, 3)))
    
    # Label the eroded components with 4-connectivity
    labeled, n = ndimage.label(eroded.astype(np.uint8), structure=CROSS_4)
    
    # Dilate each component back individually to prevent re-merging
    result = np.zeros_like(binary_mask, dtype=bool)
    
    for i in range(1, n + 1):
        single_comp = (labeled == i)
        # Dilate back
        dilated_comp = binary_dilation(single_comp, footprint=np.ones((3, 3)))
        # Only add pixels that were originally foreground
        dilated_comp = dilated_comp & binary_mask
        result |= dilated_comp
    
    return result


for im in tqdm(sorted(os.listdir(imgs_root))):
    if im.startswith("."):
        continue
    if not im.lower().endswith(".bmp"):
        continue
    
    stem = os.path.splitext(im)[0]
    case_folder = os.path.join(out_root, stem)
    os.makedirs(case_folder, exist_ok=True)
    
    mask_path = os.path.join(masks_root, f"{stem}_anno{mask_ext}")
    if not os.path.exists(mask_path):
        print(f"[WARN] Mask not found for {stem}: {mask_path}")
        continue
    
    # -------------------
    # LOAD + BINARIZE
    # -------------------
    mask_np = np.array(Image.open(mask_path))
    if mask_np.ndim == 3:
        gray01 = (mask_np.sum(axis=-1) > 0).astype(np.uint8)
    else:
        gray01 = (mask_np > 0).astype(np.uint8)
    
    # -------------------
    # ENHANCED SEPARATION STRATEGY
    # -------------------
    # Step 1: Remove tiny specks first
    binary_clean = remove_small_objects(gray01.astype(bool), min_size=20)
    
    # Step 2: Apply separation for close components
    binary_separated = separate_close_components(binary_clean, min_separation=2)
    
    binary01 = binary_separated.astype(np.uint8)
    
    # -------------------
    # LABEL USING CLEAN SEPARATION
    # -------------------
    cc, ncomp = label_components_clean(binary01)
    props = regionprops(cc)
    
    if not props:
        print(f"[WARN] No gland components found in {stem}. Skipping.")
        continue
    
    H, W = binary01.shape
    areas = np.array([p.area for p in props])
    median_area = float(np.median(areas))
    
    # -------------------
    # FILTER OUT VERY SMALL GLANDS
    # -------------------
    # Calculate size threshold: exclude glands smaller than 30% of median area
    # This prevents selecting tiny peripheral artifacts
    median_area = float(np.median(areas))
    min_area_threshold = median_area * 0.3  # Adjust this factor as needed (0.2-0.5 typical)
    
    # -------------------
    # BUILD CANDIDATE LIST WITH ALL METRICS (excluding too-small glands)
    # -------------------
    cands = []
    for p in props:
        # Skip glands that are too small
        if p.area < min_area_threshold:
            continue
            
        y, x = p.centroid
        bbox_area = max(1, (p.bbox[2]-p.bbox[0]) * (p.bbox[3]-p.bbox[1]))
        extent = p.area / bbox_area
        ecc = getattr(p, "eccentricity", 0.0)
        dist_border = min(y, x, H-1-y, W-1-x)
        
        # Calculate major axis length for "longest" criterion
        major_axis = getattr(p, "major_axis_length", 0.0)
        
        cands.append({
            "label": p.label,
            "area": int(p.area),
            "ecc": float(ecc),
            "extent": float(extent),
            "centroid": (float(y), float(x)),
            "dist_border": float(dist_border),
            "major_axis": float(major_axis),
        })
    
    if not cands:
        print(f"[WARN] No glands above size threshold in {stem}. Skipping.")
        continue
    
    out_paths = []
    
    # -------------------
    # EXPORT ALL COMPONENTS
    # -------------------
    if export_mode == "all":
        for i, c in enumerate(cands, 1):
            m = (cc == c["label"]).astype(np.uint8)
            m = (m * 255).astype(np.uint8) if use_255 else m
            out = os.path.join(case_folder, f"{stem}_component_{i:03d}.png")
            Image.fromarray(m).save(out)
            out_paths.append(out)
    
    # -------------------
    # EXPORT DIVERSE WITH MEANINGFUL LABELS
    # -------------------
    else:
        selected_glands = {}  # dict to store {descriptor: candidate}
        
        # 1. LARGEST GLAND (by area)
        largest = max(cands, key=lambda d: d["area"])
        selected_glands["largest"] = largest
        
        # 2. LONGEST GLAND (by major axis length / eccentricity)
        # Filter out the already selected largest to avoid duplication
        remaining = [c for c in cands if c["label"] != largest["label"]]
        if remaining:
            # Longest = highest eccentricity (most elongated) or highest major axis
            longest = max(remaining, key=lambda d: (d["major_axis"], d["ecc"]))
            selected_glands["longest"] = longest
            
            # Update remaining
            remaining = [c for c in remaining if c["label"] != longest["label"]]
        
        # 3. ROUNDEST GLAND (lowest eccentricity, closest to circular)
        if remaining:
            # Roundest = lowest eccentricity
            roundest = min(remaining, key=lambda d: d["ecc"])
            selected_glands["roundest"] = roundest
            
            # Update remaining
            remaining = [c for c in remaining if c["label"] != roundest["label"]]
        
        # 4. PERIPHERAL GLAND (closest to border, area closest to median)
        if remaining:
            # Peripheral = minimum distance to border, with area close to median as tiebreaker
            peripheral = min(remaining, 
                           key=lambda d: (d["dist_border"], abs(d["area"] - median_area)))
            selected_glands["peripheral"] = peripheral
        
        # -------------------
        # SAVE SELECTED GLANDS WITH DESCRIPTIVE NAMES
        # -------------------
        for descriptor, cand in selected_glands.items():
            m = (cc == cand["label"]).astype(np.uint8)
            m = (m * 255).astype(np.uint8) if use_255 else m
            out = os.path.join(case_folder, f"{stem}_query_mask_{descriptor}.png")
            Image.fromarray(m).save(out)
            out_paths.append(out)
    
