"""
Segmentation Evaluation Tool - Simplified Version
==================================================

This script uses built-in functions from popular libraries to evaluate 
segmentation models. Much simpler and more efficient than custom implementations.

Date: 2025

gIoU / cIoU notes
------------------
Both metrics are implemented in torchmetrics and operate on axis-aligned bounding
boxes (xyxy format).  For segmentation masks we derive the tight bounding box of
each binary mask's foreground and pass it to the torchmetrics functional API.

  * gIoU (Generalized IoU, Rezatofighi et al. 2019) penalises non-overlapping
    boxes proportionally to the area of their convex enclosure, ranging from
    [-1, 1].  It is widely used in referring-expression segmentation benchmarks
    (GRES, ReLA, etc.) as a complement to pixel-level Dice/IoU.

  * cIoU (Complete IoU, Zheng et al. 2019) further penalises centre-point
    distance and aspect-ratio inconsistency, giving a more holistic measure of
    bounding-box alignment.  Range: [-1, 1].

Both degrade gracefully to standard IoU when the boxes overlap perfectly and
are equal in size/shape.  Empty-mask edge cases (one or both masks all-zero)
return 0.0 for both metrics — the same convention used by the torchmetrics
class-level implementations.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional
import warnings
warnings.filterwarnings('ignore')

# Main evaluation libraries
from skimage import io, measure
from skimage.transform import resize
from scipy.spatial.distance import directed_hausdorff
from skimage.metrics import hausdorff_distance
import surface_distance
import os, re, json
import shutil
import sklearn

import torch
from torchmetrics.functional.detection import (
    generalized_intersection_over_union,
    complete_intersection_over_union,
)

REGION_RE = re.compile(r"_region[_-](\d+)\.png$", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Bounding-box helpers
# ---------------------------------------------------------------------------

def mask_to_bbox_xyxy(mask: np.ndarray) -> Optional[torch.Tensor]:
    """
    Return the tight bounding box of a binary mask as a float32 tensor
    of shape (1, 4) in xyxy format, or None if the mask is empty.

    Uses np.where — no custom IoU maths required.
    """
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any():
        return None
    y1, y2 = np.where(rows)[0][[0, -1]]
    x1, x2 = np.where(cols)[0][[0, -1]]
    # torchmetrics expects float boxes; add 1 to y2/x2 so the box has non-zero area
    return torch.tensor([[float(x1), float(y1), float(x2 + 1), float(y2 + 1)]])


def compute_giou_ciou_from_masks(
    pred_binary: np.ndarray,
    gt_binary:   np.ndarray,
) -> Dict[str, float]:
    """
    Compute gIoU and cIoU between the bounding boxes of two binary masks
    using torchmetrics functional API.

    Parameters
    ----------
    pred_binary : np.ndarray  — predicted binary mask  (H × W, values 0/1)
    gt_binary   : np.ndarray  — GT binary mask         (H × W, values 0/1)

    Returns
    -------
    dict with keys 'gIoU' and 'cIoU', both floats in [-1, 1].
    Returns 0.0 for both when one or both masks are empty (no foreground).
    """
    pred_box = mask_to_bbox_xyxy(pred_binary)
    gt_box   = mask_to_bbox_xyxy(gt_binary)

    if pred_box is None or gt_box is None:
        # One mask is entirely empty — pathological case; return 0
        return {'gIoU': 0.0, 'cIoU': 0.0}

    # torchmetrics functional API: preds and target are (N, 4) float tensors
    giou_val = generalized_intersection_over_union(
        pred_box, gt_box, aggregate=True
    ).item()

    ciou_val = complete_intersection_over_union(
        pred_box, gt_box, aggregate=True
    ).item()

    return {'gIoU': giou_val, 'cIoU': ciou_val}


# ---------------------------------------------------------------------------
# GT name / symlink helpers (unchanged)
# ---------------------------------------------------------------------------

def pred_to_gt_name(pred_name: str, mapper_json_path: str) -> str:
    """
    Map predicted mask name (…_region_#.png) -> GT mask name
    (…_(y1, x1, y2, x2)_region#.png) using the num_to_bbox json.

    Returns: gt_filename (basename only)
    """
    pred_name = os.path.basename(pred_name)
    m = REGION_RE.search(pred_name)
    if not m:
        raise ValueError(f"Could not parse region id from: {pred_name}")

    region_id = m.group(1)  # "1", "2", ...

    with open(mapper_json_path, "r") as f:
        js = json.load(f)

    comp = js["components"].get(str(region_id))
    if comp is None:
        raise KeyError(f"Region {region_id} not found in {mapper_json_path}")

    bb = comp["bbox_xyxy"]
    x1, y1, x2, y2 = bb["x1"], bb["y1"], bb["x2"], bb["y2"]

    base   = REGION_RE.sub("", pred_name)
    gt_name = f"{base}_({y1}, {x1}, {y2}, {x2})_region{region_id}.png"
    return gt_name


def build_gt_symlinks_like_pred(pred_dir, gt_dir, json_dir, out_gt_like_pred):
    pred_dir        = Path(pred_dir)
    gt_dir          = Path(gt_dir)
    json_dir        = Path(json_dir)
    out_gt_like_pred = Path(out_gt_like_pred)
    out_gt_like_pred.mkdir(parents=True, exist_ok=True)

    for pred_path in pred_dir.glob("*.png"):
        case_id = REGION_RE.sub("", pred_path.name).rstrip(".")
        mapper  = json_dir / f"{case_id}_num_to_bbox.json"

        gt_name = pred_to_gt_name(pred_path.name, str(mapper))
        gt_path = gt_dir / gt_name
        if not gt_path.exists():
            print(f"[WARN] Missing GT: {gt_path}")
            continue

        target = out_gt_like_pred / pred_path.name
        if target.exists():
            continue

        try:
            os.symlink(gt_path, target)
        except OSError:
            shutil.copy2(gt_path, target)


# ---------------------------------------------------------------------------
# Main evaluator
# ---------------------------------------------------------------------------

class SimpleSegmentationEvaluator:
    """
    Simplified segmentation evaluator using built-in library functions.

    Metrics
    -------
    Semantic  : Dice, IoU, Precision, Recall, Accuracy   (sklearn)
    Boundary  : HD95, Surface Dice, Avg Surface Distance  (surface-distance)
    Box-level : gIoU, cIoU                               (torchmetrics)
    Instance  : AJI (sklearn), PQ/SQ/RQ (panopticapi, optional)
    """

    def __init__(
        self,
        pred_dir: str,
        gt_dir: str,
        instance_segmentation: bool = False,
        dataset: str = "colon",
        json_dir: str = None,
        out_gt_like_pred: str = None,
    ):
        self.pred_dir             = Path(pred_dir)
        self.gt_dir               = Path(gt_dir)
        self.instance_segmentation = instance_segmentation
        self.dataset              = dataset
        self.json_dir             = json_dir
        self.out_gt_like_pred     = out_gt_like_pred
        self.results              = []


        if instance_segmentation:
            try:
                from panopticapi.utils import get_traceback, rgb2id
                self.panopticapi_available = True
            except ImportError:
                print(
                    "Warning: panopticapi not available. "
                    "Install with: pip install git+https://github.com/cocodataset/panopticapi.git"
                )
                self.panopticapi_available = False

    # ------------------------------------------------------------------
    # Pixel-level semantic metrics
    # ------------------------------------------------------------------

    def compute_confusion_matrix_metrics(
        self, pred: np.ndarray, gt: np.ndarray
    ) -> Dict[str, float]:
        from sklearn.metrics import (
            jaccard_score, precision_score, recall_score,
            f1_score, accuracy_score,
        )

        pred_flat = pred.flatten().astype(np.uint8)
        gt_flat   = gt.flatten().astype(np.uint8)

        keep = (pred_flat == 1) | (gt_flat == 1)
        if not np.any(keep):
            # No masks (both pred and gt empty) -> all metrics = 0
            return {'Dice': 0.0, 'IoU': 0.0, 'Precision': 0.0, 'Recall': 0.0, 'Accuracy': 0.0}

        pred_k = pred_flat[keep]
        gt_k   = gt_flat[keep]

        return {
            'Dice':      f1_score(gt_k, pred_k, zero_division=0),
            'IoU':       jaccard_score(gt_k, pred_k, zero_division=0),
            'Precision': precision_score(gt_k, pred_k, zero_division=0),
            'Recall':    recall_score(gt_k, pred_k, zero_division=0),
            'Accuracy':  accuracy_score(gt_k, pred_k),
        }

    # ------------------------------------------------------------------
    # Boundary metrics
    # ------------------------------------------------------------------

    def compute_boundary_metrics(
        self,
        pred: np.ndarray,
        gt: np.ndarray,
        spacing_mm: tuple = (1.0, 1.0),
    ) -> Dict[str, float]:
        pred_bool = pred.astype(bool)
        gt_bool   = gt.astype(bool)

        if not np.any(pred_bool) or not np.any(gt_bool):
            # No masks (one or both empty) -> all metrics = 0
            return {
                'HD95':                0.0,
                'Surface_Dice':        0.0,
                'Avg_Surface_Distance': 0.0,
            }

        surface_distances = surface_distance.compute_surface_distances(
            gt_bool, pred_bool, spacing_mm=spacing_mm
        )

        return {
            'HD95': surface_distance.compute_robust_hausdorff(surface_distances, 95),
            'Surface_Dice': surface_distance.compute_surface_dice_at_tolerance(
                surface_distances, tolerance_mm=2.0
            ),
            'Avg_Surface_Distance': surface_distance.compute_average_surface_distance(
                surface_distances
            )[0],
        }

    # ------------------------------------------------------------------
    # Bounding-box IoU variants  (NEW)
    # ------------------------------------------------------------------

    def compute_box_iou_metrics(
        self,
        pred_binary: np.ndarray,
        gt_binary:   np.ndarray,
    ) -> Dict[str, float]:
        """
        Compute gIoU and cIoU from the bounding boxes of the binary masks.

        Delegates entirely to torchmetrics.functional.detection:
          * generalized_intersection_over_union  (gIoU)
          * complete_intersection_over_union      (cIoU)

        Both functions expect float (N,4) tensors in xyxy format and return
        a scalar tensor when aggregate=True.  Range for both: [-1, 1].

        Returns
        -------
        dict with keys 'gIoU' and 'cIoU'.
        """
        return compute_giou_ciou_from_masks(pred_binary, gt_binary)

    # ------------------------------------------------------------------
    # Instance metrics
    # ------------------------------------------------------------------

    def compute_instance_metrics_panoptic(
        self, pred: np.ndarray, gt: np.ndarray
    ) -> Dict[str, float]:
        from panopticapi.evaluation import pq_compute

        pred_annotation = {'segments_info': []}
        gt_annotation   = {'segments_info': []}

        pred_ids = np.unique(pred)[1:]
        gt_ids   = np.unique(gt)[1:]

        if len(pred_ids) == 0 and len(gt_ids) == 0:
            # No masks (no segments in either) -> all metrics = 0
            return {'PQ': 0.0, 'SQ': 0.0, 'RQ': 0.0}

        for segment_id in pred_ids:
            pred_annotation['segments_info'].append({
                'id': int(segment_id),
                'category_id': 1,
                'area': int(np.sum(pred == segment_id)),
            })

        for segment_id in gt_ids:
            gt_annotation['segments_info'].append({
                'id': int(segment_id),
                'category_id': 1,
                'area': int(np.sum(gt == segment_id)),
            })

        pq_result = pq_compute(
            gt_annotation, pred_annotation,
            pred, gt,
            categories=[{'id': 1, 'isthing': True}],
        )

        if pq_result:
            return {
                'PQ': pq_result['All']['pq'],
                'SQ': pq_result['All']['sq'],
                'RQ': pq_result['All']['rq'],
            }
        return {'PQ': 0.0, 'SQ': 0.0, 'RQ': 0.0}

    def compute_aji_simple(self, pred: np.ndarray, gt: np.ndarray) -> float:
        from sklearn.metrics import jaccard_score

        pred_instances = np.unique(pred)[1:]
        gt_instances   = np.unique(gt)[1:]

        if len(gt_instances) == 0:
            # No masks (no GT instances) -> metrics = 0
            return 0.0

        matched_gt       = set()
        intersection_sum = 0

        for pred_id in pred_instances:
            pred_mask = (pred == pred_id).flatten()
            best_iou, best_gt_id = 0, None

            for gt_id in gt_instances:
                if gt_id in matched_gt:
                    continue
                gt_mask = (gt == gt_id).flatten()
                iou = jaccard_score(gt_mask, pred_mask, zero_division=0)
                if iou > best_iou:
                    best_iou, best_gt_id = iou, gt_id

            if best_gt_id is not None:
                matched_gt.add(best_gt_id)
                intersection_sum += np.sum((pred == pred_id) & (gt == best_gt_id))

        union_sum = np.sum((pred > 0) | (gt > 0))
        return intersection_sum / union_sum if union_sum > 0 else 0.0

    # ------------------------------------------------------------------
    # Single-pair evaluation
    # ------------------------------------------------------------------

    def evaluate_pair(self, pred_path: Path, gt_path: Path) -> Dict[str, float]:
        """
        Evaluate one prediction / ground-truth pair.

        Metrics computed
        ----------------
        Dice, IoU, Precision, Recall, Accuracy   — sklearn (pixel-level)
        HD95, Surface_Dice, Avg_Surface_Distance  — surface-distance (boundary)
        gIoU, cIoU                                — torchmetrics (box-level)
        AJI, PQ, SQ, RQ                           — instance (optional)
        """
        # ── Load ──────────────────────────────────────────────────────────
        pred = io.imread(pred_path)
        gt   = io.imread(gt_path)

        if pred.ndim == 3:
            pred = (pred[..., :3].sum(axis=2) > 0).astype(np.uint8) * 255
        if gt.ndim == 3:
            gt = (gt[..., :3].sum(axis=2) > 0).astype(np.uint8) * 255

        if pred.shape != gt.shape:
            pred = resize(
                pred, gt.shape,
                order=0, preserve_range=True, anti_aliasing=False,
            ).astype(pred.dtype)

        assert pred.shape == gt.shape, f"Shape mismatch: {pred.shape} vs {gt.shape}"

        metrics = {'filename': pred_path.name}

        pred_binary = (pred > 0).astype(np.uint8)
        gt_binary   = (gt   > 0).astype(np.uint8)

        # ── Pixel-level metrics ───────────────────────────────────────────
        metrics.update(self.compute_confusion_matrix_metrics(pred_binary, gt_binary))

        # ── Boundary metrics ──────────────────────────────────────────────
        try:
            metrics.update(self.compute_boundary_metrics(pred_binary, gt_binary))
        except Exception as e:
            print(f"Warning: boundary metrics failed for {pred_path.name}: {e}")
            metrics.update({'HD95': np.nan, 'Surface_Dice': np.nan, 'Avg_Surface_Distance': np.nan})

        # ── Box-level IoU metrics (gIoU, cIoU) ───────────────────────────
        try:
            metrics.update(self.compute_box_iou_metrics(pred_binary, gt_binary))
        except Exception as e:
            print(f"Warning: box IoU metrics failed for {pred_path.name}: {e}")
            metrics.update({'gIoU': np.nan, 'cIoU': np.nan})

        # ── Instance metrics (optional) ───────────────────────────────────
        if self.instance_segmentation:
            metrics['AJI'] = self.compute_aji_simple(pred, gt)

            if self.panopticapi_available:
                try:
                    metrics.update(self.compute_instance_metrics_panoptic(pred, gt))
                except Exception as e:
                    print(f"Warning: PQ metrics failed for {pred_path.name}: {e}")
                    metrics.update({'PQ': np.nan, 'SQ': np.nan, 'RQ': np.nan})

        return metrics

    # ------------------------------------------------------------------
    # GT name mapping
    # ------------------------------------------------------------------

    def pred_name_to_gt_name(self, pred_name: str) -> str:
        """
        Convert a prediction filename to the corresponding GT filename.

        prostate convention
        -------------------
        Same mask_id; prediction has '_pred' before .png
        e.g. 'ZT76_39_A_1_5__..._region5_pred.png' → 'ZT76_39_A_1_5__..._region5.png'

        breast / bcss convention
        ------------------------
        Predictions are saved as  {base}__{base}_{region_id}_pred.png
        GT masks are saved as     {base}_{region_id}.png

        All other datasets: filenames are expected to match exactly.
        """
        if pred_name.endswith('_pred.png'):
            # prostate (and any dataset with same mask_id + _pred suffix)
            if self.dataset in ("prostate",):
                return pred_name[: -len('_pred.png')] + '.png'
            # breast: GT has different structure (shortened after __)
            if self.dataset in ("breast",) and '__' in pred_name:
                after_double = pred_name.split('__', 1)[1]
                if after_double.endswith('_pred.png'):
                    return after_double[: -len('_pred.png')] + '.png'
        return pred_name

    # ------------------------------------------------------------------
    # Batch evaluation
    # ------------------------------------------------------------------

    def evaluate_all(self, file_pattern: str = "*.png") -> pd.DataFrame:
        # Exclude macOS resource-fork shadow files (._*) created on FAT/exFAT drives
        pred_files = sorted(
            p for p in self.pred_dir.glob(file_pattern)
            if not p.name.startswith('._')
        )
     
        if not pred_files:
            raise ValueError(
                f"No files matching '{file_pattern}' in {self.pred_dir}"
            )

        print(f"Found {len(pred_files)} files to evaluate")
  
        for pred_path in pred_files:
            # gt_name = self.pred_name_to_gt_name(pred_path.name)
            # gt_path = self.gt_dir / gt_name
            # gt_name = str(pred_path).split("/")[-1].split("_contoured")[0] + ".png"
            # gt_path = self.gt_dir / gt_name
            gt_name = str(pred_path).split("/")[-1].split("_region_")[-1]
            gt_path = self.gt_dir / gt_name
            # gt_name = str(pred_path).split("/")[-1].split("_pred")[0] + ".png"
            # gt_path = self.gt_dir / gt_name


    

            if not gt_path.exists():
                print(f"Warning: No GT found for {pred_path.name}, skipping...")
                continue

            print(f"Evaluating: {pred_path.name}")

            try:
                self.results.append(self.evaluate_pair(pred_path, gt_path))
            except Exception as e:
                print(f"Error evaluating {pred_path.name}: {e}")

        df = pd.DataFrame(self.results)

        if len(df) > 0:
            numeric_df       = df.select_dtypes(include=[np.number])
            summary          = numeric_df.mean()
            summary['filename'] = 'MEAN'

            std_row          = numeric_df.std()
            std_row['filename'] = 'STD'

            df = pd.concat(
                [df, pd.DataFrame([summary]), pd.DataFrame([std_row])],
                ignore_index=True,
            )

        return df

    def save_results(self, df: pd.DataFrame, output_path: str):
        df.to_csv(output_path, index=False, float_format='%.4f')
        print(f"\nResults saved to: {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description='Evaluate segmentation models using built-in library functions',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Semantic segmentation
  python simple_evaluator.py --pred ./predictions --gt ./ground_truth

  # Instance segmentation
  python simple_evaluator.py --pred ./predictions --gt ./ground_truth --instance

  # With specific file pattern
  python simple_evaluator.py --pred ./predictions --gt ./ground_truth --pattern "*.tif"
        """,
    )

    parser.add_argument('--pred',              required=True,                    help='Directory with predicted masks')
    parser.add_argument('--gt',                required=True,                    help='Directory with ground truth masks')
    parser.add_argument('--output',            default='evaluation_results.csv', help='Output CSV file')
    parser.add_argument('--pattern',           default='*.png',                  help='File pattern (default: *.png)')
    parser.add_argument('--instance',          action='store_true',              help='Enable instance metrics')
    parser.add_argument('--dataset',           default='colon',                  help='Dataset name')
    parser.add_argument('--json_dir',          default=None,                     help='Directory with json files')
    parser.add_argument('--out_gt_like_pred',  default=None,                     help='Directory to save gt like pred')
    args = parser.parse_args()

    evaluator = SimpleSegmentationEvaluator(
        pred_dir          = args.pred,
        gt_dir            = args.gt,
        instance_segmentation = args.instance,
        dataset           = args.dataset,
        json_dir          = args.json_dir,
        out_gt_like_pred  = args.out_gt_like_pred,
    )

    print(f"\n{'='*60}")
    print("Segmentation Evaluation (Using Built-in Functions)")
    print(f"{'='*60}")
    print(f"Predictions : {args.pred}")
    print(f"Ground Truth: {args.gt}")
    print(f"Mode        : {'Instance' if args.instance else 'Semantic'} Segmentation")
    print(f"{'='*60}\n")

    results_df = evaluator.evaluate_all(file_pattern=args.pattern)

    print(f"\n{'='*60}")
    print("Evaluation Results")
    print(f"{'='*60}")
    print(results_df.to_string(index=False))

    evaluator.save_results(results_df, args.output)

    print(f"\n{'='*60}")
    print(f"Evaluation complete! Processed {len(results_df) - 2} images")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
