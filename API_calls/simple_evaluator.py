"""
Segmentation Evaluation Tool - Simplified Version
==================================================

Author: Segmentation Evaluator
Date: 2025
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

REGION_RE = re.compile(r"_region[_-](\d+)\.png$", re.IGNORECASE)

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

    # base case id = everything before "_region_#"
    base = REGION_RE.sub("", pred_name)  # removes suffix "_region_#.png"
    # build GT name exactly like your example: (y1, x1, y2, x2)_region#
    gt_name = f"{base}_({y1}, {x1}, {y2}, {x2})_region{region_id}.png"
    return gt_name




def build_gt_symlinks_like_pred(pred_dir, gt_dir, json_dir, out_gt_like_pred):
    pred_dir = Path(pred_dir)
    gt_dir = Path(gt_dir)
    json_dir = Path(json_dir)
    out_gt_like_pred = Path(out_gt_like_pred)
    out_gt_like_pred.mkdir(parents=True, exist_ok=True)

    for pred_path in pred_dir.glob("*.png"):
        case_id = pred_path.stem.split("_region_")[0]  # e.g. ZT111_4_A_4_5
        mapper = json_dir / f"{case_id}_num_to_bbox.json"

        gt_name = pred_to_gt_name(pred_path.name, str(mapper))
        gt_path = gt_dir / gt_name
        if not gt_path.exists():
            print(f"[WARN] Missing GT: {gt_path}")
            continue

        # Make GT appear with same filename as pred
        target = out_gt_like_pred / pred_path.name
        if target.exists():
            continue

        # symlink if possible, else copy
        try:
            os.symlink(gt_path, target)
        except OSError:
            shutil.copy2(gt_path, target)


class SimpleSegmentationEvaluator:
    """
    Simplified segmentation evaluator using built-in library functions.
    
    This version is cleaner and relies on established libraries for all metrics.
    """
    
    def __init__(self, pred_dir: str, gt_dir: str, instance_segmentation: bool = False, dataset: str = "colon", json_dir: str = None, out_gt_like_pred: str = None):
        """
        Initialize the evaluator.
        
        Parameters:
        -----------
        pred_dir : str
            Directory containing predicted segmentation masks
        gt_dir : str
            Directory containing ground truth segmentation masks
        instance_segmentation : bool
            If True, compute instance-level metrics (using panopticapi)
            If False, compute only semantic metrics
        """
        self.pred_dir = Path(pred_dir)
        self.gt_dir = Path(gt_dir)
        self.instance_segmentation = instance_segmentation
        self.json_dir = json_dir
        self.out_gt_like_pred = out_gt_like_pred
        self.results = []
        if dataset == "prostate":
            build_gt_symlinks_like_pred(self.pred_dir, self.gt_dir, self.json_dir, self.out_gt_like_pred)
            self.gt_dir = Path(out_gt_like_pred)  # IMPORTANT: evaluate against symlink folder
        
        # Try to import panopticapi for instance segmentation
        if instance_segmentation:
            try:
                from panopticapi.utils import get_traceback, rgb2id
                self.panopticapi_available = True
            except ImportError:
                print("Warning: panopticapi not available. Install with: pip install git+https://github.com/cocodataset/panopticapi.git")
                self.panopticapi_available = False
    
    def compute_confusion_matrix_metrics(self, pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
        """
        Compute metrics based on confusion matrix using sklearn.
        
        Parameters:
        -----------
        pred : np.ndarray
            Predicted binary mask
        gt : np.ndarray
            Ground truth binary mask
            
        Returns:
        --------
        dict : Dictionary with Dice, IoU, Precision, Recall, Accuracy
        """
        from sklearn.metrics import (
            jaccard_score, 
            precision_score, 
            recall_score, 
            f1_score,
            accuracy_score
        )
        
        # Flatten arrays for sklearn
        pred_flat = pred.flatten()
        gt_flat = gt.flatten()
        
        # Compute metrics (all built-in!)
        metrics = {
            'Dice': f1_score(gt_flat, pred_flat, zero_division=0),
            'IoU': jaccard_score(gt_flat, pred_flat, zero_division=0),
            'Precision': precision_score(gt_flat, pred_flat, zero_division=0),
            'Recall': recall_score(gt_flat, pred_flat, zero_division=0),
            'Accuracy': accuracy_score(gt_flat, pred_flat)
        }
        
        return metrics
    
    def compute_boundary_metrics(self, pred: np.ndarray, gt: np.ndarray, 
                                 spacing_mm: tuple = (1.0, 1.0)) -> Dict[str, float]:
        """
        Compute boundary-based metrics using surface-distance library.
        
        This library is specifically designed for medical image evaluation
        and implements all surface distance metrics efficiently.
        
        Parameters:
        -----------
        pred : np.ndarray
            Predicted binary mask
        gt : np.ndarray
            Ground truth binary mask
        spacing_mm : tuple
            Pixel spacing in mm (for medical images)
            
        Returns:
        --------
        dict : Dictionary with HD95, Surface Dice, and other surface metrics
        """
        # Convert to boolean
        pred_bool = pred.astype(bool)
        gt_bool = gt.astype(bool)
        
        # Handle empty masks
        if not np.any(pred_bool) or not np.any(gt_bool):
            return {
                'HD95': np.inf if np.any(pred_bool) != np.any(gt_bool) else 0.0,
                'Surface_Dice': 0.0 if np.any(pred_bool) != np.any(gt_bool) else 1.0,
                'Avg_Surface_Distance': np.inf if np.any(pred_bool) != np.any(gt_bool) else 0.0
            }
        
        # Compute surface distances (this function does all the heavy lifting!)
        surface_distances = surface_distance.compute_surface_distances(
            gt_bool, pred_bool, spacing_mm=spacing_mm
        )
        
        # Extract metrics using built-in functions
        metrics = {
            'HD95': surface_distance.compute_robust_hausdorff(surface_distances, 95),
            'Surface_Dice': surface_distance.compute_surface_dice_at_tolerance(
                surface_distances, tolerance_mm=2.0
            ),
            'Avg_Surface_Distance': surface_distance.compute_average_surface_distance(
                surface_distances
            )[0]  # Average of pred->gt distances
        }
        
        return metrics
    
    def compute_instance_metrics_panoptic(self, pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
        """
        Compute instance segmentation metrics using panopticapi.
        
        This is the official implementation used in COCO and other benchmarks.
        
        Parameters:
        -----------
        pred : np.ndarray
            Predicted instance mask (each instance has unique label)
        gt : np.ndarray
            Ground truth instance mask
            
        Returns:
        --------
        dict : Dictionary with PQ, SQ, RQ metrics
        """
        from panopticapi.evaluation import pq_compute
        
        # Prepare data in the format expected by panopticapi
        pred_annotation = {
            'segments_info': []
        }
        gt_annotation = {
            'segments_info': []
        }
        
        # Get unique instances (excluding background)
        pred_ids = np.unique(pred)[1:]
        gt_ids = np.unique(gt)[1:]
        
        # Create segments_info for predictions
        for segment_id in pred_ids:
            pred_annotation['segments_info'].append({
                'id': int(segment_id),
                'category_id': 1,  # Single category for now
                'area': int(np.sum(pred == segment_id))
            })
        
        # Create segments_info for ground truth
        for segment_id in gt_ids:
            gt_annotation['segments_info'].append({
                'id': int(segment_id),
                'category_id': 1,
                'area': int(np.sum(gt == segment_id))
            })
        
        # Compute PQ using official implementation
        pq_result = pq_compute(
            gt_annotation, pred_annotation, 
            pred, gt,
            categories=[{'id': 1, 'isthing': True}]
        )
        
        # Extract metrics
        if pq_result:
            metrics = {
                'PQ': pq_result['All']['pq'],
                'SQ': pq_result['All']['sq'],
                'RQ': pq_result['All']['rq']
            }
        else:
            metrics = {'PQ': 0.0, 'SQ': 0.0, 'RQ': 0.0}
        
        return metrics
    
    def compute_aji_simple(self, pred: np.ndarray, gt: np.ndarray) -> float:
        """
        Compute Aggregated Jaccard Index (AJI) for instance segmentation.
        
        This is a simplified but commonly used implementation for histopathology.
        
        Parameters:
        -----------
        pred : np.ndarray
            Predicted instance mask
        gt : np.ndarray
            Ground truth instance mask
            
        Returns:
        --------
        float : AJI score
        """
        from sklearn.metrics import jaccard_score
        
        pred_instances = np.unique(pred)[1:]
        gt_instances = np.unique(gt)[1:]
        
        if len(gt_instances) == 0:
            return 1.0 if len(pred_instances) == 0 else 0.0
        
        matched_gt = set()
        intersection_sum = 0
        
        # For each predicted instance, find best matching GT
        for pred_id in pred_instances:
            pred_mask = (pred == pred_id).flatten()
            best_iou = 0
            best_gt_id = None
            
            for gt_id in gt_instances:
                if gt_id in matched_gt:
                    continue
                gt_mask = (gt == gt_id).flatten()
                
                # Use sklearn's jaccard_score
                iou = jaccard_score(gt_mask, pred_mask, zero_division=0)
                
                if iou > best_iou:
                    best_iou = iou
                    best_gt_id = gt_id
            
            if best_gt_id is not None:
                matched_gt.add(best_gt_id)
                gt_mask = (gt == best_gt_id)
                pred_mask = (pred == pred_id)
                intersection_sum += np.sum(pred_mask & gt_mask)
        
        # Calculate union of all instances
        union_sum = np.sum((pred > 0) | (gt > 0))
        
        return intersection_sum / union_sum if union_sum > 0 else 0.0
    
    def evaluate_pair(self, pred_path: Path, gt_path: Path) -> Dict[str, float]:
        """
        Evaluate a single prediction-ground truth pair using library functions.
        
        Parameters:
        -----------
        pred_path : Path
            Path to predicted mask
        gt_path : Path
            Path to ground truth mask
            
        Returns:
        --------
        dict : Dictionary containing all computed metrics
        """
        # Load images
        pred = io.imread(pred_path)
        gt = io.imread(gt_path)

        # if pred is RGB, convert to 1-channel
        if pred.ndim == 3 and pred.shape[2] == 3:
            pred = (pred.sum(axis=2) > 0).astype(np.uint8) * 255  # binary 0/255

        
        # Ensure same shape
        if pred.shape != gt.shape:
            pred = resize(
                pred,
                gt.shape,
                order=0,              # nearest neighbor (keeps labels)
                preserve_range=True,
                anti_aliasing=False
            ).astype(pred.dtype)
        assert pred.shape == gt.shape, f"Shape mismatch: {pred.shape} vs {gt.shape}"
        
        # Initialize results
        metrics = {'filename': pred_path.name}
        
        # Binarize for semantic metrics
        pred_binary = (pred > 0).astype(np.uint8)
        gt_binary = (gt > 0).astype(np.uint8)
        
        # Compute semantic metrics using sklearn
        confusion_metrics = self.compute_confusion_matrix_metrics(pred_binary, gt_binary)
        metrics.update(confusion_metrics)
        
        # Compute boundary metrics using surface-distance library
        try:
            boundary_metrics = self.compute_boundary_metrics(pred_binary, gt_binary)
            metrics.update(boundary_metrics)
        except Exception as e:
            print(f"Warning: Could not compute boundary metrics for {pred_path.name}: {e}")
            metrics.update({
                'HD95': np.nan,
                'Surface_Dice': np.nan,
                'Avg_Surface_Distance': np.nan
            })
        
        # Compute instance metrics if requested
        if self.instance_segmentation:
            # AJI (custom but uses sklearn's jaccard internally)
            metrics['AJI'] = self.compute_aji_simple(pred, gt)
            
            # Panoptic Quality (if panopticapi is available)
            if self.panopticapi_available:
                try:
                    pq_metrics = self.compute_instance_metrics_panoptic(pred, gt)
                    metrics.update(pq_metrics)
                except Exception as e:
                    print(f"Warning: Could not compute PQ metrics for {pred_path.name}: {e}")
                    metrics.update({'PQ': np.nan, 'SQ': np.nan, 'RQ': np.nan})
        
        return metrics
    
    def evaluate_all(self, file_pattern: str = "*.png") -> pd.DataFrame:
        """
        Evaluate all image pairs in the directories.
        
        Parameters:
        -----------
        file_pattern : str
            Glob pattern for image files
            
        Returns:
        --------
        pd.DataFrame : DataFrame containing evaluation results
        """
        pred_files = sorted(self.pred_dir.glob(file_pattern))
        
        if len(pred_files) == 0:
            raise ValueError(f"No files found matching pattern '{file_pattern}' in {self.pred_dir}")
        
        print(f"Found {len(pred_files)} files to evaluate")
        
        for pred_path in pred_files:
            gt_path = self.gt_dir / pred_path.name
            
            if not gt_path.exists():
                print(f"Warning: No ground truth found for {pred_path.name}, skipping...")
                continue
            
            print(f"Evaluating: {pred_path.name}")
            
            try:
                metrics = self.evaluate_pair(pred_path, gt_path)
                self.results.append(metrics)
            except Exception as e:
                print(f"Error evaluating {pred_path.name}: {str(e)}")
                continue
        
        # Convert to DataFrame
        df = pd.DataFrame(self.results)
        
        # Add summary statistics
        if len(df) > 0:
            summary = df.select_dtypes(include=[np.number]).mean()
            summary['filename'] = 'MEAN'
            df = pd.concat([df, pd.DataFrame([summary])], ignore_index=True)
            
            std_row = df.select_dtypes(include=[np.number]).std()
            std_row['filename'] = 'STD'
            df = pd.concat([df, pd.DataFrame([std_row])], ignore_index=True)
        
        return df
    
    def save_results(self, df: pd.DataFrame, output_path: str):
        """Save evaluation results to CSV file."""
        df.to_csv(output_path, index=False, float_format='%.4f')
        print(f"\nResults saved to: {output_path}")


def main():
    """Main function with command-line interface."""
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
        """
    )
    
    parser.add_argument('--pred', required=True, help='Directory with predicted masks')
    parser.add_argument('--gt', required=True, help='Directory with ground truth masks')
    parser.add_argument('--output', default='evaluation_results.csv', help='Output CSV file')
    parser.add_argument('--pattern', default='*.png', help='File pattern (default: *.png)')
    parser.add_argument('--instance', action='store_true', help='Enable instance metrics')
    parser.add_argument('--dataset', default='colon', help='Dataset name')
    parser.add_argument('--json_dir', default=None, help='Directory with json files')
    parser.add_argument('--out_gt_like_pred', default=None, help='Directory to save gt like pred')
    args = parser.parse_args()
    
    # Create evaluator
    evaluator = SimpleSegmentationEvaluator(
            pred_dir=args.pred,
            gt_dir=args.gt,
            instance_segmentation=args.instance,
            dataset=args.dataset,
            json_dir=args.json_dir,
            out_gt_like_pred=args.out_gt_like_pred
        )

    
    # Run evaluation
    print(f"\n{'='*60}")
    print("Segmentation Evaluation (Using Built-in Functions)")
    print(f"{'='*60}")
    print(f"Predictions: {args.pred}")
    print(f"Ground Truth: {args.gt}")
    print(f"Mode: {'Instance' if args.instance else 'Semantic'} Segmentation")
    print(f"{'='*60}\n")
    
    results_df = evaluator.evaluate_all(file_pattern=args.pattern)
    
    # Display results
    print(f"\n{'='*60}")
    print("Evaluation Results")
    print(f"{'='*60}")
    print(results_df.to_string(index=False))
    
    # Save results
    evaluator.save_results(results_df, args.output)
    
    print(f"\n{'='*60}")
    print(f"Evaluation complete! Processed {len(results_df)-2} images")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
