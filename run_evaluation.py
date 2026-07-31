from collections import defaultdict
import os
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from get_dmod_coords import get_dmod_coordinates
from get_rpca_coords import get_rpca_coordinates

TEST_DIR = "new_data/for_testing"
OUTPUT_LOG_FILE = "output/results.txt"
DMOD_WEIGHTS = "dmodnet_10_10_2_new_lr_50.pth"
DISTANCE_THRESHOLD = 5.0

def get_gt_coordinates(txt_file_path, extension=".png"):
    """Parses a standard MOT tracking .txt file into a list of dictionaries."""
    frame_dict = defaultdict(list)
    with open(txt_file_path, 'r') as file:
        for line in file:
            if not line.strip(): continue
            parts = line.strip().split(',')
            frame_id, obj_id = int(parts[0]), int(parts[1])
            bbox_left, bbox_top = float(parts[2]), float(parts[3])
            bbox_width, bbox_height = float(parts[4]), float(parts[5])
            x1, y1 = int(bbox_left), int(bbox_top)
            x2, y2 = int(bbox_left + bbox_width), int(bbox_top + bbox_height)
            frame_dict[frame_id].append({"id": obj_id, "bbox": [x1, y1, x2, y2]})

    if not frame_dict: return []
    max_frame = max(frame_dict.keys())
    
    all_frame_results = []
    for frame_id in range(1, max_frame + 1):
        filename = f"{frame_id:06d}{extension}"
        all_frame_results.append({
            "filename": filename,
            "detections": frame_dict.get(frame_id, [])
        })
    return all_frame_results

def get_centers(boxes):
    """Helper to convert a list of [x1, y1, x2, y2] into [cx, cy] center points."""
    centers = []
    for box in boxes:
        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        centers.append([cx, cy])
    return np.array(centers)

def evaluate_predictions(pred_results, gt_results, distance_threshold):
    """Runs the Hungarian Algorithm frame-by-frame and calculates metrics."""
    tp, fp, fn = 0, 0, 0

    pred_dict = {os.path.splitext(f["filename"])[0]: f["detections"] for f in pred_results}
    gt_dict = {os.path.splitext(f["filename"])[0]: f["detections"] for f in gt_results}

    # 2. Get a unified set of all unique frames across both lists
    all_frame_names = set(pred_dict.keys()).union(set(gt_dict.keys()))

    # 3. Iterate through every single frame independently
    for frame_name in all_frame_names:
        
        # Pull the boxes for this frame (defaults to an empty list if the frame is missing)
        pred_boxes = [d['bbox'] for d in pred_dict.get(frame_name, [])]
        gt_boxes = [d['bbox'] for d in gt_dict.get(frame_name, [])]

        # Edge Cases: Empty frames
        if not pred_boxes and not gt_boxes:
            continue
        if not pred_boxes: # Prediction is empty (e.g., Tracker warming up) -> All GTs missed
            fn += len(gt_boxes)
            continue
        if not gt_boxes:   # GT is empty -> All Predictions are False Positives
            fp += len(pred_boxes)
            continue

        # Extract centers
        pred_centers = get_centers(pred_boxes)
        gt_centers = get_centers(gt_boxes)

        # Distance Matrix & Hungarian Matching
        dist_matrix = cdist(pred_centers, gt_centers, metric="euclidean")
        row_ind, col_ind = linear_sum_assignment(dist_matrix)

        valid_matches = 0
        for r, c in zip(row_ind, col_ind):
            if dist_matrix[r, c] <= distance_threshold:
                valid_matches += 1

        tp += valid_matches
        fp += len(pred_centers) - valid_matches
        fn += len(gt_centers) - valid_matches

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * ((precision * recall) / (precision + recall)) if (precision + recall) > 0 else 0.0

    return tp, fp, fn, precision, recall, f1

if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUTPUT_LOG_FILE), exist_ok=True)
    
    global_dmod_tp, global_dmod_fp, global_dmod_fn = 0, 0, 0
    global_rpca_tp, global_rpca_fp, global_rpca_fn = 0, 0, 0

    # Get a list of all folders in the test directory
    video_folders = sorted([f for f in os.listdir(TEST_DIR) if os.path.isdir(os.path.join(TEST_DIR, f))])

    with open(OUTPUT_LOG_FILE, 'w') as log_file:
        for vid_id in video_folders:
            print(f"Evaluating Video: {vid_id}...")
            video_path = os.path.join(TEST_DIR, vid_id, "img")
            gt_file = os.path.join(TEST_DIR, vid_id, "mot", f"{vid_id}.txt")

            # 1. Fetch Coordinates
            gt_coords = get_gt_coordinates(gt_file)
            dmod_coords = get_dmod_coordinates(video_path, DMOD_WEIGHTS)
            rpca_coords = get_rpca_coordinates(video_path)

            # 2. Evaluate
            d_tp, d_fp, d_fn, d_prec, d_rec, d_f1 = evaluate_predictions(dmod_coords, gt_coords, DISTANCE_THRESHOLD)
            r_tp, r_fp, r_fn, r_prec, r_rec, r_f1 = evaluate_predictions(rpca_coords, gt_coords, DISTANCE_THRESHOLD)

            # 3. Add to globals
            global_dmod_tp += d_tp; global_dmod_fp += d_fp; global_dmod_fn += d_fn
            global_rpca_tp += r_tp; global_rpca_fp += r_fp; global_rpca_fn += r_fn

            # 4. Print & Log Video Results
            result_str = (
                f"=== Results for {vid_id} ===\n"
                f"Metric        | DMODNet         | RPCA \n"
                f"--------------|-----------------|-----------------\n"
                f"True Pos (TP) | {d_tp:<15} | {r_tp}\n"
                f"False Pos(FP) | {d_fp:<15} | {r_fp}\n"
                f"False Neg(FN) | {d_fn:<15} | {r_fn}\n"
                f"Precision     | {d_prec:<15.4f} | {r_prec:.4f}\n"
                f"Recall        | {d_rec:<15.4f} | {r_rec:.4f}\n"
                f"F1 Score      | {d_f1:<15.4f} | {r_f1:.4f}\n\n"
            )
            print(result_str)
            log_file.write(result_str)

        # Print & Log Global Results
        g_dmod_prec = global_dmod_tp / (global_dmod_tp + global_dmod_fp) if (global_dmod_tp + global_dmod_fp) > 0 else 0
        g_dmod_rec = global_dmod_tp / (global_dmod_tp + global_dmod_fn) if (global_dmod_tp + global_dmod_fn) > 0 else 0
        g_dmod_f1 = 2 * ((g_dmod_prec * g_dmod_rec) / (g_dmod_prec + g_dmod_rec)) if (g_dmod_prec + g_dmod_rec) > 0 else 0

        g_rpca_prec = global_rpca_tp / (global_rpca_tp + global_rpca_fp) if (global_rpca_tp + global_rpca_fp) > 0 else 0
        g_rpca_rec = global_rpca_tp / (global_rpca_tp + global_rpca_fn) if (global_rpca_tp + global_rpca_fn) > 0 else 0
        g_rpca_f1 = 2 * ((g_rpca_prec * g_rpca_rec) / (g_rpca_prec + g_rpca_rec)) if (g_rpca_prec + g_rpca_rec) > 0 else 0

        global_str = (
            f"==========================================================\n"
            f"                  FINAL GLOBAL METRICS                    \n"
            f"==========================================================\n"
            f"Metric        | DMODNet         | RPCA \n"
            f"--------------|-----------------|-----------------\n"
            f"Total TP      | {global_dmod_tp:<15} | {global_rpca_tp}\n"
            f"Total FP      | {global_dmod_fp:<15} | {global_rpca_fp}\n"
            f"Total FN      | {global_dmod_fn:<15} | {global_rpca_fn}\n"
            f"Avg Precision | {g_dmod_prec:<15.4f} | {g_rpca_prec:.4f}\n"
            f"Avg Recall    | {g_dmod_rec:<15.4f} | {g_rpca_rec:.4f}\n"
            f"Avg F1 Score  | {g_dmod_f1:<15.4f} | {g_rpca_f1:.4f}\n"
        )
        print(global_str)
        log_file.write(global_str)
