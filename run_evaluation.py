import xml.etree.ElementTree as ET
import os
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

GT_DIR = "final_for_real"
PRED_DIR = "final_testing/predictions/absolute_10"
OUTPUT_LOG_FILE = f"{PRED_DIR}/results.txt"
MODEL_NAME = "DMODNet_5_2Y"
MODEL_WEIGHTS = "dmodnet_5_dice_2y.pth"
DISTANCE_THRESHOLD = 5.0

def get_center_from_xml(xml_root):
    """
    Given an xml root object, return an array of arrays
    [[cx, cy], [cx, cy], ...] representing the center 
    coordinates of every bounding box.
    """
    centers = []
    for obj in xml_root.findall("object"):
        bndbox = obj.find("bndbox")
        if bndbox is not None:
            xmin = float(bndbox.find('xmin').text)
            ymin = float(bndbox.find('ymin').text)
            xmax = float(bndbox.find('xmax').text)
            ymax = float(bndbox.find('ymax').text)
            
            # Calculate center points
            cx = (xmin + xmax) / 2.0
            cy = (ymin + ymax) / 2.0
            centers.append([cx, cy])
            
    return np.array(centers)

total_tp = 0
total_fp = 0
total_fn = 0

with open(OUTPUT_LOG_FILE, "w") as log:
    def log_print(message):
        print(message)
        log.write(message+"\n\n")

    gt_folder = os.listdir(GT_DIR)
    pred_folder = os.listdir(PRED_DIR)
    for vid_id in pred_folder:
        if vid_id not in gt_folder:
            print(f"{vid_id} not found in gt. Skipping")
            continue

        tp = 0
        fp = 0
        fn = 0

        gt_xml_folder = os.path.join(GT_DIR, vid_id, "Annotations")
        pred_xml_folder = os.path.join(PRED_DIR, vid_id, "xmls")

        pred_xml_files = os.listdir(pred_xml_folder)
        if len(os.listdir(gt_xml_folder)) != len(pred_xml_files):
            print(f"{vid_id} prediction does not match gt. Skipping")
            continue

        for xml_file in pred_xml_files[3:]:
            pred_path = os.path.join(pred_xml_folder, xml_file)
            pred_root = ET.parse(pred_path).getroot()

            gt_path = os.path.join(gt_xml_folder, xml_file)
            gt_root = ET.parse(gt_path).getroot()

            pred_centers = get_center_from_xml(pred_root)
            gt_centers = get_center_from_xml(gt_root)

            if len(pred_centers) == 0 and len(gt_centers) == 0:
                continue
            elif len(pred_centers) == 0:
                fn += len(gt_centers)
                continue
            elif len(gt_centers) == 0:
                fp += len(pred_centers)
                continue

            dist_matrix = cdist(pred_centers, gt_centers, metric="euclidean")
            row_ind, col_ind = linear_sum_assignment(dist_matrix)

            valid_matches = 0
            for r, c in zip(row_ind, col_ind):
                if dist_matrix[r, c] <= DISTANCE_THRESHOLD:
                    valid_matches += 1

            tp += valid_matches
            fp += len(pred_centers) - valid_matches
            fn += len(gt_centers) - valid_matches

        precision = tp/(tp+fp)
        recall = tp/(tp+fn)
        f1 = 2*((precision*recall)/(precision+recall))

        log_print(f"=== Results for {vid_id} ===\
    \nTrue Positive: {tp}\
    \nFalse Positive: {fp}\
    \nFalse Negative: {fn}\
    \nPrecision: {precision}\
    \nRecall: {recall}\
    \nF1: {f1}")
        
        total_tp += tp
        total_fp += fp
        total_fn += fn

    precision = total_tp/(total_tp+total_fp)
    recall = total_tp/(total_tp+total_fn)
    f1 = 2*((precision*recall)/(precision+recall))

    log_print(f"=== Overall results ===\
    \nTrue Positive: {total_tp}\
    \nFalse Positive: {total_fp}\
    \nFalse Negative: {total_fn}\
    \nPrecision: {precision}\
    \nRecall: {recall}\
    \nF1: {f1}")
