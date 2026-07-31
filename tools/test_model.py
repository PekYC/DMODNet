import torch
import cv2
import os
import numpy as np
from main import natural_sort_key, DMODNet
from components.rpca import robust_pca
from components.local_threshold import local_threshold
from components.morpher import opener, closer
from components.contraster import contraster
from components.binarizer import binarizer
from tools.sort import Sort

def extract_boxes_and_scores(binarised_image, threshold=0.5, merge_distance=5):
    """
    Extracts bounding boxes from a continuous heatmap and merges those 
    that are within a specified distance of each other's edges.
    
    raw_heatmap: 2D numpy array (e.g., 514x514) with values between 0.0 and 1.0.
    threshold: The cutoff to determine what is background vs foreground.
    merge_distance: Maximum distance in pixels between the edges of two bounding boxes to merge them.
    
    Returns:
    boxes: np.array of shape (N, 4) in [xmin, ymin, xmax, ymax] format.
    """    
    # 2. Find the contours (the islands/blobs of pixels)
    contours, _ = cv2.findContours(binarised_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    initial_boxes = []
    
    for contour in contours:
        # 3. Get the bounding box coordinates for this blob
        x, y, w, h = cv2.boundingRect(contour)
        initial_boxes.append([x, y, x+w, y+h])
        
    merged_boxes = initial_boxes.copy()
    merges_occured = True

    while merges_occured:
        merges_occured = False
        consolidated = []

        while merged_boxes:
            current_box = merged_boxes.pop(0)
            xmin1, ymin1, xmax1, ymax1 = current_box

            merged = False
            for i, other_box in enumerate(consolidated):
                xmin2, ymin2, xmax2, ymax2 = other_box
                dx = max(0, max(xmin1, xmin2) - min(xmax1, xmax2))
                dy = max(0, max(ymin1, ymin2) - min(ymax1, ymax2))

                if dx <= merge_distance and dy <= merge_distance:
                    consolidated[i] = [
                        min(xmin1, xmin2),
                        min(ymin1, ymin2),
                        max(xmax1, xmax2),
                        max(ymax1, ymax2)
                    ]
                    merged = True
                    merges_occured = True
                    break

            if not merged:
                consolidated.append(current_box)

        merged_boxes = consolidated
    return np.array(merged_boxes)


def test_dmod(model_path, num_iterations, test_folder):
    """
    Given a folder of images, output the predictions as an array of centers
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DMODNet(num_iterations = num_iterations, return_background=True)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    mot_tracker = Sort(max_age=5, min_hits=3, iou_threshold=0.3)

    all_files = [f for f in os.listdir(test_folder) if f.endswith(".jpg")]
    all_files = sorted(all_files, key=natural_sort_key)

    output = []
    skipped = 0

    for i in range(0, len(all_files), 5):
        chunk_files = all_files[i:i+5]

        if len(chunk_files) < 5:
            skipped = len(chunk_files)
            print(f"skipping {skipped}")
            break

        flattened_frames = []
        for file in chunk_files:
            img_path = os.path.join(test_folder, file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (512, 512))
            tensor_img = torch.from_numpy(img).float() / 255.0
            flattened = tensor_img.view(-1, 1)
            flattened_frames.append(flattened)

        # Create the Observation Matrix O: Shape (262144, 5)
        O_matrix = torch.cat(flattened_frames, dim=1)

        # FIX 1: Add a batch dimension -> Shape becomes (1, 262144, 5)
        O_matrix = O_matrix.unsqueeze(0) 

        # FIX 2: Move the data to the GPU (or CPU) to match the model
        O_matrix = O_matrix.to(device) 

        # --- 3. PREDICTION (DIAGNOSTIC MODE) ---
        with torch.no_grad():
            background_heatmap = model(O_matrix)

        background_heatmap = background_heatmap.squeeze().cpu().numpy()
        background_heatmap = background_heatmap.reshape(512, 512)
        background_heatmap = np.clip(background_heatmap, 0.0, 1.0)

        for file in chunk_files:
            img_path = os.path.join(test_folder, file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (512, 512))
            img_normalised = img.astype(np.float32) / 255.0

            foreground = img_normalised - background_heatmap
            frame = (foreground * 255.0).clip(0, 255).astype(np.uint8)

            # Post-processing
            frame = contraster(frame, 120, 2)
            frame = binarizer(frame, 10)
            frame = closer(frame, 2)
            frame = opener(frame, 2)

            # Tracking
            contours, _  = cv2.findContours(frame, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            detections = []

            for idx, contour in enumerate(contours):
                x, y, w, h = cv2.boundingRect(contour)
                detections.append([x, y, x+w, y+h])

            if len(detections) > 0:
                detections = np.array(detections)
            else:
                detections = np.empty((0, 4))

            track_bbs_ids = mot_tracker.update(detections)

            canvas = np.zeros_like(frame)
            for tracked_object in track_bbs_ids:
                x1, y1, x2, y2 = map(int, tracked_object[:4])
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 2)
        
            output.append(canvas)

    final_output = np.array(output)
    return final_output, skipped


def test_rpca(model_path, num_iterations, test_folder):
    all_files = [f for f in os.listdir(test_folder) if f.endswith(".jpg")]
    all_files = sorted(all_files, key=natural_sort_key)

    output = []
    original_shape = (512, 512)

    skipped = 0
    for i in range(0, len(all_files), 40):
        chunk_files = all_files[i:i+40]

        if len(chunk_files) < 40:
            skipped = len(chunk_files)
            print(f"skipping {skipped}")
            break

        flattened_frames = []
        for file in chunk_files:
            img_path = os.path.join(test_folder, file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (512, 512))

            flattened_frames.append(img.flatten())

        V = np.column_stack(flattened_frames).astype(np.float32)

        B, F = robust_pca(V)

        for j in range(40):
            frame = F[:, j].reshape(original_shape)
            frame = np.abs(frame)

            frame = local_threshold(frame, 25)
            frame = contraster(frame, 50, 2)
            output_image = binarizer(frame, 20)

            output.append(output_image)
    final_output = np.array(output)

    return final_output, skipped
