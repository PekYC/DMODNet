import torch
import cv2
import os
import numpy as np
import time
from scipy.sparse.csgraph import connected_components

from main import DMODNet
from components.sort import Sort
from components.local_threshold import local_threshold

def get_dmod_coordinates(
    input_path, 
    model_weights_path, 
    num_iterations=10, 
    num_frames=10, 
    interval=2, 
    lt_size=7, 
    binary_threshold=75, 
    device_name="cuda"
):
    """
    Runs DMOD + SORT on a folder of images and returns a list of bounding box coordinates.
    """
    device = torch.device(device_name)

    # Initialize model
    model = DMODNet(num_iterations=num_iterations, evaluation=True, return_all=False, return_background=False)
    state_dict = torch.load(model_weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # Initialize SORT tracker
    mot_tracker = Sort(max_age=5, min_hits=5, iou_threshold=0.1)

    images = sorted([file for file in os.listdir(input_path) if file.endswith(".png")])
    if not images:
        print(f"No images found in {input_path}")
        return []

    # Handle image resizing logic
    height, width, _ = cv2.imread(os.path.join(input_path, images[0])).shape
    if height > 1000:
        height = height // 2
        width = width // 2

    if width > 1000:
        width = width // 2
        height = height // 2

    print(f"Processing resolution: {width}x{height}")

    fifo_tensor = torch.zeros((width * height, num_frames), dtype=torch.float32)
    frames_loaded = 0
    
    # Store all coordinates across the video
    all_frame_results = []

    print("Model loaded, running predictions")
    start_time = time.time()
    
    for i, file in enumerate(images):
        is_even = (i % interval == 0)

        # Skip logic for frame buffering
        if frames_loaded < num_frames and not is_even:
            continue

        # Process colour image
        colour_img = cv2.imread(os.path.join(input_path, file), cv2.IMREAD_COLOR)
        colour_img = cv2.resize(colour_img, (width, height), interpolation=cv2.INTER_AREA)

        # Add gray image to tensor
        if is_even:
            gray_img = cv2.cvtColor(colour_img, cv2.COLOR_BGR2GRAY)
            tensor_img = torch.from_numpy(gray_img).float() / 255.0

            fifo_tensor = torch.roll(fifo_tensor, shifts=-1, dims=1)
            fifo_tensor[:, -1] = tensor_img.view(-1)
            frames_loaded += 1

        if frames_loaded < num_frames:
            continue

        if is_even:
            # run prediction
            batch_tensor = fifo_tensor.unsqueeze(0).to(device)
            with torch.no_grad():
                predicted_output = model(batch_tensor)

            heatmap_array = predicted_output.view(height, width).cpu().numpy()
            clipped_image = np.clip(heatmap_array, a_min=0.0, a_max=1.0)
            clipped_image = (clipped_image * 255).astype(np.uint8)

            # Post processing
            edited_image = local_threshold(clipped_image, lt_size)
            edited_image = cv2.normalize(edited_image, None, 0, 255, cv2.NORM_MINMAX)
            _, edited_image = cv2.threshold(edited_image, binary_threshold, 255, cv2.THRESH_BINARY)
            edited_image = cv2.dilate(edited_image, np.ones((3, 3), np.uint8), iterations=1)

            # Tracking
            contours, _ = cv2.findContours(edited_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            detections = []
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                detections.append([x, y, x+w, y+h])

            detections = np.array(detections) if len(detections) > 0 else np.empty((0, 4))
            track_bbs_ids = mot_tracker.update(detections)
        else:
            # run interpolation
            track_bbs_ids = mot_tracker.interpolate()

        # Extract grouping results and coordinates
        current_frame_detections = []
        if len(track_bbs_ids) > 0:
            boxes = track_bbs_ids[:, :4]
            ids = track_bbs_ids[:, 4]

            xx1 = np.maximum(boxes[:, None, 0], boxes[None, :, 0])
            yy1 = np.maximum(boxes[:, None, 1], boxes[None, :, 1])
            xx2 = np.minimum(boxes[:, None, 2], boxes[None, :, 2])
            yy2 = np.minimum(boxes[:, None, 3], boxes[None, :, 3])

            overlaps = (xx2 - xx1 > 0) & (yy2 - yy1 > 0)
            n_components, labels = connected_components(overlaps, directed=False)

            for comp in range(n_components):
                group_indices = np.where(labels == comp)[0]
                group_boxes = boxes[group_indices]

                x1 = int(np.min(group_boxes[:, 0]))
                y1 = int(np.min(group_boxes[:, 1]))
                x2 = int(np.max(group_boxes[:, 2]))
                y2 = int(np.max(group_boxes[:, 3]))

                surviving_id = int(np.min(ids[group_indices]))
                
                # Append to current frame's payload rather than drawing a rectangle
                current_frame_detections.append({
                    "id": surviving_id,
                    "bbox": [x1, y1, x2, y2]
                })

        # Append final processed frame to main array
        all_frame_results.append({
            "filename": file,
            "detections": current_frame_detections
        })

    end_time = time.time()
    print(f"Finished processing in {end_time - start_time:.2f} seconds")

    return all_frame_results