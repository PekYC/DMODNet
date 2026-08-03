"""
process_video.py

Execution and inference pipeline for DMODNet (Deep Unfolding Network for Moving Object Detection).

This script provides a command-line interface to process video files through the 
pre-trained DMODNet architecture. It handles the complete video processing lifecycle:
1. Video I/O and hardware-accelerated frame decoding.
2. Dynamic frame-skipping logic to maintain target FPS without bottlenecking the GPU.
3. Model inference to extract the moving object (foreground) mask.
4. Post-processing steps including local thresholding, scaling, binarization, and morphological opening.
5. Multi-object tracking using the SORT (Simple Online and Realtime Tracking) algorithm 
   to maintain object IDs and estimate bounding boxes across skipped frames.
6. Rendering and exporting the final annotated video.
"""

import argparse
import torch
import cv2
import numpy as np
import imageio
from main import DMODNet
from components.sort import Sort
from components.local_threshold import local_threshold
from scipy.sparse.csgraph import connected_components

def main():
    # Arguments
    parser = argparse.ArgumentParser(description="DMODNet full pipeline")
    parser.add_argument("--input", required=True, help="Path to input video (.mp4)")
    parser.add_argument("--output", required=True, help="Path to output video (.mp4)")
    parser.add_argument("--weights", required=True, help="Path to pytorch weights (.pth)")
    parser.add_argument("--num_iterations", type=int, default=10, help="Number of DMOD iterations, default 10")
    parser.add_argument("--num_frames", type=int, default=10, help="Number of frames to generate one prediction")
    parser.add_argument("--interval", type=int, default=2, help="Frame skip interval (2 means 1 pred every 2 frames)")
    parser.add_argument("--lt_size", type=int, default=7, help="Size of local threshold window")
    parser.add_argument("--lt_k", type=int, default=2, help="K factor for local threshold")
    parser.add_argument("--binary_threshold", type=int, default=75, help="Binarisation threshold")
    parser.add_argument("--max_age", type=int, default=5, 
                        help="Number of frames an object can be missing before SORT discards it")
    parser.add_argument("--min_hits", type=int, default=5, 
                        help="Number of frames an object needs to be detected before SORT displays it")
    parser.add_argument("--iou_threshold", type=float, default=0.1, help="Minimum overlap for a valid SORT detection")

    args = parser.parse_args()


    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading model weights from {args.weights}")
    model = DMODNet(num_iterations=args.num_iterations, evaluation=True, return_all=False, return_background=False)
    state_dict = torch.load(args.weights, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    mot_tracker = Sort(max_age=args.max_age, min_hits=args.min_hits, iou_threshold=args.iou_threshold)


    # Video I/O
    print(f"Opening video: {args.input}")
    reader = imageio.get_reader(args.input)
    fps = reader.get_meta_data()['fps']

    first_frame = reader.get_data(0)
    height, width, _ = first_frame.shape

    if height > 1000 or width > 1000:
        height = height//2
        width = width//2

    writer = imageio.get_writer(args.output, fps=fps)


    # Prediction
    fifo_tensor = torch.zeros((width * height, args.num_frames), dtype=torch.float32)
    frames_loaded = 0

    print("Model loaded, running predictions")
    for i, frame in enumerate(reader):
        is_process_frame = (i % args.interval == 0)

        if frames_loaded < args.num_frames and not is_process_frame:
            continue

        # Process colour image
        colour_img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        colour_img = cv2.resize(colour_img, (width, height), interpolation=cv2.INTER_AREA)
        track_img = colour_img.copy()

        # Add gray image to tensor
        if is_process_frame:
            gray_img = cv2.cvtColor(colour_img, cv2.COLOR_BGR2GRAY)
            tensor_img = torch.from_numpy(gray_img).float() / 255.0

            fifo_tensor = torch.roll(fifo_tensor, shifts=-1, dims=1)
            fifo_tensor[:, -1] = tensor_img.view(-1)
            frames_loaded += 1

        if frames_loaded < args.num_frames:
            continue

        if is_process_frame:
            # run prediction
            batch_tensor = fifo_tensor.unsqueeze(0).to(device)
            with torch.no_grad():
                predicted_output = model(batch_tensor)

            heatmap_array = predicted_output.view(height, width).cpu().numpy()
            clipped_image = np.clip(heatmap_array, a_min=0.0, a_max=1.0)
            clipped_image = (clipped_image * 255).astype(np.uint8)

            # Post processing
            edited_image = local_threshold(clipped_image, args.lt_size)
            edited_image = cv2.normalize(edited_image, None, 0, 255, cv2.NORM_MINMAX)
            _, edited_image = cv2.threshold(edited_image, args.binary_threshold, 255, cv2.THRESH_BINARY)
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

        # Draw results on colour image
        if len(track_bbs_ids) > 0:
            boxes = track_bbs_ids[:, :4]
            ids = track_bbs_ids[:, 4]

            # This part is to merge boxes together if they are overlapping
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

                cv2.rectangle(track_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)

        # Writing
        track_img_rgb = cv2.cvtColor(track_img, cv2.COLOR_BGR2RGB)
        writer.append_data(track_img_rgb)


    # Cleanup
    writer.close()
    reader.close()
    print(f"Processing complete! Video saved to {args.output}")

if __name__ == "__main__":
    main()

