"""
Using a pth file, run predictions on an entire folder. Folder should have the 
following flattened structure:
root
 | 001
 | | 000001.jpg
 | | 000002.jpg
 | | 000003.jpg
 ...

"""
import torch
import os
import cv2
import subprocess
import numpy as np
from main import natural_sort_key, DMODNet
from components.draw import draw
from components.binarizer import binarizer
from components.morpher import closer, opener
from components.local_threshold import local_threshold
from components.contraster import contraster
from tools.sort import Sort

# ==========================================
# CONFIGURATION
# ==========================================
DATA_ROOT = "dataset/train/Split_Inputs"   
OUTPUT_ROOT = "eval_metrics/11_11_new_data_tired"        
MODEL_WEIGHTS = "dmodnet_11_11_new_data.pth"    
BATCH_SIZE = 8
WINDOW_SIZE = 11
# ==========================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Model Setup
    print("Loading model...")
    model = DMODNet(num_iterations=11, evaluation=True, return_all=False)
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=device))
    model.to(device)
    model.eval()

    video_ids = sorted([d for d in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, d))])[:6]
    print(f"Found {len(video_ids)} video sequences to process.")

    # 2. Prediction Loop
    with torch.no_grad():
        for vid_id in video_ids:
            print(f"\n--- Processing video {vid_id} ---")

            seq_input_folder = os.path.join(DATA_ROOT, vid_id)
            seq_masks_folder = os.path.join(OUTPUT_ROOT, vid_id, "masks")
            seq_xml_folder = os.path.join(OUTPUT_ROOT, vid_id, "xmls")
            os.makedirs(seq_masks_folder, exist_ok=True)
            os.makedirs(seq_xml_folder, exist_ok=True)
            
            mot_tracker = Sort(max_age=10, min_hits=3, iou_threshold=0.3)

            # Grab only images and sort them naturally
            frames = sorted(
                [f for f in os.listdir(seq_input_folder) if f.lower().endswith(('.jpg', '.png', '.jpeg'))],
                key=natural_sort_key
            )

            if len(frames) < WINDOW_SIZE:
                print(f"Skipping {vid_id}: Not enough frames ({len(frames)} < {WINDOW_SIZE})")
                continue

            # --- FIFO Tensor Initialization ---
            fifo_tensor = torch.zeros((512 * 512, WINDOW_SIZE), dtype=torch.float32)
            frames_loaded = 0
            
            # Manual batching accumulators
            O_matrices_batch = []
            frame_names_batch = []
            orig_img_paths_batch = []

            for i, frame_filename in enumerate(frames):
                img_path = os.path.join(seq_input_folder, frame_filename)
                
                # 1. Read & Process exactly 1 new frame
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    raise ValueError(f"Could not read image: {img_path}")
                    
                img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
                tensor_img = torch.from_numpy(img).float() / 255.0
                
                # 2. Roll FIFO left and insert the new frame at the end
                fifo_tensor = torch.roll(fifo_tensor, shifts=-1, dims=1)
                fifo_tensor[:, -1] = tensor_img.view(-1)
                frames_loaded += 1

                # 3. Only start predicting once the FIFO has a full 11-frame history
                if frames_loaded >= WINDOW_SIZE:
                    # Calculate the center frame of the current window for drawing/saving
                    center_idx = i - (WINDOW_SIZE // 2)
                    center_frame_filename = frames[center_idx]
                    center_frame_basename = os.path.splitext(center_frame_filename)[0]
                    center_frame_path = os.path.join(seq_input_folder, center_frame_filename)
                    
                    O_matrices_batch.append(fifo_tensor.clone())
                    frame_names_batch.append(center_frame_basename)
                    orig_img_paths_batch.append(center_frame_path)

                    # ==========================================
                    # BATCH EXECUTION & POST-PROCESSING
                    # ==========================================
                    if len(O_matrices_batch) == BATCH_SIZE or i == len(frames) - 1:
                        
                        O_batch = torch.stack(O_matrices_batch, dim=0).to(device, non_blocking=True)
                        predictions = model(O_batch) 
                
                        current_batch_size = predictions.size(0)
                        masks = predictions.view(current_batch_size, 512, 512).cpu().numpy()

                        for b_idx in range(current_batch_size):
                            f_name = frame_names_batch[b_idx]
                            orig_img_path = orig_img_paths_batch[b_idx]
                            mask = masks[b_idx]
                            
                            processed_mask = np.clip(mask, a_min=0.0, a_max=1.0)
                            visible_mask = (processed_mask * 255).astype(np.uint8)

                            # Post-processing
                            visible_mask = binarizer(visible_mask, 5)
                            visible_mask = closer(visible_mask, 2)

                            # Tracking
                            contours, _  = cv2.findContours(visible_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                            detections = []

                            for contour in contours:
                                x, y, w, h = cv2.boundingRect(contour)
                                detections.append([x, y, x+w, y+h])

                            detections = np.array(detections) if len(detections) > 0 else np.empty((0, 4))
                            track_bbs_ids = mot_tracker.update(detections)

                            # Resizing & Display Canvas
                            original_image = cv2.imread(orig_img_path, cv2.IMREAD_COLOR)
                            orig_h, orig_w = original_image.shape[:2]
                            scale_x = orig_w / 512.0
                            scale_y = orig_h / 512.0
                            display_image = cv2.resize(original_image, (512, 512), interpolation=cv2.INTER_AREA)

                            # XML Generation
                            xml_content = f"""<annotation>
    <folder>{vid_id}</folder>
    <filename>{f_name}.jpg</filename>
    <size>
        <width>{orig_w}</width>
        <height>{orig_h}</height>
        <depth>3</depth>
    </size>"""
                            
                            if len(track_bbs_ids) > 0:
                                track_bbs_ids = track_bbs_ids[track_bbs_ids[:, 4].argsort()]

                            for tracked_object in track_bbs_ids:
                                x1, y1, x2, y2 = map(int, tracked_object[:4])
                                track_id = int(tracked_object[4])

                                orig_x1 = int(x1 * scale_x)
                                orig_y1 = int(y1 * scale_y)
                                orig_x2 = int(x2 * scale_x)
                                orig_y2 = int(y2 * scale_y)

                                xml_content += f"""
    <object>
        <name>target</name>
        <track_id>{track_id}</track_id>
        <bndbox>
            <xmin>{orig_x1}</xmin>
            <ymin>{orig_y1}</ymin>
            <xmax>{orig_x2}</xmax>
            <ymax>{orig_y2}</ymax>
        </bndbox>
    </object>"""

                                cv2.rectangle(display_image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)

                            # Save out to output folder
                            xml_content += "\n</annotation>"
                            xml_save_path = os.path.join(seq_xml_folder, f"{f_name}.xml")
                            with open(xml_save_path, 'w') as xml_file:
                                xml_file.write(xml_content)

                            img_save_path = os.path.join(seq_masks_folder, f"{f_name}.jpg")
                            cv2.imwrite(img_save_path, display_image)
                        
                        # Clear out the batch lists
                        O_matrices_batch = []
                        frame_names_batch = []
                        orig_img_paths_batch = []
                
            print(f"Done! Predicted masks saved to: {seq_masks_folder}")
            ffmpeg_command = f"ffmpeg -y -framerate 10 -pattern_type glob -i '{seq_masks_folder}/*.jpg' -c:v libx264 -pix_fmt yuv420p '{OUTPUT_ROOT}/{vid_id}/{vid_id}_final_output.mp4'"

            try:
                subprocess.run(ffmpeg_command, shell=True, check=True)
                print(f"Video successfully generated: {vid_id}_final_output.mp4")
            except subprocess.CalledProcessError as e:
                print(f"An error occurred while trying to run FFmpeg: {e}")

if __name__ == '__main__':
    main()