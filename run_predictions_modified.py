"""
Using a pth file, run predictions on an entire folder of images.
root
 | 001
 | | JPEGImages
 | | | patch_000001
 | | | patch_000002
 | | | | 000002.jpg
 | | | | 000004.jpg
 ...

"""
import torch
import os
import shutil
import cv2
import subprocess
import numpy as np
from torch.utils.data import Dataset, DataLoader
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
DATA_ROOT = "new_data/test_5_middle/inputs"   
OUTPUT_ROOT = "eval_metrics/og_pth_SAT/masks"        
MODEL_WEIGHTS = "dmodnet_5_dice_2y.pth"    
BATCH_SIZE = 8                     
# ==========================================

class PatchDataset(Dataset):
    def __init__(self, input_dir):
        self.input_dir = input_dir
        # Automatically grab all subfolders in the input directory
        self.patch_folders = sorted(
            [p for p in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, p))],
            key=natural_sort_key
        )

    def __len__(self):
        return len(self.patch_folders)

    def __getitem__(self, idx):
        patch_name = self.patch_folders[idx]
        patch_path = os.path.join(self.input_dir, patch_name)
        
        # Grab exactly 5 frames for the DMOD observation matrix
        frame_files = sorted(os.listdir(patch_path), key=natural_sort_key)[:5]
        
        flattened_frames = []
        for file in frame_files:
            img_path = os.path.join(patch_path, file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            
            # Safety check in case a folder is empty or image is corrupt
            if img is None:
                raise ValueError(f"Could not read image: {img_path}")
                
            img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
            tensor_img = torch.from_numpy(img).float() / 255.0
            flattened = tensor_img.view(-1, 1)
            flattened_frames.append(flattened)

        O_matrix = torch.cat(flattened_frames, dim=1)
        
        # Optional: grab the path of the middle frame in case you want to draw boxes later
        middle_frame_path = os.path.join(patch_path, frame_files[-1]) 
        
        return O_matrix, patch_name, middle_frame_path


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Model Setup
    print("Loading model...")
    model = DMODNet(num_iterations=5, evaluation=True, return_all=False)
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=device))
    model.to(device)
    model.eval()

    video_ids = sorted([d for d in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, d))])
    print(f"Found {len(video_ids)} video sequences to process.")

    # 3. Prediction Loop
    with torch.no_grad():
        for vid_id in video_ids:
            print(f"\n--- Processing video {vid_id} ---")

            seq_input_folder = os.path.join(DATA_ROOT, vid_id, "JPEGImages")
            seq_orig_folder = os.path.join(OUTPUT_ROOT, vid_id, "original")
            seq_masks_folder = os.path.join(OUTPUT_ROOT, vid_id, "masks")
            seq_xml_folder = os.path.join(OUTPUT_ROOT, vid_id, "xmls")
            os.makedirs(seq_orig_folder, exist_ok=True)
            os.makedirs(seq_masks_folder, exist_ok=True)
            os.makedirs(seq_xml_folder, exist_ok=True)
            
            mot_tracker = Sort(max_age=10, min_hits=3, iou_threshold=0.3)

            dataset = PatchDataset(seq_input_folder)
            dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=16, pin_memory=True)

            for O_matrices, patch_names, orig_img_paths in dataloader:
                O_matrices = O_matrices.to(device, non_blocking=True)
                predictions = model(O_matrices) 
        
                current_batch_size = predictions.size(0)
                masks = predictions.view(current_batch_size, 512, 512).cpu().numpy()

                for i in range(current_batch_size):
                    patch_name = patch_names[i]
                    mask = masks[i]
                    
                    # Clip extreme math values and convert to standard 0-255 grayscale image 
                    # This is likely where the black cars go missing. Experiment with np.abs
                    processed_mask = np.clip(mask, a_min=0.0, a_max=1.0)
                    processed_mask = (processed_mask * 255).astype(np.uint8)

                    # Post-processing
                    # visible_mask = contraster(visible_mask, 60, 2)
                    # visible_mask = local_threshold(visible_mask, 8)
                    visible_mask = binarizer(processed_mask, 5)
                    visible_mask = closer(visible_mask, 2)
                    # visible_mask = opener(visible_mask, 2)

                    # Tracking
                    contours, _  = cv2.findContours(visible_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    detections = []

                    for contour in contours:
                        x, y, w, h = cv2.boundingRect(contour)
                        detections.append([x, y, x+w, y+h])

                    detections = np.array(detections) if len(detections) > 0 else np.empty((0, 4))
                    track_bbs_ids = mot_tracker.update(detections)

                    # Rezising
                    original_image = cv2.imread(orig_img_paths[i], cv2.IMREAD_COLOR)
                    orig_h, orig_w = original_image.shape[:2]
                    scale_x = orig_w / 512.0
                    scale_y = orig_h / 512.0
                    display_image = cv2.resize(original_image, (512, 512), interpolation=cv2.INTER_AREA)

                    # xml generation
                    xml_content = f"""<annotation>
    <folder>{vid_id}</folder>
    <filename>{patch_name}.jpg</filename>
    <size>
        <width>{orig_w}</width>
        <height>{orig_h}</height>
        <depth>3</depth>
    </size>"""
                    
                    # Drawing and xml population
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
                    xml_save_path = os.path.join(seq_xml_folder, f"{patch_name}.xml")
                    with open(xml_save_path, 'w') as xml_file:
                        xml_file.write(xml_content)

                    img_save_path = os.path.join(seq_masks_folder, f"{patch_name}.jpg")
                    cv2.imwrite(img_save_path, visible_mask)

                    img_save_path = os.path.join(seq_orig_folder, f"{patch_name}.jpg")
                    cv2.imwrite(img_save_path, processed_mask)
                
            print(f"Done! All predicted masks have been successfully saved to: {seq_masks_folder}")
            ffmpeg_command = f"ffmpeg -y -framerate 10 -pattern_type glob -i '{seq_masks_folder}/*.jpg' -c:v libx264 -pix_fmt yuv420p '{OUTPUT_ROOT}/{vid_id}/{vid_id}_final_output.mp4'"

            try:
                # Run the command exactly as if you typed it in the terminal
                subprocess.run(ffmpeg_command, shell=True, check=True)
                print(f"Video successfully generated: {vid_id}_final_output.mp4")
            except subprocess.CalledProcessError as e:
                print(f"An error occurred while trying to run FFmpeg: {e}")

                
            ffmpeg_command = f"ffmpeg -y -framerate 10 -pattern_type glob -i '{seq_orig_folder}/*.jpg' -c:v libx264 -pix_fmt yuv420p '{OUTPUT_ROOT}/{vid_id}/{vid_id}_original_output.mp4'"

            try:
                # Run the command exactly as if you typed it in the terminal
                subprocess.run(ffmpeg_command, shell=True, check=True)
                print(f"Video successfully generated: {vid_id}_original_output.mp4")
            except subprocess.CalledProcessError as e:
                print(f"An error occurred while trying to run FFmpeg: {e}")

if __name__ == '__main__':
    main()