"""
Splits 'detect_voc' folder from ViSO dataset into subfolders by video,
and groups the images into patches, with 1 xml file representing each 
patch.
"""

import os
import shutil
import xml.etree.ElementTree as ET

# --- Configuration ---
ROOT_DIR = "data/car"
ANNOT_DIR = os.path.join(ROOT_DIR, "Annotations")
IMG_DIR = os.path.join(ROOT_DIR, "JPEGImages")
OUTPUT_DIR = "split_dataset_111_last"

PATCH_SIZE = 11
FRAME_STEP = 1 # The interval between frames inside a patch
# To get 5 frames with a step of 2 (e.g., 1, 3, 5, 7, 9), we need a span of 9 consecutive frames
SPAN = (PATCH_SIZE - 1) * FRAME_STEP + 1 
TARGET_XML_IDX = -1

def main():
    print("Scanning XML files and extracting video IDs...")
    
    # Dictionary to map video_id -> list of frame basenames (e.g., "000001")
    video_to_frames = {}
    
    # 1. Parse all XMLs and group them by video_id
    for xml_file in sorted(os.listdir(ANNOT_DIR)):
        if not xml_file.endswith(".xml"):
            continue
            
        xml_path = os.path.join(ANNOT_DIR, xml_file)
        base_name = os.path.splitext(xml_file)[0]
        
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            # Extract video ID using your logic
            folder_text = root.find("folder").text.replace('\\', '/')
            video_id = folder_text.split('/')[-2]
            
            if video_id not in video_to_frames:
                video_to_frames[video_id] = []
            
            video_to_frames[video_id].append(base_name)
            
        except Exception as e:
            print(f"Skipping {xml_file}: Could not extract video_id. Error: {e}")

    print(f"Found {len(video_to_frames)} unique video clips. Generating patches...")

    # 2. Process each video clip
    for video_id, frames in video_to_frames.items():
        # Sort frames naturally to ensure chronological order (000001, 000002, ...)
        frames = sorted(frames)
        
        # Create the destination folders for this video_id
        vid_annot_dir = os.path.join(OUTPUT_DIR, video_id, "Annotations")
        vid_img_dir = os.path.join(OUTPUT_DIR, video_id, "JPEGImages")
        os.makedirs(vid_annot_dir, exist_ok=True)
        os.makedirs(vid_img_dir, exist_ok=True)
        
        patch_count = 1
        
        # 3. Sliding window to create patches
        # We iterate through the frames, stopping when we can no longer form a full 9-frame span
        for i in range(len(frames) - SPAN + 1):
            
            # Extract the 5 specific frames using the step size of 2
            # e.g., index i, i+2, i+4, i+6, i+8
            patch_frames = [frames[i + (j * FRAME_STEP)] for j in range(PATCH_SIZE)]
            
            # The middle frame is at the center index (2) of the patch list
            center_frame_basename = patch_frames[TARGET_XML_IDX]
            
            patch_name = f"patch_{patch_count:06d}"
            
            # --- Copying the Annotation ---
            # Patch_00001.xml -> The XML of the middle image
            src_xml = os.path.join(ANNOT_DIR, center_frame_basename + ".xml")
            dst_xml = os.path.join(vid_annot_dir, patch_name + ".xml")
            
            if os.path.exists(src_xml):
                shutil.copy2(src_xml, dst_xml)
            else:
                print(f"Warning: Missing XML for {center_frame_basename}")

            # --- Copying the Images ---
            # Create the patch folder inside the video's JPEGImages folder
            patch_img_folder = os.path.join(vid_img_dir, patch_name)
            os.makedirs(patch_img_folder, exist_ok=True)
            
            for frame_basename in patch_frames:
                src_img = os.path.join(IMG_DIR, frame_basename + ".jpg")
                dst_img = os.path.join(patch_img_folder, frame_basename + ".jpg")
                
                if os.path.exists(src_img):
                    shutil.copy2(src_img, dst_img)
                else:
                    print(f"Warning: Missing Image {frame_basename}.jpg")
                    
            patch_count += 1
            
        print(f"  - Processed Video {video_id}: Created {patch_count - 1} patches.")

    print("\nDataset restructuring complete!")

if __name__ == "__main__":
    main()