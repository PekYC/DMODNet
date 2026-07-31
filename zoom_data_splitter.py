"""
Given an input image directory and annotations (xml files), split the images into 
5-video patches with an interval of 2. For eg: (0001, 0003, 0005, 0007, 0009) and 
save in sub-directories of another given output directory. Also, generates a 
binary mask from the annotation files, corresponding to the middle video of each 
patch.
"""

import os
import re
import cv2
import shutil
import numpy as np
import xml.etree.ElementTree as ET
from pathlib import Path

def natural_sort_key(filename):
    """Helper function to sort files numerically (1, 2, 10 instead of 1, 10, 2)."""
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', filename)]

def generate_patches_and_masks():
    # 4. Sliding Window & Mask Generation
    patch_size = 11
    interval = 1
    center_idx = -1
    global_patch_count = 1

    window_span = (patch_size - 1) * interval + 1

    test_clips = ["003", "008", "019", "026"]
    # 1. Setup Input Paths
    img_dir = Path("zoom_data/JPEGImages")
    xml_dir = Path("zoom_data/Annotations")
    tar_dir = Path("zoom_data/Targets")
    
    # Setup Output Paths
    output_base = Path(f"zoom_data/window-{window_span}-last")

    for split in ["train", "test"]:
        (output_base / split / "inputs").mkdir(parents=True, exist_ok=True)
        (output_base / split / "target").mkdir(parents=True, exist_ok=True)

    # 2. Get sorted list of annotations
    annotations = [f for f in os.listdir(xml_dir) if f.endswith('.xml')]
    annotations.sort(key=natural_sort_key)

    # 3. Group files by BOTH Video ID and Letter Suffix
    print("Grouping files by Video ID and Quadrant Letter...")
    groups = {}
    
    for annot in annotations:
        xml_path = xml_dir / annot
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            # Extract video ID from <folder> (e.g., "G:/data/001/img1" -> "001")
            # We replace backslashes just in case Windows paths are used in the XML
            folder_text = root.find("folder").text.replace('\\', '/')
            video_id = folder_text.split('/')[-2] 
            
            # Extract letter from <filename> (e.g., "000001a.jpg" -> "a")
            filename_text = root.find("filename").text
            match = re.search(r'\d+([a-zA-Z]+)\.jpg', filename_text)
            letter = match.group(1) if match else "unknown"
            
            # Create a compound key locking the video ID and the letter together
            group_key = (video_id, letter)
            
            if group_key not in groups:
                groups[group_key] = []
                
            groups[group_key].append(annot)
            
        except Exception as e:
            print(f"Skipping {annot}: Error parsing XML - {e}")


    print("Creating patches and generating masks...")

    # Iterate through our strictly separated groups
    for (video_id, letter), annot_list in groups.items():
        num_frames = len(annot_list)

        split_folder = "test" if video_id in test_clips else "train"
        
        # Stop early enough so we always have a full 5-frame window
        for i in range(num_frames - window_span + 1):
            
            # Grab the 5 sequential XML file names for this window
            window_annots = annot_list[i : i + window_span : interval]
            center_annot = window_annots[center_idx]
            
            patch_folder_name = f"clip_{video_id}_{letter}_patch_{global_patch_count:04d}"
            
            # Route the inputs to the correct split dynamically
            patch_dir = output_base / split_folder / "inputs" / patch_folder_name
            patch_dir.mkdir(exist_ok=True)
            
            # A. Copy the 5 matching image frames into the new patch folder
            for ann_file in window_annots:
                img_file = ann_file.replace('.xml', '.jpg')
                src_img = img_dir / img_file
                dst_img = patch_dir / img_file
                
                if src_img.exists():
                    shutil.copy2(src_img, dst_img)
            
            # B. Generate the Binary Mask for the center frame
            center_tar_path = tar_dir / center_annot

            # Safely swap the .xml extension for .jpg
            center_tar_path = center_tar_path.with_suffix(".jpg")

            if center_tar_path.exists():
                dst_img = output_base / split_folder / "target" / f"{patch_folder_name}_mask.png"
                shutil.copy2(center_tar_path, dst_img)

            global_patch_count += 1

    print("Data splitting and mask generation complete!")

if __name__ == "__main__":
    generate_patches_and_masks()