import xml.etree.ElementTree as ET
import shutil
from pathlib import Path
import os
import cv2

# 1. FIX: Wrap strings in Path() so .mkdir() and file routing works correctly
image_folder = Path("zoom_data/JPEGImages")
annotations_folder = Path("zoom_data/Annotations")
new_img_folder = Path("zoom_data/Images")
new_annot_folder = Path("zoom_data/Annots")
masks_folder = Path("zoom_data/Masks")

new_img_folder.mkdir(parents=True, exist_ok=True)
new_annot_folder.mkdir(parents=True, exist_ok=True)
masks_folder.mkdir(parents=True, exist_ok=True)

# 2. Get sorted list of annotations
annotations = sorted(os.listdir(annotations_folder))

patch_size = 5
center_idx = patch_size // 2  

# ==========================================
# STEP 1: GROUP FILES BY VIDEO
# ==========================================
print("Grouping files by video...")
video_groups = {}

for annot in annotations:
    annot_path = annotations_folder / annot
    tree = ET.parse(annot_path)
    root = tree.getroot()

    # Extract video ID (Using [-1] grabs the last part of the path safely)
    video_id = root.find("folder").text.split("/")[-2]

    # Create a list for this video if it doesn't exist yet
    if video_id not in video_groups:
        video_groups[video_id] = []
        
    video_groups[video_id].append(annot)

# ==========================================
# STEP 2: SLIDING WINDOW PATCH GENERATION
# ==========================================
print("Creating 5-frame patches...")

# Iterate through the groups we just made
for video_id, annot_list in video_groups.items():
    num_frames = len(annot_list)
    patch_count = 1

    # This loop acts as a "Sliding Window"
    # It stops early enough so we don't grab a patch with less than 5 frames at the end
    for i in range(num_frames - patch_size + 1):
        
        # Grab the 5 sequential XML file names for this specific window
        window_annots = annot_list[i : i + patch_size]
        
        # Identify the center XML file (Frame 3)
        center_annot = window_annots[center_idx]

        # Name our new patch folder (e.g., clip_001_patch_01)
        patch_folder_name = f"clip_{video_id}_patch_{patch_count:02d}"
        patch_dir = new_img_folder / patch_folder_name
        patch_dir.mkdir(exist_ok=True)

        # Copy the 5 matching image frames into the new patch folder
        for ann_file in window_annots:
            img_file = ann_file.replace('.xml', '.jpg') # Assuming images are .jpg
            src_img = image_folder / img_file
            dst_img = patch_dir / img_file
            
            # shutil.copy2 preserves original file metadata (creation dates, etc.)
            if src_img.exists():
                shutil.copy2(src_img, dst_img)

        # Copy ONLY the center annotation to the Annots folder and rename it
        src_ann = annotations_folder / center_annot
        dst_ann = new_annot_folder / f"{patch_folder_name}_target.xml"
        shutil.copy2(src_ann, dst_ann)

        center_img_file = center_annot.replace('.xml', '.jpg')
        center_img_path = image_folder / center_img_file

        if center_img_path.exists():
            # Read the center image
            frame = cv2.imread(str(center_img_path))
            
            # Parse the center annotation
            tree = ET.parse(src_ann)
            root = tree.getroot()
            
            # Draw the bounding boxes exactly like draw.py
            for obj in root.findall("object"):
                bbox = obj.find("bndbox")
                if bbox is not None:
                    # int(float()) handles occasional decimal coordinates safely
                    xmin = int(float(bbox.find("xmin").text))
                    ymin = int(float(bbox.find("ymin").text))
                    xmax = int(float(bbox.find("xmax").text))
                    ymax = int(float(bbox.find("ymax").text))
                    
                    # Draw red rectangle
                    cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 0, 255), 1)
            
            # Save the drawn frame to the new Masks folder
            mask_dst = masks_folder / f"{patch_folder_name}_mask.jpg"
            cv2.imwrite(str(mask_dst), frame)

        patch_count += 1

print("Data splitting complete! Ready for DMODNet.")