"""
Given an input image directory and annotations (xml files), crop the images into 4
quadrants and save in another given output directory, while also splitting the annotations
to match.
"""

import os
import cv2
import copy
import xml.etree.ElementTree as ET

def process_dataset():
    # Input directories
    input_img_dir = "new_data/for_training/59/img"
    
    # Output directories
    out_img_dir = os.path.join("new_data", "zoomed")
    
    # Create output directories if they don't exist
    os.makedirs(out_img_dir, exist_ok=True)

    # Quadrant definitions: (suffix, x_start, y_start, width, height)
    # We enforce exactly 512x512 so outputs are identical for 1024 and 1025 images.
    quadrants = [
        ('a', 0, 0, 256, 256),       # Top-Left
        ('b', 256, 0, 256, 256),     # Top-Right
        ('c', 0, 256, 256, 256),     # Bottom-Left
        ('d', 256, 256, 256, 256)    # Bottom-Right
    ]

    # Iterate through all files in the JPEGImages folder
    for img_name in sorted(os.listdir(input_img_dir)):
        if not img_name.lower().endswith('.jpg'):
            continue

        img_path = os.path.join(input_img_dir, img_name)
        base_name = os.path.splitext(img_name)[0]

        # Load image
        img = cv2.imread(img_path)
        if img is None:
            print(f"Could not read {img_name}")
            continue

        h, w = img.shape[:2]

        # Requirement: Skip if not exactly 1024x1024 or 1025x1025
        if (w, h) not in [(512, 512), (1025, 1025)]:
            print(f"Skipped {img_name} (Size is {w}x{h}, not 1024x1024 or 1025x1025)")
            continue

        print("sus")
        # Generate the 4 new images and XMLs
        for suffix, x_start, y_start, q_w, q_h in quadrants:
            # 1. Crop and save the new image quadrant
            cropped_img = img[y_start:y_start+q_h, x_start:x_start+q_w]
            new_img_name = f"{base_name}{suffix}.jpg"
            cv2.imwrite(os.path.join(out_img_dir, new_img_name), cropped_img)

    print("Data splitting complete!")

if __name__ == "__main__":
    process_dataset()