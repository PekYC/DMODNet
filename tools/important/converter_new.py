"""
Uses coordinates from xml file to extract moving objects from a satellite image and
paste onto a black canvas. 
"""

import xml.etree.ElementTree as ET
import os
import cv2
import numpy as np

# 1. Define your directories here
annotations_folder = "zoom_data/Annotations"
original_image_folder = "zoom_data/JPEGImages"
output_folder = "zoom_data/Targets"

# Safety check: Ensure the output folder actually exists so cv2.imwrite doesn't silently fail
os.makedirs(output_folder, exist_ok=True)

to_convert = [img for img in os.listdir(annotations_folder) if img.endswith(".xml")]

for xml_file in to_convert:
    print(f"Converting {xml_file}...")
    
    # 2. Parse the XML file
    path_to_xml = os.path.join(annotations_folder, xml_file)
    root = ET.parse(path_to_xml).getroot()

    # 3. Load the corresponding original image
    # Assuming the image shares the same base name as the XML but ends in .jpg
    base_name = os.path.splitext(xml_file)[0]
    image_name = f"{base_name}.jpg" 
    path_to_image = os.path.join(original_image_folder, image_name)
    
    original_img = cv2.imread(path_to_image, cv2.IMREAD_GRAYSCALE)
    
    if original_img is None:
        print(f"  -> Warning: Could not find/read image {path_to_image}. Skipping.")
        continue

    # 4. Create a completely black canvas that perfectly matches the original image 
    # (This ensures it has the exact same height, width, and color channels)
    black_canvas = np.zeros_like(original_img)

    # 5. Extract target coordinates and paste the image patches
    annotations = root.findall("object")
    for obj in annotations:
        bbox = obj.find("bndbox")
        xmin = int(bbox.find("xmin").text)
        ymin = int(bbox.find("ymin").text)
        xmax = int(bbox.find("xmax").text)
        ymax = int(bbox.find("ymax").text)

        # NumPy Slicing: Copy the pixels from the original image and paste them onto the black canvas
        black_canvas[ymin:ymax, xmin:xmax] = original_img[ymin:ymax, xmin:xmax]

    # 6. Resize the image to 512x512
    # Note: Changed to INTER_LINEAR (standard for real images) instead of INTER_NEAREST (used for binary masks)
    final_image = cv2.resize(black_canvas, (512, 512), interpolation=cv2.INTER_LINEAR)

    # 7. Save to the output folder
    output_path = os.path.join(output_folder, f"{base_name}.jpg")
    cv2.imwrite(output_path, final_image)