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
    input_img_dir = "dataset/train/Split_Inputs/005"
    input_xml_dir = "dataset/train/Split_Counts/005"
    
    # Output directories
    out_img_dir = os.path.join("zoom_data", "JPEGImages")
    out_xml_dir = os.path.join("zoom_data", "Annotations")
    
    # Create output directories if they don't exist
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_xml_dir, exist_ok=True)

    # Quadrant definitions: (suffix, x_start, y_start, width, height)
    # We enforce exactly 512x512 so outputs are identical for 1024 and 1025 images.
    quadrants = [
        ('a', 0, 0, 512, 512),       # Top-Left
        ('b', 512, 0, 512, 512),     # Top-Right
        ('c', 0, 512, 512, 512),     # Bottom-Left
        ('d', 512, 512, 512, 512)    # Bottom-Right
    ]

    # Iterate through all files in the JPEGImages folder
    for img_name in sorted(os.listdir(input_img_dir)):
        if not img_name.lower().endswith('.jpg'):
            continue

        img_path = os.path.join(input_img_dir, img_name)
        base_name = os.path.splitext(img_name)[0]
        xml_path = os.path.join(input_xml_dir, base_name + '.xml')

        # Check if the corresponding XML exists
        if not os.path.exists(xml_path):
            print(f"Skipping {img_name}: No corresponding XML found.")
            continue

        # Load image
        img = cv2.imread(img_path)
        if img is None:
            print(f"Could not read {img_name}")
            continue

        h, w = img.shape[:2]

        # Requirement: Skip if not exactly 1024x1024 or 1025x1025
        if (w, h) not in [(1024, 1024), (1025, 1025)]:
            print(f"Skipped {img_name} (Size is {w}x{h}, not 1024x1024 or 1025x1025)")
            continue

        # Parse the original XML file
        tree = ET.parse(xml_path)
        root = tree.getroot()

        # Generate the 4 new images and XMLs
        for suffix, x_start, y_start, q_w, q_h in quadrants:
            # 1. Crop and save the new image quadrant
            cropped_img = img[y_start:y_start+q_h, x_start:x_start+q_w]
            new_img_name = f"{base_name}{suffix}.jpg"
            cv2.imwrite(os.path.join(out_img_dir, new_img_name), cropped_img)

            # 2. Process and save the matching XML
            new_root = copy.deepcopy(root)

            # Update <filename> tag
            filename_elem = new_root.find('filename')
            if filename_elem is not None:
                filename_elem.text = new_img_name

            # Update <size> tag to 512x512
            size_elem = new_root.find('size')
            if size_elem is not None:
                width_elem = size_elem.find('width')
                height_elem = size_elem.find('height')
                if width_elem is not None: width_elem.text = str(q_w)
                if height_elem is not None: height_elem.text = str(q_h)

            # Remove all existing <object> tags from the copied tree
            for obj in new_root.findall('object'):
                new_root.remove(obj)

            # Filter and recalculate bounding boxes for the current quadrant
            for obj in root.findall('object'):
                bndbox = obj.find('bndbox')
                if bndbox is None:
                    continue

                # Parse coordinates (using float then int to handle occasional decimal coords)
                xmin = int(float(bndbox.find('xmin').text))
                ymin = int(float(bndbox.find('ymin').text))
                xmax = int(float(bndbox.find('xmax').text))
                ymax = int(float(bndbox.find('ymax').text))

                # Calculate intersection with the current quadrant boundaries
                new_xmin = max(0, xmin - x_start)
                new_ymin = max(0, ymin - y_start)
                new_xmax = min(q_w, xmax - x_start)
                new_ymax = min(q_h, ymax - y_start)

                # If the bounding box is valid (meaning the object exists inside this quadrant)
                if new_xmin < new_xmax and new_ymin < new_ymax:
                    # Inject the recalculated bounding box values
                    new_obj = copy.deepcopy(obj)
                    new_bndbox = new_obj.find('bndbox')
                    new_bndbox.find('xmin').text = str(new_xmin)
                    new_bndbox.find('ymin').text = str(new_ymin)
                    new_bndbox.find('xmax').text = str(new_xmax)
                    new_bndbox.find('ymax').text = str(new_ymax)
                    
                    # Append it to the new XML root
                    new_root.append(new_obj)

            # Write the modified XML to the destination
            new_xml_name = f"{base_name}{suffix}.xml"
            new_tree = ET.ElementTree(new_root)
            new_tree.write(os.path.join(out_xml_dir, new_xml_name))

    print("Data splitting complete!")

if __name__ == "__main__":
    process_dataset()