import xml.etree.ElementTree as ET
import cv2
import numpy as np
import os

def xml_to_mask(xml_path, target_size=(512, 512)):
    """
    Parses a single VOC XML file and returns a binary mask array.
    """
    # Parse the XML file
    root = ET.parse(xml_path).getroot()

    # Extract original dimensions to build the canvas
    size = root.find("size")
    width = int(size.find("width").text)
    height = int(size.find("height").text)
    
    # Create a blank black canvas (0s)
    annot_image = np.zeros((height, width), dtype=np.uint8)

    # Find all objects and draw them as solid white rectangles (255)
    annotations = root.findall("object")
    for obj in annotations:
        bbox = obj.find("bndbox")
        # Safety cast: string -> float -> int (prevents crashes on decimal coordinates)
        xmin = int(float(bbox.find("xmin").text))
        ymin = int(float(bbox.find("ymin").text))
        xmax = int(float(bbox.find("xmax").text))
        ymax = int(float(bbox.find("ymax").text))

        # Draw the filled rectangle
        cv2.rectangle(annot_image, (xmin, ymin), (xmax, ymax), 255, -1)

    # Resize the final mask using Nearest Neighbor to prevent gray edge artifacts
    annot_image = cv2.resize(annot_image, target_size, interpolation=cv2.INTER_NEAREST)

    return annot_image