"""
Converts xml files into binary mask jpg files, outputted to the same folder.
"""

import xml.etree.ElementTree as ET
import os
import cv2
import numpy as np

folder = "dataset/test/Annots"
to_convert = [img for img in os.listdir(folder) if img.endswith(".xml")]

for file in to_convert:
    print(f"converting {file}")
    path_to_file = os.path.join(folder, file)

    root = ET.parse(path_to_file).getroot()

    size = root.find("size")
    width = int(size.find("width").text)
    height = int(size.find("height").text)
    annot_image = np.zeros((height, width), dtype=np.uint8)

    annotations = root.findall("object")
    for obj in annotations:
        bbox = obj.find("bndbox")
        xmin = int(bbox.find("xmin").text)
        ymin = int(bbox.find("ymin").text)
        xmax = int(bbox.find("xmax").text)
        ymax = int(bbox.find("ymax").text)

        cv2.rectangle(annot_image, (xmin, ymin), (xmax, ymax), 255, -1)

    annot_image = cv2.resize(annot_image, (512, 512), interpolation=cv2.INTER_NEAREST)

    cv2.imwrite(f"{folder}/{file.split(".xml")[0]}.jpg", annot_image)

