import xml.etree.ElementTree as ET
import cv2
import numpy as np

def draw(original_image, binary_mask, min_size):
    contours, hierarchy = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        center_x = x + (w // 2)
        center_y = y + (h // 2)

        # 2. Force the width and height to be at least your minimum size
        w = max(w, min_size)
        h = max(h, min_size)

        # 3. Recalculate the top-left (x, y) starting point so the box stays perfectly centered
        new_x = center_x - (w // 2)
        new_y = center_y - (h // 2)

        cv2.rectangle(original_image, (new_x, new_y), (new_x+w, new_y+h), (0, 0, 255), 1)        
    return original_image

def draw_annotation(original_image, annotation):
    root = ET.parse(annotation).getroot()
    annotations = root.findall("object")

    for obj in annotations:
        bbox = obj.find("bndbox")
        xmin = int(bbox.find("xmin").text)
        ymin = int(bbox.find("ymin").text)
        xmax = int(bbox.find("xmax").text)
        ymax = int(bbox.find("ymax").text)
        # print(xmin, ymin, xmax, ymax)

        cv2.rectangle(original_image, (xmin, ymin), (xmax, ymax), (0, 0, 255), 1)
    return original_image

def draw_merge(original_image, binarised_image, merge_distance=10):
    """
    Extracts bounding boxes from a continuous heatmap and merges those 
    that are within a specified distance of each other's edges.
    
    raw_heatmap: 2D numpy array (e.g., 514x514) with values between 0.0 and 1.0.
    merge_distance: Maximum distance in pixels between the edges of two bounding boxes to merge them.
    
    Returns:
    boxes: np.array of shape (N, 4) in [xmin, ymin, xmax, ymax] format.
    """    
    # 2. Find the contours (the islands/blobs of pixels)
    contours, _ = cv2.findContours(binarised_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    initial_boxes = []
    
    for contour in contours:
        # 3. Get the bounding box coordinates for this blob
        x, y, w, h = cv2.boundingRect(contour)
        initial_boxes.append([x, y, x+w, y+h])
        
    merged_boxes = initial_boxes.copy()
    merges_occured = True

    while merges_occured:
        merges_occured = False
        consolidated = []

        while merged_boxes:
            current_box = merged_boxes.pop(0)
            xmin1, ymin1, xmax1, ymax1 = current_box

            merged = False
            for i, other_box in enumerate(consolidated):
                xmin2, ymin2, xmax2, ymax2 = other_box
                dx = max(0, max(xmin1, xmin2) - min(xmax1, xmax2))
                dy = max(0, max(ymin1, ymin2) - min(ymax1, ymax2))

                if dx <= merge_distance and dy <= merge_distance:
                    consolidated[i] = [
                        min(xmin1, xmin2),
                        min(ymin1, ymin2),
                        max(xmax1, xmax2),
                        max(ymax1, ymax2)
                    ]
                    merged = True
                    merges_occured = True
                    break

            if not merged:
                consolidated.append(current_box)

        merged_boxes = consolidated

    for box in merged_boxes:
        cv2.rectangle(original_image, (box[0], box[1]), (box[2], box[3]), (0, 0, 255), 1)
    
    return original_image
