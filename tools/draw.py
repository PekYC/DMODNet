import xml.etree.ElementTree as ET
import cv2
import os

image_folder = "dataset/train/Split_Inputs/019"
annotation_folder = "dataset/train/Split_Counts/019"

images = sorted([img for img in os.listdir(image_folder)])
annotations = sorted([annot for annot in os.listdir(annotation_folder)])

print(f"Loaded {len(images)} frames. Press 'q' to stop playback.")

for annot_name, image_name in zip(annotations, images):
    image_path = os.path.join(image_folder, image_name)
    frame = cv2.imread(image_path)

    annot_path = os.path.join(annotation_folder, annot_name)
    root = ET.parse(annot_path).getroot()
    annotation = root.findall("object")

    for obj in annotation:
        bbox = obj.find("bndbox")
        xmin = int(bbox.find("xmin").text)
        ymin = int(bbox.find("ymin").text)
        xmax = int(bbox.find("xmax").text)
        ymax = int(bbox.find("ymax").text)

        cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 0, 255), 1)

    os.makedirs("output/for_pres/019", exist_ok=True)
    save_path = os.path.join("output/for_pres/019", image_name)
    frame = cv2.resize(frame, (512, 512))
    cv2.imwrite(save_path, frame)