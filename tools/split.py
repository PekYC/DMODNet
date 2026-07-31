import xml.etree.ElementTree as ET
import os
import shutil

image_folder = "dataset/test/Inputs"
annotations_folder = "dataset/test/Counts"

# Create new root folders to safely store the sorted subfolders
out_image_folder = "dataset/test/Split_Inputs"
out_annot_folder = "dataset/test/Split_Counts"

os.makedirs(out_image_folder, exist_ok=True)
os.makedirs(out_annot_folder, exist_ok=True)

# Only grab XML files to avoid reading hidden system files like .DS_Store
annotations = sorted([annot for annot in os.listdir(annotations_folder) if annot.endswith('.xml')])

print("Starting to split files into video subfolders...")

for annotation in annotations:
    annot_path = os.path.join(annotations_folder, annotation)
    
    # Parse the XML to extract the video ID
    tree = ET.parse(annot_path)
    root = tree.getroot()
    video_id = root.find("folder").text.split("/")[2]

    # Create the dedicated subdirectories for this specific video
    vid_img_dir = os.path.join(out_image_folder, video_id)
    vid_annot_dir = os.path.join(out_annot_folder, video_id)
    
    os.makedirs(vid_img_dir, exist_ok=True)
    os.makedirs(vid_annot_dir, exist_ok=True)

    # Figure out the exact matching image filename (e.g., 011030.xml -> 011030.jpg)
    base_name = os.path.splitext(annotation)[0]
    image_file = base_name + ".jpg" 
    img_path = os.path.join(image_folder, image_file)

    # Move the annotation file
    dest_annot_path = os.path.join(vid_annot_dir, annotation)
    shutil.move(annot_path, dest_annot_path)

    # Move the corresponding image file (with a safety check)
    if os.path.exists(img_path):
        dest_img_path = os.path.join(vid_img_dir, image_file)
        shutil.move(img_path, dest_img_path)
    else:
        print(f"⚠️ Warning: Matching image {image_file} not found for {annotation}")

print("Successfully split all images and annotations!")