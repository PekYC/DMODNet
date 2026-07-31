import os
import xml.etree.ElementTree as ET
from xml.dom import minidom

def prettify(elem):
    """Return a pretty-printed XML string for the Element."""
    rough_string = ET.tostring(elem, 'utf-8')
    reparsed = minidom.parseString(rough_string)
    return reparsed.toprettyxml(indent="  ")

def convert_mot_to_xml(mot_file, output_dir, img_width, img_height, class_name="car"):
    # Safely create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Dictionary to group bounding boxes by their frame_id
    frame_dict = {}
    
    # Read the MOT text file
    with open(mot_file, 'r') as f:
        lines = f.readlines()
        
    for line in lines:
        parts = line.strip().split(',')
        if len(parts) < 6:
            continue # Skip malformed lines
        
        # Extract the MOT values
        frame_id = int(parts[0])
        obj_id = int(parts[1])
        bb_left = float(parts[2])
        bb_top = float(parts[3])
        bb_width = float(parts[4])
        bb_height = float(parts[5])
        
        # Convert to XML (xmin, ymin, xmax, ymax) format
        xmin = int(bb_left)
        ymin = int(bb_top)
        xmax = int(bb_left + bb_width)
        ymax = int(bb_top + bb_height)
        
        # Group by frame
        if frame_id not in frame_dict:
            frame_dict[frame_id] = []
            
        frame_dict[frame_id].append([xmin, ymin, xmax, ymax, obj_id])
        
    # Generate an XML file for each frame
    for frame_id, boxes in frame_dict.items():
        annotation = ET.Element('annotation')
        
        # Format filename (e.g., pad with zeros: 000001.jpg). 
        # Change the 06d to match your dataset's image naming convention!
        img_filename = f"{frame_id:06d}.jpg" 
        
        ET.SubElement(annotation, 'folder').text = 'JPEGImages'
        ET.SubElement(annotation, 'filename').text = img_filename
        
        # XMLs usually require the image size. Since the MOT file doesn't have it, 
        # we pull it from the variables you pass into this function.
        size = ET.SubElement(annotation, 'size')
        ET.SubElement(size, 'width').text = str(img_width)
        ET.SubElement(size, 'height').text = str(img_height)
        ET.SubElement(size, 'depth').text = '3'
        
        # Add a bounding box for every car in this frame
        for box in boxes:
            xmin, ymin, xmax, ymax, obj_id = box
            
            obj = ET.SubElement(annotation, 'object')
            ET.SubElement(obj, 'name').text = class_name
            ET.SubElement(obj, 'pose').text = 'Unspecified'
            ET.SubElement(obj, 'truncated').text = '0'
            ET.SubElement(obj, 'difficult').text = '0'
            
            bndbox = ET.SubElement(obj, 'bndbox')
            ET.SubElement(bndbox, 'xmin').text = str(xmin)
            ET.SubElement(bndbox, 'ymin').text = str(ymin)
            ET.SubElement(bndbox, 'xmax').text = str(xmax)
            ET.SubElement(bndbox, 'ymax').text = str(ymax)
            
        # Write to file
        xml_str = prettify(annotation)
        xml_filename = f"{frame_id:06d}.xml"
        xml_path = os.path.join(output_dir, xml_filename)
        
        with open(xml_path, 'w') as f:
            f.write(xml_str)
            
    print(f"Successfully created {len(frame_dict)} XML files in {output_dir}")

# --- EXECUTION ---
# Change these values to match your SAT dataset specifics!
MOT_FILE_PATH = "new_data/train/02/mot/02.txt"
OUTPUT_DIRECTORY = "new_data/train/02/ant"
IMAGE_WIDTH = 512 # Update to the SAT video's actual width
IMAGE_HEIGHT = 512 # Update to the SAT video's actual height

convert_mot_to_xml(MOT_FILE_PATH, OUTPUT_DIRECTORY, IMAGE_WIDTH, IMAGE_HEIGHT)