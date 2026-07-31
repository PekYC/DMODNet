from components.draw import draw, draw_annotation, draw_merge
import os
import cv2

def get_matching_mask(original_filename, mask_files_list):
    # 1. Remove the ".jpg" extension
    base_name = original_filename.split('.')[0]
    
    # 2. Convert "010734" to the integer 10734 (this instantly removes leading zeros!)
    frame_number = int(base_name)
    
    # 3. Create the exact pattern we expect to see in the mask filename
    search_pattern = f"patch_{frame_number}_"
    
    # 4. Search the list of mask files for this pattern
    for mask_file in mask_files_list:
        if search_pattern in mask_file:
            return mask_file
            
    # If the loop finishes and finds nothing, print an error
    print(f"WARNING: Could not find a matching mask for {original_filename}")
    return None


masks = "output/dmodnet_20_opened"
original = "dataset/test/Split_Inputs/016"
output_dir = "output/dmodnet_20_drawn-merge-5_016"

mask_files = sorted(os.listdir(masks))
original_files = sorted(os.listdir(original))

for i, file in enumerate(original_files):
    matching_mask_name = get_matching_mask(file, mask_files)
    if matching_mask_name is None:
        print(f"Couldn't find {file}")
        continue
    mask_path = os.path.join(masks, matching_mask_name)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, (512, 512))

    image_path = os.path.join(original, file)
    image = cv2.imread(image_path)
    image = cv2.resize(image, (512, 512))

    new_image = draw_merge(image, mask, merge_distance=5)
    # new_image = draw_annotation(image, mask_path)
    image = cv2.resize(image, (512, 512))
    print(f"Processing {mask_path} with {image_path}")
    os.makedirs(output_dir, exist_ok=True)
    cv2.imwrite(f"{output_dir}/{file}", new_image)
