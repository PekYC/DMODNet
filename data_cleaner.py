import cv2
import glob
import os

# Point this to your training data folder
target_dir = "new_data/for_training/"

# Grab every single jpg in every subfolder
all_images = glob.glob(os.path.join(target_dir, "**", "*.jpg"), recursive=True)

print(f"Found {len(all_images)} images. Starting sanitization...")

count = 0
for img_path in all_images:
    # 1. OpenCV reads the image (ignoring the corrupted internal headers)
    img = cv2.imread(img_path)
    
    if img is not None:
        # 2. Overwrite the file as a strictly standard, clean JPEG
        cv2.imwrite(img_path, img)
        count += 1
    else:
        print(f"Completely unreadable file found and skipped: {img_path}")

print(f"Sanitization complete! {count} images washed.")