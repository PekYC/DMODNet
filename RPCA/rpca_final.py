import cv2
import os
from components.draw import draw

original_folder = "raw_images"
mask_folder = "rpca_binarised"

originals = sorted([img for img in os.listdir(original_folder) if img.endswith(".jpg")])
masks = sorted([img for img in os.listdir(mask_folder) if img.endswith(".jpg")])

for original, mask in zip(originals, masks):
    frame = cv2.imread(os.path.join(original_folder, original), cv2.IMREAD_COLOR)
    frame = cv2.resize(frame, (1024, 1024))

    annotation = cv2.imread(os.path.join(mask_folder, mask), cv2.IMREAD_GRAYSCALE)
    annotation = cv2.resize(annotation, (1024, 1024), interpolation=cv2.INTER_NEAREST)

    _, annotation = cv2.threshold(annotation, 127, 255, cv2.THRESH_BINARY)

    frame = draw(frame, annotation, 5)        

    os.makedirs("rpca_final", exist_ok=True)
    save_path = os.path.join("rpca_final", original)
    
    cv2.imwrite(save_path, frame)
    print(f"Saved {original}")

