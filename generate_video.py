"""
generate_video.py

Contains the function to convert frame coordinates into videos, and the script
to generate a video from a given folder. To change video, modify the filepath 
below and to generate RPCA video, import the RPCA video function and swap out the 
DMOD function below.
"""


import cv2
import os
import subprocess
from get_dmod_coords import get_dmod_coordinates

def create_tracking_video(
    coordinates, 
    input_path, 
    output_path, 
    video_filename="output.mp4", 
    fps=10
):
    """
    Takes a list of frame coordinates, draws them onto the original images, 
    and compiles them into an MP4 video using FFmpeg.
    """
    # Create directories for the output video and the temporary drawn frames
    os.makedirs(output_path, exist_ok=True)
    frames_dir = os.path.join(output_path, "drawn_frames")
    os.makedirs(frames_dir, exist_ok=True)

    print("Drawing bounding boxes on frames...")
    
    # 1. Loop through the results and draw bounding boxes
    for frame_data in coordinates:
        filename = frame_data["filename"]
        detections = frame_data["detections"]
        
        # Load the original image
        img_path = os.path.join(input_path, filename)
        img = cv2.imread(img_path)
        
        if img is None:
            print(f"Warning: Could not read {img_path}. Skipping.")
            continue
            
        # Draw each detection on the image
        for det in detections:
            obj_id = det["id"]
            x1, y1, x2, y2 = det["bbox"]
            
            # Draw the red bounding box
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 1)
            
        # Save the heavily drawn image to our temporary folder
        save_path = os.path.join(frames_dir, filename)
        cv2.imwrite(save_path, img)

    print("Frames saved. Compiling video with FFmpeg...")

    # 2. Run the FFmpeg command
    final_video_path = os.path.join(output_path, video_filename)
    
    # Notice we use the standard glob pattern for the temporary frames folder
    ffmpeg_command = (
        f"ffmpeg -y -framerate {fps} -pattern_type glob "
        f"-i '{frames_dir}/*.png' -c:v libx264 -pix_fmt yuv420p '{final_video_path}'"
    )

    try:
        # Run the command exactly as if typed in the Linux/WSL terminal
        subprocess.run(ffmpeg_command, shell=True, check=True)
        print(f"Video successfully generated: {final_video_path}")
    except subprocess.CalledProcessError as e:
        print(f"An error occurred while trying to run FFmpeg: {e}")

video_input_path = "new_data/for_testing/69/img"
output_dir = "output/dmod_processed/069"

# 1. Run inference (Get the coordinates)
dmod_results = get_dmod_coordinates(
    input_path=video_input_path, 
    model_weights_path="dmodnet_10_10_2_new_lr_50.pth"
)

# 2. Pass those exact results into the visualizer to get your MP4
create_tracking_video(
    coordinates=dmod_results, 
    input_path=video_input_path, 
    output_path=output_dir,
    video_filename="final_dmod_sort.mp4"
)