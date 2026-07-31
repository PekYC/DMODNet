# 1. Make sure your output directory exists so ffmpeg doesn't silently fail
# mkdir -p output/videos

# 2. Loop through every subfolder in the training directory
for dir in airplane/*/img/; do
    
    # Extract just the folder name (the clip_id) from the path
    clip_id=$(basename "$dir")
    
    echo "Processing video: $clip_id"
    
    # Run your exact ffmpeg command using the variables
    ffmpeg -y -framerate 10 -pattern_type glob -i "${dir}*.png" -c:v libx264 -pix_fmt yuv420p "${dir}final_output.mp4"
    
done