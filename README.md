# Small Moving Object Detection Using DMODNet

This is the code for <u>running predictions</u> using the DMODNet pipeline. 
The code for training the model along with detailed description of other 
failed attempts can be found at the [development branch](https://github.com/PekYC/DMODNet/tree/development).

## Instructions

1. Run `docker build -t <image name> .` 

2. Edit `run_docker.sh`
   1. replace DATA_DIR_NAME with the path to the folder of input videos (which should all be in .mp4)
   2. replace OUTPUT_DIR_NAME with the path to the output folder
   3. replace IMAGE_NAME with the name used when building the container

3. Run `run_docker.sh`

4. Run the following command to make predictions: <br>
python process_video.py \
  --input path_to_input/video.mp4 \
  --output path_to_output/video.mp4 \
  --weights dmodnet_10_10_2_new_lr_50.pth \
  --num_iterations 10 \
  --binary_threshold 75

NOTE: Since a docker container was created for this project, any changes made to the python script will only exist inside the image. I.e., the files on your local
computer will not be changed. To make modifications that remain, either edit the 
files directly, or use the development environment found in the link above.