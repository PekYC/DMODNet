# Edit the workspace to the required folder and run this file 
# Change the docker_name to the one saved in the docker file 
WORKSPACE=$PWD
DATA=$PWD/data

# docker build -t object_detection .

docker run -it --rm \
	--gpus all \
	--shm-size=16g \
    -w $WORKSPACE \
	-v $WORKSPACE:$WORKSPACE \
	-v $DATA:$DATA \
	-v /tmp/.X11-unix:/tmp/.X11-unix:rw \
	-e DISPLAY=unix$DISPLAY \
	object_detection2

# docker run -p 5000:5000 your-image-name python app.py