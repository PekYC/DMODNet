# Modify this part based on your folder names
DATA_DIR_NAME = "data"
OUTPUT_DIR_NAME = "output"
IMAGE_NAME = "dmodnet_v2"

DATA_PATH = $PWD/$DATA_DIR_NAME
OUTPUT_PATH = $PWD/$OUTPUT_DIR_NAME

docker run -it --rm \
	--gpus all \
	--shm-size=16g \
    -w /home/ \
	-v $DATA_PATH:/home/$DATA_DIR_NAME \
	-v $OUTPUT_PATH:/home/$OUTPUT_DIR_NAME \
	$IMAGE_NAME
