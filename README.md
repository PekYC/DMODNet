# Small Moving Object Detection Using DMODNet (Development)

This is the code for training, evaluating, and any other data processing
or experimenting for the Small Moving Object Detection project. The code
for simply running predictions can be found at the [production branch](https://github.com/PekYC/DMODNet/tree/production).

## Documentation

1. `main.py`
Where the DMODNet architecture is defined. Also where the train script is.

2. `process_patch_dmod.py`
Runs a single patch of images through dmod. Mostly used to check effects of post-processing effects.

3. `get_dmod_coords.py` & `get_rpca_coords.py`
Runs DMOD and RPCA on a folder of images respectively, and outputs a list of dictionaries, each item representing the detected coordinates in each frame.

4. `generate_video.py`
Makes use of either the dmod script or rpca script with ffmpeg to draw the coordinates onto the original frame, then combine the frames together to make a video using ffmpeg.

5. `run_evaluation.py`
Runs on an entire test folder, with each subfolder representing one video. Generates metrics like recall, precision, f1, and fps onto a txt file.

6. Components folder: A bunch of files that are used in other scripts, including post-processing methods, drawing boxes, etc. Some are legacy code and not used.

7. tools folder: Splits SAT and VISO datasets respectively into patches (eg: [0001.jpg, 0002.jpg, 0003.jpg], [0002.jpg, 0003.jpg, 0004.jpg]). Each patch is a subfolder. This is necessary because training DMOD requires patches, rather than one whole folder. The size of the patch represents how many images are fed into the model for one prediction.

## Past Attempts

1. Optical Flow using RAFT
Tried and failed. Able to detect big motions, but cannot detect small cars

2. Tensor RPCA
Tensor RPCA is basically RPCA but without flattening the images into 1D-arrays.
So TRPCA is calculating on a 3D matrix of (Height, Width, Time) instead of a 
2D-array of (Height * Width, Time) like in standard RPCA. The idea is that the 
model has additional information to work with, namely the spatial dimention.
However, the results were pretty much the same as regular RPCA, but like 50x 
slower. Maybe I implemented wrongly, since no publicly available implementation 
either and I tried to implement from scratch, but yeah.

3. uQRPCA+
uQRPCA+ is RPCA but with imaginary numbers instead of just real numbers. The idea
is that instead of dealing with grayscale images, we can now process colour images.
Again, this is to give the model more information to work with while still remaining
as a 2D image (albeit with imaginary numbers). Unfortunately, the results were very 
bad and like optical flow, failed to detect small objects. I got the code directly 
from the author of the original paper, so this one is not a problem with my 
implementation for sure. 

4. ByteTrack (to replace SORT)
Because ByteTrack matches high-score and low-score detection boxes, it has a 
built-in max_age of 1. Meaning, if an object goes missing for 2 or more frames,
ByteTrack stops tracking it. This increases the amount of "blinking" in the 
final output. In the end, simply using SORT with a higher max age worked better.




## Future Works

1. ByteTrack revisited
Earlier, it was mentioned that ByteTrack failed because it has a built-in max age
of 1. However, the creators of ByteTrack did so because of its unique feature to
match high and low score detection boxes. The idea is that when an object is 
occulded or lighting change a bit, its confidence score will drop from high to low, 
and ByteTrack will still be able to track it. In my implementation, I simply filtered
out all pixels below a certain brightness. So it was an unfair comparison as I was
not using ByteTrack's main feature. 

Future attempts at this project can attempt to assign a confidence score to each of
the detection boxes. This is easier said than done because DMOD outputs a digital 
image (brightness from 0-255) while cv2.contours() requires a binary image. 


2. Displacement Filter
One of the biggest weaknesses of DMOD is it is extremely sensitive to windy scenes. 
A gust of wind can cause a branch or tarp to constantly sway and oscillate in place. 
Since this is still movement, it is picked up by DMOD, thus leading to many false positives.

One way to counter this is to measure the displacement of each object over several 
frames. The idea is that regular objects like people, planes, or vehicles will move in a
certain direction (not necessarily linear, but at least in the same general direction 
throughout the video), thus generating displacement. On the other hand, objects that
sway and osciallate in place have 0 or very low displacement. A simple filter can be set
up to ignore objects with displacement below a certain threshold. 

The downsides to this method is it cannot detect objects that move in place, such as 
machinery or things that rotate, or whatever. Also, it is still susceptible to clouds
generating false positives.

## References

1. Main reference paper: <br>
"DMODNet: Deep Unfolding Network for Moving Object Detection in Satellite Videos"
    IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, Vol. 19 (2026).
    DOI/URL: https://ieeexplore.ieee.org/document/11419723

2. VISO Dataset: https://github.com/QingyongHu/VISO <br>
Yin, Q., Hu, Q., Liu, H., Zhang, F., Wang, Y., Lin, Z., An, W., & Guo, Y. (2021). Detecting and tracking small and dense moving objects in satellite videos: A benchmark. IEEE Transactions on Geoscience and Remote Sensing.

3. SAT-MTB Dataset: https://github.com/Alioth2000/RASVSR <br>
Wang, H., Li, S., & Zhao, M. (2024). A lightweight recurrent aggregation network for satellite video super-resolution. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 17, 685-695. https://doi.org/10.1109/JSTARS.2023.3332449