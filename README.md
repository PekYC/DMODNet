# Small Moving Object Detection Using DMODNet (Development)

This is the code for training, evaluating, and any other data processing
or experimenting for the Small Moving Object Detection project. The code
for simply running predictions can be found at _______________.

## Instructions

...

## Past Attempts

1. Optical Flow using RAFT
Tried and failed. Able to detect big motions, but cannot detect small cars

2. Tensor RPCA
Tensor RPCA is basically _______.
Results were pretty much the same as regular RPCA, but like 50x slower. Maybe
I implemented wrongly, since no publicly available implementation either and 
I tried to implement from scratch, but yeah.

3. uQRPCA+
uQRPCA+ is ______________.
Unfortunately, the results were very bad and like optical flow, failed to detect 
small objects. I got the code directly from the author of the original paper, so
this one is not a problem with my implementation for sure. 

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