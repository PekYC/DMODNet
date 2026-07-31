import cv2
import numpy as np

def amfd(prev_frame, curr_frame, next_frame):
    dt1 = cv2.absdiff(curr_frame, prev_frame)
    dt2 = cv2.absdiff(next_frame, prev_frame)
    dt3 = cv2.absdiff(next_frame, curr_frame)

    Id = ((dt1 + dt2 + dt3) / 3).astype(np.float32)
    
    return Id