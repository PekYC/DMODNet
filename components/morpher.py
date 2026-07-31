import numpy as np
import cv2

def closer(frame, kernel_size):
    kernel = np.ones(kernel_size, np.uint8)

    frame = cv2.erode(frame, kernel, iterations=1)
    frame = cv2.dilate(frame, kernel, iterations=1)

    return frame

def opener(frame, kernel_size):
    kernel = np.ones(kernel_size, np.uint8)

    frame = cv2.dilate(frame, kernel, iterations=1)
    frame = cv2.erode(frame, kernel, iterations=1)

    return frame
