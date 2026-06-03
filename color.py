import cv2
import numpy as np

image_path = '/Users/orange/Downloads/images.jpeg'
frame = cv2.imread(image_path)
hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

# 取图片中心点的HSV值
h, w = frame.shape[:2]
print(hsv[h//2, w//2])