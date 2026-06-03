import cv2
import numpy as np

img_path = '/Users/orange/Downloads/images.jpeg'
img = cv2.imread(img_path, 1)

height, width = img.shape[:2]
res = cv2.resize(img,(2*width, 2*height), interpolation = cv2.INTER_CUBIC)
cv2.imshow('Result', res)
cv2.waitKey(0)
cv2.destroyAllWindows()
