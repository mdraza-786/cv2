import cv2

import numpy as np

image=cv2.imread("phase6\shape.png")
gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)

_,thresh=cv2.threshold(gray,200,255,cv2.THRESH_BINARY)

contours,hierarchy=cv2.findContours(thresh,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)

cv2.drawContours(image,contours,-1,(0,255,0),3)

cv2.imshow("Contours",image)
cv2.waitKey(0)
cv2.destroyAllWindows()