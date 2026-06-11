import cv2
import numpy as np
image=cv2.imread("phase4\low.png")

sharpen_kernel=np.array([
    [0,-1,0],
    [-1,5,-1],
    [0,-1,0]
])

sharpend=cv2.filter2D(image,-4,sharpen_kernel)
median=cv2.medianBlur(sharpend,5)
cv2.imshow("Original Iamge ",image)
cv2.imshow("median Image ",median)
cv2.imshow("Sharpning Image ",sharpend)


cv2.waitKey(0)
cv2.destroyAllWindows()