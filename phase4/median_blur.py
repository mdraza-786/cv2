import cv2

image=cv2.imread("phase4/flower.png")

median_blur=cv2.medianBlur(image,13)

cv2.imshow("Original Image",image)
cv2.imshow("Median Blur",median_blur)
cv2.waitKey(0)
cv2.destroyAllWindows()