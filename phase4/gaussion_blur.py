import cv2

image=cv2.imread("phase4/free-nature-images.jpg")

gaussion_blur=cv2.GaussianBlur(image,(7,7),5)

cv2.imshow("Original image",image)
cv2.imshow("Gussiour Blur",gaussion_blur)

cv2.waitKey(0)
cv2.destroyAllWindows()