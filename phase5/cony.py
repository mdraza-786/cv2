import cv2

image=cv2.imread("phase5\man.png")

edge=cv2.Canny(image,70,70)

cv2.imshow("ORIGINAL IMAGE",image)
cv2.imshow("Cony_edge",edge)
cv2.waitKey()
cv2.destroyAllWindows()