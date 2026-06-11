import cv2
import numpy as np
img1= np.ones((300,300),dtype="uint8")
img2= np.zeros((300,300),dtype="uint8")

cv2.circle(img1,(150,150),100,255,-1)
cv2.rectangle(img2,(100,100),(250,250),255,-1)

bitwaise_and=cv2.bitwise_and(img1,img2)
bitwaise_or=cv2.bitwise_or(img1,img2)
bitwaise_not=cv2.bitwise_not(img1)

cv2.imshow("circle",img1)
cv2.imshow("Rectangle",img2)
cv2.imshow("Bitwaise_And",bitwaise_and)
cv2.imshow("Bitwaise_OR",bitwaise_or)
cv2.imshow("Bitwaise_NOT",bitwaise_not)
cv2.waitKey(0)
cv2.destroyAllWindows()
