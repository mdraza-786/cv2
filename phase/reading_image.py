import cv2

image= cv2.imread("phase/raza.png")

if image is None:
    print("else : Image is not loaded")

else:
    print("Image is Succeessfuly Loded")