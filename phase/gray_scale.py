import cv2

image= cv2.imread("D:\MY CODE\cv2\phase/raza.png")

if image is not None:
    gray =cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    cv2.imshow("Grayscale Image",gray)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("Could Not load the image ")