import cv2

image= cv2.imread("D:\MY CODE\cv2\phase/raza.png")

if image is not None:
    cv2.imshow("Image Showing",image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

else:
    print("Image is Not Loaded")