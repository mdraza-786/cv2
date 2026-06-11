import cv2
 
image=cv2.imread("phase2/raza.png")

if image is not None:
    cropped = image[100:200,150:115]
    cv2.imshow("Orignal Image ",image) 
    cv2.imshow("Cropped image",cropped)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

else:
    print("Could : image not fouund")