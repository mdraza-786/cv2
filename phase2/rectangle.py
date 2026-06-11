import cv2
 
image=cv2.imread("phase2/raza.png")

if image is None:
    print("Could: not loaded image")
    
else:
    print("image Loaded")
    pt1=(350, 20)
    pt2=(320+200, 100+100)
    color=(255,0,0)
    thickness=4
    cv2.rectangle(image,pt1,pt2,color,thickness)
    cv2.imshow("Image Focusing Rectangle",image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()