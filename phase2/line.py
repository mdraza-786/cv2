import cv2
 
image=cv2.imread("phase2/raza.png")

if image is None:
    print("Could: not loaded image")
    
else:
    print("image Loaded")
    pt1=(1000,0)
    pt2=(100,100)
    color=(255,0,0)
    thickness=4
    
    cv2.line(image,pt1,pt2,color,thickness)
    cv2.imshow("Line Drawing",image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()