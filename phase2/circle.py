import cv2
 
image=cv2.imread("phase2/raza.png")

if image is None:
    print("Could: not loaded image")
    
else:
    print("image Loaded")
    cv2.circle(image,(450,120),100,(255,0,0),5)
    cv2.imshow("circlein image",image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()