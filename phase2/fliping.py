import cv2
 
image=cv2.imread("phase2/raza.png")

if image is None:
    print("Could: not loaded image")
    
else:
    fliped_h=cv2.flip(image,1)
    fliped_v=cv2.flip(image,0)
    fliped_both=cv2.flip(image,-1)
    
    cv2.imshow("original Image",image)
    cv2.imshow("Horizontal Image",fliped_h)
    cv2.imshow("Verticale Image",fliped_v)
    cv2.imshow("Both Image",fliped_both)
    
    cv2.waitKey(0)
    cv2.destroyAllWindows
    